"""Command-line interface for sonobase.

``info`` / ``features`` / ``mask-demo`` only need the NumPy core; ``pretrain-*``
and ``extract`` require the optional ``torch`` extra and import it lazily. The
parser is split out from :func:`main` so it can be unit-tested directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import numpy as np

from sonobase.config import Config, MaskConfig
from sonobase.features.logmel import LogMelSpectrogram
from sonobase.masking import build_masker
from sonobase.utils.io import read_wav, save_array
from sonobase.version import __version__


def _synthetic_tone(sample_rate: int, seconds: float = 1.0, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _cmd_info(args: argparse.Namespace) -> int:
    payload = {"version": __version__, "config": Config().to_dict()}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    extractor = LogMelSpectrogram(n_mels=args.n_mels, sample_rate=args.sample_rate)
    if args.input:
        signal, sr = read_wav(args.input)
        print(f"loaded {args.input}: {len(signal)} samples @ {sr} Hz")
    else:
        signal = _synthetic_tone(args.sample_rate)
        print("no --input given; using a 1s 440 Hz tone")
    feats = extractor(signal)
    print(f"log-mel shape: {feats.shape}  range: [{feats.min():.2f}, {feats.max():.2f}]")
    if args.output:
        save_array(args.output, feats)
        print(f"saved features to {args.output}")
    return 0


def _cmd_mask_demo(args: argparse.Namespace) -> int:
    config = MaskConfig(strategy=args.strategy, mask_ratio=args.mask_ratio)
    spec = np.zeros((args.n_mels, args.frames), dtype=np.float32)
    masker = build_masker(config, rng=np.random.default_rng(args.seed))
    result = masker(spec)
    print(f"strategy      : {args.strategy}")
    print(f"patch grid    : {result.grid[0]} x {result.grid[1]} = {result.num_patches} patches")
    print(f"masked patches: {result.num_masked}")
    print(f"mask ratio    : {result.mask_ratio:.3f}")
    return 0


def _load_spectrograms(args: argparse.Namespace, feature: LogMelSpectrogram) -> list[np.ndarray]:
    from sonobase.data.dataset import SpectrogramDataset
    from sonobase.data.manifest import read_manifest

    rng = np.random.default_rng(args.seed)
    if args.manifest:
        dataset = SpectrogramDataset(
            read_manifest(args.manifest),
            feature=feature,
            num_frames=args.frames,
            root=args.root,
            rng=rng,
        )
    else:
        freqs = np.linspace(200.0, 2000.0, args.num_clips)
        clips = [_synthetic_tone(feature.config.sample_rate, freq=float(f)) for f in freqs]
        dataset = SpectrogramDataset(clips, feature=feature, num_frames=args.frames, rng=rng)
    return [dataset[i] for i in range(len(dataset))]


def _cmd_pretrain_mae(args: argparse.Namespace) -> int:
    import torch

    from sonobase.config import TrainConfig
    from sonobase.models import MaskedSpectrogramAutoencoder
    from sonobase.train import Trainer, mae_loss

    feature = LogMelSpectrogram(n_mels=args.n_mels)
    specs = np.stack(_load_spectrograms(args, feature)).astype(np.float32)
    tensor = torch.from_numpy(specs)

    model = MaskedSpectrogramAutoencoder(mask_ratio=args.mask_ratio)
    config = TrainConfig(max_steps=args.steps, warmup_steps=min(2, args.steps), log_every=1)
    trainer = Trainer(model, config, mae_loss)

    def batches():
        for _ in range(args.steps):
            idx = torch.randint(0, tensor.shape[0], (args.batch_size,))
            yield tensor[idx]

    history = trainer.fit(batches())
    print(f"finished {trainer.step} steps; final loss {history[-1]:.4f}")
    if args.output:
        trainer.save_checkpoint(args.output)
        print(f"saved checkpoint to {args.output}")
    return 0


def _cmd_pretrain_contrastive(args: argparse.Namespace) -> int:
    import torch

    from sonobase.augment import Compose, GaussianNoise, SpecAugment
    from sonobase.config import TrainConfig
    from sonobase.models import ContrastiveAudioModel
    from sonobase.train import Trainer, contrastive_loss

    feature = LogMelSpectrogram(n_mels=args.n_mels)
    specs = np.stack(_load_spectrograms(args, feature)).astype(np.float32)
    tensor = torch.from_numpy(specs)
    rng = np.random.default_rng(args.seed)
    augment = Compose([SpecAugment(rng=rng), GaussianNoise(0.1, rng=rng)])

    model = ContrastiveAudioModel(temperature=args.temperature)
    config = TrainConfig(max_steps=args.steps, warmup_steps=min(2, args.steps), log_every=1)
    trainer = Trainer(model, config, contrastive_loss)

    def _view(batch_np: np.ndarray) -> torch.Tensor:
        views = np.stack([augment(s) for s in batch_np]).astype(np.float32)
        return torch.from_numpy(views)

    def batches():
        for _ in range(args.steps):
            idx = torch.randint(0, tensor.shape[0], (args.batch_size,))
            batch_np = specs[idx.numpy()]
            yield _view(batch_np), _view(batch_np)

    history = trainer.fit(batches())
    print(f"finished {trainer.step} steps; final loss {history[-1]:.4f}")
    if args.output:
        trainer.save_checkpoint(args.output)
        print(f"saved checkpoint to {args.output}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    import torch

    from sonobase.models import SpectrogramTransformer

    feature = LogMelSpectrogram(n_mels=args.n_mels)
    if args.input:
        signal, _ = read_wav(args.input)
    else:
        signal = _synthetic_tone(feature.config.sample_rate)
    spec = feature(signal)
    frames = (spec.shape[1] // 16) * 16
    spec = spec[:, :frames]

    encoder = SpectrogramTransformer()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        model_state = state.get("model", state)
        encoder.load_state_dict(
            {k[len("encoder.") :]: v for k, v in model_state.items() if k.startswith("encoder.")},
            strict=False,
        )
    embedding = encoder.embed(torch.from_numpy(spec).unsqueeze(0))
    vector = embedding.squeeze(0).numpy()
    print(f"embedding dim: {vector.shape[0]}")
    if args.output:
        save_array(args.output, vector)
        print(f"saved embedding to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonobase",
        description="Self-supervised audio representation learning toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"sonobase {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="print version and default configuration")
    p_info.set_defaults(func=_cmd_info)

    p_feat = sub.add_parser("features", help="extract a log-mel spectrogram")
    p_feat.add_argument("--input", help="input WAV file (defaults to a synthetic tone)")
    p_feat.add_argument("--output", help="write the features to this .npy file")
    p_feat.add_argument("--n-mels", type=int, default=64)
    p_feat.add_argument("--sample-rate", type=int, default=16000)
    p_feat.set_defaults(func=_cmd_features)

    p_mask = sub.add_parser("mask-demo", help="show masking statistics for a spectrogram")
    p_mask.add_argument("--strategy", default="random", choices=["random", "block", "timefreq"])
    p_mask.add_argument("--mask-ratio", type=float, default=0.75)
    p_mask.add_argument("--n-mels", type=int, default=64)
    p_mask.add_argument("--frames", type=int, default=96)
    p_mask.add_argument("--seed", type=int, default=0)
    p_mask.set_defaults(func=_cmd_mask_demo)

    p_mae = sub.add_parser("pretrain-mae", help="masked-spectrogram pretraining (needs torch)")
    _add_pretrain_args(p_mae)
    p_mae.add_argument("--mask-ratio", type=float, default=0.75)
    p_mae.set_defaults(func=_cmd_pretrain_mae)

    p_con = sub.add_parser(
        "pretrain-contrastive", help="contrastive pretraining (needs torch)"
    )
    _add_pretrain_args(p_con)
    p_con.add_argument("--temperature", type=float, default=0.2)
    p_con.set_defaults(func=_cmd_pretrain_contrastive)

    p_ext = sub.add_parser("extract", help="extract a clip embedding (needs torch)")
    p_ext.add_argument("--input", help="input WAV file (defaults to a synthetic tone)")
    p_ext.add_argument("--checkpoint", help="encoder/model checkpoint to load")
    p_ext.add_argument("--output", help="write the embedding to this .npy file")
    p_ext.add_argument("--n-mels", type=int, default=64)
    p_ext.set_defaults(func=_cmd_extract)

    return parser


def _add_pretrain_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", help="JSONL manifest of clips (else synthetic data)")
    parser.add_argument("--root", help="base directory for relative manifest paths")
    parser.add_argument("--output", help="write a checkpoint to this path")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-clips", type=int, default=16)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 1
    return int(func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
