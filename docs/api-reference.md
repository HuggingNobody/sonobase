# API 参考

以下列出稳定的公共接口。完整签名以源码 docstring 为准。

## `sonobase`（顶层）

- `LogMelSpectrogram` —— 对数梅尔谱提取器。
- `Config`, `FeatureConfig`, `MaskConfig`, `ModelConfig`, `TrainConfig` —— 配置对象。
- `__version__` —— 版本字符串。

## `sonobase.features`

- `LogMelSpectrogram(config=None, **overrides)`：`__call__(signal) -> (n_mels, T)`。
- `stft(signal, n_fft, hop_length, win_length=None, *, center=True, window=None)`。
- `magnitude_spectrogram(...) -> (n_freq, T)`：`power=1` 幅度谱，`power=2` 功率谱。
- `hann_window(win_length)`、`frame_signal(signal, frame_length, hop_length, *, center=True)`。
- `mel_filterbank(sample_rate, n_fft, n_mels, f_min=0, f_max=None, *, htk=False, norm="slaney")`。
- `hz_to_mel(hz, *, htk=False)`、`mel_to_hz(mel, *, htk=False)`。

## `sonobase.masking`

- `RandomPatchMask`、`BlockMask`、`TimeFrequencyMask`：`__call__(spec) -> MaskResult`。
- `build_masker(config: MaskConfig, *, rng=None)`。
- `MaskResult`：`.mask`、`.grid`、`.num_masked`、`.mask_ratio`、`.keep_indices`、`.mask_indices`。
- `patch_grid_shape(spec_shape, patch_freq, patch_time)`。

## `sonobase.augment`

- `SpecAugment`、`GaussianNoise`、`Gain`、`TimeShift`、`Compose`。
- `mixup(spec_a, spec_b, alpha=0.2, *, rng=None) -> (mixed, lam)`。

## `sonobase.losses`

- `info_nce(z1, z2, temperature=0.2) -> float`（别名 `nt_xent`）。
- `masked_reconstruction_loss(pred, target, mask, *, normalize_target=False) -> float`。

## `sonobase.schedule`

- `warmup_cosine(step, warmup_steps, max_steps, base_lr, min_lr=0.0) -> float`。
- `WarmupCosineSchedule(base_lr, warmup_steps, max_steps, min_lr=0.0)`。

## `sonobase.data`

- `ManifestEntry`、`read_manifest`、`write_manifest`、`build_manifest_from_dir`。
- `SpectrogramDataset(sources, *, feature=None, augment=None, num_frames=None, root=None)`。

## `sonobase.models`（需要 `torch` extra）

- `SpectrogramTransformer(config=None, **overrides)`：`forward -> (B, embed_dim)`，
  `forward_features -> (B, N, embed_dim)`，`embed(x)` 用于推理。
- `MaskedSpectrogramAutoencoder(config=None, mask_ratio=0.75)`：`forward -> {"loss","pred","mask"}`。
- `ContrastiveAudioModel(config=None, *, encoder=None, temperature=0.2)`：
  `forward(view1, view2) -> {"loss","z1","z2"}`，`encode(x)`。
- `LinearProbe(encoder, num_classes, *, freeze_encoder=True)`。
- `build_model(name, *args, **kwargs)`、`available_models()`、`torch_available()`。

## `sonobase.train`（需要 `torch` extra）

- `Trainer(model, config: TrainConfig, compute_loss)`：`fit(batches)`、`train_step(batch)`、
  `save_checkpoint(path)`。
- `mae_loss(model, batch)`、`contrastive_loss(model, batch)`。
- `build_optimizer(model, config)`、`param_groups(model, weight_decay)`。
