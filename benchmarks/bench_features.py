"""Micro-benchmark for log-mel feature extraction.

Not a rigorous benchmark -- just a quick way to eyeball throughput while
iterating on the NumPy feature stack.

Usage::

    python benchmarks/bench_features.py --clips 200 --seconds 4
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from sonobase import LogMelSpectrogram


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=200)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--n-mels", type=int, default=64)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    sr = 16000
    signals = [
        rng.standard_normal(int(args.seconds * sr)).astype(np.float32) for _ in range(args.clips)
    ]
    extractor = LogMelSpectrogram(n_mels=args.n_mels)

    # warm up (build filterbank / window caches, JIT-free but fair)
    extractor(signals[0])

    start = time.perf_counter()
    for sig in signals:
        extractor(sig)
    elapsed = time.perf_counter() - start

    audio_seconds = args.clips * args.seconds
    print(f"processed {args.clips} clips ({audio_seconds:.0f}s audio) in {elapsed:.3f}s")
    print(f"throughput: {audio_seconds / elapsed:.1f}x realtime")


if __name__ == "__main__":
    main()
