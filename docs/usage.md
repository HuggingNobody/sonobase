# 使用指南

本页覆盖从原始音频到自监督预训练、再到下游特征提取的完整流程。

## 1. 特征提取

`LogMelSpectrogram` 把一维波形转成对数梅尔谱，形状为 `(n_mels, n_frames)`。
它在构造时预计算 Hann 窗与梅尔滤波器组，因此可以在一个数据集上反复调用而不重复建表。

```python
from sonobase import LogMelSpectrogram
from sonobase.config import FeatureConfig

extractor = LogMelSpectrogram(FeatureConfig(sample_rate=16000, n_mels=64))
feats = extractor(waveform)          # (64, T)
```

常用参数（`FeatureConfig`）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `sample_rate` | 16000 | 采样率 |
| `n_fft` / `win_length` | 400 | STFT 窗长（25 ms @16 kHz） |
| `hop_length` | 160 | 帧移（10 ms @16 kHz） |
| `n_mels` | 64 | 梅尔滤波器数量 |
| `f_min` / `f_max` | 50 / 8000 | 频率范围（Hz） |

读取 WAV 使用标准库 `wave`，无需 `soundfile` / `librosa`：

```python
from sonobase.utils.io import read_wav
signal, sr = read_wav("clip.wav")
```

## 2. 掩码策略

谱图先按 `patch_freq x patch_time`（默认 16x16）切成 patch 网格，再由掩码策略标记
需要被遮挡的 patch。目前提供三种：

- `random`：均匀随机遮挡（标准 MAE）。
- `block`：遮挡若干连续矩形块，任务更难。
- `timefreq`：整行（频带）/ 整列（时间）遮挡，接近 SpecAugment 的粗粒度版本。

```python
from sonobase.config import MaskConfig
from sonobase.masking import build_masker

masker = build_masker(MaskConfig(strategy="block", mask_ratio=0.6))
result = masker(feats[:, :96])
result.keep_indices        # 可见 patch 的展平索引
result.mask_indices        # 被遮挡 patch 的展平索引
```

## 3. 数据增强

对比学习需要为同一段音频构造两个不同的视图。增强算子都作用在谱图上：

```python
import numpy as np
from sonobase.augment import Compose, SpecAugment, GaussianNoise, Gain, mixup

rng = np.random.default_rng(0)
augment = Compose([SpecAugment(rng=rng), GaussianNoise(0.1, rng=rng), Gain(-6, 6, rng=rng)])
view = augment(feats)
```

## 4. 组织数据集

```python
from sonobase.data import ManifestEntry, write_manifest
from sonobase.data.dataset import SpectrogramDataset

# 一个 JSON-lines 清单
write_manifest("train.jsonl", [ManifestEntry(path="a.wav"), ManifestEntry(path="b.wav")])

dataset = SpectrogramDataset(
    read_manifest("train.jsonl"), root="/data", num_frames=96
)
spec = dataset[0]          # (n_mels, 96)，自动随机裁剪 / 补零
```

## 5. 预训练

`Trainer` 是一个极简训练循环，接受 `compute_loss(model, batch)` 回调，MAE 与对比
学习共用它：

```python
from sonobase.config import TrainConfig
from sonobase.models import MaskedSpectrogramAutoencoder
from sonobase.train import Trainer, mae_loss

model = MaskedSpectrogramAutoencoder(mask_ratio=0.75)
trainer = Trainer(model, TrainConfig(max_steps=1000, warmup_steps=50), mae_loss)
history = trainer.fit(my_batches)
trainer.save_checkpoint("mae.pt")
```

## 6. 下游线性探针

```python
from sonobase.models import SpectrogramTransformer
from sonobase.models.heads import LinearProbe

encoder = SpectrogramTransformer()          # 载入预训练权重后
probe = LinearProbe(encoder, num_classes=10, freeze_encoder=True)
logits = probe(batch)
```
