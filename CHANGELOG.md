# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/) 的风格，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 计划中
- 动量编码器（BYOL / JEPA 风格）分支。
- ESC-50 / UrbanSound8K 等下游任务的线性探针评测脚本。

## [0.1.0] - 2026-07-03

首个公开版本。

### 新增
- NumPy 特征栈：STFT、Slaney 梅尔滤波器组、`LogMelSpectrogram`。
- 三种掩码策略：`random` / `block` / `timefreq`，以及 `MaskResult`。
- 数据增强：SpecAugment、高斯噪声、增益、时移、mixup、`Compose`。
- 损失函数：InfoNCE / NT-Xent 与掩码重建损失的 NumPy 参考实现。
- PyTorch 模型：`SpectrogramTransformer`、`MaskedSpectrogramAutoencoder`、
  `ContrastiveAudioModel`、`LinearProbe`。
- 极简训练循环 `Trainer`（warmup + cosine、梯度裁剪、检查点）。
- `sonobase` 命令行：`info` / `features` / `mask-demo` / `pretrain-*` / `extract`。
- JSONL 清单与 `SpectrogramDataset`。
- 完整的 CI（lint + 多版本测试 + CPU torch 测试）、类型标注与文档。

## [0.0.1] - 2026-06-28

- 项目脚手架、打包配置与最早的特征原型（内部开发）。

[Unreleased]: https://github.com/HuggingNobody/sonobase/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/HuggingNobody/sonobase/releases/tag/v0.1.0
[0.0.1]: https://github.com/HuggingNobody/sonobase/releases/tag/v0.0.1
