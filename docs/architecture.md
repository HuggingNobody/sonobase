# 架构总览

sonobase 刻意分成「纯 NumPy 核心」与「PyTorch 模型层」两部分，二者通过配置对象
（`sonobase.config`）解耦。

```
                    ┌───────────────────────────┐
   waveform  ─────▶ │  features/  (NumPy)        │ ─▶ log-mel (n_mels, T)
                    │   stft · melscale · logmel │
                    └───────────────────────────┘
                                 │
             ┌───────────────────┼────────────────────┐
             ▼                   ▼                    ▼
      ┌────────────┐      ┌────────────┐       ┌────────────┐
      │ masking/   │      │ augment/   │       │ data/      │
      │ (MAE 遮挡) │      │ (对比视图) │       │ dataset    │
      └────────────┘      └────────────┘       └────────────┘
             │                   │                    │
             └───────────────────┴────────────────────┘
                                 │  (可选 torch extra)
                                 ▼
                    ┌───────────────────────────┐
                    │  models/  (PyTorch)        │
                    │   PatchEmbed · Transformer │
                    │   MAE · Contrastive · Probe│
                    └───────────────────────────┘
                                 │
                                 ▼
                    ┌───────────────────────────┐
                    │  train/  Trainer + optim   │
                    └───────────────────────────┘
```

## 模块职责

| 包 | 依赖 | 职责 |
| --- | --- | --- |
| `sonobase.config` | 无 | 特征 / 掩码 / 模型 / 训练四组 dataclass 配置与序列化 |
| `sonobase.features` | NumPy | STFT、梅尔滤波器组、对数梅尔谱 |
| `sonobase.masking` | NumPy | patch 网格划分与三种掩码策略 |
| `sonobase.augment` | NumPy | SpecAugment、噪声、增益、时移、mixup、Compose |
| `sonobase.losses` | NumPy | InfoNCE / NT-Xent 与掩码重建损失的参考实现 |
| `sonobase.schedule` | 无 | warmup + cosine 学习率 |
| `sonobase.data` | NumPy | JSONL 清单与谱图数据集 |
| `sonobase.models` | PyTorch | 骨干编码器、MAE、对比模型、线性探针 |
| `sonobase.train` | PyTorch | 优化器分组、训练循环、检查点 |

## 关键约定

- **Patch 顺序**：谱图按 `(freq, time)` 行主序切 patch，`PatchEmbed`、`patchify`
  与二维 sincos 位置编码三者严格保持同一顺序，保证 MAE 的遮挡 / 还原可对齐。
- **位置编码**：使用无参数的二维 sine-cosine 编码，因此编码器天然支持变长时间轴，
  不需要为不同时长重新初始化。
- **可选依赖边界**：`import sonobase.models` 本身不导入 torch，具体模型类在首次访问时
  才惰性加载（见 `models/__init__.py` 的 `__getattr__`）。

## 为什么参考实现用 NumPy

损失与掩码的数学在 `losses.py` / `masking.py` 里有一份纯 NumPy 版本，既作为可读的
「规范」，也让绝大多数单测无需 GPU / torch 即可运行；`models` 里的 torch 版本再用
张量算子复刻同样的目标，二者在测试中互相印证。
