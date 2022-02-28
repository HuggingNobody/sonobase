# 示例 (Examples)

这里收录了一些可直接运行的小脚本，展示 sonobase 的典型用法。

| 脚本 | 说明 | 是否需要 torch |
| --- | --- | --- |
| `extract_logmel.py` | 从 WAV（或合成音）提取对数梅尔谱 | 否 |
| `pretrain_mae.py` | 用掩码谱图自编码器做一次小规模预训练 | 是 |
| `pretrain_contrastive.py` | 用对比学习（NT-Xent）做一次小规模预训练 | 是 |

运行前请先安装项目：

```bash
pip install -e ".[torch]"     # 需要神经网络示例时
```

每个脚本都可以直接执行，例如：

```bash
python examples/extract_logmel.py path/to/audio.wav
```
