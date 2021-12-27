# 贡献指南

感谢你有兴趣为 **sonobase** 做贡献！本项目目前处于早期阶段，欢迎任何形式的
反馈、bug 报告、文档改进与代码贡献。

## 开发环境

推荐使用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # 核心 + 开发依赖（不含 torch）
pip install -e ".[dev,torch]"    # 需要跑神经网络时再装 torch
```

`torch` 是可选依赖：特征提取、掩码、增强、损失等核心逻辑仅依赖 NumPy，可以在没有
GPU / 没有安装 torch 的环境下完整测试。

## 运行检查

提交前请确保以下命令通过：

```bash
ruff check .
ruff format --check .
mypy
pytest
```

也可以直接安装 [pre-commit](https://pre-commit.com/) 让钩子自动运行：

```bash
pre-commit install
```

## 代码风格

- 遵循 `ruff` 的规则（行宽 100，isort 风格导入）。
- 公共函数 / 类需要类型标注与简短 docstring；仅在“为什么”不显然时才写注释。
- 新增功能请配套测试；数值相关的实现尽量给出可对照的参考值。

## 提交与 PR

- 提交信息推荐使用类似 `feat:` / `fix:` / `docs:` 的前缀，但不强制。
- 一个 PR 尽量只做一件事，方便 review。
- 若改动了公共 API，请在 `CHANGELOG.md` 中补充一条记录。

## 行为准则

参与本项目即表示你同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
