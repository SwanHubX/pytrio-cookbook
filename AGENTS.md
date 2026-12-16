# AGENTS.md

本文件面向在 `pytrio-cookbook` 仓库中工作的 AI Coding Agent。

## 仓库定位

- `pytrio-cookbook` 是 **PyTRIO 官方案例仓库**，不是训练框架。
- 严禁创建跨案例共享的 Python 框架包（如 `pytrio_cookbook/`、`common/`、`core/`）。每个案例目录必须保持自包含，直接调用 `import pytrio as trio`。

## 目录规则

- 两级路径（`examples/<category>/<case>/`）：`getting-started`、`sft`、`agentic-rl`
- 三级路径（`examples/<category>/<algorithm>/<task>/`）：`preference`、`rl`、`distillation`
- 目录名统一 `kebab-case`，Python 模块名统一 `snake_case`。
- 每个算法目录和叶节点案例目录都必须有 `README.md`；凡包含 `.py` 源码的案例目录都必须有独立 `pyproject.toml`。

## 编写与调试 PyTRIO 代码

- 编写、迁移或调试 PyTRIO 训练/推理脚本时，建议先参考官方 [pytrio-skill](https://github.com/SwanHubX/pytrio-skill) 与 [PyTRIO 文档](https://docs.pytrio.com) 核对 SDK API 签名与 `Datum` 对齐细节。
- 修改目录结构或新增案例后，必须更新根 `README.md`（及对应算法 `README.md`）并运行：

```bash
python3 scripts/check_structure.py
```
