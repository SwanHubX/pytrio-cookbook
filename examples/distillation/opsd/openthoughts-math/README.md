# OPSD — OpenThoughts-Math 在线自蒸馏

> 官方文档：<https://docs.pytrio.com/examples/distillation/opsd>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

使用同一初始模型同时担任 Student 与固定在 step 0 的特权 Teacher：Student 仅看题目进行 on-policy 采样，Teacher 在 prompt 中额外看到参考解答并对 Student completion 计算逐 token `compute_logprobs`，通过 reverse-KL 自蒸馏提升数学推理能力。

## 核心要点

- **算法**：On-Policy Self-Distillation（特权 Teacher prompt 提供稠密逐 token 信号，参考解答不直接作为 SFT label）
- **核心 PyTRIO API**：`compute_logprobs(_async)`、`forward_backward(_async, loss_fn="importance_sampling")`
- **数据集**：`siyanzhao/Openthoughts_math_30k_opsd`（训练）与 `yentinglin/aime_2025`（评测）

## 目标文件规划

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`swanlab`、`numpy` 等） |
| `prepare_data.py` | 数据集加载与预处理 |
| `train.py` | 同步版 OPSD 训练脚本 |
| `train_async.py` | 异步版 OPSD 训练脚本 |
| `eval.py` | AIME25 评测脚本 |
| `analysis.py` | 训练与评测分析脚本 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/distillation/opsd>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/opsd>
