# GSPO — DAPO-Math 序列级策略优化

> 官方文档：<https://docs.pytrio.com/examples/rl/gspo>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

在 DAPO-Math 数据集上使用 PyTRIO 的 `forward_backward_custom` 实现 GSPO（Group Sequence Policy Optimization），以 completion 序列级重要性比率（几何平均）替代 token 级比率进行裁剪，并在 AIME25 上验证数学推理提升。

## 核心要点

- **算法**：GSPO（序列级重要性比率 + 序列级裁剪，prompt token 不参与 ratio 计算）
- **核心 PyTRIO API**：`forward_backward_custom`（本地 PyTorch 自定义序列级 loss）、`optim_step`、`save_weights_and_get_sampling_client`
- **数据集**：DAPO-Math（训练）与 AIME25（评测），配合 `math_verify` 校验答案

## 目标文件规划

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`torch`、`math_verify`、`swanlab` 等） |
| `prepare_data.py` | 数据下载与预处理 |
| `data.py` | 数据读取与 `Datum` 构造 |
| `reward.py` | 基于 `math_verify` 的答案奖励计算 |
| `rollout.py` | Group rollout 采样逻辑 |
| `loss.py` | 本地 PyTorch 序列级 GSPO 自定义损失函数 |
| `train.py` | 训练主入口 |
| `eval.py` | AIME25 评测脚本 |
| `analysis.py` | 训练指标与评测结果分析 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/rl/gspo>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/gspo>
