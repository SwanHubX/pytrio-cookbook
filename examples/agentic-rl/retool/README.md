# ReTool（代码解释器工具强化学习）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/retool>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

在数学推理任务上训练可多轮调用 Python 代码解释器的 Agent：模型自主编写并执行代码辅助推理，本地隔离沙箱返回执行输出（进入后续上下文但不参与 loss），通过动态 micro-batch packing 与内置 `ppo` loss 完成强化学习更新。

## 核心要点

- **训练范式**：Code-interlaced Agentic RL（多轮 observation mask + outcome reward + 动态 micro-batch packing）
- **核心 PyTRIO API**：`sample_async`、`forward_backward_async(loss_fn="ppo")`、`optim_step_async`
- **执行环境与数据集**：本地 Python subprocess 沙箱（生产处理不可信代码时建议使用容器/专用沙箱并剥离环境变量凭证）；数据集 `BytedTsinghua-SIA/DAPO-Math-17k`（训练）与 AIME25（评测）

## 目标文件规划

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`math_verify`、`swanlab` 等） |
| `prepare_data.py` | DAPO-Math / AIME25 数据准备 |
| `data.py` | 数据读取与多轮轨迹 `Datum` 构造 |
| `protocol.py` | `code_interpreter` 工具调用协议与解析 |
| `sandbox.py` | 本地 Python 代码执行沙箱 |
| `reward.py` | 基于 `math_verify` 的最终答案奖励 |
| `rollout.py` | 多轮代码执行轨迹采样 |
| `train.py` | 训练主入口 |
| `eval.py` | 评测脚本 |
| `analysis.py` | 工具调用率、沙箱成功率与准确率分析 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/retool>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/retool>
