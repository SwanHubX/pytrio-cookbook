# AgentOPSD（Agent 轨迹在线自蒸馏）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/agentopsd>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

将在线自蒸馏（OPSD）扩展到长轨迹多轮交互 Agent 场景（ALFWorld）：结合静态 SkillBank 经验资产构造同快照 Self-Teacher，通过 `compute_logprobs_async` 提供稠密反馈，并结合轮次级信念递归（turn-level belief-recursion）信用分配与内置 `ppo` loss 更新策略。

## 核心要点

- **训练范式**：Agent 在线自蒸馏（ALFWorld + SkillBank 同快照 Self-Teacher + 轮次级信用分配）
- **核心 PyTRIO API**：`sample_async`、`compute_logprobs_async`、`forward_backward_async(loss_fn="ppo")`、`optim_step_async`
- **环境依赖**：**Python ≥ 3.13**、本地 ALFWorld / TextWorld 环境（`alfworld-download`）

## 目标文件规划

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（显式声明 `requires-python = ">=3.13"` 与 `alfworld` 等依赖） |
| `skills/alfworld/` | 供 Self-Teacher 使用的固定 SkillBank 静态资产 |
| `data.py` | 游戏数据与轨迹构造 |
| `protocol.py` | 多轮交互协议与解析 |
| `environment.py` | ALFWorld 环境封装 |
| `skills.py` | SkillBank 检索与特权 prompt 构造 |
| `rollout.py` | 多轮交互轨迹采集 |
| `teacher.py` | 同快照 Self-Teacher `compute_logprobs_async` 打分 |
| `advantages.py` | 轮次级信念递归信用分配 |
| `loss.py` | 损失与指标统计辅助模块 |
| `train.py` | 训练主入口 |
| `eval.py` | 评测脚本 |
| `analysis.py` | 训练与评测分析 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/agentopsd>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/agentopsd>
