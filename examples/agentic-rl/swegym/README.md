# SWE-Gym（编码 Harness RL）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/swegym>
> 当前状态：🚧 骨架就绪（待整理轻量接入配置与 `pyproject.toml`）

将真实编码 Agent Harness（Codex + Docker 仓库隔离环境）接入 PyTRIO 进行 GRPO 强化学习：模型驱动 Codex 在独立 Docker 仓库容器中定位并修复 GitHub Issue，依据单元测试通过结果计算奖励并更新策略模型。

> **架构说明**：本案例依赖外部完整编码 Harness（`Rondo-RL` + `Codex` + Docker）。遵循 `pytrio-cookbook`「不做框架」的定位，本目录仅保留面向 PyTRIO 的任务配置、数据准备与最小接入代码，不将整套 `Rondo-RL` 框架源码拷贝进仓库。

## 核心要点

- **训练范式**：Harness RL（外部编码 Agent 在容器内完成多轮代码读写与测试，使用 GRPO `importance_sampling` 更新驱动模型）
- **核心 PyTRIO API**：`forward_backward(_async, loss_fn="importance_sampling")`、`optim_step(_async)`、PyTRIO 推理代理层
- **外部前置条件与数据集**：Docker 引擎（SWE-Gym 仓库镜像）、Codex Harness、`Rondo-RL`、`SWE-Bench-Package`（`swegym`）；数据集 `NovaSky-AI/SkyRL-v0-293-data`

## 目标文件规划

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（声明对 PyTRIO 及外部 harness 依赖） |
| `config.yaml` | SWE-Gym 任务、容器与 GRPO 训练配置 |
| `prepare.py` | 数据准备与任务清单生成 |
| `tasks.py` | SWE-Gym 任务定义与 PyTRIO 接入入口 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/swegym>
- 参考 Harness 实现：<https://github.com/KMnO4-zx/Rondo-RL/tree/main/examples/swegym_grpo>
- 实验说明：<https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/swegym/readme.md>
