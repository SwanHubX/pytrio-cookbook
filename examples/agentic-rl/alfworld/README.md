# ALFWorld（长轨迹具身环境 Agentic RL）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/alfworld>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

在本地 ALFWorld / TextWorld（PDDL）具身文本交互环境中训练长轨迹 Agent（最高 50 轮交互 / 12k tokens）：同一 group 的 rollout 来自同一游戏与相同初始 observation 且持有独立环境实例，环境反馈 token 全部 mask，仅对 assistant action token 执行 PPO 更新。

## 核心要点

- **训练范式**：长轨迹有状态环境 Agentic RL（同游戏独立环境、observation mask、内置 `ppo` loss）
- **核心 PyTRIO API**：`sample_async`、`forward_backward_async(loss_fn="ppo")`、`optim_step_async`
- **环境依赖**：本地安装 `alfworld`（TextWorld / PDDL）并运行 `alfworld-download` 下载游戏数据

## 目标文件规划

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`alfworld`、`swanlab` 等） |
| `data.py` | 游戏列表加载与轨迹 `Datum` 构造 |
| `protocol.py` | 动作指令模板与解析协议 |
| `environment.py` | ALFWorld 游戏环境封装与资源清理 |
| `rollout.py` | 长轨迹多轮环境交互采样 |
| `advantages.py` | 同游戏组内轨迹级优势计算 |
| `train.py` | 训练主入口 |
| `eval.py` | 任务成功率与步数评测 |
| `analysis.py` | 成功率、非法动作率与 token 成本分析 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/alfworld>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/alfworld>
