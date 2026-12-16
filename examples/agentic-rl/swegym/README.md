# SWE-Gym（编码 Harness RL）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/swegym>

将真实的编码 Agent Harness（默认 Codex + Docker 隔离仓库容器）接入 PyTRIO 执行 GRPO 强化学习：模型驱动 Codex 在独立仓库容器中读代码、修 bug，随后将补丁打到全新干净容器中运行官方单元测试判分（全过得 `1`，否则 `0`），并基于每题 16 次独立 session 的得分差异使用 `importance_sampling` 更新 `Qwen/Qwen3.5-4B` LoRA 权重。

> **架构说明**：本案例的容器调度、Codex 代理与 OpenAI/Responses 协议转发由外部轻量工具 [Rondo-RL](https://github.com/KMnO4-zx/Rondo-RL) 驱动。遵循 `pytrio-cookbook`「不做框架」的定位，本目录保留面向 PyTRIO 的任务配置、数据与镜像准备脚本及题集入口，不将整套 `Rondo-RL` 框架源码拷贝进本仓库。

## 核心要点

- **训练范式**：Harness RL（240 道 SWE-Gym 训练题，每步 4 题 × 每题 16 个独立 session，共 60 步 / 3,840 次 rollout，内置 `importance_sampling` GRPO）
- **核心 PyTRIO API**：`create_lora_training_client`、`forward_backward_async(loss_fn="importance_sampling")`、`optim_step_async`、PyTRIO 推理代理层（`pytrio_shim`）
- **外部前置条件与数据集**：x86_64 Linux + Docker（完整 293 题镜像约 780 GB，小规模试跑 8 题 + 15 题约 30 GB；建议 32 GB 内存）、[Rondo-RL](https://github.com/KMnO4-zx/Rondo-RL) + Codex Harness、`SWE-Bench-Package`（`swegym`）；数据集 `NovaSky-AI/SkyRL-v0-293-data`

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 本目录数据准备脚本的独立依赖声明（`pytrio>=0.2.12`、`huggingface_hub`、`pyarrow`、`pyyaml`） |
| `config.yaml` | SWE-Gym 60 步 GRPO 完整训练配置（模型、Harness、并发、LoRA 与 SwanLab 参数） |
| `prepare.py` | 下载 `SkyRL-v0-293-data`、调用官方 `swegym` harness 生成评分脚本、写出 `tasks.jsonl` 并拉取 Docker 镜像 |
| `tasks.py` | 读取 `prepare.py` 生成的 `tasks.jsonl`（适合小规模试跑） |
| `tasks_240.py` | 过滤 MONAI 后的 240 题完整训练清单入口 |

## 环境准备

1. 准备 `uv`、Docker、PyTRIO 登录，并拉取 [Rondo-RL](https://github.com/KMnO4-zx/Rondo-RL)（按其 README 安装依赖与 `harnesses/`）：

```bash
trio login
docker login

git clone https://github.com/KMnO4-zx/Rondo-RL.git /path/to/Rondo-RL
```

2. 在本目录准备数据集与 Docker 镜像（`swegym` 不在 PyPI，通过 `uv run --with` 临时安装）：

```bash
cd examples/agentic-rl/swegym

# 完整准备 240 道训练题及镜像（小规模试跑可加 --limit 8）
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
    python prepare.py

# 准备 15 道验证测试题（tasks.validation.jsonl）
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
    python prepare.py --split validation
```

如需用 `--verify` 验证标准答案 patch 评分链路，指定 `--rondo-dir /path/to/Rondo-RL`（或环境变量 `RONDO_RL_DIR`）。

## 快速运行

在 `Rondo-RL` 环境中指向本目录的 `config.yaml` 启动 rollout 或 60 步 GRPO 训练：

```bash
# 可选：抽 4 题试跑基座模型 rollout（每题 4 次）
cd /path/to/Rondo-RL
PYTHONPATH=src uv run python -m rondo.rollout \
    /path/to/pytrio-cookbook/examples/agentic-rl/swegym/config.yaml \
    --sessions 4

# 正式 60 步 GRPO 训练（每步 4 题 × 16 session）
PYTHONPATH=src uv run python -m rondo.train \
    /path/to/pytrio-cookbook/examples/agentic-rl/swegym/config.yaml
```

## 预期结果

在 15 道跨仓库验证测试集上（每题试 16 次，共 240 次尝试，关闭显式 thinking 的实验参考结果）：

| Qwen3.5-4B | avg@16（通过的尝试） | pass@16（至少解出一次的题） |
| :--- | :---: | :---: |
| Base | 13.8% (33/240) | 40.0% (6/15) |
| Step 30 | 25.0% (60/240) | 60.0% (9/15) |
| Step 60 | **31.7% (76/240)** | **60.0% (9/15)** |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/swegym>
- Harness 与训练驱动仓库：<https://github.com/KMnO4-zx/Rondo-RL/tree/main/examples/swegym_grpo>
- 实验记录：<https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/swegym/readme.md>
