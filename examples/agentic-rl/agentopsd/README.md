# AgentOPSD（Agent 轨迹在线自蒸馏）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/agentopsd>

将在线自蒸馏（OPSD）扩展到长轨迹多轮交互 Agent 场景（ALFWorld）：结合静态 SkillBank 经验资产构造同快照 Self-Teacher，通过 `compute_logprobs_async` 提供稠密反馈，并结合轮次级信念递归（turn-level belief-recursion）信用分配与内置 `ppo` loss 更新策略。

> **成本提示**：正式 80-step 配置每个 update 采样 `16 × 8 = 128` 条长轨迹并叠加同轨迹 Teacher 复评，建议先运行 1-step smoke 验证环境与全链路后再启动完整训练。

## 核心要点

- **训练范式**：Agent 在线自蒸馏（ALFWorld + 固定 SkillBank 同快照 Self-Teacher + 轮次级信用分配 + 内置 `ppo`）
- **核心 PyTRIO API**：`sample_async`、`compute_logprobs_async`、`forward_backward_async(loss_fn="ppo")`、`optim_step_async`
- **环境依赖**：**Python ≥ 3.13**、本地 `alfworld==0.4.2`（TextWorld / PDDL）及 `alfworld-download` 游戏数据

## 文件说明

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`requires-python = ">=3.13"`，`pytrio`、`alfworld`、`spacy`、`swanlab` 等） |
| `skills/alfworld/` | 供 Self-Teacher 使用的固定 SkillBank 静态经验资产与映射配置 |
| `data.py` | ALFWorld 游戏数据加载（默认读取本目录 `datasets/alfworld`） |
| `protocol.py` | 多轮交互协议与动作解析 |
| `environment.py` | ALFWorld / TextWorld 环境封装与资源清理 |
| `skills.py` | SkillBank 检索与特权 Teacher prompt 构造 |
| `rollout.py` | 多轮长轨迹交互采样 |
| `teacher.py` | 同快照 Self-Teacher `compute_logprobs_async` 复评打分 |
| `advantages.py` | 轮次级信念递归信用分配 |
| `loss.py` | 损失与指标统计辅助模块 |
| `train.py` | 训练主入口 |
| `eval.py` | `valid_seen`（140 题）与 `valid_unseen`（134 题）共 274 题评测脚本 |
| `analysis.py` | 汇总 `eval_results/` 并绘制 checkpoint 对比图 |

## 环境准备

```bash
trio login
swanlab login

cd examples/agentic-rl/agentopsd
uv sync
uv run alfworld-download --data-dir "$PWD/datasets/alfworld"
```

## 快速运行

### 1. 1-step 冒烟验证

```bash
uv run python train.py \
    --max-steps 1 \
    --tasks-per-update 1 \
    --group-size 4 \
    --max-turns 20 \
    --teacher-concurrency 4 \
    --save-every 1 \
    --seed 3 \
    --run-name agentopsd-smoke \
    --swanlab-mode disabled
```

### 2. 启动 80-step 正式训练

```bash
uv run python train.py \
    --base-model Qwen/Qwen3.5-4B \
    --max-steps 80 \
    --tasks-per-update 16 \
    --group-size 8 \
    --max-turns 50 \
    --max-trajectory-tokens 14336 \
    --max-action-tokens 512 \
    --temperature 1.0 \
    --top-p 1.0 \
    --teacher-concurrency 16 \
    --gamma 0.95 \
    --reshape-lambda 0.5 \
    --weight-bound 0.2 \
    --ppo-clip-low 0.8 \
    --ppo-clip-high 1.24 \
    --lora-rank 32 \
    --learning-rate 4e-6 \
    --save-every 40 \
    --seed 42 \
    --run-name agentopsd-alfworld-qwen35-4b \
    --swanlab-mode online
```

### 3. 评测 Base 与 checkpoint

```bash
# 评测 Base 模型（valid_seen + valid_unseen 共 274 题）
uv run python eval.py \
    --base-model Qwen/Qwen3.5-4B \
    --split all \
    --games-per-batch 16 \
    --temperature 0.01 \
    --seed 42 \
    --output eval_results/base-qwen35-4b-eval.jsonl \
    --swanlab-mode disabled

# 评测训练后的 Sampler 权重
uv run python eval.py \
    --base-model Qwen/Qwen3.5-4B \
    --model-path 'trio://RUN_ID/sampler_weights/WEIGHTS_NAME' \
    --split all \
    --games-per-batch 16 \
    --temperature 0.01 \
    --seed 42 \
    --output eval_results/checkpoint-eval.jsonl \
    --swanlab-mode disabled

uv run python analysis.py
```

## 预期结果

训练阶段可在 SwanLab 观察成功率、非法动作率、同快照 Self-Teacher reverse KL 与 turn-level credit 指标；评测阶段通过 `eval.py` 与 `analysis.py` 对比 Base、Step 40 与 Step 80 在 seen / unseen 游戏集上的成功率变化。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/agentopsd>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/agentopsd>
