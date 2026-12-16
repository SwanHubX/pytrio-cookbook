# ALFWorld（长轨迹具身环境 Agentic RL）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/alfworld>

在本地 ALFWorld / TextWorld（PDDL）具身文本交互环境中训练长轨迹 Agent（最高 50 轮交互 / 12k tokens）：同一 group 的 rollout 来自同一游戏与相同初始 observation 且各自持有独立环境实例，环境反馈 token 全部 mask（advantage 为 0），仅对 assistant action token 执行内置 `ppo` 更新。

> **成本提示**：正式 80-step 配置每个 update 采样 64 条长轨迹（单条最高 12K tokens），建议先执行 1-step smoke 验证环境与全链路后再启动完整训练。

## 核心要点

- **训练范式**：长轨迹有状态环境 Agentic RL（同游戏独立环境、observation mask、内置 `ppo` loss）
- **核心 PyTRIO API**：`sample_async`、`forward_backward_async(loss_fn="ppo")`、`optim_step_async`、`save_state_async`、`save_weights_for_sampler_async`
- **环境依赖**：Python ≥ 3.13、本地 `alfworld==0.4.2`（TextWorld / PDDL）及通过 `alfworld-download` 下载的 PDDL 游戏数据

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`requires-python = ">=3.13"`，`pytrio`、`alfworld`、`spacy`、`swanlab` 等） |
| `data.py` | ALFWorld 游戏列表加载（默认读取本目录 `datasets/alfworld`） |
| `protocol.py` | 动作指令模板与解析协议 |
| `environment.py` | ALFWorld / TextWorld 游戏环境封装与资源清理 |
| `rollout.py` | 长轨迹多轮环境交互采样 |
| `advantages.py` | 同游戏组内轨迹级优势计算 |
| `train.py` | 训练主入口 |
| `eval.py` | `valid_seen`（140 题）与 `valid_unseen`（134 题）共 274 个游戏评测脚本 |
| `analysis.py` | 汇总 `eval_results/` 并绘制 checkpoint 评测对比图 |

## 环境准备

```bash
trio login
swanlab login

cd examples/agentic-rl/alfworld
uv sync
uv run alfworld-download --data-dir "$PWD/datasets/alfworld"
```

## 快速运行

### 1. 1-step 冒烟验证

```bash
uv run python train.py \
    --max-steps 1 \
    --games-per-batch 1 \
    --group-size 8 \
    --max-episode-steps 10 \
    --save-every 0 \
    --run-name alfworld-smoke \
    --swanlab-mode disabled
```

### 2. 启动 80-step 正式训练

```bash
uv run python train.py \
    --base-model Qwen/Qwen3.5-4B \
    --max-steps 80 \
    --games-per-batch 8 \
    --group-size 8 \
    --max-episode-steps 50 \
    --max-trajectory-tokens 12000 \
    --max-assistant-tokens 2048 \
    --temperature 1.0 \
    --top-p 1.0 \
    --learning-rate 1e-6 \
    --save-every 20 \
    --run-name alfworld-agent-rl-qwen35-4b \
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
    --output eval_results/checkpoint-80steps.jsonl \
    --swanlab-mode disabled

uv run python analysis.py
```

## 预期结果

训练阶段可在 SwanLab 观察任务成功率、非法动作率、平均环境交互步数与 prefill/训练成本；评测阶段可通过 `eval.py` 与 `analysis.py` 对比 Base 与各步 checkpoint 在 seen / unseen 两个划分上的成功率提升。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/alfworld>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/alfworld>
