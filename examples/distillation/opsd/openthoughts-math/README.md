# OPSD — OpenThoughts-Math 在线自蒸馏

> 官方文档：<https://docs.pytrio.com/examples/distillation/opsd>

使用同一初始模型同时担任 Student 与固定在 step 0 的特权 Teacher：Student 仅看数学题目进行 on-policy 采样，Teacher 在 prompt 中额外看到参考解答并对 Student 生成轨迹调用 `compute_logprobs(_async)`，以逐 token reverse KL 作为优势更新 Student（参考解答不直接作为 SFT label），提供**同步版**与**异步版**训练及 AIME 2025 评测。

## 核心要点

- **算法**：On-Policy Self-Distillation（同源模型特权自蒸馏 + reverse-KL advantage + `importance_sampling`）
- **核心 PyTRIO API**：`sample(_async)`、`compute_logprobs(_async)`、`forward_backward(_async, loss_fn="importance_sampling")`、`optim_step(_async)`
- **数据集**：`siyanzhao/Openthoughts_math_30k_opsd`（训练，固定 revision）与 `yentinglin/aime_2025`（评测，30 题）

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`matplotlib`、`numpy`、`swanlab`、`tqdm`） |
| `prepare_data.py` | 下载固定 revision 的 OPSD 训练集与 AIME25 评测集到 `datasets/` |
| `train.py` | 同步版 OPSD 训练脚本 |
| `train_async.py` | 异步并发 OPSD 训练脚本 |
| `eval.py` | AIME 2025 评测脚本（支持 Base 与 Sampler checkpoint） |
| `analysis.py` | 汇总 `eval-results/` 并绘制 AIME25 进度图 |

## 环境准备

```bash
trio login
swanlab login

cd examples/distillation/opsd/openthoughts-math
uv sync
uv run python prepare_data.py
```

## 快速运行

### 1. 启动训练（异步版推荐）

```bash
uv run python train_async.py \
    --steps 100 \
    --batch-size 32 \
    --group-size 1 \
    --max-tokens 1024 \
    --sample-size 0 \
    --save-every-steps 25 \
    --max-concurrency 32 \
    --swanlab-mode online
```

也可用 `uv run python train.py` 运行同步版以逐步查看数据与 logprob 对齐流程。

### 2. 运行 AIME25 评测与分析

```bash
# 评测 Base 模型
uv run python eval.py \
    --val-n 12 \
    --max-tokens 38912 \
    --temperature 1.0 \
    --enable-thinking false \
    --output eval-results/aime25-base.jsonl

# 评测训练后的 Sampler 权重
uv run python eval.py \
    --val-n 12 \
    --max-tokens 38912 \
    --temperature 1.0 \
    --enable-thinking false \
    --model-path 'trio://RUN_ID/sampler_weights/OPSD_WEIGHTS_NAME' \
    --output eval-results/aime25-sampler-steps100.jsonl

uv run python analysis.py
```

## 预期结果

训练过程中在 SwanLab 观察 `reverse_kl`、completion token 数与 `trainer/*` 指标变化；在 AIME25 上可通过 `eval.py` 和 `analysis.py` 对比 Base 与各 step checkpoint 的 Average@12 与 Pass@12 变化。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/distillation/opsd>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/opsd>
