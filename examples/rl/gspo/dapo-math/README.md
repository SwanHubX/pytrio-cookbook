# GSPO — DAPO-Math 序列级策略优化

> 官方文档：<https://docs.pytrio.com/examples/rl/gspo>

在 DAPO-Math 数学推理数据集上通过 PyTRIO 的 `forward_backward_custom` 实现 GSPO（Group Sequence Policy Optimization）：以 completion 序列级重要性比率（token 概率比的几何平均）替代 token 级比率并执行序列级裁剪，在 AIME 2025 评测集上验证数学推理增益。

## 核心要点

- **算法**：GSPO（序列级重要性比率 + 序列级裁剪；prompt token 不参与 ratio，保留原始 batch 分母归一化）
- **核心 PyTRIO API**：`forward_backward_custom_async`（本地 PyTorch 自定义序列级 loss）、`optim_step_async`、`save_weights_and_get_sampling_client_async`
- **默认基座模型与数据集**：`Qwen/Qwen3.5-4B`；DAPO-Math（训练）与 AIME 2025（评测），配合 `math_verify` 校验数学答案

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`torch`、`datasets`、`math-verify`、`matplotlib`、`swanlab` 等） |
| `prepare_data.py` | 下载并整理 DAPO-Math 训练集与 AIME25 评测集 |
| `data.py` | 读取并循环消费 DAPO-Math 题目 |
| `reward.py` | 基于 `math_verify` 的数学答案验证奖励 |
| `rollout.py` | 异步 group rollout 采样逻辑 |
| `loss.py` | 本地 PyTorch GSPO 序列级裁剪自定义损失函数 |
| `train.py` | 训练主入口（含定期保存 state 与 sampler weights） |
| `eval.py` | AIME 2025 评测脚本 |
| `analysis.py` | 汇总 `eval-results/` 并绘制 AIME25 进度图 |

## 环境准备

`forward_backward_custom` 需要本地安装 `torch` 以执行自定义 loss 的反向传播。

```bash
trio login
swanlab login

cd examples/rl/gspo/dapo-math
uv sync
uv run python prepare_data.py
```

## 快速运行

### 1. 启动训练

```bash
uv run python train.py \
    --max-steps 100 \
    --groups-per-step 8 \
    --group-size 8 \
    --max-prompt-tokens 2048 \
    --max-tokens 4096 \
    --save-every 20 \
    --swanlab-mode online
```

### 2. 运行 AIME25 评测与分析

```bash
# 评测 Base 模型
uv run python eval.py

# 评测训练得到的 Sampler 权重
uv run python eval.py \
    --model-path 'trio://RUN_ID/sampler_weights/GSPO_WEIGHTS_NAME' \
    --output eval-results/aime25-gspo-step100.jsonl

# 绘制对比图
uv run python analysis.py
```

## 预期结果

训练阶段可在 SwanLab 监控序列级 importance ratio、clip 比例、有效组数、reward 与原始 batch 分母；评测后可通过 `analysis.py` 汇总 Base 与各 checkpoint 在 AIME25 上的 Average@N 与 Pass@N 变化。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/rl/gspo>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/gspo>
