# Spec-o3（多模态天文光谱工具调用 Agent）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/spec-o3>

面向天文光谱分类的多模态工具调用 Agent 案例，采用「Cold-start SFT → 多模态工具调用 GRPO」两阶段训练：模型在推理过程中可多轮调用本地光谱缩放与红移校正绘图工具（`spectral_visualization_tool`），将新生成的局部光谱图像编码为 `ImageChunk` 反馈到多轮上下文中继续推理。

## 核心要点

- **训练范式**：两阶段 Cold-start 多模态 SFT + 多模态多轮工具调用 GRPO（`max_turns=8`、`max_seq_len=16384`）
- **核心 PyTRIO API**：`trio.ModelInput(chunks=[...])`、`trio.ImageChunk`、自定义 Jinja Chat Template、从 SFT `state_path` 衔接 RL 训练
- **数据集与工具**：`Maxwell-Jia/Spec-o3-ColdStartSFT`、`Maxwell-Jia/SpecVI-Bench`；本地 `.npz` 光谱数组缩放绘图工具

## 文件说明

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立多模态与科学绘图依赖配置（`pytrio`、`transformers`、`torch`、`torchvision`、`pillow`、`matplotlib`、`pyarrow`、`swanlab` 等） |
| `templates/qwen3_5_spec_o3.jinja` | 多模态工具调用专用 Jinja 模板 |
| `prepare_data.py` | 下载并整理 SFT 数据（`sft`）与 SpecVI-Bench RL/评测数据（`bench`） |
| `protocol.py` | 图文 chunks 构造、SFT mask 与动作解析协议 |
| `tools.py` | 本地天文光谱缩放与红移校正绘图工具 |
| `rollout.py` | 多轮多模态工具交互采样 |
| `train_sft.py` | 阶段 1：Cold-start 多模态 SFT |
| `train_rl.py` | 阶段 2：从 SFT `state_path` 启动多模态工具调用 GRPO |
| `eval.py` | SpecVI-Bench 开发集 / 测试集并发评测脚本 |
| `analysis.py` | 汇总并绘制 Accuracy / Macro F1 / 格式合规率对比图 |

## 环境准备

```bash
trio login
swanlab login

cd examples/agentic-rl/spec-o3
uv sync

# 依次准备 SFT 与 Bench 数据（bench 依赖 sft 对象列表划分开发集）
uv run python prepare_data.py sft
uv run python prepare_data.py bench
```

## 快速运行

### 1. 阶段 1：Cold-start SFT（2 epochs）

```bash
uv run python train_sft.py \
    --base-model Qwen/Qwen3.5-4B \
    --epochs 2 \
    --batch-size 4 \
    --rank 32 \
    --learning-rate 2e-5 \
    --seed 42 \
    --run-name spec-o3-sft \
    --swanlab-mode online
```

记录 epoch 2 打印的 `state_path`（供 RL 阶段继续训练）和 `sampler_path`（供评测）。

### 2. 阶段 2：多模态工具调用 GRPO

```bash
uv run python train_rl.py \
    --state-path '<SFT epoch 2 的 state_path>' \
    --epochs 1 \
    --batch-size 8 \
    --group-size 8 \
    --learning-rate 1e-6 \
    --max-turns 8 \
    --max-tokens 2048 \
    --max-seq-len 16384 \
    --temperature 1.0 \
    --top-p 1.0 \
    --save-every 100 \
    --seed 42 \
    --run-name spec-o3-rl \
    --swanlab-mode online
```

### 3. 评测 Base、SFT 与 RL

```bash
# Base 模型
uv run python eval.py \
    --base-model Qwen/Qwen3.5-4B \
    --output outputs/base-dev-6144 \
    --max-tokens 6144 \
    --max-seq-len 16384 \
    --concurrency 16 \
    --temperature 0.6 \
    --seed 42

# 训练后 checkpoint（传入对应的 sampler_path）
uv run python eval.py \
    --base-model Qwen/Qwen3.5-4B \
    --model-path '<sampler_path>' \
    --output outputs/rl-dev-6144 \
    --max-tokens 6144 \
    --max-seq-len 16384 \
    --concurrency 16 \
    --temperature 0.6 \
    --seed 42

uv run python analysis.py
```

## 预期结果

在 256 题 SpecVI-Bench 开发集上，经过 Cold-start SFT 与 3-epoch RL 后，4B / 9B 模型分别可答对 175 / 191 题；每个评测输出目录会保存 `metrics.json`、`trajectories.jsonl` 以及工具生成的局部光谱图。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/spec-o3>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/spec-o3>
