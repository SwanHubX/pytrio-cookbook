# Decision Model Jev（稀疏监督决策模型）

> 官方文档：<https://docs.pytrio.com/examples/sft/decision-model-jev>

使用 PyTRIO 训练固定候选集决策模型（PyTRIO-Jev）：通过共享的自定义 Jinja Chat Template 在 marker 位置实施单 token 稀疏 SFT，并在推理阶段结合 `include_prompt_logprobs` / `topk_prompt_logprobs` 输出校准后的候选概率分布与温度校准（Temperature Calibration）。

## 核心要点

- **训练范式**：稀疏位置监督微调（输入保留 marker 骨架，仅在 marker 前一位置 `m - 1` 设置正确候选 target 与非零 weight，`cross_entropy`）
- **核心 PyTRIO API**：`forward_backward_async`、`optim_step_async`、`SamplingClient.sample_async`（`include_prompt_logprobs` / `topk_prompt_logprobs`）
- **默认基座模型与数据集**：`Qwen/Qwen3.5-4B`；`LocalLLaMA/typed-decisions` 与 `Team-ACE/ToolACE`

## 文件说明

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`numpy`、`swanlab`、`tqdm`） |
| `templates/qwen3_5_jev.jinja` | 训练与推理共用的决策 marker Jinja 模板 |
| `prepare_data.py` | 下载并切分 `typed-decisions`、ToolACE 与五项基准评测集 |
| `data.py` | marker 定位、候选映射与稀疏 `Datum` 构造 |
| `train.py` | 异步稀疏 SFT 训练脚本 |
| `inference.py` | 基于 prompt logprobs 的候选概率推理与内置样例测试 |
| `calibrate.py` | 在 calibration 划分上拟合温度缩放参数 `T` |
| `eval.py` | 五项基准评测（Accuracy / ECE / Brier） |
| `analysis.py` | 汇总多组评测结果并与参考基线对照 |

## 环境准备

```bash
trio login
swanlab login

cd examples/sft/decision-model-jev
uv sync
uv run python prepare_data.py
```

## 快速运行

### 1. 小规模冒烟验证

```bash
uv run python train.py --max-samples 64 --epochs 1 --save-every 0 --swanlab-mode offline
```

### 2. 正式训练（约 2160 条 × 2 epoch ≈ 270 步）

```bash
uv run python train.py --epochs 2 --batch-size 16 --save-every 60 --swanlab-mode online
```

### 3. 推理、温度校准与评测

```bash
# 内置样例试跑推理（不传 --weights 则评 Base 模型）
uv run python inference.py --weights 'trio://YOUR_SAMPLER_WEIGHTS'

# 在 calibration 划分上拟合温度 T
uv run python calibrate.py --weights 'trio://YOUR_SAMPLER_WEIGHTS'

# 五项基准评测与汇总对照
uv run python eval.py --weights 'trio://YOUR_SAMPLER_WEIGHTS' --calibration outputs/calibration.json --tag step-270
uv run python analysis.py
```

## 预期结果

训练阶段可在 SwanLab 观察按监督位置归一化的 loss 与 `supervised_tokens`；评测与校准后可通过 `eval.py` 与 `analysis.py` 查看五项基准上的 Accuracy、ECE（Expected Calibration Error）与 Brier 分数提升。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/sft/decision-model-jev>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/pytrio-jev>
