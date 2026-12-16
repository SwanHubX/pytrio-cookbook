# Decision Model Jev（稀疏监督决策模型）

> 官方文档：<https://docs.pytrio.com/examples/sft/decision-model-jev>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

使用 PyTRIO 训练固定候选集决策模型（PyTRIO-Jev），覆盖自定义 Jinja Chat Template、marker 位置单 token 稀疏 SFT、基于 `include_prompt_logprobs` / `topk_prompt_logprobs` 的候选概率推理以及温度校准（Temperature Calibration）。

## 核心要点

- **训练范式**：稀疏位置监督微调（marker 前一位置设置非零 weight，`cross_entropy`）
- **核心 PyTRIO API**：`forward_backward_async`、`optim_step_async`、`SamplingClient.sample`（`include_prompt_logprobs` / `topk_prompt_logprobs`）
- **数据集**：`LocalLLaMA/typed-decisions`、`Team-ACE/ToolACE`

## 目标文件规划

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`swanlab` 等） |
| `templates/qwen3_5_jev.jinja` | 训练与推理共用的决策 marker Jinja 模板 |
| `prepare_data.py` | 数据集下载与预处理 |
| `data.py` | marker 定位、候选映射与稀疏 `Datum` 构造 |
| `train.py` | 异步稀疏 SFT 训练脚本 |
| `inference.py` | 基于 prompt logprobs 的候选概率推理 |
| `calibrate.py` | 温度校准脚本 |
| `eval.py` | Accuracy / ECE / Brier 评测脚本 |
| `analysis.py` | 实验结果分析与统计 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/sft/decision-model-jev>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/pytrio-jev>
