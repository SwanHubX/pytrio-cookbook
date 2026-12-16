# DPO — HH-RLHF 偏好对齐

> 官方文档：<https://docs.pytrio.com/examples/preference/dpo>

在 ModelScope `Anthropic/hh-rlhf` 偏好数据集上，使用 PyTRIO 的自定义损失接口 `forward_backward_custom` 在本地 PyTorch 中实现标准 Direct Preference Optimization（DPO）：先由 Reference 模型计算每条 `chosen` / `rejected` 回复的 logprob，再通过闭包传入本地 DPO pairwise loss 完成 LoRA 更新。

## 核心要点

- **训练范式**：离线偏好优化（DPO），batch 按 `[chosen_0, rejected_0, ...]` 交错排列，损失公式：
  `-log sigmoid(beta * ((log pi_chosen - log ref_chosen) - (log pi_rejected - log ref_rejected)))`
- **核心 PyTRIO API**：`compute_logprobs`、`forward_backward_custom`、`optim_step`、`save_weights_for_sampler`
- **默认基座模型与数据集**：`Qwen/Qwen3.5-4B`；脚本自动从 ModelScope 下载 `Anthropic/hh-rlhf`（默认 `helpful-base`，支持组合 `helpful-online`、`helpful-rejection-sampled`、`harmless-base`）

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`tqdm`、`swanlab`、`numpy`、`torch`） |
| `train.py` | 同步版 DPO 训练脚本（含自动下载数据集、Reference logprob 预计算与本地 PyTorch custom loss） |

## 环境准备

`forward_backward_custom` 依赖本地安装 `torch` 以构建 autograd 计算图。

```bash
trio login
swanlab login

cd examples/preference/dpo/hh-rlhf
uv sync
```

## 快速运行

```bash
uv run python train.py \
    --steps 500 \
    --batch-size 16 \
    --sample-size 50000 \
    --max-length 1024 \
    --base-model Qwen/Qwen3.5-4B \
    --swanlab-mode online
```

也可通过 `--dataset-subsets helpful-base harmless-base` 组合多个子集，或使用 `--no-swanlab` 关闭实验上传。

## 预期结果

训练过程中在 SwanLab 与终端重点关注以下指标：

- `dpo/loss`：本地计算的 DPO custom loss
- `dpo/accuracy`：`chosen` log-ratio 高于 `rejected` log-ratio 的比例
- `dpo/margin`：`chosen` 与 `rejected` 隐式 reward 差值
- `dpo/chosen_reward`、`dpo/rejected_reward`：偏好两侧的相对 reward

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/preference/dpo>
- ModelScope 数据集：<https://www.modelscope.cn/datasets/Anthropic/hh-rlhf>
- Hugging Face 原始数据集：<https://huggingface.co/datasets/Anthropic/hh-rlhf>
