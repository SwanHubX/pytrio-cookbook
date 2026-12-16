# GRPO — GSM8K 数学推理

> 官方文档：<https://docs.pytrio.com/examples/rl/grpo>

在 Hugging Face `openai/gsm8k` 数学应用题数据集上运行标准 GRPO（Group Relative Policy Optimization）：每道题采样 `group_size` 条回答，按 `\boxed{}` 提取并比对标准答案得到 0/1 规则奖励，计算组内相对优势（`reward - mean(group_rewards)`），再用内置 `loss_fn="importance_sampling"` 更新 LoRA。提供**同步版**与**异步版**两套完整脚本。

## 核心要点

- **算法**：GRPO（无需 value model，同题组内 reward 相对均值作为 advantage；整组 reward 相同即退化 group 时跳过更新）
- **核心 PyTRIO API**：`save_weights_and_get_sampling_client(_async)`、`sample(_async)`、`forward_backward(_async, loss_fn="importance_sampling")`、`optim_step(_async)`、`save_weights_for_sampler(_async)`
- **默认基座模型与数据集**：`Qwen/Qwen3.5-4B`；首次运行自动从 Hugging Face Hub 加载 `openai/gsm8k`（`main` / `train`）

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`tqdm`、`swanlab`、`numpy`） |
| `train.py` | 同步版 GRPO 脚本，便于理解远程 `future` / `.result()` 调用边界 |
| `train_async.py` | 异步版 GRPO 脚本，同 batch 内并发采样多道题 rollout，适合作为正式训练模板 |

## 环境准备

```bash
trio login
swanlab login  # 如仅先跑通流程，运行命令可加 --no-swanlab

cd examples/rl/grpo/gsm8k
uv sync
```

## 快速运行

```bash
# 同步版
uv run python train.py \
    --steps 100 \
    --batch-size 4 \
    --group-size 4 \
    --max-tokens 512 \
    --base-model Qwen/Qwen3.5-4B \
    --no-swanlab

# 异步版（同 batch 并发 rollout）
uv run python train_async.py \
    --steps 100 \
    --batch-size 4 \
    --group-size 4 \
    --max-tokens 512 \
    --base-model Qwen/Qwen3.5-4B \
    --no-swanlab
```

加入 `--all-data` 可按 GSM8K 完整 `train` split 训练一遍（忽略 `--steps`）。

## 预期结果

训练过程中建议重点关注以下观测指标：

- `reward`：当前 batch 的平均规则奖励
- `frac_degenerate`：同一题所有回答 reward 相同的退化 group 比例（比例越高，有效 GRPO 信号越少）
- `datums`：实际进入 `forward_backward` 的 completion 数
- `rollout/completion_tokens_mean`、`rollout/completion_tokens_hit_max_frac`（异步版）：生成长度与触及 `max_tokens` 上限的比例
- `trainer/*`：PyTRIO 服务端返回的训练指标

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/rl/grpo>
- 数据集：<https://huggingface.co/datasets/openai/gsm8k>
