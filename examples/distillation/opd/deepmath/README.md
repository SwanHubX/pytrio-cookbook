# OPD — DeepMath 在线蒸馏

> 官方文档：<https://docs.pytrio.com/examples/distillation/opd>

在 ModelScope `AI-ModelScope/DeepMath-103K` 数学推理数据集上运行标准 On-Policy Distillation（OPD）：由当前 Student 模型（默认 `Qwen/Qwen3.5-4B`）在线采样，由 Teacher 模型（默认 `Qwen/Qwen3.6-27B`）对 Student 实际生成的 completion 计算逐 token `compute_logprobs`，并以 `advantages = -kl_penalty_coef * (student_logprob - teacher_logprob)` 驱动 `importance_sampling` 更新。提供**同步版**与**异步版**两套完整脚本。

## 核心要点

- **算法**：OPD（Student on-policy 采样 + Teacher 对同轨迹计算 logprob + reverse KL 逐 token 优势）
- **核心 PyTRIO API**：`save_weights_and_get_sampling_client(_async)`、`sample(_async)`、`compute_logprobs(_async)`、`forward_backward(_async, loss_fn="importance_sampling")`、`optim_step(_async)`
- **默认基座模型与数据集**：Student `Qwen/Qwen3.5-4B` + Teacher `Qwen/Qwen3.6-27B`；脚本自动从 ModelScope 下载 `AI-ModelScope/DeepMath-103K` parquet 分片（默认下载 1/10 个分片，可通过 `--num-shards` 调整）

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`tqdm`、`swanlab`、`numpy`） |
| `train.py` | 同步版 OPD 训练脚本，便于理解 Teacher / Student logprob 对齐逻辑 |
| `train_async.py` | 异步版 OPD 训练脚本，并发执行 Student rollout 与 Teacher logprob 计算，适合正式训练 |

## 环境准备

```bash
trio login
swanlab login

cd examples/distillation/opd/deepmath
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
    --sample-size 5000 \
    --base-model Qwen/Qwen3.5-4B \
    --teacher-base-model Qwen/Qwen3.6-27B \
    --swanlab-mode online

# 异步版（高吞吐并发）
uv run python train_async.py \
    --steps 100 \
    --batch-size 4 \
    --group-size 4 \
    --max-tokens 512 \
    --sample-size 5000 \
    --base-model Qwen/Qwen3.5-4B \
    --teacher-base-model Qwen/Qwen3.6-27B \
    --swanlab-mode online
```

## 预期结果

OPD 训练过程中建议重点关注以下观测指标：

- `opd/reverse_kl_mean`、`opd/reverse_kl_std`：Student 与 Teacher 在 Student 轨迹上的偏好差异
- `data/completion_tokens_mean`、`data/completion_tokens_total`：每步使用的 completion token 数
- `data/completion_tokens_per_second`：整步综合吞吐（包含采样、Teacher 打分与训练更新）
- `data/datums`：实际进入 `forward_backward` 的 completion 数
- `trainer/*`：PyTRIO 服务端返回的训练指标

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/distillation/opd>
- ModelScope 数据集：<https://www.modelscope.cn/datasets/AI-ModelScope/DeepMath-103K>
