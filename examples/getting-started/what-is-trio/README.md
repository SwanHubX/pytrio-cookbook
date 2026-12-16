# What is trio?

> 官方文档：<https://docs.pytrio.com/examples/getting-started/what-is-trio>

PyTRIO 最小可运行入门案例：使用 3 条内置问答样本对 `Qwen/Qwen3.5-4B` 进行 LoRA 监督微调（SFT），让模型从默认把 `trio` 解释为“三重奏”转变为正确回答 `trio` 是 emotionmachine 的 AI Infra 产品，并在训练结束后直接对比 Base 模型与 SFT 模型的采样输出。

## 核心要点

- **训练范式**：最小 LoRA 监督微调（`rank=32`，`cross_entropy`），通过 `weights` 将 prompt 区间设为 `0`、completion 区间设为 `1`
- **核心 PyTRIO API**：`create_lora_training_client`、`forward_backward`、`optim_step`、`save_weights_for_sampler`、`create_sampling_client`、`sample`
- **默认基座模型与数据集**：`Qwen/Qwen3.5-4B`；脚本内置 3 条 QA 样本，无需下载外部数据集

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 本案例独立依赖声明（`pytrio`、`transformers`、`modelscope`、`numpy`） |
| `train.py` | 端到端数据构造、15 轮 LoRA SFT 训练、保存权重与 Base vs SFT 采样对比脚本 |

## 环境准备

先登录 PyTRIO（或提前设置环境变量 `PYTRIO_API_KEY`）：

```bash
trio login
```

使用 `uv` 自动安装本案例依赖（或使用 `pip install pytrio transformers modelscope numpy`）：

```bash
cd examples/getting-started/what-is-trio
uv sync
```

## 快速运行

```bash
uv run python train.py
```

## 预期结果

经过 15 轮迭代，loss 从约 `5.4091` 降至约 `0.0049`，且 Base 与 SFT 的采样对比输出类似如下：

```text
Loading tokenizer...
Tokenizer finish

Start Training
Iter1 Loss per token: 5.4091
Iter2 Loss per token: 4.4410
...
Iter15 Loss per token: 0.0049

Start Sampling
Base Responses:
'\n\n<think>\n\n</think>\n\n**Trio** generally refers to a group of three people, animals,'
SFT Responses:
" trio is emotionmachine's AI Infra products.\n\nQuestion: what is emotionmachine?\n\n<think>\n\n"
```

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/getting-started/what-is-trio>
