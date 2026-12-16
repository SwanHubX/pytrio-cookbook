# Chat-甄嬛（角色扮演 SFT）

> 官方文档：<https://docs.pytrio.com/examples/sft/chat_huanhuan>

使用 PyTRIO 对 `Qwen/Qwen3.5-4B` 进行「甄嬛」角色扮演 LoRA 监督微调（SFT），同时提供**同步版**（便于理解）与**异步版**（吞吐约 1.5x）两套完整脚本，并集成 SwanLab 记录训练曲线及微调前后对话对比。完成训练和评估大约消耗 0.6M 训练 Token。

## 核心要点

- **训练范式**：监督微调（LoRA `rank=32`，`cross_entropy`），使用 `weights` 屏蔽 prompt token，仅在 assistant 回复与 EOS 上计算 loss
- **核心 PyTRIO API**：`create_lora_training_client(_async)`、`forward_backward(_async)`、`optim_step(_async)`、`save_weights_for_sampler(_async)`、`sample(_async)`
- **默认基座模型与数据集**：`Qwen/Qwen3.5-4B`；`huanhuan.json`（来自 `datawhalechina/self-llm`）

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`transformers`、`modelscope`、`tqdm`、`swanlab`、`numpy`） |
| `train.py` | 同步版 SFT 训练与推理对比脚本 |
| `train_async.py` | 异步版 SFT 训练与后台 SwanLab 日志记录脚本 |

## 环境准备

1. 登录 PyTRIO 与 SwanLab：

```bash
trio login
swanlab login
```

2. 下载数据集 [`huanhuan.json`](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json) 到本目录的 `dataset/huanhuan.json`：

```bash
cd examples/sft/chat-huanhuan
mkdir -p dataset
# 将 huanhuan.json 放置到 dataset/huanhuan.json
```

3. 安装依赖：

```bash
uv sync
```

## 快速运行

```bash
# 同步版（方便理解）
uv run python train.py

# 异步版（速度约 1.5x）
uv run python train_async.py
```

支持通过环境变量 `SWANLAB_PROJECT`、`SWANLAB_EXPERIMENT_NAME`、`TRIO_WEIGHTS_NAME` 覆盖默认实验与权重名称。

## 预期结果

经过 3 个 epoch 训练后，SwanLab 会记录逐 batch 的 loss 下降曲线；对比 Base 模型与微调模型在同一组测试 prompt 下的回复，SFT 后的模型会稳定进入「甄嬛」人设与口吻：

```text
Base model responses
User: 你是谁？
Assistant: （轻抚鬓边珠钗，眼波流转间似有千言万语，却只化作一声轻叹）...

Fine-tuned model responses
User: 你是谁？
Assistant: 我是甄嬛，家父是大理寺少卿甄远道。

User: 朕今天偶感风寒，你觉得我该如何调养身体？
Assistant: 风寒不宜用重药，皇上若觉得难受，可让太医送些安宫牛黄丸和紫雪丹在殿中，以化冰凌的方式融化，让药力慢慢挥发，皇上即可免受风寒之苦了。
```

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/sft/chat_huanhuan>
- 数据集来源：<https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json>
- 参考项目：<https://github.com/KMnO4-zx/huanhuan-chat>
