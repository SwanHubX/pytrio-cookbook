# GRPO — GeoQA 多模态视觉推理（Vision GRPO）

> 官方文档：<https://docs.pytrio.com/examples/rl/vision-grpo>

将 GRPO 扩展到多模态图像输入：在 `hz2475/geoQA` 中文几何选择题上，模型同时读取题目、四个候选项与几何图片，输出 `\boxed{A}` / `\boxed{B}` / `\boxed{C}` / `\boxed{D}`。脚本完整演示图文 `ImageChunk` 构造、`expected_tokens` 对齐校验、异步 group rollout、`importance_sampling` LoRA 更新以及固定 100 题测试集评测。

## 核心要点

- **算法与模态**：多模态 GRPO（要求 `pytrio >= 0.2.7`）；使用匹配的 `AutoImageProcessor` 计算 `ImageChunk.expected_tokens`，并在采样后校验 `response.input_tokens == len(prompt)`
- **核心 PyTRIO API**：`trio.ModelInput(chunks=[...])`、`trio.ImageChunk`、`trio.types.EncodedTextChunk`、`forward_backward_async(loss_fn="importance_sampling")`、`save_weights_for_sampler_async`、`save_state_async`
- **默认基座模型与数据集**：`Qwen/Qwen3.5-4B`；`hz2475/geoQA`（原始 train 3,503 条 + 按 `seed=42` 固定的 100 条 test 评测集）

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立多模态依赖（`pytrio>=0.2.7`、`datasets>=5.0.0`、`pillow`、`torch`、`torchvision`、`transformers`、`swanlab` 等） |
| `prepare_data.py` | 从 Hugging Face 下载 GeoQA 并导出 `datasets/train.parquet` 与固定 100 题 `datasets/test.parquet` |
| `train.py` | 异步图文 group rollout、reward 计算、GRPO 更新与定期保存 `*-sampler` / `*-state` checkpoint |
| `eval.py` | 在固定 100 条 GeoQA test 样本上异步并发评测 Base 模型或指定 `trio://` Sampler 权重 |

## 环境准备

官方文档测试环境为 Python 3.13+（需 `pytrio >= 0.2.7`）：

```bash
trio login
swanlab login

cd examples/rl/grpo/vision-geoqa
uv sync
uv run python prepare_data.py
```

## 快速运行

### 1. 运行训练

先用 20 steps 验证数据、图文采样、reward、训练与 checkpoint 全链路：

```bash
uv run python train.py \
    --steps 20 \
    --batch-size 8 \
    --group-size 8 \
    --max-tokens 1024 \
    --save-every 10 \
    --swanlab-mode online
```

复现文档 step-100 参考配置：

```bash
uv run python train.py \
    --steps 100 \
    --batch-size 8 \
    --group-size 8 \
    --max-tokens 1024 \
    --save-every 25 \
    --swanlab-mode online
```

### 2. 固定集评测

```bash
# 评测 Base 模型
uv run python eval.py --output eval-results-base.json

# 评测 step-100 Sampler 权重
uv run python eval.py \
    --model-path 'trio://YOUR_STEP_100_SAMPLER_WEIGHTS' \
    --output eval-results-step-100.json
```

## 预期结果

在固定 100 条 GeoQA test 集上（`temperature=0.0`、`seed=42`、`max_tokens=1024`），官方文档参考评测结果如下：

| 模型 | Accuracy | Format rate | 采样速度 | 总耗时 |
| :--- | :---: | :---: | :---: | :---: |
| Base (`Qwen/Qwen3.5-4B`) | 71.0% | 75.0% | 2.20 sample/s | 48.65s |
| Vision GRPO step 100 | 87.0% | 91.0% | 2.35 sample/s | 49.45s |
| **提升** | **+16.0 pp** | **+16.0 pp** | +0.15 sample/s | +0.80s |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/rl/vision-grpo>
- 数据集：<https://huggingface.co/datasets/hz2475/geoQA>
- 参考完整实验：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/vision-grpo>
