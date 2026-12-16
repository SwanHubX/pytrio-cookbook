# OPD — 医疗领域多阶段与双教师在线蒸馏（Medical OPD）

> 官方文档：<https://docs.pytrio.com/examples/distillation/medical-opd>

面向医疗领域知识注入与通用能力防遗忘的多阶段在线蒸馏实战案例：完整覆盖医疗领域 SFT（构造领域 Teacher）、单教师在线蒸馏（SAR-OPD，含同步与异步双版本）、C-Eval 通用能力在线蒸馏以及双教师交替在线蒸馏（IDT-OPD），并配套 MedQA-zh 与 C-Eval 评测分析脚本。

## 核心要点

- **算法与阶段**：Stage 1 医疗 SFT → Stage 2 单教师 SAR-OPD → C-Eval 通用 OPD / 双教师交替 IDT-OPD（使用内置 `loss_fn="ppo"`）
- **核心 PyTRIO API**：`forward_backward(_async, loss_fn="cross_entropy" | "ppo")`、`compute_logprobs(_async)`、PyTRIO OpenAI 兼容推理接口（用于并发评测）
- **数据集**：`FreedomIntelligence/medical-o1-reasoning-SFT`、`bigbio/med_qa`、`ceval/ceval-exam`

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`openai`、`python-dotenv`、`matplotlib`、`swanlab` 等） |
| `.env.example` | 环境变量模板（评测阶段通过 OpenAI 兼容接口使用 `PYTRIO_API_KEY`） |
| `prepare_data.py` | 下载并整理 Medical SFT、MedQA-zh 与 C-Eval 数据集 |
| `stage1_sft.py` | 阶段 1：医疗领域 SFT，产出医疗领域 Teacher 权重 |
| `stage2_sar_opd.py` | 阶段 2（同步版）：医疗单教师 SAR-OPD |
| `stage2_sar_opd_async.py` | 阶段 2（异步版）：医疗单教师 SAR-OPD |
| `stage3_ceval_opd_async.py` | C-Eval 通用能力在线蒸馏 |
| `stage4_idt_opd.py` | 双教师交替在线蒸馏（IDT-OPD，兼顾医疗提升与通用能力保持） |
| `eval_medical.py` | MedQA-zh 医疗问答并发评测脚本 |
| `eval_ceval.py` | C-Eval 通用能力并发评测脚本 |
| `analysis.py` | 汇总并绘制各阶段实验对比图 |

## 环境准备

```bash
trio login
swanlab login

cd examples/distillation/opd/medical
uv sync

# 配置评测所需的 PYTRIO_API_KEY
cp .env.example .env
# 编辑 .env 填入 PYTRIO_API_KEY

# 下载并准备数据集
uv run python prepare_data.py
```

## 快速运行

### 1. Stage 1：训练 Medical SFT Teacher

```bash
uv run python stage1_sft.py \
    --num-epochs 3 \
    --batch-size 16 \
    --max-length 2048 \
    --swanlab-mode online
```

### 2. Stage 2：运行医疗 SAR-OPD（或双教师 IDT-OPD）

将上一步输出的 SFT `sampler_weights` 路径填入 `--teacher-model-path`：

```bash
uv run python stage2_sar_opd_async.py \
    --teacher-model-path 'trio://RUN_ID/sampler_weights/SFT_WEIGHTS_NAME' \
    --steps 300 \
    --batch-size 4 \
    --group-size 4 \
    --sample-size 0 \
    --max-tokens 2048 \
    --learning-rate 4e-5 \
    --save-every-steps 300 \
    --swanlab-mode online
```

也可直接运行同步版 `stage2_sar_opd.py`、通用蒸馏 `stage3_ceval_opd_async.py` 或双教师交替蒸馏 `stage4_idt_opd.py`（可用 `--help` 查看完整参数）。

### 3. 运行 MedQA-zh 与 C-Eval 评测

```bash
uv run python eval_medical.py \
    --model 'trio://RUN_ID/sampler_weights/OPD_WEIGHTS_NAME' \
    --max-tokens 1024 \
    --concurrency 16

uv run python eval_ceval.py \
    --model 'trio://RUN_ID/sampler_weights/OPD_WEIGHTS_NAME' \
    --max-tokens 8192 \
    --concurrency 16

uv run python analysis.py
```

## 预期结果

逐题评测结果与汇总指标会写入 `eval-results/`。通过对比 Base、SFT、SAR-OPD 与双教师 IDT-OPD 在 MedQA-zh 与 C-Eval 上的双轴得分，可直观验证在线蒸馏在注入医疗知识的同时显著缓解通用能力遗忘。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/distillation/medical-opd>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/medical-opd>
