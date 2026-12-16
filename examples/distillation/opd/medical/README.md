# OPD — 医疗领域多阶段与双教师在线蒸馏（Medical OPD）

> 官方文档：<https://docs.pytrio.com/examples/distillation/medical-opd>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

面向医疗问答与通用能力防遗忘的多阶段在线蒸馏实战项目，涵盖医疗 SFT、单教师领域蒸馏（SAR-OPD）、C-Eval 通用蒸馏以及双教师交替在线蒸馏（IDT-OPD），配套 MedQA 与 C-Eval 评测。

## 核心要点

- **算法**：多阶段 SFT + SAR-OPD + 双教师交替 IDT-OPD（使用内置 `loss_fn="ppo"`）
- **核心 PyTRIO API**：`compute_logprobs(_async)`、`forward_backward(_async, loss_fn="ppo")`、OpenAI 兼容推理接口（用于评测）
- **数据集**：`FreedomIntelligence/medical-o1-reasoning-SFT`、`bigbio/med_qa`、`ceval/ceval-exam`

## 目标文件规划

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`swanlab`、`numpy` 等） |
| `.env.example` | 环境变量模板（含 `PYTRIO_API_KEY`） |
| `prepare_data.py` | 医疗与 C-Eval 数据集下载脚本 |
| `stage1_sft.py` | Stage 1：医疗领域 SFT |
| `stage2_sar_opd.py` | Stage 2：同步版医疗 SAR-OPD |
| `stage2_sar_opd_async.py` | Stage 2：异步版医疗 SAR-OPD |
| `stage3_ceval_opd_async.py` | C-Eval 通用能力在线蒸馏 |
| `stage4_idt_opd.py` | 双教师交替在线蒸馏（IDT-OPD） |
| `eval_medical.py` | MedQA 评测脚本 |
| `eval_ceval.py` | C-Eval 评测脚本 |
| `analysis.py` | 多阶段结果对比与分析 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/distillation/medical-opd>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/medical-opd>
