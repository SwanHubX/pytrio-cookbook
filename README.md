<h1 align="center">PyTRIO Cookbook</h1>

<div align="center">
  <img src="assets/pytrio-cover.jpg" width="88%" alt="PyTRIO SDK & Cloud Training Workflow" />
</div>

<div align="center">

[![Docs](https://img.shields.io/badge/Docs-docs.pytrio.com-2563eb)](https://docs.pytrio.com)
[![PyPI](https://img.shields.io/pypi/v/pytrio)](https://pypi.org/project/pytrio/)
[![Agent Skill](https://img.shields.io/badge/Agent_Skill-pytrio--skill-16a34a)](https://github.com/SwanHubX/pytrio-skill)
[![SwanLab](https://img.shields.io/badge/Tracking-SwanLab-f97316)](https://github.com/SwanHubX/SwanLab)

</div>

我们为社区提供一套面向远程大模型后训练与推理的工具与实践案例，主要包括 **`pytrio`** 与 **`pytrio-cookbook`**：

- **`pytrio`** 是面向研究者与开发者的远程大模型训练与推理 Python SDK。你的本地代码负责数据准备、训练循环与环境交互，分布式前向/反向传播、优化器更新、采样与权重存储由 PyTRIO 云端自动弹性完成。
- **`pytrio-cookbook`**（本仓库）是 PyTRIO 官方案例仓库，提供覆盖 SFT、偏好优化、强化学习、在线蒸馏与 Agentic RL 的真实可运行案例。与框架型仓库不同，**本仓库不做公共训练框架封装**——每个案例独立成目录、自带独立 `pyproject.toml` 并直接调用原生 `import pytrio as trio`，方便按需查阅、复制与二次改造（如需封装式训练框架，可参考 [SwanHubX/triotune](https://github.com/SwanHubX/triotune)）。

---

## 安装与准备

1. 访问 [PyTRIO 官网](https://pytrio.cn) 注册账号并获取访问权限（文档见 [docs.pytrio.com](https://docs.pytrio.com)）。
2. 安装 [`uv`](https://docs.astral.sh/uv/) 与 PyTRIO CLI 并登录（或将密钥导出为环境变量 `PYTRIO_API_KEY`）：
   ```bash
   pip install -U pytrio
   trio login
   trio status
   ```
3. （可选）登录 [SwanLab](https://swanlab.cn) 以可视化训练指标与实验对比：
   ```bash
   swanlab login
   ```
4. 克隆本仓库，进入任意案例目录通过 `uv run` 直接运行（各案例依赖完全隔离，无需安装整个仓库的全部依赖）：
   ```bash
   git clone https://github.com/SwanHubX/pytrio-cookbook.git
   cd pytrio-cookbook/examples/getting-started/what-is-trio
   uv run python train.py
   ```

---

## PyTRIO 原语

下面用十几行代码展示 PyTRIO 微调与采样的核心原语（完整 API 与异步/多模态/自定义 Loss 说明见 [快速开始文档](https://docs.pytrio.com/guide/get-started/quick-start)）：

```python
import pytrio as trio

service_client = trio.ServiceClient()
training_client = service_client.create_lora_training_client(
    base_model="Qwen/Qwen3.5-4B", rank=32,
)

# 前向反向计算与优化器更新（内置 loss 或 forward_backward_custom）
training_client.forward_backward(batch, loss_fn="cross_entropy").result()
training_client.optim_step(trio.AdamParams(learning_rate=1e-4)).result()

# 保存完整训练状态，或实时导出当前权重用于 on-policy 采样
training_client.save_state(name="my-checkpoint-state").result()
sampling_client = training_client.save_weights_and_get_sampling_client()
sampling_client.sample(
    prompt=trio.ModelInput.from_ints(prompt_tokens),
    sampling_params=trio.SamplingParams(max_tokens=256, temperature=0.7),
    num_samples=4,
).result()

# 保存持久化 Sampler 权重用于评测、分享或 OpenAI 兼容接口调用
weights = training_client.save_weights_for_sampler(name="my-sampler").result()
```

- 最小入门 SFT 闭环见 [`examples/getting-started/what-is-trio/train.py`](examples/getting-started/what-is-trio/train.py)。
- 最小 GRPO（同步 / 异步）训练闭环见 [`examples/rl/grpo/gsm8k/train.py`](examples/rl/grpo/gsm8k/train.py) 与 [`train_async.py`](examples/rl/grpo/gsm8k/train_async.py)。

如需将训练完成的 LoRA 权重下载到本地（支持 Transformers+PEFT / vLLM / SGLang 部署），可直接使用 `trio` CLI：

```bash
trio checkpoint list
trio checkpoint download trio://<run_id>/sampler_weights/<name> -o ./checkpoint
```

---

## 案例导航

本仓库收录了 PyTRIO 官方文档全部 **6 大类 16 个完整案例**，统一存放在 `examples/` 目录下：

- **入门（`getting-started/`）**：
  - [**What is trio?**](examples/getting-started/what-is-trio/) — 3 条样本跑通 LoRA SFT 与 Base / SFT 采样对比的最小入门脚本。
- **监督微调（`sft/`）**：
  - [**Chat-甄嬛**](examples/sft/chat-huanhuan/) — 角色扮演 SFT，提供同步版与异步版（速度约 1.5x）及 SwanLab 曲线记录。
  - [**Decision Model Jev**](examples/sft/decision-model-jev/) — 固定候选决策模型，涵盖自定义 Jinja 模板、marker 稀疏 SFT、候选概率推理与温度校准。
- **偏好优化（`preference/`）**：
  - [**DPO · HH-RLHF**](examples/preference/dpo/hh-rlhf/) — 基于 `forward_backward_custom` 与 Reference logprobs 在本地 PyTorch 实现标准 DPO pairwise loss（算法总览见 [`preference/dpo/`](examples/preference/dpo/)）。
- **强化学习（`rl/`）**：
  - [**GRPO · GSM8K**](examples/rl/grpo/gsm8k/) — 数学应用题可验证奖励 RLVR（同步 + 异步双版本，内置 `importance_sampling`）。
  - [**GRPO · Vision GeoQA**](examples/rl/grpo/vision-geoqa/) — 多模态几何推理视觉 GRPO，展示 `ImageChunk` 长度对齐、异步训练与固定集评测（GRPO 任务对比见 [`rl/grpo/`](examples/rl/grpo/)）。
  - [**GSPO · DAPO-Math**](examples/rl/gspo/dapo-math/) — 基于 `forward_backward_custom` 实现序列级重要性比率裁剪，并在 AIME 2025 上评测（算法总览见 [`rl/gspo/`](examples/rl/gspo/)）。
- **在线蒸馏（`distillation/`）**：
  - [**OPD · DeepMath**](examples/distillation/opd/deepmath/) — 通用数学单教师在线蒸馏（同步 + 异步双版本，`Qwen3.5-4B` ← `Qwen3.6-27B`）。
  - [**OPD · Medical**](examples/distillation/opd/medical/) — 医疗领域多阶段 SFT + SAR-OPD + 双教师交替 IDT-OPD，兼顾领域提升与通用能力防遗忘（OPD 任务对比见 [`distillation/opd/`](examples/distillation/opd/)）。
  - [**OPSD · OpenThoughts-Math**](examples/distillation/opsd/openthoughts-math/) — 同源特权 Teacher 在线自蒸馏（同步 + 异步双版本）与 AIME 2025 评测（算法总览见 [`distillation/opsd/`](examples/distillation/opsd/)）。
- **智能体强化学习（`agentic-rl/`）**：
  - [**Search-R1**](examples/agentic-rl/search-r1/) — 多轮搜索工具 RL（支持 DeepSeek Search / Wikipedia / Keenable 后端与 observation mask）。
  - [**ReTool**](examples/agentic-rl/retool/) — 代码解释器工具 RL（本地 Python subprocess 沙箱 + AIME 2025 `retool` / `text-only` 评测）。
  - [**ALFWorld**](examples/agentic-rl/alfworld/) — 长轨迹具身文本环境 RL（最高 50 轮 / 12k tokens，内置 `ppo`）。
  - [**Spec-o3**](examples/agentic-rl/spec-o3/) — 多模态天文光谱工具调用 Agent（Cold-start SFT + 多模态工具 GRPO）。
  - [**SWE-Gym**](examples/agentic-rl/swegym/) — 真实编码 Agent Harness RL（对接外部 Rondo-RL + Codex + Docker 仓库容器与单元测试判分）。
  - [**AgentOPSD**](examples/agentic-rl/agentopsd/) — 长轨迹 Agent 在线自蒸馏（ALFWorld + SkillBank 同快照 Self-Teacher + 轮次级信用分配）。

### 按特性速查

| 案例 | 路径 | 形态 | 关键特性 / 核心 API | 官方文档 |
| :--- | :--- | :--- | :--- | :--- |
| What is trio? | [`getting-started/what-is-trio`](examples/getting-started/what-is-trio/) | 单脚本 | 最小 LoRA SFT、`cross_entropy`、采样对比 | [文档](https://docs.pytrio.com/examples/getting-started/what-is-trio) |
| Chat-甄嬛 | [`sft/chat-huanhuan`](examples/sft/chat-huanhuan/) | 同步 + 异步 | 角色 SFT、assistant-only mask、SwanLab | [文档](https://docs.pytrio.com/examples/sft/chat_huanhuan) |
| Decision Model Jev | [`sft/decision-model-jev`](examples/sft/decision-model-jev/) | 多文件项目 | 稀疏 marker SFT、自定义 Jinja、`prompt_logprobs`、温度校准 | [文档](https://docs.pytrio.com/examples/sft/decision-model-jev) |
| DPO (HH-RLHF) | [`preference/dpo/hh-rlhf`](examples/preference/dpo/hh-rlhf/) | 单脚本 | `forward_backward_custom`、pairwise loss、Reference logprob | [文档](https://docs.pytrio.com/examples/preference/dpo) |
| GRPO (GSM8K) | [`rl/grpo/gsm8k`](examples/rl/grpo/gsm8k/) | 同步 + 异步 | group-relative advantage、内置 `importance_sampling` | [文档](https://docs.pytrio.com/examples/rl/grpo) |
| GRPO (Vision GeoQA) | [`rl/grpo/vision-geoqa`](examples/rl/grpo/vision-geoqa/) | 多文件项目 | 多模态 `ImageChunk`、视觉 RLVR、固定集异步评测 | [文档](https://docs.pytrio.com/examples/rl/vision-grpo) |
| GSPO (DAPO-Math) | [`rl/gspo/dapo-math`](examples/rl/gspo/dapo-math/) | 多文件项目 | `forward_backward_custom`、序列级裁剪、AIME 2025 评测 | [文档](https://docs.pytrio.com/examples/rl/gspo) |
| OPD (DeepMath) | [`distillation/opd/deepmath`](examples/distillation/opd/deepmath/) | 同步 + 异步 | Teacher `compute_logprobs`、reverse KL、`importance_sampling` | [文档](https://docs.pytrio.com/examples/distillation/opd) |
| OPD (Medical) | [`distillation/opd/medical`](examples/distillation/opd/medical/) | 多文件项目 | 多阶段 SFT + SAR-OPD + 双教师 IDT-OPD、MedQA / C-Eval 评测 | [文档](https://docs.pytrio.com/examples/distillation/medical-opd) |
| OPSD (OpenThoughts) | [`distillation/opsd/openthoughts-math`](examples/distillation/opsd/openthoughts-math/) | 多文件项目 | 同源特权 Teacher、`compute_logprobs_async`、同步 + 异步 | [文档](https://docs.pytrio.com/examples/distillation/opsd) |
| Search-R1 | [`agentic-rl/search-r1`](examples/agentic-rl/search-r1/) | 多文件项目 | 多轮搜索工具调用（DeepSeek / Wikipedia / Keenable）、observation mask | [文档](https://docs.pytrio.com/examples/agentic-rl/search-r1) |
| ReTool | [`agentic-rl/retool`](examples/agentic-rl/retool/) | 多文件项目 | 代码解释器工具、本地 subprocess 沙箱、内置 `ppo` | [文档](https://docs.pytrio.com/examples/agentic-rl/retool) |
| ALFWorld | [`agentic-rl/alfworld`](examples/agentic-rl/alfworld/) | 多文件项目 | Python ≥ 3.13、长轨迹具身环境（TextWorld/PDDL）、内置 `ppo` | [文档](https://docs.pytrio.com/examples/agentic-rl/alfworld) |
| Spec-o3 | [`agentic-rl/spec-o3`](examples/agentic-rl/spec-o3/) | 多文件项目 | 多模态天文光谱缩放工具、Cold-start SFT + 工具 GRPO | [文档](https://docs.pytrio.com/examples/agentic-rl/spec-o3) |
| SWE-Gym | [`agentic-rl/swegym`](examples/agentic-rl/swegym/) | 外部 Harness 集成 | 对接 Rondo-RL + Codex + Docker 仓库环境、GRPO | [文档](https://docs.pytrio.com/examples/agentic-rl/swegym) |
| AgentOPSD | [`agentic-rl/agentopsd`](examples/agentic-rl/agentopsd/) | 多文件项目 | Python ≥ 3.13、ALFWorld + SkillBank、同快照自蒸馏 | [文档](https://docs.pytrio.com/examples/agentic-rl/agentopsd) |

每个案例目录均包含完整的 `README.md`（核心要点、文件说明、环境准备、启动命令与预期结果）以及独立的 `pyproject.toml`。

### 目录结构约定

- **两级目录**（`examples/<category>/<case>/`）：`getting-started/`、`sft/`、`agentic-rl/`
- **三级目录**（`examples/<category>/<algorithm>/<task>/`）：`preference/`、`rl/`、`distillation/`（算法目录附带 `README.md` 对比同算法下不同任务）

---

## 文档与资源

- **PyTRIO 官方文档**：[docs.pytrio.com](https://docs.pytrio.com)（含快速开始、异步调用、多模态、自定义 Loss、权重管理与 CLI 手册）
- **模型列表与定价**：[pytrio.cn/home/pricing](https://pytrio.cn/home/pricing)
- **更新日志**：[docs.pytrio.com/changelog](https://docs.pytrio.com/changelog)

---

## Agent Skills

如果你使用 Claude Code、Codex、Cursor 等 AI Coding Agent 编写或调试 PyTRIO 训练代码，推荐安装官方 [**pytrio-skill**](https://github.com/SwanHubX/pytrio-skill)：

```bash
npx skills add SwanHubX/pytrio-skill -g -y
```

安装后，Agent 会自动参考最新 PyTRIO SDK 签名与最佳实践，辅助完成以下工作：

- **快速搭建与改造实验**：基于本仓库案例替换数据集、Prompt、奖励函数、模型与超参数，覆盖 SFT、DPO、GRPO、GSPO、OPD、OPSD 与各类 Agentic RL 任务。
- **排查训练与对齐问题**：核对自回归右移 `Datum` 对齐、多模态 `ImageChunk.expected_tokens`、异步双层 `await` 边界与 `forward_backward_custom` 闭包契约。
- **实验跟踪与权重管理**：默认集成 [SwanLab](https://github.com/SwanHubX/SwanLab) 指标记录，并支持通过 `trio` CLI 查询工作区、复用公开权重或提交批量推理。

在本仓库内协作的 Agent 规范详见 [AGENTS.md](AGENTS.md)。

---

## 仓库校验与贡献

本仓库不依赖全局 Python 环境；修改目录结构、新增案例或更新索引文档后，请运行零依赖结构校验脚本：

```bash
python3 scripts/check_structure.py
```

我们非常欢迎社区贡献新的 PyTRIO 实战案例或改进现有实现。提交 PR 前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)，确保新案例满足「自包含、无共享框架耦合、独立 `pyproject.toml` 与完整 `README.md`」规范。

---

## Citation

如果你在研究或工程项目中使用了 PyTRIO 或本仓库案例，欢迎引用：

```bibtex
@misc{swanhubx2026pytrio,
  author = {SwanHubX},
  title = {PyTRIO Cookbook},
  year = {2026},
  url = {https://github.com/SwanHubX/pytrio-cookbook},
}
```
