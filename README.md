# PyTRIO Cookbook

[PyTRIO](https://docs.pytrio.com) 官方案例仓库，提供**方便可查、自包含、拿来即改**的大模型后训练与推理实践案例。

> **仓库定位**：`pytrio-cookbook` 是**案例仓库，而非训练框架**。
>
> - 每个案例独立成目录，直接调用原汁原味的 `import pytrio as trio`，不封装隐藏训练循环的公共框架层。
> - 每个案例维护独立的 `pyproject.toml` 依赖，互不冲突，复制单个目录即可独立运行或二次改造。
> - 如果你在寻找基于 PyTRIO 的训练框架封装，可以参考 [SwanHubX/triotune](https://github.com/SwanHubX/triotune)；如果你希望 AI 编程助手帮你编写与调试 PyTRIO 代码，推荐搭配 [SwanHubX/pytrio-skill](https://github.com/SwanHubX/pytrio-skill)。

---

## 快速开始

### 1. 前置准备

1. 安装 [`uv`](https://docs.astral.sh/uv/)（推荐，用于隔离各案例依赖）或直接使用 Python 环境。
2. 安装 PyTRIO CLI 并登录（或设置环境变量 `PYTRIO_API_KEY`）：

```bash
uv tool install pytrio
# 或 pip install -U pytrio

trio login
trio status
```

3. 如需可视化训练曲线，可配置 [SwanLab](https://swanlab.cn)：

```bash
swanlab login
```

### 2. 运行第一个案例

```bash
cd examples/getting-started/what-is-trio
uv run python train.py
```

---

## 按需求速查

| 我想做什么 | 推荐案例 |
| :--- | :--- |
| 第一次跑通 PyTRIO LoRA SFT 与推理对比 | [`getting-started/what-is-trio`](examples/getting-started/what-is-trio/) |
| 学习同步 vs 异步训练写法与 SwanLab 记录 | [`sft/chat-huanhuan`](examples/sft/chat-huanhuan/) · [`rl/grpo/gsm8k`](examples/rl/grpo/gsm8k/) · [`distillation/opd/deepmath`](examples/distillation/opd/deepmath/) |
| 学习固定候选分类 / 稀疏监督 / 温度校准 | [`sft/decision-model-jev`](examples/sft/decision-model-jev/) |
| 学习自定义损失函数 `forward_backward_custom` | [`preference/dpo/hh-rlhf`](examples/preference/dpo/hh-rlhf/) · [`rl/gspo/dapo-math`](examples/rl/gspo/dapo-math/) |
| 学习多模态（图文 `ImageChunk`）训练与评测 | [`rl/grpo/vision-geoqa`](examples/rl/grpo/vision-geoqa/) · [`agentic-rl/spec-o3`](examples/agentic-rl/spec-o3/) |
| 学习在线蒸馏（单教师 / 双教师 / 自蒸馏） | [`distillation/opd/deepmath`](examples/distillation/opd/deepmath/) · [`distillation/opd/medical`](examples/distillation/opd/medical/) · [`distillation/opsd/openthoughts-math`](examples/distillation/opsd/openthoughts-math/) |
| 学习多轮工具调用 / 沙箱 / 长轨迹 Agentic RL | [`agentic-rl/search-r1`](examples/agentic-rl/search-r1/) · [`agentic-rl/retool`](examples/agentic-rl/retool/) · [`agentic-rl/alfworld`](examples/agentic-rl/alfworld/) · [`agentic-rl/agentopsd`](examples/agentic-rl/agentopsd/) |
| 学习编码 Harness（Codex + Docker）接入 RL | [`agentic-rl/swegym`](examples/agentic-rl/swegym/) |

---

## 案例总览

当前已收录 PyTRIO 官方文档全部 **6 大类 16 个案例**，均按独立 `pyproject.toml` + `README.md` 自包含组织。

### 1. 入门（`getting-started/`）

| 案例 | 目录 | 形态 | 关键特性 / 核心 API | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| What is trio? | [`examples/getting-started/what-is-trio`](examples/getting-started/what-is-trio/) | 单脚本 | 最小 LoRA SFT、`cross_entropy`、Base vs SFT 采样对比 | [文档](https://docs.pytrio.com/examples/getting-started/what-is-trio) | ✅ 可运行 |

### 2. 监督微调（`sft/`）

| 案例 | 目录 | 形态 | 关键特性 / 核心 API | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chat-甄嬛 | [`examples/sft/chat-huanhuan`](examples/sft/chat-huanhuan/) | 同步 + 异步 | 角色扮演微调、assistant-only mask、SwanLab | [文档](https://docs.pytrio.com/examples/sft/chat_huanhuan) | ✅ 可运行 |
| Decision Model Jev | [`examples/sft/decision-model-jev`](examples/sft/decision-model-jev/) | 多文件项目 | 稀疏 marker SFT、自定义 Jinja、`prompt_logprobs`、温度校准 | [文档](https://docs.pytrio.com/examples/sft/decision-model-jev) | ✅ 可运行 |

### 3. 偏好优化（`preference/`）

| 算法 | 任务 / 案例 | 目录 | 形态 | 关键特性 / 核心 API | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [DPO](examples/preference/dpo/) | HH-RLHF | [`examples/preference/dpo/hh-rlhf`](examples/preference/dpo/hh-rlhf/) | 单脚本 | `forward_backward_custom`、pairwise loss、Reference logprob | [文档](https://docs.pytrio.com/examples/preference/dpo) | ✅ 可运行 |

### 4. 强化学习（`rl/`）

| 算法 | 任务 / 案例 | 目录 | 形态 | 关键特性 / 核心 API | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [GRPO](examples/rl/grpo/) | GSM8K 数学推理 | [`examples/rl/grpo/gsm8k`](examples/rl/grpo/gsm8k/) | 同步 + 异步 | group-relative advantage、内置 `importance_sampling` | [文档](https://docs.pytrio.com/examples/rl/grpo) | ✅ 可运行 |
| [GRPO](examples/rl/grpo/) | GeoQA 多模态几何 | [`examples/rl/grpo/vision-geoqa`](examples/rl/grpo/vision-geoqa/) | 多文件项目 | 多模态 `ImageChunk`、视觉 RLVR、异步训练与评测 | [文档](https://docs.pytrio.com/examples/rl/vision-grpo) | ✅ 可运行 |
| [GSPO](examples/rl/gspo/) | DAPO-Math 序列级裁剪 | [`examples/rl/gspo/dapo-math`](examples/rl/gspo/dapo-math/) | 多文件项目 | `forward_backward_custom`、序列级重要性比率裁剪 | [文档](https://docs.pytrio.com/examples/rl/gspo) | ✅ 可运行 |

### 5. 在线蒸馏（`distillation/`）

| 算法 | 任务 / 案例 | 目录 | 形态 | 关键特性 / 核心 API | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [OPD](examples/distillation/opd/) | DeepMath 数学推理 | [`examples/distillation/opd/deepmath`](examples/distillation/opd/deepmath/) | 同步 + 异步 | Teacher `compute_logprobs`、reverse KL、`importance_sampling` | [文档](https://docs.pytrio.com/examples/distillation/opd) | ✅ 可运行 |
| [OPD](examples/distillation/opd/) | 医疗多阶段 / 双教师 | [`examples/distillation/opd/medical`](examples/distillation/opd/medical/) | 多文件项目 | 多阶段 SFT + SAR-OPD + 双教师 IDT-OPD、内置 `ppo` | [文档](https://docs.pytrio.com/examples/distillation/medical-opd) | ✅ 可运行 |
| [OPSD](examples/distillation/opsd/) | OpenThoughts-Math 自蒸馏 | [`examples/distillation/opsd/openthoughts-math`](examples/distillation/opsd/openthoughts-math/) | 多文件项目 | 同源特权 Teacher、`compute_logprobs_async`、同步 + 异步 | [文档](https://docs.pytrio.com/examples/distillation/opsd) | ✅ 可运行 |

### 6. 智能体强化学习（`agentic-rl/`）

| 案例 | 目录 | 形态 | 关键特性 / 核心 API | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Search-R1 | [`examples/agentic-rl/search-r1`](examples/agentic-rl/search-r1/) | 多文件项目 | 多轮搜索工具调用、DeepSeek / Wikipedia / Keenable 后端、observation mask | [文档](https://docs.pytrio.com/examples/agentic-rl/search-r1) | ✅ 可运行 |
| ReTool | [`examples/agentic-rl/retool`](examples/agentic-rl/retool/) | 多文件项目 | 代码解释器工具、本地 subprocess 沙箱、动态 micro-batch | [文档](https://docs.pytrio.com/examples/agentic-rl/retool) | ✅ 可运行 |
| ALFWorld | [`examples/agentic-rl/alfworld`](examples/agentic-rl/alfworld/) | 多文件项目 | 长轨迹具身文本环境（TextWorld/PDDL）、内置 `ppo` | [文档](https://docs.pytrio.com/examples/agentic-rl/alfworld) | ✅ 可运行 |
| Spec-o3 | [`examples/agentic-rl/spec-o3`](examples/agentic-rl/spec-o3/) | 多文件项目 | 多模态天文光谱缩放工具、Cold-start SFT + 工具 RL | [文档](https://docs.pytrio.com/examples/agentic-rl/spec-o3) | ✅ 可运行 |
| SWE-Gym | [`examples/agentic-rl/swegym`](examples/agentic-rl/swegym/) | 外部 Harness 集成 | 对接 Rondo-RL + Codex + Docker 仓库环境、GRPO | [文档](https://docs.pytrio.com/examples/agentic-rl/swegym) | ✅ 可运行 |
| AgentOPSD | [`examples/agentic-rl/agentopsd`](examples/agentic-rl/agentopsd/) | 多文件项目 | Python ≥ 3.13、ALFWorld + SkillBank、同快照自蒸馏 | [文档](https://docs.pytrio.com/examples/agentic-rl/agentopsd) | ✅ 可运行 |

---

## 目录结构约定

本仓库按训练范式与算法层级组织：

- `getting-started/`、`sft/`、`agentic-rl/`：两级结构 `examples/<category>/<case>/`
- `preference/`、`rl/`、`distillation/`：三级结构 `examples/<category>/<algorithm>/<task>/`（算法目录下附带 `README.md` 汇总同算法各任务对比）

```text
pytrio-cookbook/
├── README.md
├── CONTRIBUTING.md
├── AGENTS.md
├── scripts/
│   └── check_structure.py              # 仓库目录、命名与索引链接校验脚本
└── examples/
    ├── getting-started/
    │   └── what-is-trio/
    ├── sft/
    │   ├── chat-huanhuan/
    │   └── decision-model-jev/
    ├── preference/
    │   └── dpo/
    │       ├── README.md
    │       └── hh-rlhf/
    ├── rl/
    │   ├── grpo/
    │   │   ├── README.md
    │   │   ├── gsm8k/
    │   │   └── vision-geoqa/
    │   └── gspo/
    │       ├── README.md
    │       └── dapo-math/
    ├── distillation/
    │   ├── opd/
    │   │   ├── README.md
    │   │   ├── deepmath/
    │   │   └── medical/
    │   └── opsd/
    │       ├── README.md
    │       └── openthoughts-math/
    └── agentic-rl/
        ├── search-r1/
        ├── retool/
        ├── alfworld/
        ├── spec-o3/
        ├── swegym/
        └── agentopsd/
```

新增或迁移案例请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 相关资源

- **PyTRIO 官方文档**：https://docs.pytrio.com
- **PyTRIO Skill（面向 AI Coding Agent）**：https://github.com/SwanHubX/pytrio-skill
- **SwanLab 实验跟踪**：https://github.com/SwanHubX/SwanLab
