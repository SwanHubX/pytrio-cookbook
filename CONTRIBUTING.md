# 贡献指南（CONTRIBUTING）

欢迎为 `pytrio-cookbook` 贡献或迁移 PyTRIO 实践案例！提交前请了解本仓库的核心定位与目录约定。

---

## 一、核心原则

1. **案例仓库，而非框架**
   - 每个案例必须直接调用 PyTRIO SDK（`import pytrio as trio`），不要在仓库内抽象跨案例复用的公共训练框架或 `common/` 工具包。
   - 允许在不同案例间保留少量清晰、直观的样板代码，以保证用户打开任意单个案例目录都能从头到尾看懂并独立运行。
2. **一案例一目录，依赖自包含**
   - 每个案例独占一个目录，自带 `README.md` 和独立 `pyproject.toml`。
   - 优先支持 `uv run python ...` 在案例目录内直接运行，避免不同案例之间的依赖冲突（如 `torch`、`torchvision`、`alfworld`、Python 版本差异）。
3. **无硬编码密钥**
   - 严禁提交真实 `PYTRIO_API_KEY`、搜索 API Key 或其他凭证。需要外部环境变量时，请提供 `.env.example`。

---

## 二、目录放置与命名规范

### 1. 目录层级规则

所有案例统一放置在 `examples/` 下，按以下两类规则确定路径：

- **两级目录 `examples/<category>/<case>/`**：
  - `getting-started/`：快速入门与核心特性最小示例
  - `sft/`：监督微调（SFT 本身即算法，直接按任务分）
  - `agentic-rl/`：智能体强化学习（按代表方法或环境命名）
- **三级目录 `examples/<category>/<algorithm>/<task>/`**：
  - `preference/`：偏好优化（如 `dpo/hh-rlhf/`）
  - `rl/`：强化学习（如 `grpo/gsm8k/`、`grpo/vision-geoqa/`、`gspo/dapo-math/`）
  - `distillation/`：在线蒸馏（如 `opd/deepmath/`、`opd/medical/`、`opsd/openthoughts-math/`）
  - 算法目录（如 `examples/rl/grpo/`）必须包含一份简短的 `README.md`，汇总该算法下的任务对比。

### 2. 命名规范

- **目录名**：统一使用小写 `kebab-case`（如 `chat-huanhuan`、`vision-geoqa`、`search-r1`）。任务目录名建议保留模态或领域辨识度（例如多模态 GRPO 使用 `vision-geoqa` 而非仅 `geoqa`）。
- **Python 文件名**：统一使用 `snake_case`，避免混用数字前缀（`00-xxx.py`）和英式拼写（`analyse.py`）。

---

## 三、案例内部结构约定（三档）

### 1. 轻量单脚本 / 同步异步成对案例

```text
examples/rl/grpo/gsm8k/
├── README.md
├── pyproject.toml
├── train.py               # 主入口（同步版或唯一版本）
└── train_async.py         # 异步版（有成对实现时使用 *_async.py）
```

### 2. 完整多文件实验案例

```text
examples/agentic-rl/retool/
├── README.md              # 合并原 readme.md / start.md 为单份完整说明
├── pyproject.toml         # 独立依赖与 requires-python 声明
├── .env.example           # 按需提供
├── prepare_data.py        # 数据下载与预处理
├── data.py                # 数据加载与 Datum 构造
├── protocol.py            # Prompt 模板与工具/动作协议（按需）
├── sandbox.py             # 环境/工具封装（按语义命名：sandbox.py / search.py / environment.py / tools.py）
├── rollout.py             # 轨迹采样
├── reward.py              # 奖励函数
├── loss.py                # 自定义 Loss（按需）
├── train.py               # 训练主入口（多阶段可用 train_sft.py / train_rl.py 或 stage*_*.py）
├── eval.py                # 评测脚本
├── analysis.py            # 结果统计与分析（统一使用 analysis.py）
├── templates/             # 自定义 Jinja Chat Template（按需）
└── assets/ (或 skills/)   # 案例专属静态资产（按需）
```

### 3. 外部重型 Harness / 框架集成案例

当案例依赖外部完整框架或容器环境（如 `SWE-Gym` 依赖 `Rondo-RL` + Codex + Docker）时，不要将整套外部框架源码拷贝进仓库，仅保留 PyTRIO 任务配置、数据准备与接入胶水代码，并在 `README.md` 与 `pyproject.toml` 中清晰声明外部前置条件。

---

## 四、案例 `README.md` 标准模板

每个案例目录的 `README.md` 建议固定包含以下 6 个部分：

```markdown
# <案例名称>

> 官方文档：<https://docs.pytrio.com/examples/...>

一句话说明本案例解决什么任务、展示了 PyTRIO 的哪些能力。

## 核心要点

- **训练范式 / 算法**：...
- **核心 PyTRIO API**：`create_lora_training_client` / `forward_backward` / ...
- **默认基座模型与数据集**：...

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `train.py` | ... |

## 环境准备

列出 Python 版本、依赖安装命令（如 `uv sync`）以及外部服务/环境变量说明。

## 快速运行

提供可直接复制执行的命令（如 `uv run python train.py`）。

## 预期结果

给出参考训练指标、loss/reward 趋势、采样对比或 SwanLab 关键监控项。

## 参考来源

列出相关论文、数据集与原始实验仓库链接（如有）。
```

---

## 五、提交前检查清单

1. 新案例已放置到正确分类/算法路径下，目录名为 `kebab-case`。
2. 案例目录内包含完整的 `README.md`，包含 `.py` 代码的目录必须同时提供独立 `pyproject.toml`。
3. 案例代码未跨案例 `import`，未提交密钥或大体积数据/权重文件。
4. 已同步更新根目录 [README.md](README.md) 索引表（以及对应的算法目录 `README.md`）。
5. 运行结构校验脚本且全部通过：

```bash
python3 scripts/check_structure.py
```
