# ReTool（代码解释器工具强化学习）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/retool>

在数学推理任务上训练可多轮调用 Python 代码解释器的 Agent：模型在思考过程中穿插编写并执行 Python 代码，本地隔离 subprocess 沙箱返回执行输出（进入后续上下文但不参与 loss），配合动态 micro-batch packing 与内置 `ppo` loss 更新策略，并在 AIME 2025 上评测 `retool` 与 `text-only` 两种模式。

## 核心要点

- **训练范式**：Code-interlaced Agentic RL（多轮 observation mask + outcome reward + 内置 `ppo` loss）
- **核心 PyTRIO API**：`sample_async`、`forward_backward_async(loss_fn="ppo")`、`optim_step_async`
- **执行环境与数据集**：本地 Python subprocess 沙箱（生产处理不可信代码时建议使用容器或专用沙箱并剥离环境变量凭证）；数据集 `BytedTsinghua-SIA/DAPO-Math-17k`（训练）与 `yentinglin/aime_2025`（评测）

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`math-verify`、`matplotlib`、`swanlab` 等） |
| `prepare_data.py` | 下载并整理 DAPO-Math-17k（`train.jsonl` / `dev.jsonl`）与 AIME 2025（`datasets/aime_2025`） |
| `data.py` | 题目加载数据结构 |
| `protocol.py` | `code_interpreter` 工具调用标签与多轮消息协议 |
| `sandbox.py` | 本地 Python subprocess 代码执行沙箱 |
| `reward.py` | 基于 `math_verify` 的最终答案奖励 |
| `rollout.py` | 多轮代码执行轨迹状态机与采样 |
| `train.py` | 训练主入口 |
| `eval.py` | AIME 2025 评测脚本（支持 `retool` 与 `text-only` 对照模式） |
| `analysis.py` | 汇总 `eval-results/` 并绘制 pass / format 对比图 |
| `test_eval.py` | 评测辅助逻辑单元测试 |

## 环境准备

```bash
trio login
swanlab login

cd examples/agentic-rl/retool
uv sync
uv run python prepare_data.py
```

## 快速运行

### 1. 启动训练

先运行 20-step 验证实验（完整实验可将 `--max-steps` 设为 `200`、`--save-every` 设为 `50`）：

```bash
uv run python train.py \
    --max-steps 20 \
    --save-every 5 \
    --run-name retool-qwen35-4b-step20
```

### 2. AIME 2025 评测与分析

```bash
# 评测 Base 模型
uv run python eval.py \
    --mode retool \
    --val-n 12 \
    --temperature 1.0 \
    --top-p 0.7 \
    --output eval-results/aime25-retool-base.jsonl

# 评测训练后的 Sampler 权重
uv run python eval.py \
    --mode retool \
    --val-n 12 \
    --temperature 1.0 \
    --top-p 0.7 \
    --model-path 'trio://RUN_ID/sampler_weights/RETOOL_WEIGHTS_NAME' \
    --output eval-results/aime25-retool-step200.jsonl

uv run python analysis.py
```

## 预期结果

训练阶段可在 SwanLab 观测工具调用次数、沙箱执行成功率、轨迹 token 长度与答案 reward；评测输出报告 AIME 2025 上的 Average@12、Pass@12、boxed 格式率与代码调用统计。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/retool>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/retool>
