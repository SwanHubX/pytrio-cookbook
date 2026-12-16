# Search-R1（多轮搜索工具强化学习）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/search-r1>

在 NQ + HotpotQA 开放域问答任务上训练会自主发起多轮检索的推理 Agent：模型在推理过程中输出检索 query，工具后端返回的搜索结果作为 observation 拼接到上下文但通过 mask 排除出 loss；同一题 group 内计算相对优势后提交 PyTRIO `importance_sampling` 更新。支持 DeepSeek 官方 Search API、Wikipedia（免 Key）和 Keenable 三种检索后端。

## 核心要点

- **训练范式**：多轮搜索工具 Agentic RL（轨迹级 GRPO 优势 + observation mask + 8,192 token 单轨上限）
- **核心 PyTRIO API**：`sample_async`、`forward_backward_async(loss_fn="importance_sampling")`、`optim_step_async`
- **搜索后端与数据集**：DeepSeek Search API（`.env` 配置 `DEEPSEEK_API_KEY`）、Wikipedia（免 Key）或 Keenable（可选 `KEENABLE_API_KEY`）；数据集 `PeterJinGo/nq_hotpotqa_train`

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`datasets`、`httpx`、`modelscope`、`python-dotenv`、`swanlab` 等） |
| `.env.example` | 搜索 API Key 环境变量模板 |
| `prepare_data.py` | NQ + HotpotQA 训练与评测数据准备 |
| `data.py` | 问答样本加载 |
| `protocol.py` | 搜索标签解析与多轮对话协议 |
| `search.py` | DeepSeek Search / Wikipedia / Keenable 搜索客户端 |
| `rollout.py` | 多轮搜索交互轨迹采集与 observation mask |
| `reward.py` | 格式与 Exact Match 问答奖励函数 |
| `train.py` | 训练主入口 |
| `eval.py` | 固定题集评测脚本 |
| `analysis.py` | 评测指标汇总与对比图绘制 |
| `test_*.py` | 奖励、评测与 Keenable 客户端单元测试 |

## 环境准备

```bash
trio login
swanlab login

cd examples/agentic-rl/search-r1
uv sync
uv run python prepare_data.py
```

如使用 DeepSeek Search 后端（默认），复制并填写 `.env`：

```bash
cp .env.example .env
# 在 .env 中设置 DEEPSEEK_API_KEY=...
```

如希望免 Key 体验，训练与评测命令中传入 `--search-backend wikipedia` 即可。

## 快速运行

### 1. 启动训练

```bash
# DeepSeek Search 后端
uv run python train.py \
    --max-steps 20 \
    --questions-per-batch 8 \
    --group-size 8 \
    --save-every 5 \
    --base-model Qwen/Qwen3.5-4B \
    --search-backend deepseek \
    --run-name search-r1-qwen35-4b-deepseek \
    --swanlab-mode online

# 或使用免 Key 的 Wikipedia 后端
uv run python train.py \
    --max-steps 20 \
    --questions-per-batch 8 \
    --group-size 8 \
    --save-every 5 \
    --base-model Qwen/Qwen3.5-4B \
    --search-backend wikipedia \
    --run-name search-r1-qwen35-4b-wikipedia \
    --swanlab-mode online
```

正式训练可将 `--max-steps` 调整为 `100`、`--save-every` 调整为 `50`。

### 2. 评测与单元测试

```bash
# 评测 Base 模型
uv run python eval.py \
    --batch-size 16 \
    --base-model Qwen/Qwen3.5-4B \
    --search-backend deepseek \
    --search-count 3 \
    --search-concurrency 16 \
    --search-timeout 60 \
    --output eval_result/eval_results_base_deepseek_api.jsonl

# 评测训练后的 Sampler 权重
uv run python eval.py \
    --batch-size 16 \
    --model-path 'trio://RUN_ID/sampler_weights/STEP_20_WEIGHTS_NAME' \
    --search-backend deepseek \
    --search-count 3 \
    --search-concurrency 16 \
    --search-timeout 60 \
    --output eval_result/eval_results_rl_step_20_deepseek_api.jsonl

# 运行单元测试与画图
uv run python -m unittest discover -s . -p "test_*.py"
uv run python analysis.py
```

## 预期结果

训练阶段可在 SwanLab 监控格式合规率、搜索成功率/错误率、平均轮次、搜索调用次数与 EM reward；评测阶段请确保 Base 与 checkpoint 使用完全一致的 `--search-backend` 与搜索参数。

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/search-r1>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/search-r1>
