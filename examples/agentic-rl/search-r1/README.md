# Search-R1（多轮搜索工具强化学习）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/search-r1>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

在 NQ + HotpotQA 开放域问答任务上训练会自主调用搜索工具的推理 Agent：模型可在推理过程中多轮发起检索请求，搜索返回结果以 observation 形式拼接到上下文但不计入 loss（observation mask），并按完整同题 group 计算优势后拆 micro-batch 累积梯度更新。

## 核心要点

- **训练范式**：多轮搜索工具 Agentic RL（GRPO 轨迹级优势 + observation mask + micro-batch 梯度累积）
- **核心 PyTRIO API**：`sample_async`、`forward_backward_async(loss_fn="importance_sampling")`、`optim_step_async`
- **外部依赖与数据集**：外部搜索服务（知乎全球搜索 API，`ZHIHU_SEARCH_KEYS`）；数据集 `PeterJinGo/nq_hotpotqa_train`

## 目标文件规划

| 文件 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立依赖配置（`pytrio`、`swanlab` 等） |
| `.env.example` | 环境变量模板（含 `ZHIHU_SEARCH_KEYS`） |
| `prepare_data.py` | NQ + HotpotQA 数据准备 |
| `data.py` | 数据读取与 `Datum` 构造（含 observation mask） |
| `protocol.py` | 搜索调用标签解析与多轮协议 |
| `search.py` | 搜索 API 客户端封装 |
| `rollout.py` | 多轮搜索交互轨迹采集 |
| `reward.py` | 格式与问答准确度奖励函数 |
| `train.py` | 训练主入口 |
| `eval.py` | 评测脚本 |
| `analysis.py` | 搜索次数、轮数与正确率分析 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/search-r1>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/search-r1>
