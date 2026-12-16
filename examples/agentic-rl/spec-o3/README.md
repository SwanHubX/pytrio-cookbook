# Spec-o3（多模态天文光谱工具调用 Agent）

> 官方文档：<https://docs.pytrio.com/examples/agentic-rl/spec-o3>
> 当前状态：🚧 骨架就绪（待从 `agentic-rl-lab` 迁入代码与 `pyproject.toml`）

面向天文光谱分析的多模态工具调用 Agent 案例，采用「Cold-start SFT + 多模态工具调用 RL」两阶段训练：模型可在推理过程中调用本地光谱缩放与红移校正绘图工具，并将新生成的光谱图像通过 `ImageChunk` 反馈到多轮上下文中继续推理。

## 核心要点

- **训练范式**：两阶段 Cold-start SFT + 多模态工具调用 Agentic RL
- **核心 PyTRIO API**：`trio.ModelInput(chunks=[...])`、`trio.ImageChunk`、自定义 Jinja Chat Template、异步 SFT 与 RL 更新
- **数据集与工具**：`Maxwell-Jia/Spec-o3-ColdStartSFT`、`Maxwell-Jia/SpecVI-Bench`；本地 `.npz` 光谱缩放/红移绘图工具

## 目标文件规划

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `pyproject.toml` | 独立多模态与科学绘图依赖配置（`pytrio`、`pillow`、`numpy`、`matplotlib`、`swanlab` 等） |
| `templates/qwen3_5_spec_o3.jinja` | 多模态工具调用专用 Jinja 模板 |
| `prepare_data.py` | 数据集与 `.npz` 光谱数据准备 |
| `protocol.py` | 多轮图文消息组装与工具调用解析 |
| `tools.py` | 本地天文光谱缩放与红移校正绘图工具 |
| `rollout.py` | 多轮多模态工具交互采样 |
| `train_sft.py` | 阶段 1：Cold-start 多模态 SFT |
| `train_rl.py` | 阶段 2：多模态工具调用 RL |
| `eval.py` | SpecVI-Bench 评测脚本 |
| `analysis.py` | 评测与工具调用行为分析 |

## 参考来源

- 官方文档：<https://docs.pytrio.com/examples/agentic-rl/spec-o3>
- 原始实验仓库：<https://github.com/datawhalechina/agentic-rl-lab/tree/main/experiments/spec-o3>
