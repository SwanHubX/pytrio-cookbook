# GSPO（Group Sequence Policy Optimization）

本目录收纳基于 PyTRIO 实现的 GSPO 强化学习案例。GSPO 在序列级别计算 completion token 概率比的几何平均并执行序列级裁剪，在 PyTRIO 中通过 `forward_backward_custom` 自定义本地 PyTorch 损失实现。

## 任务列表

| 任务 | 目录 | 形态 | 说明 | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| DAPO-Math 数学推理 | [`dapo-math/`](dapo-math/) | 多文件项目 | DAPO-Math 训练 + AIME25 评测，含自定义 `loss.py` | [文档](https://docs.pytrio.com/examples/rl/gspo) | 🚧 骨架就绪 |
