# OPSD（On-Policy Self-Distillation）

本目录收纳基于 PyTRIO 实现的在线自蒸馏（OPSD）案例。Student 与 Teacher 源自同一初始模型，Teacher 通过包含参考解答的 privileged prompt 对 Student 轨迹调用 `compute_logprobs_async`，无需更大外部教师模型即可获得稠密 token 级监督。

## 任务列表

| 任务 | 目录 | 形态 | 说明 | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| OpenThoughts-Math 数学自蒸馏 | [`openthoughts-math/`](openthoughts-math/) | 多文件项目 | 含同步/异步训练与 AIME25 评测 | [文档](https://docs.pytrio.com/examples/distillation/opsd) | 🚧 骨架就绪 |
