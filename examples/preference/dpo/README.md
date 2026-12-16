# DPO（Direct Preference Optimization）

本目录收纳基于 PyTRIO 实现的 DPO 偏好优化案例。在 PyTRIO 中，DPO 通常通过提前计算参考模型（Reference）的 `logprobs`，再配合本地 PyTorch 自定义损失函数 `forward_backward_custom` 实现 pairwise objective。

## 任务列表

| 任务 | 目录 | 形态 | 说明 | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| HH-RLHF 偏好对齐 | [`hh-rlhf/`](hh-rlhf/) | 单脚本 | 基于 `Anthropic/hh-rlhf` 的标准 DPO 入门实现 | [文档](https://docs.pytrio.com/examples/preference/dpo) | ✅ 可运行 |
