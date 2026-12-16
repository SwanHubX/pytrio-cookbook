# GRPO（Group Relative Policy Optimization）

本目录收纳基于 PyTRIO 实现的 GRPO 强化学习案例。核心范式为对同一 prompt 采样一组 rollout、计算可验证奖励与组内相对优势（group-relative advantage），再使用内置 `loss_fn="importance_sampling"` 进行策略更新。

## 任务列表

| 任务 | 目录 | 模态 / 领域 | 形态 | 说明 | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GSM8K 数学推理 | [`gsm8k/`](gsm8k/) | 纯文本数学 | 同步 + 异步 | GRPO 最小标准模板，展示同步与异步两种写法 | [文档](https://docs.pytrio.com/examples/rl/grpo) | ✅ 可运行 |
| GeoQA 视觉几何 | [`vision-geoqa/`](vision-geoqa/) | 多模态图文 | 多文件项目 | 使用 `ImageChunk` + `EncodedTextChunk` 进行多模态 RLVR 训练与评测 | [文档](https://docs.pytrio.com/examples/rl/vision-grpo) | ✅ 可运行 |
