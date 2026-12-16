# OPD（On-Policy Distillation）

本目录收纳基于 PyTRIO 实现的在线蒸馏（OPD）案例。Student 模型进行 on-policy 采样后，由 Teacher 模型对 Student 实际生成的轨迹计算 `compute_logprobs`，并以逐 token 的 reverse KL 作为优势信号驱动更新。

## 任务列表

| 任务 | 目录 | 场景 / 难度 | 形态 | 说明 | 官方文档 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| DeepMath 数学推理 | [`deepmath/`](deepmath/) | 通用数学 · 单教师入门 | 同步 + 异步 | 标准 OPD 最小模板，使用 `importance_sampling` | [文档](https://docs.pytrio.com/examples/distillation/opd) | ✅ 可运行 |
| 医疗领域多阶段蒸馏 | [`medical/`](medical/) | 垂直领域 · 多阶段/双教师 | 多文件项目 | SFT + SAR-OPD + 双教师交替 IDT-OPD，配套 MedQA / C-Eval 评测 | [文档](https://docs.pytrio.com/examples/distillation/medical-opd) | 🚧 骨架就绪 |
