# VSMask 实验日志索引与异常追踪规范

本目录记录 `02_VSMask` 非开源从零复现全过程中的**环境核对、模型细节比对、实测数据、异常现象、根因分析与修复验证**，确保所有报告结论与答辩数据均有据可查。

## 记录原则
1. **先核对再扩展**：每个模块先在最小样本（1 条/1 人）上验证形状、梯度流、波形回环与物理意义，确认无异常后再扩至全量说话人。
2. **异常必留痕**：遇到指标反常、重建衰减、维度不匹配、跨采样率失真等问题，必须记录「现象 → 排查假设 → 根因定位 → 修复方案 → 修复前后对照数据」。
3. **脚本与数据可复现**：每份日志写明运行命令、随机种子、输入路径与输出文件路径。

## 日志目录
- [00_exp0_target_models_and_baseline.md](00_exp0_target_models_and_baseline.md)：阶段 0 — 三大原论文模型（AdaIN-VC / AutoVC / SV2TTS）+ OpenVoice V2 部署、预处理与论文 Table 4 对齐核查、4 项异常排查修复及无保护攻击基线实测（已完成）
- [01_exp1_vsmask_core_reproduction.md](01_exp1_vsmask_core_reproduction.md)：阶段 1 — VSMask 从零实现、Table 4 步长笔误核对、STFT/裁剪/尺度标定 4 项排坑及双说话人端到端验证（已完成）
- [02_exp2_main_ablation_transfer_waveguard.md](02_exp2_main_ablation_transfer_waveguard.md)：阶段 2 — 全量 20 人 Table 1（5 方法×4 性别）、Appendix B/组件消融、3×3 Table 2 跨模型矩阵 & Fig. 7、Table 3 WaveGuard 全量复现日志（已完成）
- [03_exp3_bonus_robust_vsmask.md](03_exp3_bonus_robust_vsmask.md)：阶段 3（问题摸底与 v1 归档参照）— 跨代迁移/压缩净化失效摸底、清晰度-鲁棒性悬崖定量证明、频带剥离与嵌入回弹机理剖析，以及早期初版 `Robust-VSMask v1` 探索记录（**代码与权重完整保留作白盒参照，后续正式主拓展统一采用下方 `04` 的 `VSMask v2`**）
- [04_exp_v2_five_stage_evolution.md](04_exp_v2_five_stage_evolution.md)：**【正式主拓展 · +15 分核心方案】** VSMask v2 五阶段机理演进 — 阶段 1【新旧考官 × 原版机制】归因诊断（含 2024 `NS3 FACodec` 与 `Whisper WER`）、阶段 2&3 机制 A/B 工程排坑与正交组件消融、阶段 4 机制 A+C（零现代克隆训练以 `8.33%` 反超白盒 v1）8 人全量验证与 `F.normalize` Bug 修复复核、以及阶段 5 机制 D（长停顿中途截断 + 0 秒 FiLM 通用即插即用 + 跨语种中文测试 + GPU/CPU 延迟基准）（已完成）
