# VSMask（ACM WiSec 2023）复现与拓展执行规划（定稿）

> 目标日期：**2026-12-22 线上验收**（验收后 5 个工作日内提交项目报告）
> 选题编号：非开源表 `R044 / A037`（**确认完全无官方开源代码，须从零实现并训练自研权重；全程坚持“边做边核对、异常即记录分析修复”原则**）

---

## 实验总体配置（已定稿）

- **目标语音合成模型（全覆盖 3+1 矩阵）**：
  1. **AdaIN-VC**（主复现白盒模型，严格对齐原文 Table 1 / Table 3 / Appendix A Table 4）
  2. **AutoVC + HiFi-GAN**（跨模型 VC 对照，Table 2 + 前端高速演示备选）
  3. **SV2TTS / Real-Time-Voice-Cloning**（跨模型 TTS 对照，16 kHz 原生匹配 LibriSpeech，Table 2）
  4. **OpenVoice V2**（现代 2024 零样本克隆对照，阶段 4 跨代迁移加分项）
- **数据集与受试规模（贴近论文规模）**：
  - 复用本地 LibriSpeech `test-clean`（16 kHz，共 40 人 = 20 男 + 20 女，筛选 `≥3.0s` 语音共 2,229 条）。
  - 依据 Exp 1 单人训练实测耗时，选取 **12–20 位受害说话人（男女各半，6M+6F 至 10M+10F）**，每人配对 1 位异性目标说话人，严格隔离训练集与未见测试集，完整覆盖 **M2M / F2F / M2F / F2M** 四种性别组合。
- **实验日志与异常追踪**：所有参数核对、维度对齐、异常现象、排坑分析与定量结果均实时沉淀至 [experiment_logs/](../experiment_logs/README.md)。

---

## 阶段 0：环境配置、目标模型部署与攻击基线（Exp 0）

- [ ] 在课程选题表 / 助教处确认登记 `R044 / A037 VSMask`
- [x] 确认本地 PyTorch / CUDA 环境（已创建独立 `vsmask` 环境：`Python 3.10.22` + `PyTorch 2.5.1+cu124` + RTX 4060 8GB，详见 [environment.md](environment.md)）
- [x] 拉取并封装四大目标合成模型（`AdaIN-VC` + `AutoVC/HiFi-GAN` + `SV2TTS` + 本地 `OpenVoice V2`），逐一核对采样率、Mel 维度、帧移与论文 Table 4 / Section 5 的一致性（已完成，详见 [00_exp0_target_models_and_baseline.md](../experiment_logs/00_exp0_target_models_and_baseline.md)）
- [x] 运行 **Exp 0 无保护攻击基线**：验证 4 个合成模型在无保护语音下均可高分攻破本地 SpeechBrain ECAPA-TDNN（阈值 $k = 0.25$）：`AdaIN-VC 83.75%`、`AutoVC 85.00%`、`SV2TTS 80.00%`、`OpenVoice V2 100.00%`

---

## 阶段 1：从零实现 VSMask 核心算法与单人端到端跑通（Exp 1 · 核心复现 25 分）

严格对照 [VSMask_WiSec2023.pdf](../paper/VSMask_WiSec2023.pdf) 第 4 节与 Appendix A Table 4 从零编写 PyTorch 代码：

- [x] **频谱与等响加权约束模块（[constraints.py](../code/constraints.py)）**：
  - 实现与目标模型严格一致的可微 STFT / Mel 频谱前向与**可微原相位波形逆投影**（精度 `3.16e-5`，零扰动恒等 `SNR=95.7 dB / STOI=1.000`）；
  - 实现 Section 4.4 三频段加权幅值约束（`<1.6 kHz: 1.15ϵ`、`1.6–4 kHz: 0.85ϵ`、`>4 kHz: ϵ`）。
- [x] **通用扰动头训练（[train_header.py](../code/train_header.py)）**：
  - 实现 Section 4.3 公式 (4) 的 PGD 通用扰动头优化（长度 `t + Δt = 1.65s = 132 帧`），推离源说话人 $E_s(x)$ 并拉向异性目标说话人 $E_s(y)$（$\lambda=1$）。
- [x] **实时预测网络训练（[predictive_net.py](../code/predictive_net.py), [train_predictive.py](../code/train_predictive.py)）**：
  - 严格按 Appendix A Table 4 实现 7 层下采样 + 5 层上采样 + `tanh` 预测网络 $f_\theta$（8.39M 参数，13 层形状 100% 精确对齐）；
  - 结合通用扰动头进行滑窗端到端训练并保存自研权重至 `code/checkpoints/`（单人训练仅 ~1 分钟）。
- [x] **端到端保护与推理封装（[protect_audio.py](../code/protect_audio.py)）**：
  - 支持任意野生音频（`.wav/.mp3/.flac`）一键添加 VSMask 保护，实测单窗预测 GPU `7.2 ms` / CPU `50.4 ms`（CPU 整句 `~201 ms < 400 ms` 实时红线）。

---

## 阶段 2：论文主实验、消融与鲁棒性全量复现（Exp 2 · 实验验证 10 分）

- [x] **Exp 2.1（复现 Table 1：五方法 × 四性别主对照）**：20 人 × 4 性别 = 160 组/方法，`Raw 83.12% (0.378)` → **`VSMask 1.25% (0.065)`**，`STOI=0.786`，GPU 单窗 `4.02 ms` / 整句 `30.6 ms`（比离线 PGD 快 >1,000×）
- [x] **Exp 2.2（消融实验 · Appendix B + 核心组件）**：ISO-226 将 `1.6–4 kHz` 敏感区能量压降 `-12.7%`；前 1.65s 盲区 `无头 77.5% → 有头 2.5%`；纯尾部预测独立 `0.0% ASR`
- [x] **Exp 2.3（跨模型迁移矩阵 · Table 2 & Fig. 7）**：完成 `AdaIN-VC ↔ AutoVC ↔ SV2TTS` 完整 3×3 迁移矩阵与三模型模型内对比（详见 [02_exp2_main_ablation_transfer_waveguard.md](../experiment_logs/02_exp2_main_ablation_transfer_waveguard.md)）
- [x] **Exp 2.4（WaveGuard 传统自适应变换 · Table 3）**：`Denoiser / Down-Up 12k&8k / 8-bit 量化 / Mel-128 / LPC-10` 全部维持 `0.044–0.079`（与论文 `0.073–0.096` 高度一致）

---

## 阶段 3（早期摸底与 v1 归档参照）：真实场景失效剖析 & `Robust-VSMask v1`（保留不删）

> **版本定位说明**：本阶段前半部分（层级 1–3：20 人压力测试、清晰度–鲁棒性悬崖、频带剥离与嵌入回弹剖析）作为后续 v2 改进的问题根源基础；后半部分初版方案 `Robust-VSMask v1`（白盒双编码器 + EoT + 门控）**完整保留代码/权重/数据不删除，但仅作为早期探索与白盒参照基线归档**，后续答辩 PPT、项目报告与主系统统一采用下方 **阶段 3b 的 `VSMask v2`** 作为正式主拓展方案。完整数据与排坑记录见 [03_exp3_bonus_robust_vsmask.md](../experiment_logs/03_exp3_bonus_robust_vsmask.md)：

- [x] **层级 1 & 2（问题暴露与定量证明）**：
  - 20 人压力测试暴露出 `OpenVoice V2 + Opus 16k` 下 ASR 较无压缩飙升 `2.67×`（`7.5% → 20.0%`）；
  - 8 人 $\epsilon$ 扫参曲线定量揭示**清晰度–鲁棒性悬崖**：在论文默认清晰度点 `eps=0.10`（`STOI=0.881`, `PESQ=2.19`），原版 VSMask 面对 `OpenVoice V2` 与 `Opus 16k` 崩溃至 `41.7%–68.8% ASR`。
- [x] **层级 3（机理剖析）**：
  - 频带投影留存率证明 `Opus 16k` 剥离 `43.1%` 中频与 `42.2%` 高频对抗方向，`MetricGAN+` 摧毁高频方向（`cos=0.205, proj=38.4%`），而音乐分离器 `Demucs` 留存 `90.1%`；
  - 声纹轨迹证明 `Opus 16k` 引发嵌入空间定向回弹（`AdaIN +0.094`, `OpenVoice +0.068`），且原版静默帧噪声占活跃帧 `81.1%` 浪费感知预算。
- [x] **层级 4（提出并验证 `Robust-VSMask`）**：
  - 零额外推理延迟（GPU `3.33 ms/窗` / `RTF=0.0074`，CPU `47.85 ms/窗` / `RTF=0.106`），集成**锥角归一化双编码器集成** + **可微信道 EoT** + **因果波形 RMS 自适应静音门控**；
  - 8 人全量受控对比（`eps=0.10`, 24 句）：`OpenVoice V2` Clean `41.7% → 8.3%`（`-33.3 pp`）、Opus 16k `50.0% → 29.2%`（`-20.8 pp`）、MetricGAN+ `25.0% → 8.3%`（`-16.7 pp`）、Demucs `41.7% → 16.7%`（`-25.0 pp`），`SQUIM-PESQ` 反超原版 `+0.192`（`2.036 → 2.228`），4 行消融表逐级验证各组件贡献（4 人消融集 OV2 全 4 项 `0.0% ASR`）。

---

## 阶段 3b（【正式主拓展 · +15 分核心加分方案】）：VSMask v2 五阶段机理升级（已完成，详见 [04_exp_v2_five_stage_evolution.md](../experiment_logs/04_exp_v2_five_stage_evolution.md)）

- [x] **Step 1（归因诊断）**：锁定原版机制对比 2019 老老师 vs 2024 `OV2` 新老师，证实换新老师在未见 `2024 NS3` 上零进步（`58.3%`）且 `Whisper WER` 暴涨 `6.5× (15.4%)`。
- [x] **Step 2–3（机制 A+B 与正交消融）**：严格零现代克隆模型训练，证明机制 A（同相位平滑乘性声道滤波 + 稳态/动态分解 + 静音透传）为决定性主引擎。
- [x] **Step 4（机制 A+C，8 人全量）**：叠加 Bhattacharyya 目标人群散度，零现代模型训练即打到 `OV2 Opus16k = 8.3%`（反超白盒 v1 `29.2%`）、`PESQ = 2.65`、`SNR = +3.69 dB`，并逆转最差个体 `p275`（`100% → 0%`）。
- [x] **Step 5（机制 D 实战落地）**：`D-1` 长停顿截断 `OV2 54.2% → 12.5%`；`D-2` 互斥 12 人训练在线 FiLM 实现 0 秒即插即用与中文盲试；`D-3` 纯 CPU 达 `11.8×–13.5×` 实时。

---

## 阶段 4：案例可视化与对比包（Exp 4 · 10 分，已完成）

- [x] 原声 vs 原版保护 vs V2 机制 A+C 保护及扰动残差 + 跨代克隆攻防 **综合频谱对比图**（`outputs/figures/fig1_spectrogram_4panel.png`）；
- [x] 20 人 Table 1 / 3×3 迁移热力图 / WaveGuard（`fig2`）、清晰度悬崖与频带留存（`fig3`）、V2 五阶段演进（`fig4`）、机制 C 逐人收敛与真实声纹 PCA 移位图（`fig5`）、长停顿攻击与 GPU/CPU 延迟对比图（`fig6`）；
- [x] 离线交互对比试听台（`outputs/v2_listening_demo/index.html`，含男声 `p275`、女声 `p266` 与中文跨语种保护/克隆音频）。

---

## 阶段 5：前端接入（10 分，已完成）与华为云部署包（10 分，就绪待上线）

- [x] 在 `frontend/` 实现完整 FastAPI + 单页离线 Web 演示系统（支持任意野生音频上传、浏览器麦克风现场录音、内置样例、4 引擎实时切换、FFmpeg 微信 Opus 16k/12k 信道模拟、三联频谱图及一键 `2024 OpenVoice V2 + ECAPA-TDNN` 克隆攻防裁决），并通过 GPU + 纯 CPU 自动化冒烟测试（`frontend/test_smoke.py`）。
- [x] 在 `deploy/` 完成 100% 离线自包含华为云部署套件（`prepare_cloud_bundle.py` + `setup_huawei_ecs.sh` + `Dockerfile` + `DEPLOY_GUIDE.md`），待华为云 ECS IP 就绪后一键 SSH 上线联调。

---

## 阶段 6：开源交付、验收 PPT 与项目报告（README 5 分已完成；PPT 与报告按指令暂缓）

- [x] 完善 GitHub 规范 `README.md` 与 `.gitignore`（含清晰复现命令、权重目录表与预览配图；网盘链接待上传后回填）；
- [ ] 上传自研权重与目标模型权重至网盘并推送 GitHub；
- [ ] 制作 **9 分钟验收汇报 PPT**（`slides/`），于 **12 月 22 日** 完成线上验收；
- [ ] 验收后 5 个工作日内提交项目报告（`report/`）及互评贡献说明。
