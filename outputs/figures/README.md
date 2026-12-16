# VSMask & VSMask v2 高清实验可视化图库（Exp 4 · 10 分）

本目录所有配图均由 [exp4_generate_all_figures.py](../../experiments/exp4_generate_all_figures.py) 直接读取已验证的 JSON 实验日志与落盘 `.wav` 音频实时计算生成（300 DPI，零硬编码估算）。

| 图表文件 | 覆盖实验阶段 | 核心展示内容与数据源 |
|---|---|---|
| [fig1_spectrogram_4panel.png](fig1_spectrogram_4panel.png) | 案例可视化 & V2 机制 A+C | 男声 `p275` 原始 / 2023 原版 / V2 机制 A+C 的 Log-Mel 频谱、绝对扰动残差热图（直观展示静默帧清零与共振峰贴合）及三款现代克隆攻防柱状图（数据源：`v2_listening_demo/`） |
| [fig2_exp2_reproduction_overview.png](fig2_exp2_reproduction_overview.png) | 阶段 2（原论文复现） | 20 人 Table 1 五方法对比（ASR/STOI）+ 3×3 Table 2 跨模型迁移热力图 + Table 3 WaveGuard 七种传统变换抗性（数据源：`outputs/exp2_main/`） |
| [fig3_cliff_and_stripping.png](fig3_cliff_and_stripping.png) | 阶段 3 & 4（失效机理） | (a) 原版「清晰度–鲁棒性悬崖」曲线与 V2 机制 A+C 帕累托突破点；(b) `Opus 16k/12k` 与 `MetricGAN+` 下的频带方向留存率 `cos_dir` 对比（展示高频留存 `2.66×–3.78×` 跃升） |
| [fig4_v2_five_stage_evolution.png](fig4_v2_five_stage_evolution.png) | V2 阶段 1 / 3 / 4 主线 | (a) 阶段 1 新旧考官归因诊断（WER 暴涨 `15.4%` & NS3 零进步）；(b) 阶段 3 零现代模型正交消融（证明机制 A 为主引擎）；(c) 阶段 4 全量 8 人主对比（V2 机制 A+C 以 `8.3%` 反超白盒 v1 `29.2%`） |
| [fig5_mech_c_variance_and_tsne.png](fig5_mech_c_variance_and_tsne.png) | V2 阶段 4（机制 C） | (a) SUB8 全 8 人逐个体 `OV2+Opus16k` 收敛对比（`p275` 从 `100%` 失守逆转至 `0%`）；(b) 48 条未见测试句在声纹嵌入空间的真实 2D PCA 定向移位轨迹（男→女 / 女→男群） |
| [fig6_mech_d_pause_and_latency.png](fig6_mech_d_pause_and_latency.png) | V2 阶段 5（机制 D） | (a) `D-1` 1.6s 死静音长停顿中途截断攻击（OV2 狂降 `-41.7 pp`）；(b) `D-3` RTX 4060 GPU 与 i9-13900H 纯 CPU 实时延迟对比（纯 CPU 仍达 `11.8×–13.5×` 实时） |
