# VSMask & VSMask v2：实时防 AI 语音克隆内容保护系统（非开源论文从零复现与前沿机理升级）

> 《语音识别与合成》课程大作业 · **真非开源单题路线（表内编号 `R044 / A037`）**（姐妹开源项目见 [DP-VOXLET-Sou-Soo](https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo)）  
> 原论文：**VSMask: Defending Against Voice Synthesis Attack via Real-Time Predictive Perturbation**（ACM WiSec 2023, `arXiv:2305.05736`）  
> **华为云在线演示**：https://119.3.239.200/vsmask/ （支持 HTTPS 浏览器录音、真实 Opus 压缩与 OpenVoice V2 克隆攻防测试；直连端口：http://119.3.239.200:8000/ ；Swagger 文档：https://119.3.239.200/vs/docs ）

本项目从零完成了无官方开源代码的 **VSMask（2023）** 核心算法实现、20 说话人全量论文主实验复现，并进一步针对 2024–2026 现代零样本语音克隆（`OpenVoice V2`、`NaturalSpeech 3 FACodec`）与真实通信压缩/降噪信道（微信级 `Opus 16k/12k`、`MetricGAN+`），系统推进了 **VSMask v2 五阶段机理级演进**、**Web 实时攻防演示平台**与**华为云纯 CPU 离线一键部署方案**。

> **拓展版本定位说明（v1 保留归档 / v2 正式主推）**：  
> 本项目先后进行了两代拓展探索：早期初版 **`Robust-VSMask v1`**（`code/robust_vsmask.py`、日志 `03`）采用“白盒双编码器集成 + Opus EoT + 因果 RMS 门控”路线，现**完整保留代码、权重与数据不删除**，仅作为**历史探索与白盒参照基线**归档；后续验收 PPT、项目报告、核心可视化及云端主演示**均以 `VSMask v2`（机制 A+C+D，零现代克隆参与训练的机理级升级，日志 `04`）作为正式主拓展与 +15 分核心加分方案**。

![VSMask 原版 vs V2 机制 A+C 时频谱与防御对比](outputs/figures/fig1_spectrogram_4panel.png)

---

## 一、核心亮点速览

1. **非开源核心 100% 从零精准复现（Exp 0–2）**：
   - 严格对齐原论文 Section 4 与 Appendix A Table 4 的 **8.39M 因果预测网络 `VSMaskPredictiveNet`**、**1.65s 通用扰动头**、**ISO-226 三频段等响约束**与可微原相位逆投影；
   - 全量 **20 说话人（10M+10F，160 组配对）**主实验：`AdaIN-VC` 攻破率由 `83.12%` 降至 **`1.25%`**（与论文对齐），完成 `AdaIN-VC / AutoVC / SV2TTS` **3×3 跨模型迁移矩阵**与 **WaveGuard 7 种自适应防御**全量复现。
2. **严谨归因诊断 → 零现代模型训练反超白盒方案（VSMask v2 五阶段演进）**：
   - **阶段 1（归因诊断）**：控制变量证明即便将训练考官换成 2024 `OpenVoice V2`，原版加性机制在 100% 未见的 2024 `NaturalSpeech 3 FACodec` 上依然零进步（`58.3%`），且 `Whisper WER` 暴涨 **6.5×（`15.38%`）**，确凿证明问题出在底层加性噪声机制落后；
   - **阶段 2–4（机制 A + 机制 C）**：将加性噪声替换为**同相位平滑乘性声道频谱调音（机制 A）**并叠加**闭式 Bhattacharyya 异性别目标人群散度（机制 C）**——**训练全程零现代克隆模型（`OV2`/`NS3`/`AutoVC`/`ECAPA` 100% 隔离）、零压缩模拟、单人仅训 42 秒**：
     - 全量 8 说话人（`SUB8`, 24 未见句）：`SQUIM-PESQ` 跃升至 **`2.65`**（超原版 `+0.61`），时域 `SNR` 提升 **`+5.26 dB`**（`-1.58 → +3.69 dB`），`Whisper WER` 降至 **`4.43%`**；
     - 100% 未见 **`OpenVoice V2 + 微信 Opus 16k`** 攻破率狂降至 **`8.3%`**（原版 `54.2%`，并直接反超白盒训练 `OV2+EoT` 的阶段 3 `Robust-VSMask v1` `29.2%` 达 `-20.8 pp`！），`Opus 12k` 压至 **`4.2%`**，`2024 NS3 + Opus 16k` 降 `-25.0 pp`（`66.7% → 41.7%`）；
     - 消除随机单点目标“抽奖翻车”，最差个体 `p275` 从 `100.0%` 失守逆转至 **`0.0%`**。
   - **阶段 5（机制 D 实战落地）**：
     - `D-1` 抵御 **1.6s 死静音长停顿中途截断攻击**（丢弃全部句首 Header）：`OV2` 攻破率从原版 `54.2%` 狂降至 **`12.5%`**；
     - `D-2` **说话人无关在线 FiLM 通用版**：仅用互斥 12 人训练，对 8 位陌生测试者实现 **0 秒免注册即插即用**（`PESQ 2.58`, `SNR +4.12 dB`, `MetricGAN+ cos 0.713`）；
     - `D-3` 实时流式速度：RTX 4060 GPU **`3.70 ms/窗`（156× 实时）**，**纯 CPU（i9-13900H）`49–57 ms/窗`（11.8×–13.5× 实时）**，满足无卡云服务器实时部署。

![VSMask v2 五阶段机理演进主成果](outputs/figures/fig4_v2_five_stage_evolution.png)

---

## 二、项目目录结构

```text
02_VSMask/
├── README.md                                  # 本说明文档
├── code/                                      # 核心算法与封装（100% 从零实现）
│   ├── constraints.py                         # 可微 STFT/Mel、原相位逆投影、ISO-226 三频段约束
│   ├── predictive_net.py                      # 原论文 Table 4 8.39M 因果预测网络
│   ├── train_header.py / train_predictive.py  # 通用扰动头与预测网络训练
│   ├── protect_audio.py                       # 原版 VSMask 实时流式推理引擎
│   ├── robust_vsmask.py                       # [归档参照] 早期初版 Robust-VSMask v1（白盒双编码器+EoT+门控，保留不删）
│   ├── vsmask_v2_core.py                      # [正式主拓展] VSMask v2 核心：机制 A / 机制 B / 机制 C
│   ├── vsmask_v2_mech_d.py                    # [正式主拓展] VSMask v2 机制 D：在线 FiLM 0秒通用预测器
│   ├── wavlm_ssl_guide.py                     # 纯 PyTorch 离线 WavLM-Base-Plus-SV 引导模块
│   ├── v2_eval_harness.py                     # 4 跨代考官（含 2024 NS3 FACodec）+ WER/PESQ 评测套件
│   ├── target_models/                         # AdaIN-VC / AutoVC / SV2TTS / OpenVoice V2 / ECAPA 封装
│   └── checkpoints/                           # 自研模型权重（见下方网盘下载说明）
├── experiments/                               # 全套一键复现实验脚本
│   ├── exp0_baseline.py                       # 阶段 0：四大合成模型无保护攻击基线
│   ├── exp1_validate.py                       # 阶段 1：核心算子核对与双人端到端验证
│   ├── exp2_train_all_vctk.py                 # 阶段 2：20 说话人全量训练
│   ├── exp2_eval_table1_ablation_waveguard.py # 阶段 2：Table 1 / 消融 / Table 3 WaveGuard
│   ├── exp2_table2_cross_model.py             # 阶段 2：Table 2 3×3 跨模型迁移矩阵
│   ├── exp3_1_stress_test.py / exp3_1b_*.py   # 阶段 3：跨代/压缩/净化压力测试与清晰度悬崖
│   ├── exp3_3_robust_vsmask.py / exp3_4_*.py  # 阶段 3：Robust-VSMask v1 全量与消融验证
│   ├── exp_v2_step1_diagnostic.py             # V2 阶段 1：新旧考官 × 原版机制归因诊断
│   ├── exp_v2_step2_3_4_core.py               # V2 阶段 2–3：机制 A+B 联合与正交组件消融
│   ├── exp_v2_step4_mech_c_sub8.py            # V2 阶段 4：机制 A+C 全量 8 人验证
│   ├── exp_v2_step5_mech_d.py                 # V2 阶段 5：机制 D-1/D-2/中文/GPU&CPU 延迟基准
│   └── exp4_generate_all_figures.py           # 案例可视化：一键生成 6 张 300 DPI 高清论文图
├── frontend/                                  # 交互式 Web 实时攻防演示平台（FastAPI）
│   ├── app.py                                 # 支持 GPU/纯CPU、上传/录音、Opus模拟与 OV2 攻击裁决
│   ├── static/                                # 零外链冷瓷极简独立前端（在线防护/原生PCM录音/案例矩阵/6图浏览/独立README）
│   └── test_smoke.py                          # GPU + 纯 CPU 端到端自动化接口冒烟测试
├── deploy/                                    # 华为云平台离线一键部署套件
│   ├── nginx_speech_portal.conf               # Nginx 80/443 HTTPS 双论文独立前端与 API 反向代理配置
│   ├── prepare_cloud_bundle.py                # 自动打包最小离线部署包（零海外网络依赖）
│   ├── setup_huawei_ecs.sh                    # Ubuntu 22.04 ECS 一键装环境 + systemd 后台常驻
│   ├── requirements_cloud_cpu.txt             # 精简纯 CPU 依赖清单
│   ├── Dockerfile / docker-compose.yml        # 容器化部署配置
│   └── DEPLOY_GUIDE.md                        # 华为云 ECS / Docker / ModelArts 详细部署文档
├── report/                                    # 课程大作业完整项目报告（PDF + Markdown）
├── slides/                                    # 最终 18 页验收 PPT（PDF + 逐页演讲稿）
├── outputs/
│   ├── figures/                               # 6 张 300 DPI 高清实验配图及索引
│   └── v2_listening_demo/                     # 离线交互对比试听台（index.html + audio/）
├── experiment_logs/                           # 00–04 全过程完整实验日志与排坑记录
├── paper_survey_and_roadmap/                  # 2018–2026 顶会前沿调研与 V2 规划文档
└── docs/                                      # 课程大作业要求、环境配置与执行进度表
```

---

## 三、快速上手（环境安装与权重准备）

### 1. 环境安装（Python 3.10 + FFmpeg）
```bash
conda create -n vsmask python=3.10 -y
conda activate vsmask
conda install -c conda-forge ffmpeg -y

# GPU 环境（CUDA 12.4）
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 或 纯 CPU 环境（无显卡笔记本 / 华为云 CPU ECS）
# pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r deploy/requirements_cloud_cpu.txt
```
> 若需运行包含 `OpenVoice V2` 攻击模拟的功能，请安装 `pip install git+https://github.com/myshell-ai/OpenVoice.git --no-deps`（华为云离线部署包 `prepare_cloud_bundle.py` 已内置 `openvoice` 包，无需联网克隆）。

### 2. 模型权重下载与放置说明
因模型权重体积较大，已按课程要求排除在 Git 仓库之外，请下载并解压至对应目录：

| 权重包 | 放置路径 | 说明与下载链接 |
|---|---|---|
| **自研 VSMask & VSMask v2 权重**（`V2_MechA_plus_C` 8人 + `universal_film_vsmask.pt` + `Orig`/`Robust` 权重） | `code/checkpoints/` | 百度网盘链接：`[待上传后填写链接与提取码]` |
| **SpeechBrain ECAPA-TDNN**（第三方声纹评测） | `code/target_models/weights/ecapa_voxceleb/` | HuggingFace: `speechbrain/spkrec-ecapa-voxceleb`（亦包含于网盘权重包） |
| **OpenVoice V2 Converter**（2024 零样本克隆考官） | `code/target_models/weights/openvoice_v2/` | HuggingFace: `myshell-ai/OpenVoiceV2`（亦包含于网盘权重包） |
| **AdaIN-VC / AutoVC / SV2TTS 预训练权重**（全量实验复现用） | `code/target_models/weights/{adain_vc,autovc,sv2tts}/` | 详见 [experiment_logs/00_exp0_target_models_and_baseline.md](experiment_logs/00_exp0_target_models_and_baseline.md) |

---

## 四、一键运行 Web 演示前端与华为云部署

### 1. 本地启动交互式 Web 演示平台
```bash
# GPU 模式（自动检测 CUDA，无卡自动回退 CPU）
python frontend/app.py --host 0.0.0.0 --port 8000

# 强制纯 CPU 模式（本地验证华为云 CPU ECS 体验）
python frontend/app.py --host 0.0.0.0 --port 8000 --device cpu
```
启动后浏览器访问 **`http://127.0.0.1:8000/`**，即可：
- 一键加载 VCTK/中文样例、上传任意野生音频或**浏览器麦克风现场录音**；
- 实时切换 **V2 0 秒通用版 / V2 机制 A+C（主力主拓展） / 2023 原版**（并保留早期 `Robust v1` 作为参照项供对照），可选模拟 **微信 `Opus 16k` / `12k` 压缩**；
- 实时查看延迟（ms / 倍率）、`STOI`、`SQUIM-PESQ`、`SNR`、三联时频残差图，并**一键发起 2024 `OpenVoice V2` 克隆攻击对比与 `ECAPA-TDNN` 红绿灯打分**。

### 2. 运行端到端自动化冒烟测试（GPU + 纯 CPU）
```bash
python frontend/test_smoke.py
```

### 3. 华为云在线地址与一键部署
本项目已部署上线至华为云 ECS（Ubuntu 22.04，配置 `systemd` 开机自启与 Nginx 80/443 HTTPS 反向代理）：
- **VSMask v2 独立前端（HTTPS，支持浏览器录音）**：https://119.3.239.200/vsmask/
- **直连端口访问**：http://119.3.239.200:8000/
- **OpenAPI Swagger 文档**：https://119.3.239.200/vs/docs
- **双论文总入口**：https://119.3.239.200/

完整自部署指南见 [deploy/DEPLOY_GUIDE.md](deploy/DEPLOY_GUIDE.md) 及 [deploy/nginx_speech_portal.conf](deploy/nginx_speech_portal.conf)：
```bash
# 本地生成 100% 离线自包含部署包（无需云端访问 HuggingFace/GitHub）
python deploy/prepare_cloud_bundle.py

# 上传并远程一键启动 systemd 常驻服务
scp deploy/vsmask_v2_cloud_bundle.tar.gz deploy/setup_huawei_ecs.sh root@<ECS_PUBLIC_IP>:/root/
ssh root@<ECS_PUBLIC_IP> "bash /root/setup_huawei_ecs.sh /root/vsmask_v2_cloud_bundle.tar.gz"
```

---

## 五、全套实验复现命令与结果汇总

### 核心基准结果（全量 8 说话人 `SUB8`, 24 条未见语料）

| 方法 | 注册耗时 | `STOI` ↑ | `PESQ` ↑ | `WER%` ↓ | `SNR` ↑ | `OV2 Clean` ↓ | `OV2 Opus16k` ↓ | `OV2 Opus12k` ↓ | `OV2 MetricGAN+` ↓ | `2024 NS3 Op16` ↓ | 纯 CPU 延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_Raw`（无保护） | `0s` | 1.000 | 3.87 | 0.00% | +71.0 dB | 100.0% | 100.0% | 100.0% | 75.0% | 95.8% | — |
| `Orig_VSMask`（2023 原版） | `~45s/人` | 0.879 | 2.04 | 6.45% | -1.58 dB | 37.5% | 54.2% | 41.7% | 29.2% | 66.7% | `56.9 ms` (`10.7×`) |
| *`Robust-VSMask v1`（白盒 OV2+EoT）* | *`~98s/人`* | *0.873* | *2.23* | *—* | *—* | *8.3%\** | *29.2%\** | *—* | *8.3%\** | *—* | *`47.9 ms`* |
| `V2_MechA`（机制 A, 0 OV2/NS3） | `~42s/人` | 0.858 | 2.61 | **3.64%** | +3.42 dB | 29.2% | 25.0% | 29.2% | 16.7% | 54.2% | — |
| **`V2_MechA_plus_C`**（**主力版, 0 OV2/NS3**） | **`~42s/人`** | **0.860** | **2.65** | **4.43%** | **+3.69 dB** | **12.5%** | **8.3%** | **4.2%** | **8.3%** | **41.7%** | **`57.0 ms` (`11.8×`)** |
| **`V2_Universal_D2`**（**0 秒即插即用**） | **`0.0s`** | **0.868** | **2.58** | **5.00%** | **+4.12 dB** | 45.8% | 50.0% | 54.2% | 33.3% | 62.5% | **`49.3 ms` (`13.5×`)** |

### 一键复现命令行
```bash
# 原论文全量复现（Exp 0–2）
python experiments/exp0_baseline.py
python experiments/exp1_validate.py
python experiments/exp2_train_all_vctk.py
python experiments/exp2_eval_table1_ablation_waveguard.py
python experiments/exp2_table2_cross_model.py

# VSMask v2 五阶段机理演进（Step 1–5）
python experiments/exp_v2_step1_diagnostic.py
python experiments/exp_v2_step2_3_4_core.py --mode step3_abl --tag bal
python experiments/exp_v2_step4_mech_c_sub8.py
python experiments/exp_v2_step5_mech_d.py

# 重新生成全部 6 张 300 DPI 高清论文图
python experiments/exp4_generate_all_figures.py
```

---

## 六、完整实验日志与调研文档索引

- [experiment_logs/00_exp0_target_models_and_baseline.md](experiment_logs/00_exp0_target_models_and_baseline.md) — 四大目标模型对齐核查与无保护基线
- [experiment_logs/01_exp1_vsmask_core_reproduction.md](experiment_logs/01_exp1_vsmask_core_reproduction.md) — VSMask 从零实现与 4 项工程排坑
- [experiment_logs/02_exp2_main_ablation_transfer_waveguard.md](experiment_logs/02_exp2_main_ablation_transfer_waveguard.md) — 20 人 Table 1 / 消融 / 3×3 Table 2 / WaveGuard 全量复现
- [experiment_logs/03_exp3_bonus_robust_vsmask.md](experiment_logs/03_exp3_bonus_robust_vsmask.md) — 真实场景清晰度悬崖、频带剥离剖析与早期 `Robust-VSMask v1`（**保留归档作白盒参照，不作为最终主拓展**）
- [experiment_logs/04_exp_v2_five_stage_evolution.md](experiment_logs/04_exp_v2_five_stage_evolution.md) — **【正式主拓展】VSMask v2 五阶段归因诊断、正交消融、机制 A/C/D 完整实测与排坑总录**
- [paper_survey_and_roadmap/README.md](paper_survey_and_roadmap/README.md) — 2018–2026 顶会技术谱系全景调研与 V2 设计规划
- [outputs/figures/README.md](outputs/figures/README.md) — 6 张高清论文级图表目录
