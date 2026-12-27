# VSMask & VSMask v2：实时流式抗语音克隆系统（真非开源论文从零复现与跨代机理改进）

> **《语音识别与合成》课程大作业**（**真非开源论文单题路线 · 表内编号 `R044 / A037`**；经助教确认合讲的姐妹**开源论文项目**见 👉 **[DP-VOXLET-Sou-Soo](https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo)**）  
> **原论文**：*VSMask: Defending Against Voice Synthesis Attack via Real-Time Predictive Perturbation*（ACM WiSec 2023, `arXiv:2305.05736`，**完全无官方开源代码与权重**）  
> **华为云 HTTPS 在线系统（24h 常驻，支持浏览器现场录音、Opus 压缩模拟与 OpenVoice V2 实时攻防判定）**：  
> - **VSMask v2 独立站**：https://119.3.239.200/vsmask/ （Swagger API：https://119.3.239.200/vs/docs ）  
> - **双论文统一导航门户**：https://119.3.239.200/  
> **自研与评测模型权重云端发布页（GitHub Releases `v1.0-weights`）**：https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/tag/v1.0-weights

本项目严格对照原论文数学公式与附录网络结构表（并勘误还原第 2 层 `(1, 2)` 步长印刷分组错误），**100% 从零实现了 8.39M 参数因果滑动窗口预测网络与 1.65s 句首通用扰动头**，在 VCTK 20 位说话人（160 组配对）上精准复现原论文全部实验；随后面向 2024 现代黑盒克隆器（`OpenVoice V2`、`NaturalSpeech 3 FACodec`）、即时通信 `Opus` 有损压缩及真实长停顿通话场景，提出了 **三项跨代改进（机制 A / C / D 及分性别路由 `FiLM v2` 频段机理分析）**，并完成了 **Web 实时攻防平台与华为云纯 CPU HTTPS 常驻部署**。

---

## 一、模型权重上传与云端下载声明（助教运行必读）

严格遵循课程大作业 PPT（Slide 4）*“提交至 GitHub 并确保可以运行，对应权重上传至云盘并在 README 里面声明链接”* 的要求：因单个预测网络权重约 `32–38 MB`、全套多说话人与评测骨干权重合计逾 `1.5 GB`（超出 Git 仓库常规单文件追踪限制），**本项目全部自研训练权重与目标模型评测权重均已完整打包上传至本仓库 GitHub Releases 云端存储（`v1.0-weights`），并提供一行命令自动下载、解压与校验脚本**：

### 1. 一键自动下载与部署命令（强烈推荐）
在克隆仓库并激活环境后，仅需在项目根目录执行一行命令，脚本即会自动下载并解压至 `code/checkpoints/` 与 `code/target_models/weights/`（内置国内 GitHub Release 加速镜像自动回退与完整性校验）：
```bash
# 默认一键拉取运行 Web 前端、野生音频 CLI、冒烟测试及 VSMask v2 评测所需的全部核心权重：
python deploy/download_weights.py --china-mirror

# 如需同时拉取早期 2018-2019 AutoVC / SV2TTS 跨模型迁移复现权重，请加 --all：
python deploy/download_weights.py --all --china-mirror
```

### 2. 云端权重归档包直链清单
云端发布主页：https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/tag/v1.0-weights （手动下载后直接在仓库根目录 `tar -xzf <文件名>` 解压即可）

| 云端权重归档包 | 解压路径 | 包含权重与用途说明 | 云端直接下载链接 |
| :--- | :--- | :--- | :--- |
| **`vsmask_v2_self_trained_core.tar.gz`** *(必装)* | `code/checkpoints/` | **自研核心权重**：0 秒免注册通用模型 `universal_film_vsmask.pt`、分性别路由探索模型 `universal_film_v2.pt`、8 说话人主力模型 `V2_MechA_plus_C/*.pt` | [点击下载 (GitHub Release)](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_v2_self_trained_core.tar.gz) |
| **`vsmask_baselines_and_ablations.tar.gz`** *(必装)* | `code/checkpoints/` | **基线与消融自训权重**：2023 原版 VSMask 8 人权重 `orig_eps010/*.pt`、白盒参照 `Robust v1` 权重 `full/*.pt`、仅机制 A 消融权重 `V2_MechA/*.pt` | [点击下载 (GitHub Release)](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_baselines_and_ablations.tar.gz) |
| **`vsmask_web_and_eval_backbones.tar.gz`** *(必装)* | `code/target_models/weights/` | **Web 实时攻防与评测骨干**：`SpeechBrain ECAPA-TDNN`、`OpenVoice V2`、`2019 AdaIN-VC` 监督编码器、`MetricGAN+` 神经增强净化模型 | [点击下载 (GitHub Release)](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_web_and_eval_backbones.tar.gz) |
| `vsmask_legacy_vc_backbones.tar.gz` *(可选)* | `code/target_models/weights/` | **早期跨模型复现权重**：`2019 AutoVC` + `2018 SV2TTS`（仅重跑原论文 Table 2 同期三模型迁移矩阵需要） | [点击下载 (GitHub Release)](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_legacy_vc_backbones.tar.gz) |

> 此外，Web 前端与测试脚本依赖的 **41 个中英文测试与案例对比音频**（`outputs/v2_listening_demo/`，7.9 MB）及 **全部实验汇总 JSON 数据**（`outputs/*/*.json`）均已直接纳入 Git 仓库追踪，下载权重后 100% 开箱即跑。

---

## 二、对照课程大作业 PPT 评分细则完成度矩阵（100 分 + 15 分加分项）

| 课程评分模块（源自官方 PPT Slide 2–5） | 分值 | 本项目对应实现与交付物定位 |
| :--- | :---: | :--- |
| **1. 无源码论文核心方法从零复现 + 野生音频输入输出** | **25 分** | 从零实现可微 STFT/Mel 原相位逆投影、ISO-226 三频段加权、1.65s 句首通用扰动头与 8.39M 因果预测网络（[`code/`](code/)）；提供任意野生音频一键保护 CLI [`code/run_protect.py`](code/run_protect.py) |
| **2. 实验结果验证** | **10 分** | VCTK 20 位说话人（160 组配对）复现克隆攻击成功率（ASR） **`1.25%`**（高度吻合原论文 `1.2%`），单窗 GPU 延迟 **`4.02 ms`**，完整复现句首头消融、同期 `3×3` 跨模型迁移矩阵与 WaveGuard 7 种净化抗性（[`experiments/exp2_*.py`](experiments/)） |
| **3. 案例可视化与结果分析** | **10 分** | 产出 6 幅仓库专题大图（[`outputs/figures/`](outputs/figures/)）+ 报告 7 幅矢量出版图（[`report/figures/`](report/figures/)）及多阶段跨 Opus 压缩并排试听库（[`outputs/v2_listening_demo/`](outputs/v2_listening_demo/)） |
| **4. 接入系统前端** | **10 分** | 零外部 CDN 的 FastAPI 实时攻防前端（[`frontend/`](frontend/)），支持野生音频上传、浏览器麦克风录音、4 引擎与 Opus 16k/12k 信道切换、时频残差可视化及一键发起 2024 `OpenVoice V2` 克隆攻击判定 |
| **5. 整套模型部署至华为云平台** | **10 分** | 已常驻部署于华为云无独显纯 CPU ECS（https://119.3.239.200/vsmask/ ），纯 CPU 流式单窗仅 **`49.3–57.0 ms`（`11.8–13.5×` 实时）**，配置 Nginx HTTPS 与 `systemd` 自动守护（[`deploy/`](deploy/)） |
| **6. 撰写规范 README 文档** | **5 分** | 本文档 + 5 篇详实实验日志 [`experiment_logs/`](experiment_logs/) + 顶会谱系调研报告 [`paper_survey_and_roadmap/`](paper_survey_and_roadmap/) |
| **7. 项目报告与 9 分钟汇报 PPT** | **30 分** | **25 页图文并茂项目研究报告** [`report/语音识别与合成大作业项目报告_双论文复现与深度拓展.pdf`](report/语音识别与合成大作业项目报告_双论文复现与深度拓展.pdf) + **27 页答辩 PPT 与 9 分钟讲稿** [`slides/`](slides/) |
| **加分项层级 1：发现真实场景下问题** | **+3 分** | ① 经微信级 `Opus 16k/12k` 有损压缩及面对 2024 现代黑盒克隆器时原版攻击成功率回升至 `54.2%–66.7%` 且静音段底噪明显（`SNR = -1.58 dB`）；② 单一随机目标导致个体 `p275` 攻击成功率达 `100%`；③ `1.6s` 长停顿后重新开口语段保护失效且需 `45s/人` 微调注册 |
| **加分项层级 2：控制变量定量实验证明** | **+4 分** | 设计**固定加性扰动方式下更换 2024 OpenVoice V2 白盒监督**的控制实验：证实未见 NS3 攻击成功率仍为 `58.33%` 且 WER 上升至 `15.38%`，同时测定 `>4 kHz` 高频扰动经 Opus 12k / MetricGAN+ 后余弦相似度降至 `0.21 / 0.15` |
| **加分项层级 3：挖掘失效背后的物理/数学机理** | **+3 分** | ① 分析梅尔谱加性扰动集中于易被有损压缩滤除的高频段与静音段；② 分析单一随机目标说话人造成的跨个体防御波动；③ 通过 Stage 6 `FiLM v2` 四频段静态增益分析解释共享解码器在男女相反低频滤波方向下的梯度干扰 |
| **加分项层级 4：提出并验证改进方案明显改善** | **+5 分** | 全程仅用 2019 AdaIN-VC 监督（**现代克隆器与压缩信道 100% 黑盒隔离**）：**机制 A**（保持原相位的频谱包络乘性滤波 + 静音门控）+ **机制 C**（异性别说话人高斯分布闭式 Bhattacharyya 距离）使 `p275` 攻击成功率由 `100% → 0%`、`OV2 + Opus 16k` 平均攻击成功率降至 **`8.3%`**（PESQ 升至 `2.65`）；**机制 D**（静态/动态滤波分量分解 + 在线因果 FiLM）将长停顿后语段攻击成功率降至 **`12.5%`** 并实现 **`0.0 s` 免注册跨语种保护** |

---

## 三、核心实验结果速览（8 位测试说话人 · 现代克隆器与压缩信道 100% 黑盒未见）

| 防御方案 | 注册耗时 | `PESQ` ↑ | `SNR` ↑ | `WER` ↓ | `OV2` 无损 ↓ | `OV2 + Opus 16k` ↓ | `OV2 + Opus 12k` ↓ | `OV2 + MetricGAN+` ↓ | `NS3 + Opus 16k` ↓ | 个体相似度标准差 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 未保护原始语音 | `0 s` | 3.87 | +71.0 dB | 0.00% | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 0.052 |
| VSMask 原版（2023 加性） | `45 s/人` | 2.04 | -1.58 dB | 6.45% | 37.5% | 54.2% | 58.3% | 37.5% | 66.7% | 0.089 |
| *参照：白盒 OV2 加性版\** | *`98 s/人`* | *2.23* | *-0.42 dB* | *—* | *8.3%\** | *29.2%\** | *—* | *—* | *—* | *—* |
| 仅机制 A（乘性声道滤波 + 门控） | `42 s/人` | 2.61 | +3.42 dB | **3.64%** | 29.2% | 25.0% | 20.8% | 16.7% | 54.2% | 0.100 |
| **机制 A + C（本文主力改进版）** | **`42 s/人`** | **2.65** | +3.69 dB | 4.43% | **12.5%** | **8.3%** | **4.2%** | **8.3%** | **41.7%** | **0.057** |
| **机制 D 在线因果 FiLM（免注册）** | **`0.0 s`** | 2.58 | **+4.12 dB** | 5.00% | 45.8% | 50.0% | 54.2% | 33.3% | 62.5% | 0.114 |

| 时频语谱幅度残差对比（原版静音底噪 vs 机制 A 谐波共振峰调制） | 拓展二：机制 C 消除个体防御波动（`p275` 由 100% 降至 0%） | 拓展三：`1.6s` 长停顿后语段防护与 GPU/CPU 流式延迟 |
| :---: | :---: | :---: |
| ![语谱残差对比](report/figures/fig09_vsmask_ext1_spec.png) | ![机制C个体方差抑制](report/figures/fig10_vsmask_ext2_mechc.png) | ![机制D长停顿与延迟](report/figures/fig11_vsmask_ext3_mechd.png) |

---

## 四、快速开始（助教三步本地验收指南）

### 第一步：创建环境并安装依赖（Python 3.10 + FFmpeg）

```bash
git clone https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo.git
cd VSMask-v2-Sou-Soo

conda create -n vsmask python=3.10 ffmpeg -c conda-forge -y
conda activate vsmask

# GPU 环境（CUDA 12.4，推荐）
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 若为无显卡纯 CPU 环境，请改为：
# pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r deploy/requirements_cloud_cpu.txt
pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
```

### 第二步：一键下载并校验模型权重

```bash
python deploy/download_weights.py --china-mirror
```

### 第三步：运行野生音频保护 CLI、Web 前端或全自动冒烟测试

#### 方式 A：对任意野生测试音频一键施加实时防克隆保护（输入 $\to$ 输出完整流程）
```bash
# 1. 默认 0 秒免注册通用引擎（适用于任意陌生中英文说话人野生音频）
python code/run_protect.py \
  --input outputs/v2_listening_demo/audio/zh_victim_1.wav \
  --output outputs/demo_zh_protected.wav \
  --engine v2_universal

# 2. 机制 A+C 主力引擎 + 模拟微信 Opus 16 kbps 有损压缩传输
python code/run_protect.py \
  --input outputs/v2_listening_demo/audio/p275_prot_raw.wav \
  --output outputs/demo_p275_ac_opus16k.wav \
  --engine v2_mech_ac --speaker p275 --opus 16k
```

#### 方式 B：启动交互式 Web 实时攻防演示平台
```bash
# 自动检测 GPU / CPU（也可加 --device cpu 模拟华为云纯 CPU 服务器）
python frontend/app.py --host 0.0.0.0 --port 8000
```
浏览器访问 **`http://127.0.0.1:8000/`**（Swagger API 文档：`http://127.0.0.1:8000/docs`）。也可直接运行端到端全自动验收测试（一次测通全部 4 套引擎、野生音频上传、Opus 16k 压缩、`OpenVoice V2` 克隆攻击裁决与纯 CPU 模式）：
```bash
python frontend/test_smoke.py
```

#### 方式 C：复现原论文与 VSMask v2 全阶段实验脚本
```bash
# 原论文无源码全量复现（Exp 0–2）
python experiments/exp0_baseline.py
python experiments/exp1_validate.py
python experiments/exp2_train_all_vctk.py
python experiments/exp2_eval_table1_ablation_waveguard.py
python experiments/exp2_table2_cross_model.py

# VSMask v2 归因诊断、正交消融与机制 A / C / D / FiLM v2 机理实验（Step 1–6）
python experiments/exp_v2_step1_diagnostic.py
python experiments/exp_v2_step2_3_4_core.py --mode step3_abl --tag bal
python experiments/exp_v2_step4_mech_c_sub8.py
python experiments/exp_v2_step5_mech_d.py
python experiments/exp_v2_step6_film_v2.py
```

---

## 五、项目目录结构

```text
02_VSMask/
├── README.md                          # 项目总览、云端权重直链声明、评分细则映射与快速运行指南
├── code/
│   ├── constraints.py                 # 可微 STFT/Mel、保留原相位逆投影与 ISO-226 三频段约束
│   ├── predictive_net.py              # 原论文 Table 4 勘误还原的 8.39M 因果滑动窗口预测网络
│   ├── train_header.py / train_predictive.py / protect_audio.py  # 原版 VSMask 训练与流式推理
│   ├── vsmask_v2_core.py              # VSMask v2 核心：机制 A（同相位乘性声道滤波+门控）与机制 C（Bhattacharyya 散度）
│   ├── vsmask_v2_mech_d.py            # VSMask v2 机制 D：稳态/动态解耦与 0 秒在线因果 FiLM
│   ├── vsmask_v2_film_v2.py           # Stage 6 深度探索：GroupNorm + 自动性别软路由双专家 FiLM v2
│   ├── run_protect.py                 # 任意野生音频一键实时防克隆命令行工具
│   ├── target_models/                 # AdaIN-VC / AutoVC / SV2TTS / OpenVoice V2 / ECAPA-TDNN 统一封装
│   └── checkpoints/                   # 自研训练权重目录（运行 python deploy/download_weights.py 一键部署）
├── experiments/                       # Exp 0–2 原论文复现与 V2 Step 1–6 诊断/消融/评测全套脚本
├── outputs/
│   ├── figures/                       # 6 幅 300-DPI 仓库专题可视化大图
│   ├── v2_listening_demo/             # 仓库自带的中英文测试样音与多阶段跨压缩对比试听库
│   └── exp*/                          # 仓库自带的各阶段结构化实验结果 JSON
├── frontend/                          # FastAPI 实时攻防前端与 GPU/CPU 全自动冒烟测试 test_smoke.py
├── deploy/                            # 一键权重拉取 download_weights.py 与华为云纯 CPU 离线部署套件
├── experiment_logs/                   # 00~04 全过程实验记录与排坑日志
├── paper_survey_and_roadmap/          # 2018–2026 顶会语音防克隆技术路线调研与设计规划
├── report/                            # 正式定稿 25 页图文并茂项目研究报告（PDF + LaTeX + Markdown + figures/）
└── slides/                            # 正式定稿 27 页验收答辩 PPT（PDF + PPTX + 9 分钟口播讲稿与问答库）
```
