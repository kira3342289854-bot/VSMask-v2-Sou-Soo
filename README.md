# VSMask 实时流式抗语音克隆无源码复现与改进

本仓库为《语音识别与合成》课程项目代码仓库之一（作者：王宇豪，学号：1120241065）。本项目共完成两篇语音隐私保护论文的复现、分析与改进，并部署了在线交互系统：

- **论文二（本仓库，未开源论文，选题编号 `A037`）**：*VSMask: Defending Against Voice Synthesis Attack via Real-Time Predictive Perturbation*（ACM WiSec 2023，`arXiv:2305.05736`，无官方开源代码与权重）
- **论文一（配套仓库，开源论文，选题编号 `N007`）**：*DP-VOXLET: Provable Speaker Anonymization for Disentangled Speech Representations*（Interspeech 2026 / `arXiv:2608.30969`），仓库地址：https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo
- **华为云在线系统**：
  - 统一导航入口：https://119.3.239.200/
  - VSMask 子系统：https://119.3.239.200/vsmask/ （接口文档：https://119.3.239.200/vs/docs ）

---

## 1. 主要工作内容

1. **无源码完整复现**：对照原论文第 4 节公式与附录 A Table 4 网络维度表（根据第 3 层输入尺寸 $128 \times 512 \times 25$ 勘误还原第 2 层卷积步长为 `(1, 2)`），从零实现了可微 STFT/Mel 原相位波形逆变换、ISO-226 三频段等响度加权、1.65 s 句首通用扰动头与 8.39M 参数因果滑动窗口预测网络。在 VCTK 20 位说话人（160 组同性别与跨性别攻击配对）上复现出 1.25% 的克隆攻击成功率（原论文为 1.2%）与 4.02 ms 的单窗 GPU 推理耗时，并完整复现了句首头消融、同期三款语音转换模型（AdaIN-VC、AutoVC、SV2TTS）跨模型迁移以及 WaveGuard 七种信号预处理实验。
2. **改进一（频谱包络乘性滤波与静音门控，机制 A）**：针对原方法在 Opus 有损音频编码（16 kbps / 12 kbps）与 2024 年零样本克隆模型（OpenVoice V2、NaturalSpeech 3）下攻击成功率回升至 54.2%–66.7% 且静音段存在背景底噪（信噪比 $-1.58\text{ dB}$）的问题，先通过替换训练替代编码器的控制变量实验证明失效主因在于梅尔谱加性扰动集中在易被压缩滤除的高频段与静音段。随后在仅使用 2019 年 AdaIN-VC 编码器监督的黑盒条件下，将加性叠加改为保持短时相位不变的平滑频谱包络乘性滤波与因果短时能量静音门控，提高了有损编码下的调制保留率与语音质量。
3. **改进二（异性别说话人高斯分布匹配，机制 C）**：针对原论文为每位用户随机抽取单个目标说话人导致个体间防御效果波动较大（8 位测试说话人中 `p275` 的攻击成功率仍为 100.0%）的问题，将训练目标改为最小化受保护语音批次嵌入与异性别说话人群体对角高斯分布之间的闭式 Bhattacharyya 距离，使 `p275` 攻击成功率降至 0.0%，8 人在 OpenVoice V2 + Opus 16 kbps 下的平均黑盒攻击成功率降至 8.3%，PESQ 提高至 2.65。
4. **改进三（长停顿语段保护、多说话人在线 FiLM 与性别频段分析，机制 D）**：针对通话中途长静音停顿后重新开口语段缺乏句首头保护以及新用户需预先微调注册（约 42–45 s/人）的问题，引入持续作用的静态频谱滤波分量与多说话人在线因果特征线性调制（FiLM），在纯 CPU 上实现 49.3–57.0 ms/窗（超过 11 倍实时）的免注册流式推理。同时通过扩展实验（`FiLM v2`）对比分析了共享反卷积解码器在男、女说话人相反低频滤波增益方向下的梯度冲突现象。
5. **Web 交互系统与华为云纯 CPU 部署**：构建了支持音频上传、浏览器 HTTPS 麦克风录音、FFmpeg Opus 压缩模拟与在线调用 OpenVoice V2 发起零样本克隆验证的 Web 系统，并常驻部署于华为云弹性云服务器。

---

## 2. 仓库目录结构

```text
VSMask-v2-Sou-Soo/
├── README.md
├── code/
│   ├── constraints.py               # 可微 STFT/Mel 变换、保留原相位逆变换与 ISO-226 分频段加权
│   ├── predictive_net.py            # 8.39M 参数因果滑动窗口预测网络（原论文附录 Table 4）
│   ├── train_header.py              # 1.65 s 句首通用扰动头离线 PGD 训练
│   ├── train_predictive.py          # 原版因果预测网络训练
│   ├── protect_audio.py             # 原版流式保护推理与对比基线方法
│   ├── vsmask_v2_core.py            # 机制 A（频谱包络乘性滤波+静音门控）与机制 C（Bhattacharyya 距离）
│   ├── vsmask_v2_mech_d.py          # 机制 D（静态/动态分量分解与多说话人在线因果 FiLM）
│   ├── vsmask_v2_film_v2.py         # 分性别双分支多说话人模型（FiLM v2）与频段增益分析
│   ├── robust_vsmask.py             # 白盒双编码器联合训练对照基线
│   ├── wavlm_ssl_guide.py           # 多特征复合损失消融所用的冻结 WavLM 特征提取器
│   ├── v2_eval_harness.py           # 黑盒克隆模型、Opus 有损信道与客观音质统一评测模块
│   ├── run_protect.py               # 单条音频实时防克隆命令行工具
│   ├── target_models/               # AdaIN-VC / AutoVC / SV2TTS / OpenVoice V2 / ECAPA-TDNN 封装
│   └── checkpoints/                 # 训练权重存放目录（通过 download_weights.py 下载解压）
├── experiments/
│   ├── exp0_baseline.py             # VCTK 数据集划分与未保护语音克隆基线评测
│   ├── exp1_validate.py             # 单说话人复现验证与超参数核对
│   ├── exp2_train_all_vctk.py       # VCTK 20 位说话人句首头与预测网络批量训练
│   ├── exp2_eval_table1_ablation_waveguard.py  # 原论文 Table 1 主实验、句首头消融与 Table 3 信号变换
│   ├── exp2_table2_cross_model.py   # 原论文 Table 2 同期三模型跨模型迁移实验
│   ├── exp3_1_stress_test.py        # 有损压缩与现代克隆模型下的性能退化测试
│   ├── exp3_1b_enhancer_and_eps_probe.py       # 幅度预算 ε 扫描与语音增强降噪测试
│   ├── exp3_3_robust_vsmask.py      # 白盒双编码器参照模型训练与评测
│   ├── exp3_4_mechanistic_and_latency_verify.py # 分频段扰动保留率与单窗推理耗时测试
│   ├── exp_v2_step1_diagnostic.py   # 改进一：固定加性扰动下替换替代编码器控制变量实验
│   ├── exp_v2_step2_3_4_core.py     # 改进一：扰动方式与损失函数 2×2 正交消融实验
│   ├── exp_v2_step4_mech_c_sub8.py  # 改进二：8 位说话人机制 A 与机制 A+C 黑盒综合评测
│   ├── exp_v2_step5_mech_d.py       # 改进三：长停顿后语段测试、免注册在线 FiLM 与耗时评测
│   ├── exp_v2_step6_film_v2.py      # 改进三：分性别双分支 FiLM v2 实验与四频段增益分析
│   └── exp4_generate_all_figures.py # 汇总实验 JSON 数据生成对比图表
├── outputs/
│   ├── figures/                     # 实验生成的汇总对比图（6 幅 PNG）
│   ├── v2_listening_demo/           # 内置中英文测试音频与跨信道克隆对比试听音频（41 条 WAV）
│   └── exp*/                        # 各实验阶段保存的定量评测结果 JSON
├── frontend/
│   ├── app.py                       # FastAPI 后端服务与在线 OpenVoice V2 克隆验证接口
│   ├── test_smoke.py                # GPU / 纯 CPU 全接口自动化测试脚本
│   └── static/                      # 前端交互页面与静态资源
└── deploy/
    ├── download_weights.py          # 自训权重与评测模型权重一键下载校验脚本
    ├── requirements_cloud_cpu.txt   # Python 依赖清单
    ├── prepare_cloud_bundle.py      # 云端离线部署归档打包脚本
    ├── setup_huawei_ecs.sh          # 华为云 ECS 一键安装与 systemd 服务注册脚本
    ├── nginx_speech_portal.conf     # Nginx HTTPS 反向代理配置
    ├── Dockerfile                   # 容器镜像构建文件
    └── docker-compose.yml           # Docker Compose 启动配置
```

---

## 3. 环境配置与模型权重说明

### 3.1 环境安装

建议使用 Python 3.10（Conda 或 Miniforge 环境）并安装系统级 `ffmpeg`（用于音频解码与 `libopus` 有损压缩信道模拟）：

```bash
git clone https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo.git
cd VSMask-v2-Sou-Soo

conda create -n vsmask python=3.10 ffmpeg -c conda-forge -y
conda activate vsmask

# GPU 环境（CUDA 12.4）
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 无独立显卡的纯 CPU 环境请改用：
# pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r deploy/requirements_cloud_cpu.txt
pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
```

### 3.2 模型权重声明与下载方式

由于单个因果预测网络权重约 32–38 MB、多说话人自训权重与目标评测模型权重合计约 1.5 GB，本项目全部自训模型权重与评测模型权重均已打包上传至本仓库 GitHub Releases（标签：`v1.0-weights`，地址：https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/tag/v1.0-weights ）。

1. **一键自动下载、解压与完整性校验**：

```bash
# 下载运行命令行、Web 前端、自动化测试与改进实验所需的全部核心权重：
python deploy/download_weights.py --china-mirror

# 如需同时下载原论文 Table 2 跨模型复现所用的 2018-2019 AutoVC / SV2TTS 权重：
python deploy/download_weights.py --all --china-mirror
```

2. **云端权重归档包清单**（手动下载后在仓库根目录执行 `tar -xzf <文件名>` 解压即可）：

| 权重归档包 | 解压目标路径 | 包含权重说明 | 下载地址 |
| :--- | :--- | :--- | :--- |
| `vsmask_v2_self_trained_core.tar.gz` | `code/checkpoints/` | 免注册通用模型 `universal_film_vsmask.pt`、分性别双分支模型 `universal_film_v2.pt`、8 位说话人 `V2_MechA_plus_C/*.pt` | [GitHub Release 直链](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_v2_self_trained_core.tar.gz) |
| `vsmask_baselines_and_ablations.tar.gz` | `code/checkpoints/` | 2023 原版 VSMask 权重 `orig_eps010/*.pt`、白盒参照权重 `full/*.pt`、仅机制 A 消融权重 `V2_MechA/*.pt` | [GitHub Release 直链](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_baselines_and_ablations.tar.gz) |
| `vsmask_web_and_eval_backbones.tar.gz` | `code/target_models/weights/` | `SpeechBrain ECAPA-TDNN`、`OpenVoice V2`、`2019 AdaIN-VC` 替代编码器、`MetricGAN+` 语音增强模型 | [GitHub Release 直链](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_web_and_eval_backbones.tar.gz) |
| `vsmask_legacy_vc_backbones.tar.gz`（可选） | `code/target_models/weights/` | `AutoVC` 与 `SV2TTS` 预训练权重（仅重跑原论文 Table 2 跨模型实验时使用） | [GitHub Release 直链](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights/vsmask_legacy_vc_backbones.tar.gz) |

> 命令行与 Web 前端内置使用的 41 条中英文测试音频（`outputs/v2_listening_demo/`）及各阶段实验评测 JSON 数据（`outputs/exp*/`）已直接包含在 Git 仓库中。

---

## 4. 使用与实验复现指南

### 4.1 命令行处理单条音频

`code/run_protect.py` 支持对任意输入语音（`.wav` / `.mp3` / `.flac` / `.m4a` / `.ogg`）执行流式保护并输出 WAV 文件：

```bash
# 1. 使用免注册在线 FiLM 通用模型处理任意说话人语音（支持中英文）
python code/run_protect.py \
  --input outputs/v2_listening_demo/audio/zh_victim_1.wav \
  --output outputs/demo_zh_protected.wav \
  --engine v2_universal

# 2. 使用机制 A+C 模型处理预训练说话人语音，并模拟 Opus 16 kbps 有损压缩传输
python code/run_protect.py \
  --input outputs/v2_listening_demo/audio/p275_prot_raw.wav \
  --output outputs/demo_p275_ac_opus16k.wav \
  --engine v2_mech_ac --speaker p275 --opus 16k
```

### 4.2 启动本地 Web 前端与自动化接口测试

```bash
# 自动选择 GPU 或 CPU（可加 --device cpu 测试纯 CPU 模式）
python frontend/app.py --host 0.0.0.0 --port 8000
# 若配合课程统一前端平台（algorithm_research_frontend）联调，请使用 8002 端口（已内置 POST /process 适配接口）：
# python frontend/app.py --host 127.0.0.1 --port 8002
```

启动后在浏览器访问 `http://127.0.0.1:8000/`（Swagger 接口文档地址为 `http://127.0.0.1:8000/docs`）。运行以下脚本可自动测试全部四种防护引擎、Opus 16k 信道模拟、OpenVoice V2 在线克隆测试与纯 CPU 推理：

```bash
python frontend/test_smoke.py
```

### 4.3 复现原论文与改进实验

全量训练与批量评测脚本默认读取 `data/VCTK-Corpus` 目录下的 VCTK 数据集（`data/splits.json` 由 `exp0_baseline.py` 生成）：

```bash
# 1. 原论文无源码复现实验（VCTK 20 位说话人、句首头消融、3×3 跨模型迁移与 WaveGuard 信号变换）
python experiments/exp0_baseline.py
python experiments/exp1_validate.py
python experiments/exp2_train_all_vctk.py
python experiments/exp2_eval_table1_ablation_waveguard.py
python experiments/exp2_table2_cross_model.py

# 2. 有损压缩与现代克隆模型退化测试及改进实验（机制 A / C / D / FiLM v2）
python experiments/exp3_1_stress_test.py
python experiments/exp3_1b_enhancer_and_eps_probe.py
python experiments/exp_v2_step1_diagnostic.py
python experiments/exp_v2_step2_3_4_core.py --mode step3_abl --tag bal
python experiments/exp_v2_step4_mech_c_sub8.py
python experiments/exp_v2_step5_mech_d.py
python experiments/exp_v2_step6_film_v2.py

# 3. 由实验 JSON 数据重新生成汇总图表（输出至 outputs/figures/）
python experiments/exp4_generate_all_figures.py
```

### 4.4 云服务器部署说明

纯 CPU 云服务器（Ubuntu 22.04，建议 4 vCPU / 8–16 GB 内存）可通过以下两种方式部署：

1. **离线归档包一键部署**：在本地执行 `python deploy/prepare_cloud_bundle.py` 生成包含推理代码与权重的归档包，上传至云服务器后执行 `bash deploy/setup_huawei_ecs.sh vsmask_v2_cloud_bundle.tar.gz`，脚本会自动完成环境配置、注册 `vsmask-demo.service` 守护进程并通过健康检查（配合 `deploy/nginx_speech_portal.conf` 提供 HTTPS 反向代理）。
2. **Docker Compose 部署**：在仓库根目录执行 `docker compose -f deploy/docker-compose.yml up -d --build`。

---

## 5. 主要实验结果

### 5.1 原论文无源码复现结果（VCTK 20 位说话人，160 组攻击配对）

| 防御方法 / 消融配置 | 克隆余弦相似度 ↓ | 复现 ASR ↓ | 原论文 ASR | 本人验证率 ↑ | STOI ↑ | PESQ ↑ | GPU 推理耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 未保护原始语音（Raw） | 0.378 | 83.12% | 84.4% | 100.0% | 1.000 | 3.92 | — |
| 随机均匀噪声（Random Noise） | 0.352 | 80.62% | 81.9% | 100.0% | 0.925 | 2.72 | < 1 ms/窗 |
| 周期重复固定扰动（Periodical） | 0.061 | 1.88% | 3.1% | 100.0% | 0.770 | 1.56 | 5.5 ms/句 |
| 离线迭代对抗样本（Attack-VC PGD） | 0.071 | 2.50% | 0.6% | 90.0% | 0.787 | 1.56 | 31,577 ms/句 |
| VSMask（本文无源码复现） | 0.065 | 1.25% | 1.2% | 100.0% | 0.786 | 1.53 | 4.02 ms/窗（30.6 ms/句） |
| 消融：去除 1.65 s 句首通用扰动头 | 0.324 | 77.50% | — | 100.0% | 0.861 | 2.09 | 前 1.65 s 原声暴露 |

### 5.2 改进方案在未见克隆模型与有损信道下的黑盒评测（8 位说话人，训练仅用 2019 AdaIN-VC）

| 防御方案 | 注册耗时 | PESQ ↑ | SNR ↑ | WER ↓ | OV2 无损 ↓ | OV2+Opus16k ↓ | OV2+Opus12k ↓ | OV2+MetricGAN+ ↓ | NS3+Opus16k ↓ | 个体相似度标准差 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 未保护原始语音 | 0 s | 3.87 | +71.0 dB | 0.00% | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 0.052 |
| VSMask 原版（2023 加性） | 45 s/人 | 2.04 | -1.58 dB | 6.45% | 37.5% | 54.2% | 58.3% | 37.5% | 66.7% | 0.089 |
| 参照：白盒 OV2 加性版* | 98 s/人 | 2.23 | -0.42 dB | — | 8.3%* | 29.2%* | — | — | — | — |
| 仅机制 A（乘性滤波 + 静音门控） | 42 s/人 | 2.61 | +3.42 dB | 3.64% | 29.2% | 25.0% | 20.8% | 16.7% | 54.2% | 0.100 |
| 机制 A + C（乘性滤波 + 异性别分布匹配） | 42 s/人 | 2.65 | +3.69 dB | 4.43% | 12.5% | 8.3% | 4.2% | 8.3% | 41.7% | 0.057 |
| 机制 D 多说话人在线 FiLM（免注册） | 0 s | 2.58 | +4.12 dB | 5.00% | 45.8% | 50.0% | 54.2% | 33.3% | 62.5% | 0.114 |

> 注：表中 `OV2 无损` 至 `NS3+Opus16k` 各列数值均为克隆攻击成功率 ASR（判定阈值 ECAPA-TDNN $k = 0.25$，越低表示抗克隆效果越好），`*` 号参照行将 OpenVoice V2 纳入白盒训练。在裁去句首头的 1.6 s 长静音停顿后语段测试中，`机制 A+C+静态分量` 与 `机制 D 在线 FiLM` 将 OpenVoice V2 攻击成功率从原版的 54.2% 分别降至 12.5% 与 29.2%。

| 时频调制残差与克隆相似度对比 | 机制 C 个体稳定性与主成分移位 | 机制 D 长停顿语段保护与单窗推理耗时 |
| :---: | :---: | :---: |
| ![语谱残差对比](outputs/figures/fig1_spectrogram_4panel.png) | ![机制C结果](outputs/figures/fig5_mech_c_variance_and_tsne.png) | ![机制D结果](outputs/figures/fig6_mech_d_pause_and_latency.png) |
