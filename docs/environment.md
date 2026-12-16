# 本机开发与复现环境说明（VSMask）

本文档记录 `02_VSMask` 独立工作区的本地硬件配置、独立 `vsmask` 虚拟环境详情、关键依赖版本、完整从零复现命令及 Windows 避坑记录，方便后续实验复现、GitHub `README.md` 撰写及华为云部署对齐。

---

## 1. 本地硬件与系统配置

| 项目 | 配置详情 |
| :--- | :--- |
| **操作系统** | Windows（x86_64） |
| **CPU** | 13th Gen Intel(R) Core(TM) i9-13900H（14 核 20 线程） |
| **系统内存** | 31.7 GB |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存） |
| **NVIDIA 驱动** | 576.28（驱动支持最高 CUDA 12.9） |
| **磁盘空间** | C 盘可用 ~195 GB |

---

## 2. 环境管理工具与路径

- **环境管理器**：Miniforge3（`mamba 2.9.0` + `conda`）
- **项目专用独立环境**：`vsmask`（与 `01_DP-VOXLET` 的 `dp-voxlet` 环境完全隔离）
  - 环境路径：`C:\Users\administer\miniforge3\envs\vsmask`
  - Python 解释器：`C:\Users\administer\miniforge3\envs\vsmask\python.exe`
  - FFmpeg 路径：`C:\Users\administer\miniforge3\envs\vsmask\Library\bin\ffmpeg.exe`
- **版本控制工具**：Git + GitHub CLI (`gh`)

> **Windows PowerShell 使用提示**：
> - 可通过开始菜单打开 **Miniforge Prompt** 并执行 `mamba activate vsmask`（或 `conda activate vsmask`）。
> - 在未激活环境的普通 PowerShell 脚本中调用时，可直接指定解释器 `C:\Users\administer\miniforge3\envs\vsmask\python.exe`，并将 `C:\Users\administer\miniforge3\envs\vsmask\Library\bin` 加入 `PATH` 以便 `pydub` / `ffmpeg` 正常调用。

---

## 3. `vsmask` 核心软件与依赖版本（实测通过）

| 组件 / 包名 | 版本 | 用途说明 |
| :--- | :--- | :--- |
| **Python** | `3.10.22` | 基础运行时 |
| **FFmpeg** | `9.1.0` | 通过 `conda-forge` 安装于环境内，支持 Opus/AAC 压缩测试与音频读写 |
| **torch** | `2.5.1+cu124` | CUDA 12.4 GPU 训练与推理核心 |
| **torchaudio** | `2.5.1+cu124` | 可微 STFT/Mel、重采样及内置 `SQUIM_OBJECTIVE` 语音质量评测 |
| **numpy** | `1.26.4` | 固定 `<2`，避免与音频及传统克隆模型代码冲突 |
| **setuptools** | `75.8.2` | 固定 `<81`，保留 `pkg_resources` 兼容性 |
| **scipy** | `1.15.3` | 信号处理、滤波、WaveGuard 变换 |
| **librosa** | `0.11.0` | 频谱提取、Griffin-Lim、LPC 等音频特征工具 |
| **soundfile** | `0.14.0` | WAV/FLAC 读写 |
| **pydub** | `0.25.1` | 多格式野生音频与编解码转换 |
| **pyworld** | `0.3.5` | 通过 `conda-forge` 预编译安装 |
| **einops** | `0.8.2` | 张量维度重排 |
| **PyYAML** | `6.0.4` | 模型配置文件解析（AdaIN-VC / SpeechBrain） |
| **matplotlib** | `3.10.9` | 频谱对比图（Fig. 5）、等响加权分析图及柱状图绘制 |
| **speechbrain** | `1.1.2` | 论文 Section 5.2 指定 ASV 评测引擎（ECAPA-TDNN） |
| **pystoi** | `0.4.1` | 论文 Table 1 指定语音清晰度指标（STOI） |
| **noisereduce** | `3.0.3` | 论文 Table 3 自适应攻击简单去噪基线 |
| **demucs** | `4.1.0` | 阶段 4 加分项：现代神经去噪/人声分离净化攻击 |
| **MyShell-OpenVoice** | `0.0.0` (git `74a1d14`) | 阶段 4 加分项：现代零样本语音克隆迁移评测（`--no-deps` 安装） |
| **faster-whisper** | `1.2.1` | OpenVoice 切分与语音识别评测 |
| **wavmark** | `0.0.3` | OpenVoice 依赖 |
| **huggingface-hub** | `2.6.0` | SV2TTS 等预训练权重拉取 |
| **fastapi / uvicorn** | `0.162.5` / `0.54.0` | 阶段 5 Web 前端 API 后端服务 |

---

## 4. 本地复用资源路径

- **LibriSpeech `test-clean` (16 kHz)**：`../01_DP-VOXLET/data/librispeech/LibriSpeech/test-clean`（40 位说话人：20 男 / 20 女，其中 ≥3.0s 语音 2,229 条，每人 32–86 条）
- **SpeechBrain ECAPA-TDNN 权重**：`../01_DP-VOXLET/data/pretrained_asv/ecapa_voxceleb`
- **OpenVoice V2 权重缓存**：`~/.cache/huggingface/hub/models--myshell-ai--OpenVoiceV2`

---

## 5. 从零复现本环境的安装命令

```bash
# 1. 使用 mamba 创建独立环境（避免 conda --clone 在 Windows 上遇到 x264 epoch 转义 bug）
mamba create -y -n vsmask python=3.10 ffmpeg pip pyworld einops
mamba activate vsmask

# 2. 安装音频、ASV、评测、Web 与 OpenVoice 运行依赖（锁定 numpy 与 setuptools）
pip install "numpy==1.26.4" "setuptools==75.8.2" scipy librosa soundfile pydub pyyaml \
    matplotlib tqdm requests huggingface_hub onnxruntime \
    speechbrain pystoi noisereduce \
    fastapi uvicorn python-multipart \
    faster-whisper whisper-timestamped wavmark eng_to_ipa inflect unidecode \
    pypinyin cn2an jieba langid

# 3. 安装 Demucs（音频神经净化）与 OpenVoice（--no-deps 避免破坏版本锁定）
pip install "numpy==1.26.4" "setuptools==75.8.2" dora-search julius lameenc openunmix
pip install --no-deps demucs
pip install --no-deps "git+https://github.com/myshell-ai/OpenVoice.git"

# 4. 最后安装/锁定 CUDA 12.4 版 PyTorch 2.5.1（防止上述包将其覆写为最新 CPU 版）
pip install --force-reinstall --no-deps torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install "sympy==1.13.1"
```

---

## 6. 实测验证结果

执行全链路检查（FFmpeg + PyTorch CUDA + 全部包导入 + 本地 ECAPA-TDNN GPU 推理 + `pystoi` + `torchaudio.pipelines.SQUIM_OBJECTIVE`）：

```text
ffmpeg version 9.1 Copyright (c) 2000-2026 the FFmpeg developers
Python: 3.10.22
torch: 2.5.1+cu124 | torchaudio: 2.5.1+cu124
CUDA: True | Device: NVIDIA GeForce RTX 4060 Laptop GPU
numpy: 1.26.4 | setuptools: 75.8.2
ECAPA-TDNN GPU inference OK: (1, 1, 192) device: cuda:0
pystoi OK: -0.0238
torchaudio SQUIM_OBJECTIVE OK: SquimObjectiveBundle(_path='squim_objective_dns2020.pth', _sample_rate=16000)
=== ALL VSMASK ENVIRONMENT VERIFICATIONS PASSED ===
```

---

## 7. 关键避坑记录

1. **避免对含 `x264` 的 conda 环境直接执行 `conda create --clone`**：`conda-forge` 的 `x264-1!164.3095` 在 Windows 缓存中会将 `!` 转义为 `%21`，导致 `conda --clone` 收尾时抛出 `LookupError`；改用 `mamba create -n vsmask ...` 新建并复用本地 pip 缓存更快更稳。
2. **避免在 Windows 上安装 `pesq` 与 `torch-pesq`**：`pesq==0.0.4` 无 Windows 预编译 wheel（缺 MSVC 会编译失败）；`torch-pesq` 会拉取不兼容新 PyTorch 的 `torchtyping` 并可能顺带覆写 `torch` 为 CPU 版。统一使用论文原指标 **`pystoi`** + `torchaudio` 内置 **`SQUIM_OBJECTIVE`**（免编译给出客观 PESQ/STOI/SI-SDR 估计）。
3. **PyTorch CUDA 放在最后锁定或显式约束**：防止 `speechbrain` / 其他子包从默认 PyPI 拉取 CPU 版最新 `torch` 覆盖 `2.5.1+cu124`。
4. **固定 `PyTorch 2.5.1`、`numpy==1.26.4`、`setuptools==75.8.2`**：兼顾旧版克隆权重（AdaIN-VC / AutoVC / SV2TTS / OpenVoice）的反序列化兼容与 `pyworld` 正常导入。
