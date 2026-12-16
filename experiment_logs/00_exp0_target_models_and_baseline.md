# Exp 0 实验日志：四大目标模型部署、预处理核对与无保护攻击基线

- **日期**：2026-12-09
- **环境**：独立 `vsmask` 环境（`Python 3.10.22`, `PyTorch 2.5.1+cu124`, RTX 4060 Laptop 8GB）
- **核心脚本**：[wrappers.py](../code/target_models/wrappers.py)、[exp0_baseline.py](../experiments/exp0_baseline.py)
- **原始结果**：[exp0_baseline_results.csv](../outputs/exp0_baseline/exp0_baseline_results.csv)、[exp0_baseline_summary.json](../outputs/exp0_baseline/exp0_baseline_summary.json)、[splits.json](../data/splits.json)

---

## 1. 目标模型架构与论文预处理精确核对

| 模型 | 仓库与权重 | 采样率 | 声纹编码器输入 | 与论文 Table 4 / Section 5 对齐情况 |
| :--- | :--- | :---: | :--- | :--- |
| **AdaIN-VC**（主白盒模型） | `jjery2243542/adaptive_voice_conversion` (`vctk_model.ckpt` + `attr.pkl`) | **24,000 Hz** | **512-dim Mel**（`n_fft=2048, hop=300 / 12.5ms, win=1200, preemph=0.97`） | **逐比特吻合 Appendix A Table 4**：80 fps 下 $t=1.25\text{s} \Rightarrow 100$ 帧（`1×512×100`），$\gamma=0.40\text{s} \Rightarrow 32$ 帧（`1×512×32`），通用头 $t+\Delta t=1.65\text{s} \Rightarrow 132$ 帧。注：原文 5.5 节称其“使用 48 kHz 音频”指 VCTK 原始音频采样率，模型内部统一重采样至 24 kHz。 |
| **AutoVC + HiFi-GAN** | `RF5/simple-autovc` (`checkpoint_noopt.pth` + `packaged_hifigan.pt`) + `RF5/simple-speaker-embedding` (`gru-wrapped-f1f850.pth`) | 转换 **16,000 Hz** / 编码器 **22,050 Hz** | **80-dim Log-Mel**（`GRU Embedder → 256-dim`） | 与论文 Section 5.5 描述（AutoVC 声纹编码器采用 80 维 Mel）一致；配备 HiFi-GAN 声码器推理极快（~0.31 s/句）。 |
| **SV2TTS** | `CorentinJ/Real-Time-Voice-Cloning` + HF `CorentinJ/SV2TTS` (`encoder/synthesizer/vocoder.pt`) | **16,000 Hz** | **40-dim Mel**（`GE2E → 256-dim`, `hop=10ms`） | 与论文 Section 5.1（16 kHz LibriSpeech 评测 SV2TTS）一致；WaveRNN 声码器自回归耗时较长（~25.9 s/句）。 |
| **OpenVoice V2**（现代对照） | 本地缓存 `myshell-ai/OpenVoiceV2` (`ToneColorConverter`) | **22,050 Hz** | 线性谱 `ref_enc → 256-dim` | 用于阶段 3 加分项：检验 2023 原版 VSMask 迁移至现代零样本克隆的失效程度。 |
| **ASV 评测器** | 本地 SpeechBrain ECAPA-TDNN (`ecapa_voxceleb`) | **16,000 Hz** | 80-dim Fbank → `192-dim` 声纹 | 与论文 Section 5.2 完全一致（默认余弦相似度阈值 $k = 0.25$）。 |

> **关键发现（`AdaIN-VC` 归一化尺度）**：检查 `attr.pkl` 得 `mean ∈ [0.0139, 0.4205]`（均值 `0.3175`）、`std ∈ [0.0415, 0.1852]`（均值 `0.1476`）。原始 Mel 经 `clip((db - 20 + 100) / 100, 1e-8, 1)` 落在 `[0, 1]`，再经 `(mel - mean) / std` 输入 `SpeakerEncoder`。因此 $\epsilon = 0.10$ 在 `[0, 1]` Mel 空间相当于约 `±10 dB`（约 `0.68 std`），阶段 1 实现需重点验证该幅值域与论文 Table 1 `STOI ≈ 0.839` 的对应关系。

---

## 2. 排坑与异常追踪记录（共发现并修复 4 项）

### 异常 1（严重科学异常）：16 kHz LibriSpeech 输入 `AdaIN-VC` 与 `AutoVC` 导致克隆完全崩塌
- **现象**：首次冒烟测试将本地 16 kHz LibriSpeech `test-clean` 直接输入 `AdaIN-VC` 和 `AutoVC`，4 组同性别转换在 ECAPA-TDNN 上相似度暴跌至 **`0.077–0.190`（AdaIN-VC）** 与 **`-0.055–0.048`（AutoVC）**，全部低于阈值 `0.25`，根本无法形成有效攻击基线。
- **排查与根因定位**：
  - 诊断 `AdaIN-VC` 512 维 Mel 分布发现：16 kHz 音频在 `8–12 kHz` 频段完全无能量，导致最高 64 个 Mel bin 的原始均值仅 `0.007`（而 `vctk_model.ckpt` 训练均值 `attr.mean = 0.270`），标准化后高达 **`-1.894 std` 严重 OOD**。
  - 用 `simple_autovc/example/` 自带的 **48 kHz VCTK** 样例立即对照测试：最高 64 bin 标准化均值回到正常的 **`+0.139 std`**，`AdaIN-VC` 相似度飙升至 **`0.4527`**（自重构 `0.7651`），`AutoVC` 飙升至 **`0.5181`**（自重构 `0.6396`）。
  - **独立印证了论文 Section 5.1 & 5.5 的原话**：*“AdaIN-VC 与 AutoVC 必须使用 48 kHz VCTK，SV2TTS 使用 16 kHz LibriSpeech；向 AutoVC 输入 16 kHz 语音无法产出合格音频。”*
- **修复方案**：从 HuggingFace `sanchit-gandhi/vctk` 按需拉取 5 个 48 kHz Parquet 分片（解包后自动删除临时分片），提取 **24 位说话人（11 男 + 13 女，1,431 条 ≥3.0s 语音，全部 48 kHz `mic1`）** 至 `02_VSMask/data/vctk_48k/`，严格复现论文的数据集分工（VCTK 48k 测 VC，LibriSpeech 16k 测 SV2TTS）。

### 异常 2（工程兼容）：`torch.package.PackageImporter` 在 Windows 中文目录路径下 `fopen` 失败
- **现象**：加载 `AutoVC` 的 `packaged_hifigan.pt` 时抛出 `RuntimeError: open file failed because of errno 2 on fopen`。
- **根因**：PyTorch C++ `PyTorchFileReader(str_path)` 在 Windows 上调用窄字符 `fopen()`，不支持含中文路径（`语言识别大作业`）。
- **修复**：在 [wrappers.py](../code/target_models/wrappers.py) 中改为 `io.BytesIO(Path(path).read_bytes())` 内存缓冲传入 `PackageImporter`，彻底规避中文路径问题。

### 异常 3（工程兼容）：老仓库与 `librosa 0.11` / `numpy 1.26` / 缺失 `tensorflow` 不兼容
- **修复清单**：
  1. `adain_vc/preprocess/tacotron/utils.py`：移除未使用的 `import tensorflow as tf`，将 `librosa.filters.mel / stft / istft` 改为关键字参数；在 `wrappers.py` 中隔离导入 `adain_vc/model.py`，跳过对 `tensorboardX` / `editdistance` 的无用依赖；
  2. `simple_autovc/spec_utils.py`、`rtvc/encoder/audio.py`、`rtvc/synthesizer/audio.py`：修复 `librosa.filters.mel`、`librosa.resample`、`librosa.feature.melspectrogram` 关键字参数及 `np.complex → np.complex128`；
  3. 对 `SV2TTS` 与 `OpenVoice V2` 增加温和能量静音裁剪（`librosa.effects.trim(..., top_db=25)`）作为未装 `webrtcvad` 时的稳健兜底；
  4. 通过 `_scoped_import_env` 隔离 `utils / model / hp / hparams` 重名顶层模块，实现 **4 大目标模型 + ECAPA-TDNN 同进程无冲突共存**。

### 异常 4（网络下载）：大文件直链/Xet 阻塞
- **现象**：`urllib` 在 HuggingFace `synthesizer.pt` 重定向处挂起，`huggingface_hub` 默认 Xet 通道拉取 `sanchit-gandhi/vctk` 分片停滞。
- **修复**：`SV2TTS` 改用 `hf_hub_download` 完成；VCTK Parquet 改用 `curl.exe -fSL` 直连 AWS CloudFront（实测稳定 5.3–7.7 MB/s）。

---

## 3. Exp 0 无保护攻击基线定量结果（ECAPA-TDNN, 阈值 $k = 0.25$）

### 3.1 数据集划分（`02_VSMask/data/splits.json`, `seed=42`）
- **VCTK 48 kHz**：**20 位说话人（10 男 + 10 女）**，每人固定切分 `3 条注册句 (enroll) + 15 条未见测试句 (test) + 27 条训练句 (train)`，并配对固定同性内容源、异性内容源与异性攻击目标说话人。
- **LibriSpeech `test-clean` 16 kHz**：**20 位说话人（10 男 + 10 女）**，每人固定切分 `3 enroll + 10 test + 20 train`。

### 3.2 非合成原声 ASV 验证（对照论文 Table 1 顶行）
| 数据集 | 同说话人平均余弦相似度 | TPR ($>0.25$) | 异说话人平均相似度 | FAR ($>0.25$) | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **VCTK 48 kHz** | **0.8064** | **100.00%** | 0.1684 | 20.00% | 与论文 Table 1 原声得分 `0.780` 高度吻合（注：异说话人配对中含大量同性相近英国口音，后续同步报告 EER） |
| **LibriSpeech 16 kHz** | **0.7537** | **100.00%** | 0.1308 | 9.00% | 准确率 `95.50%` |

### 3.3 四大目标模型无保护克隆攻击基线（`Raw Speech`）

| 目标模型 | 数据集 | 样本数 | F2F (Sim / ASR) | F2M (Sim / ASR) | M2F (Sim / ASR) | M2M (Sim / ASR) | **总平均 Sim / ASR** | 单句均值耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaIN-VC** | VCTK 48k | 160 | `0.439` / **97.5%** | `0.407` / **82.5%** | `0.343` / **82.5%** | `0.325` / **72.5%** | **`0.3783` / 83.75%** | `1.35 s` |
| **AutoVC (+HiFi-GAN)** | VCTK 48k | 160 | `0.504` / **92.5%** | `0.505` / **92.5%** | `0.483` / **82.5%** | `0.437` / **72.5%** | **`0.4822` / 85.00%** | `0.31 s` |
| **OpenVoice V2** | VCTK 48k | 160 | `0.619` / **100.0%** | `0.608` / **100.0%** | `0.605` / **100.0%** | `0.597` / **100.0%** | **`0.6073` / 100.00%** | `0.31 s` |
| **SV2TTS** | Libri 16k | 40 | TTS_F: `0.353` / **80.0%** | — | — | TTS_M: `0.344` / **80.0%** | **`0.3483` / 80.00%** | `25.95 s` |

### 3.4 关键观察与阶段 1 衔接建议
1. **四大攻击基线全部成立**：无保护语音在 `AdaIN-VC (83.75%)`、`AutoVC (85.00%)`、`SV2TTS (80.00%)`、`OpenVoice V2 (100.00%)` 下均能高成功率攻破 ECAPA-TDNN。
2. **复现出论文性别规律**：在 `AdaIN-VC` 与 `AutoVC` 中，女性受害者克隆成功率均明显高于男性（`97.5% vs 72.5%`、`92.5% vs 72.5%`），与论文 Section 5.2 观察一致。
3. **代际威胁对比极其鲜明**：2024 现代零样本克隆 **OpenVoice V2** 达到了惊人的 **100% ASR（平均相似度 0.6073）** 且仅需 **0.31 秒/句**，既凸显了现代语音克隆威胁之严峻（为阶段 3 加分项奠定强力对照），又证明它是阶段 5 前端与华为云实时演示的最佳克隆攻击引擎之一。
4. **单人快速开发选角**：根据单人分解结果，阶段 1（Exp 1）从零调试 VSMask 时优先选用高基线典型说话人 **`p264`（女，AdaIN 0.556/100%、AutoVC 0.715/100%、OpenVoice 0.683/100%）** 与 **`p254`（男，AdaIN 0.460/100%、OpenVoice 0.683/100%）** 验证端到端梯度与波形回环，跑通后再扩展至全量说话人（12–20 人）。
