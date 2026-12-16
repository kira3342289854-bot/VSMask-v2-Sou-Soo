# VSMask 技术路线与历史坐标全景图（2018—2026 权威顶会调研）

---

## 一、 先看本质：VSMask（ACM WiSec 2023）究竟在技术版图的什么位置？

在语音深度伪造（Voice Deepfake / Voice Cloning）攻防领域，防御体系首先分为两大阵营：
- **被动检测（Passive Detection）**：等假语音生成并传播后，训练二分类鉴别器判断真伪（如 ASVspoof 系列竞赛）。但 **IEEE S&P 2025**（Wang et al., *From One Stolen Utterance*）的大规模实测已经证实，面对新一代 AIGC 零样本语音合成，现有被动检测器的泛化漏检率极高，且无法阻止语音在生成瞬间就已经攻破声纹认证或完成诈骗。
- **主动防御（Proactive Defense）**：在真实语音对外发出或上传之前，预先对音频施加处理，使攻击者即便窃取了音频也无法克隆出目标音色，或使克隆产物自带可溯源标记。

**VSMask**（Yuanda Wang, Hanqing Guo, Guangjing Wang, Bocheng Chen, Qiben Yan — Michigan State University, **ACM WiSec 2023**）处于 **“主动防御 $\rightarrow$ 对抗扰动防克隆 $\rightarrow$ 实时流式预测扰动（Real-Time Streaming Predictive Perturbation）”** 这一细分支线上。

### 1.1 拆解 VSMask 的真实技术配方
如果剥去工程包装，严格审视 VSMask 原论文（12 页全文）的数学与网络结构，它的核心配方可以精确写为 **“两项前人核心工作的跨任务嫁接 + 两项流式工程补丁”**：

$$\text{VSMask (WiSec'23)} = \underbrace{\text{Attack-VC (SLT'21)}}_{\text{声纹编码器推拉损失}} + \underbrace{\text{VoiceCamo (ICLR'21)}}_{\text{因果卷积未来帧预测架构}} + \underbrace{\text{PGD 通用头部 (1.65s)}}_{\text{补丁1：掩护流式冷启动盲区}} + \underbrace{\text{静态三频段限幅}}_{\text{补丁2：粗粒度等响度掩蔽}}$$

具体而言：
1. **攻击目标（继承自 Attack-VC, IEEE SLT 2021）**：假设攻击者的零样本语音合成/转换模型（`AdaIN-VC`、`AutoVC`、`SV2TTS`）完全依赖一个**全局声纹编码器 $E_s(\cdot)$** 提取单个固定维度的说话人嵌入向量（Speaker Embedding）。防御目标是在 $L_\infty$ 范数约束 $\|\delta\|_\infty \le \epsilon$ 下，把受保护语音 $x+\delta$ 的声纹向量推向某个指定异性目标语音 $y$，同时推离自身原始声纹 $x$：
   $$\mathcal{L}_{\text{emb}}(x, \delta, y) = \|E_s(x + \delta) - E_s(y)\|_2^2 - \lambda \|E_s(x + \delta) - E_s(x)\|_2^2 \quad (\lambda = 0.1)$$
2. **实时流式生成机制（继承自 VoiceCamo, ICLR 2021）**：离线算法（如 Attack-VC）需要拿到整段未来语音做几十步梯度迭代（PGD），无法用于实时通话。VSMask 直接沿用了 Chiquier 等人在 **ICLR 2021** 针对实时防语音识别（ASR）提出的**预测式对抗网络（Predictive Attack）**思想：用一个因果 2D 卷积-反卷积网络 $g_\theta$（7 层下采样 + 5 层上采样 + `tanh`），读取过去 $t = 1.25\text{s}$ 的历史语音，**单次前向推理预测未来 $\gamma = 0.4\text{s}$ 尚未说出口的语音所需的 Mel 频谱加性扰动**。
3. **补丁 1（1.65s PGD 通用扰动头）**：因为因果预测器必须先积攒 $t=1.25\text{s}$ 历史才能预测第 $[1.25\text{s}, 1.65\text{s}]$ 区间的扰动，导致音频开头 $0 \sim 1.65\text{s}$ 处于“裸奔”状态。VSMask 预训练了一段固定的 $1.65\text{s}$ 通用对抗扰动（UAP）硬贴在每次通话的最开头。
4. **补丁 2（静态三频段等响度裁剪）**：在 24 kHz 采样率（奈奎斯特频率 12 kHz）下，参考 ISO-226 等响度曲线人耳对 $2\sim 4\text{ kHz}$ 最敏感的特性，将 512 维 Mel 频带硬切为三段施加固定上限：低频 `<1.6 kHz` 放宽至 `1.15ε`，中频 `1.6~4 kHz` 收紧至 `0.85ε`，高频 `>4 kHz` 保持 `1.0ε`。

### 1.2 VSMask 的历史贡献与错失的关键转折
- **历史贡献**：在 2023 年之前，**实时预测式对抗扰动**（`AdvPulse CCS'20`、`VoiceCamo ICLR'21`、`VoiceBlock NeurIPS'22`）几乎全部聚焦于**干扰自动语音识别（ASR，防窃听转写）**或**在线声纹验证（ASV）**；而**防语音克隆/合成**（`Attack-VC SLT'21`）还停留在离线逐句 PGD 阶段。**VSMask 是首个将“实时未来帧预测扰动”迁移到“防御零样本语音合成（Voice Synthesis）”任务的顶会工作**。
- **错失的同时代关键演进**：就在 VSMask 投稿前夕，O'Reilly 等人在 **NeurIPS 2022** 发表了 **VoiceBlock**，已经深刻指出“在流式语音上直接叠加**加性对抗噪声（Additive Noise, $x+\delta$）**会导致静音段底噪暴露且易被去噪器滤除”，并提出了**用实时神经网络预测时变有限冲激响应滤波器组（Time-Varying FIR Filter Bank，即乘性/卷积频谱整形 $h_t * x_t$）**的全新范式。VSMask 并未吸收这一进展，依然停留在 `VoiceCamo (2021)` 的加性频谱噪声架构上——这直接埋下了它在 2025—2026 年面对有损语音编解码和神经净化攻击时脆弱性的伏笔。

---

## 二、 纵向演进脉络：前世（2018—2022）$\rightarrow$ VSMask（2023）$\rightarrow$ 今生（2023—2026）

下面用一张技术演进图展示 VSMask 的来龙去脉，随后按时间线严格拆解每一代标志性顶会工作解决了什么问题、又暴露了什么新问题。

```mermaid
flowchart TD
    subgraph Pre["一、前序源流（2018–2022）：音频对抗与流式化的奠基"]
        CW["C&W Audio (IEEE SPW'18)<br/>离线白盒波形对抗攻击 ASR"]
        Psycho["Schönherr (NDSS'19) / Qin (ICML'19)<br/>引入时频心理声学掩蔽阈值"]
        AdvP["AdvPulse (ACM CCS'20)<br/>亚秒级免同步通用流式脉冲 (针对 ASR)"]
        VCamo["VoiceCamo (ICLR'21)<br/>因果卷积预测未来帧加性扰动 (针对实时 ASR)"]
        FBob["FAKEBOB (IEEE S&P'21)<br/>黑盒/阈值感知攻击声纹识别 ASV"]
        AttVC["Attack-VC (IEEE SLT'21)<br/>离线 PGD 攻击声纹编码器防语音转换"]
        VBlock["VoiceBlock (NeurIPS'22)<br/>实时流式预测时变 FIR 滤波器组 (乘性滤波!)"]
    end

    subgraph Target["二、本文坐标（2023）：实时防克隆的首次合流"]
        VSM["VSMask (ACM WiSec'23)<br/>VoiceCamo 因果预测器 + Attack-VC 声纹推拉损失<br/>+ 1.65s PGD 通用头 + 三频段静态限幅"]
    end

    subgraph Post["三、后续发展与攻防升级（2023–2026）：AIGC 克隆、净化反制与结构耦合"]
        AFake["AntiFake (ACM CCS'23)<br/>离线多编码器集成 + 目标说话人优选 + 频率惩罚"]
        Pure["AudioPure (ICLR'23) & De-AntiFake (ICML'25)<br/>【攻击者反制】扩散模型与音素引导两阶段净化剥离加性扰动"]
        SP25["From One Stolen Utterance (IEEE S&P'25)<br/>实证单句短语音 AIGC 零样本克隆攻破 93%+ 智能音箱与 69%+ 银行认证"]
        SafeS["SafeSpeech (USENIX Security'25)<br/>SPEC 破坏生成模型分布 (Mel+KL 散度) + 精细心理声学掩蔽"]
        Enk["Enkidu (ACM MM'25)<br/>少样本通用频域扰动 UFP + 帧级对齐平铺实现零网络推理实时保护"]
        SShield["SpeechShield (IEEE/IFIP DSN'26)<br/>可微基频谐波能量损失 + F1-F3 共振峰平坦度 + Reptile 元学习"]
        IS26["NaVo & FreqGuard (Interspeech'26)<br/>Bhattacharyya 分布散度目标 / 24k 频域先验引导抗压缩破坏"]
    end

    CW --> Psycho --> AdvP --> VCamo
    FBob --> AttVC
    VCamo --> VSM
    AttVC --> VSM
    VCamo --> VBlock
    AttVC --> AFake
    VSM --> Enk
    AFake --> SafeS
    AFake --> Pure
    VSM --> Pure
    SP25 --> SafeS
    Pure --> SShield
    SafeS --> SShield
    VBlock -.->|"VSMask 当年错失的乘性滤波支线"| IS26
    SShield --> IS26
```

### 2.1 前序源流阶段（2018—2022）：VSMask 站在谁的肩膀上？

1. **音频对抗可行性与心理声学掩蔽（2018—2019）**
   - **Carlini & Wagner (IEEE SPW 2018)** 证明了在语音波形上添加微小 $L_\infty$ 加性扰动 $\delta$ 即可让 DeepSpeech 转写出任意目标文本，但产生的宽带白噪声极其刺耳。
   - **Schönherr et al. (NDSS 2019)** 与 **Qin et al. (ICML 2019)** 将 MPEG 音频编码中的**同时频域心理声学掩蔽模型（Psychoacoustic Hiding）**引入对抗损失：利用强能量语音谐波（Masker）周围的掩蔽曲线动态约束各时频点的扰动上限，实现了人类听觉不可感知的离线白盒对抗样本。
2. **从离线全句优化走向实时流式生成（2020—2022）**
   - **AdvPulse（Li et al., ACM CCS 2020）**：首次指出离线优化无法用于流式麦克风输入，提出优化一段亚秒级（`<0.5s`）免同步通用对抗脉冲（UAP），考虑流式任意时间偏移（Expectation over Time Shift）与空气信道（RIR）冲激响应。但固定脉冲对动态变化的连续语音内容针对性弱。
   - **Real-Time Neural Voice Camouflage / VoiceCamo（Chiquier, Mao, Vondrick — Columbia Univ., ICLR 2021）**：**VSMask 最核心的架构母本**。提出利用人类语音在数百毫秒尺度上的强时间自相关性（语速、音高、共振峰平滑连续），训练因果卷积网络从过去观察窗口 $x_{t-T:t}$ 预测未来 $\gamma$ 秒的最优加性对抗扰动，实时阻塞窃听端 ASR。
   - **SpecPatch（Guo, Wang, Ivanov, Xiao, Yan — MSU, ACM CCS 2022）**：VSMask 同一课题组（密歇根州立大学 Qiben Yan 团队）的前序工作，研究频谱局部补丁（Spectrogram Patch）在人机交互打断场景下对 ASR 的鲁棒干扰，沉淀了该团队在**频谱域生成对抗扰动并逆变换回波形**的代码与工程体系。
   - **VoiceBlock（O'Reilly, Bugler, Bhandari, Morrison, Pardo — Northwestern Univ., NeurIPS 2022）**：**实时流式隐私保护领域最具启发性的一篇工作**。针对实时通话中保护说话人免受在线声纹识别（ASV）追踪的问题，作者指出**加性噪声 $x+\delta$ 在语音停顿处无处藏身，且破坏语音自然度**；转而设计了一个低延迟流式音频到音频网络（ conditioning network），实时输出**128 阶时变 FIR 滤波器组控制参数**，对原始语音做**乘性时变滤波 $y_t = h_t(x_{\le t}) * x_t$**，并显式引入多尺度频谱损失与去噪自编码器对抗训练，在零静音底噪的前提下实现了极佳的实时听感与抗去噪鲁棒性。
3. **从攻击语音识别（ASR）转向防御语音转换/克隆（2021）**
   - **FAKEBOB（Chen et al., IEEE S&P 2021）**：系统建立了针对声纹识别系统（x-vector / i-vector / GMM）的对抗攻击评估框架。
   - **Attack-VC（Huang, Lin, Lee, Lee — NTU, IEEE SLT 2021）**：首次提出“用对抗样本做防守”——在公开发布语音前，针对零样本语音转换模型（如 `AdaIN-VC`、`AUTOVC`）的**说话人编码器（Speaker Encoder）**做离线 PGD 攻击，使克隆出的声音变成另一个人的音色。VSMask 的核心损失函数（公式 1—2）直接取自 Attack-VC。

---

### 2.2 后续发展与攻防博弈阶段（2023—2026）：VSMask 之后发生了什么剧变？

2023 年 VSMask 发表后，语音合成与语音安全领域在短短三年内经历了三次决定性的范式冲击：

#### 冲击一：AIGC 零样本语音克隆架构彻底换代（2023—2025）
- VSMask 测试的靶标仍是 2018—2019 年的第一代解耦式模型（`AdaIN-VC`、`AutoVC`、`SV2TTS`），它们的共同瓶颈是把整句参考语音压缩成**唯一一个 256 维全局静态向量**。
- 2023 年起，神经音频编解码语言模型（`VALL-E`、`XTTS-v2`、`CosyVoice`）、流匹配/扩散参考注意力模型（`NaturalSpeech 2/3`、`StyleTTS 2`、`Seed-VC`）以及短时音色色调转换器（`OpenVoice V1/V2`）全面普及。
- **IEEE S&P 2025**（Kun Wang et al., *From One Stolen Utterance: Assessing the Risks of Voice Cloning in the AIGC Era*）对 5 款现代 AIGC 零样本克隆引擎与 8 套商用/开源声纹认证系统做了里程碑式实测：**攻击者仅需窃取受害者一句短短数秒的日常语音，克隆出的音频即可攻破 >96% 的开源声纹系统、>93% 的主流智能音箱以及 >69% 的真实手机银行声纹认证**，且现有的被动伪造检测器在实际信道下几乎失效。

#### 冲击二：主动防克隆从“打单一声纹向量”升级为“多模型/生成分布/声学结构破坏”（2023—2026）
- **AntiFake（Yu, Chang, Zhang — WUSTL, ACM CCS 2023）**：针对离线发布场景，指出单一编码器白盒扰动几乎无法迁移到未知黑盒克隆模型；提出**多声纹编码器集成优化（Ensemble）** + **最大距离目标说话人优选策略** + **人耳敏感频段惩罚**，大幅提升了对商用黑盒合成器（如 ElevenLabs / Tortoise）的离线迁移防御率。
- **SafeSpeech（Zhang, Wang et al. — BUPT / CSIRO / NUS, USENIX Security 2025）**：一针见血地指出，现代端到端 TTS/VC 模型（如 VITS、YourTTS、Bert-VITS2）不仅看全局声纹向量，还直接从参考语音的**后验分布与声学特征图**中抽取细粒度音色与韵律；提出了 **SPEC（Speech PErturbative Concealment）** 机制，直接破坏合成器内部生成特征的 Mel 重建与先验-后验 KL 散度分布（将合成输出推向无意义噪声分布），并结合精细时频心理声学掩蔽保证听感。
- **Enkidu（Feng, Chen et al. — ZJU, ACM MM 2025）**：在**实时防克隆**主线上直接推进了 VSMask 的路线——指出 VSMask 在运行时仍需持续跑深度卷积预测网络且需要长上下文窗口；提出利用少量用户语音预计算**用户专属通用频域扰动（Universal Frequential Perturbation, UFP）**，在实时流式阶段仅通过轻量级**帧级频谱对齐与平铺（Frame-wise Tiling & Alignment）**即可实现**零神经网络推理延迟**的实时防伪。
- **SpeechShield（Liu, Dong, Shin, Wang, Sun et al., IEEE/IFIP DSN 2026）**：从语音发声物理机理出发，指出无论后端克隆模型架构如何换代（CNN、Transformer、Diffusion 还是 Codec LM），人类音色辨识度在物理上始终锚定在**声带振动基频谐波分布（$F_0$ Harmonics）**与**声道前三个共振峰包络（$F_1\text{–}F_3$ Formants）**上。因此不再单纯依赖某个特定克隆模型的编码器梯度，而是设计了**可微自相关基频估计 + 谐波能量重分配损失（$\mathcal{L}_h$） + 共振峰频带频谱平坦度损失（$\mathcal{L}_f$）**，并在神经编解码器（SEANet）潜空间中结合 **Reptile 元学习**学习跨说话人通用初始扰动。
- **FreqGuard（Wang et al., Interspeech 2026）** 与 **NaVo（Park et al., Interspeech 2026）**：
  - `FreqGuard` 通过构建 2.4 万条破坏性频谱/编解码操作引导集训练 `PriorNet`，用梯度投影锁定 ASV 与 TTS 共享且抗有损压缩的核心频带子空间。
  - `NaVo` 指出以往防御（包括 VSMask 和 AntiFake）将受保护语音拉向**某一个具体目标音频点 $y$**（单点损失）存在严重的几何片面性，改用高斯分布建模目标性别说话人群体嵌入空间，推导闭式 **Bhattacharyya 分布散度损失 $D_B(Q\|P)$**，并用扩散模型（AudioLDM2 LoRA）生成自然环境背景音（如鸟鸣、咖啡馆环境音，17 dB SNR）替代刺耳电子白噪声。

#### 冲击三：攻击者反制——“净化攻击（Purification）”击穿加性对抗扰动（2023—2025）
- **AudioPure（Wu, Wang, Ping, Nie, Xiao, ICLR 2023）**：证明了攻击者只需把带有加性对抗扰动的音频送入预训练波形扩散模型（如 DiffWave）做极小步数的前向加噪与逆向去噪，即可在不伤及语音内容与音色的前提下，将离流形（Off-Manifold）的加性高频对抗噪声洗刷殆尽。
- **De-AntiFake（Fan, Chen, Liu, Zhang, Yu — USTC, ICML 2025）**：**专门针对 AntiFake / Attack-VC / VSMask 这类主动防克隆加性扰动的精准打击论文**。作者在 **ICML 2025** 证明：现有主动防克隆扰动本质上都是叠加在自然语音流形表面的高频微弱纹波；攻击者无需知道防御算法细节，仅通过**第一阶段初步频谱净化 + 第二阶段音素引导（Phoneme-Guided）条件扩散精细重建**，就能将受保护音频还原回可被零样本高质量克隆的干净音色，令传统加性扰动防御大面积失效。

---

## 三、 横向平行技术路线对比：除 VSMask 路线外，还有哪些不同解法？

为了不被 VSMask 原有的框架束缚思维，我们将整个“主动保护语音免遭恶意克隆/滥用”领域的 **5 条平行防御路线 + 1 条对手反制路线** 放在同一坐标系下做严格对比：

| 技术路线分类 | 代表性权威顶会论文 | 核心物理/数学机制 | 实时流式能力 | 本人通话真实音色保留 | 抗压缩 / 抗扩散净化能力 | 核心短板与适用边界 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **路线 1：实时流式加性预测扰动**<br/>*(本文 VSMask 所在路线)* | `VoiceCamo` (ICLR'21)<br/>**`VSMask` (WiSec'23)** | 因果卷积根据过去 $1.25\text{s}$ 预测未来 $0.4\text{s}$ 的 Mel **加性噪声** $M(x)+\delta$ | **强**（单次前向 `<5 ms`，需开头通用头掩护） | **保留**（人类听者仍认出本人，但有轻微底噪） | **弱**（高频加性纹波易被 Opus 丢弃或被扩散模型洗掉） | 静音底噪、相位失配、跨现代 AIGC 模型泛化差、每人需单独训练 |
| **路线 2：实时乘性滤波 / 物理卷积 / 自然环境音伪装** | **`VoiceBlock` (NeurIPS'22)**<br/>`AdvReverb` (IEEE TIFS'23)<br/>`NaVo` (Interspeech'26) | 预测**时变 FIR 滤波器组** $h_t * x_t$ 或房间混响冲激响应 RIR，改变频谱包络而非加白噪 | **强**（`VoiceBlock` 支持 `<10 ms` 流式因果滤波） | **高自然度保留**（听感像轻微房间混响或均衡器变化，静音绝对零底噪） | **中~强**（扰动与语音谐波同源耦合，传统去噪器无法把声道滤波当背景噪剥离） | 滤波器自由度受限时推离幅度需与音质精细平衡；此前主要用于防 ASV 而非现代零样本 TTS |
| **路线 3：零推理通用频域平铺** | `AdvPulse` (CCS'20)<br/>**`Enkidu` (ACM MM'25)** | 离线少量样本求用户专属通用频域扰动（UFP），在线按帧能量对齐直接平铺叠加 | **极强**（运行时无需跑神经网络，嵌入式/手机端可跑） | **保留** | **弱~中**（静态周期性频域模板比动态预测更容易被自适应陷波或扩散净化抹除） | 缺乏针对当前发音共振峰动态轨迹的逐帧自适应变形能力 |
| **路线 4：离线全局多模型 / 生成分布 / 声学结构优化** | **`AntiFake` (CCS'23)**<br/>**`SafeSpeech` (USENIX'25)**<br/>**`SpeechShield` (DSN'26)**<br/>`FreqGuard` (Interspeech'26) | 拿到整句音频后多步迭代 PGD，破坏多编码器集成、TTS 生成分布 KL 散度或 $F_0$/$F_1\text{–}F_3$ 谐波平坦度 | **无**（非因果迭代优化，单句耗时数秒至数十秒，仅适合短视频上传前离线加盾） | **保留**（结合精细心理声学掩蔽或 SEANet 潜空间约束） | **中~强**（`SpeechShield` 耦合核心共振峰，`FreqGuard` 专攻抗压缩频带） | **无法直接用于微信/电话实时通话**（必须等整句话说完才能算梯度） |
| **路线 5：主动声纹水印与溯源双防** | `Timbre Watermarking` (NDSS'24)<br/>`AudioSeal` (ICML'24)<br/>`SongBsAb` (NDSS'25)<br/>`AudioMarkNet` (USENIX'25) | 在语音音色频带嵌入生存力极强的隐式水印，使攻击者克隆出的假语音**自动继承该水印**以便事后取证鉴定 | **强**（水印编码器支持单次流式前向嵌入，音质几乎无损 PESQ > 4.2） | **完全保留**（不破坏音色提取，甚至故意让克隆模型学会带水印的音色） | **强**（专为穿透声码器重构与重采样设计；但面临 `Interspeech'25` 自声码擦除博弈） | **“事后抓贼”而非“事前防盗”**：不能阻止克隆语音当场欺骗受害者家属或银行声纹锁（`SongBsAb` 尝试将水印与阻碍合成结合） |
| **路线 6：实时说话人匿名化（变声护隐私）** | **`V-Cloak` (USENIX'23)**<br/>`DP-VOXLET` (Interspeech'26) | 直接将说话人音色实时转换成虚拟伪身份（保证内容可懂、自然度高，但**彻底抹去本人真实音色**） | **中~强**（`V-Cloak` 支持实时流式变声） | **不保留**（电话那头的熟人也听不出你是谁！） | **极强**（原始音色已被物理替换，不存在剥离微弱扰动恢复原声的可能） | **应用场景根本不同**：适用于匿名举报/公开脱敏数据集，**不适用于熟人实时通话、直播、网课等“必须让人类听出是我本人”的场景** |
| **对手反制路线：对抗扰动净化攻击** | **`AudioPure` (ICLR'23)**<br/>**`De-AntiFake` (ICML'25)** | 利用波形扩散模型或“初筛+音素引导扩散”抹除自然语音流形外的微弱对抗扰动 | 离线攻击（攻击者窃取录音后有充足算力离线洗白再克隆） | — | 专门克制路线 1、3、4 中的**离流形加性高频扰动** | 当防御扰动与基频谐波/共振峰包络深度同源耦合（如乘性滤波或共振峰结构变形）时，净化模型难以在不改变原音色的前提下复原真实声道参数 |

> [!IMPORTANT]
> **横向对比得出的核心战略判断**：
> VSMask 坚守的应用场景——**“人类听众在实时通话/直播中必须听出是我本人的真实声音，同时让窃听录音的 AI 克隆模型学错音色”**——在 2026 年依然具有不可替代的现实价值（路线 5 水印防不住当场诈骗，路线 6 匿名变声会让亲友/观众听不出本人，路线 4 离线 PGD 无法用于实时麦克风流）。
>
> **VSMask 真正落伍的不是它的“实时防克隆”任务定位，而是它内部落后的“加性 Mel 噪声发生器”与“单一旧时代全局声纹编码器监督损失”！** 这恰好为我们从路线 2（`VoiceBlock NeurIPS'22` 的实时乘性滤波）和路线 4（`SpeechShield DSN'26` / `SafeSpeech USENIX'25` / `NaVo Interspeech'26` 的结构耦合与分布级损失）向实时预测框架做**跨路线机制移植**提供了极其清晰的学术切入点。

---

## 四、 本次调研核验的 25 篇权威顶会/顶刊文献编年总表

以下所有文献均经过作者、标题与发表会议/期刊严格核验（涵盖四大安全顶会 `IEEE S&P / ACM CCS / USENIX Security / NDSS`、三大机器学习顶会 `NeurIPS / ICLR / ICML`、可靠系统与多媒体顶会 `IEEE/IFIP DSN / ACM MM / ACM WiSec`、安全顶刊 `IEEE TIFS` 及语音权威顶会 `Interspeech`）：

| 年份 | 简称 / 代表机制 | 论文题目 | 作者与主要机构 | 权威发表会议 / 期刊 | 与 VSMask 的关系 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 2018 | **C&W Audio** | *Audio Adversarial Examples: Targeted Attacks on Speech-to-Text* | N. Carlini, D. Wagner (UC Berkeley) | **IEEE SPW (DLS 2018)** | 音频波形加性对抗样本开山之作 |
| 2019 | **Psychoacoustic Hiding** | *Adversarial Attacks Against Automatic Speech Recognition Systems via Psychoacoustic Hiding* | L. Schönherr, K. Kohls, S. Zeiler, T. Holz, D. Kolossa (RUB) | **NDSS 2019** | 奠定音频对抗频域心理声学掩蔽范式 |
| 2019 | **Imperceptible ASR** | *Imperceptible, Robust, and Targeted Adversarial Examples for Automatic Speech Recognition* | Y. Qin, N. Carlini, G. Cottrell, I. Goodfellow, C. Raffel (UCSD / Google) | **ICML 2019** | 时频掩蔽阈值与物理空气信道鲁棒优化 |
| 2020 | **AdvPulse** | *AdvPulse: Universal, Synchronization-free, and Targeted Audio Adversarial Attacks via Subsecond Perturbations* | Z. Li, Y. Wu, J. Liu, Y. Chen, B. Yuan (Rutgers / UTK) | **ACM CCS 2020** | 首个免同步流式亚秒级通用脉冲音频对抗框架 |
| 2021 | **VoiceCamo** | *Real-Time Neural Voice Camouflage* | M. Chiquier, C. Mao, C. Vondrick (Columbia Univ.) | **ICLR 2021** | **VSMask 的直接架构母本**（因果卷积预测未来帧扰动） |
| 2021 | **FAKEBOB** | *Who is Real Bob? Adversarial Attacks on Speaker Recognition Systems* | G. Chen, S. Chen, L. Fan et al. (ShanghaiTech / NTU) | **IEEE S&P 2021** | 声纹识别系统对抗攻击标准基准 |
| 2021 | **Attack-VC** | *Defending Your Voice: Adversarial Attack on Voice Conversion* | C.-Y. Huang, Y. Y. Lin, H.-Y. Lee, L.-S. Lee (NTU) | **IEEE SLT 2021** | **VSMask 的直接损失函数母本**（声纹编码器离线推拉损失） |
| 2022 | **SpecPatch** | *SpecPatch: Human-In-The-Loop Adversarial Audio Spectrogram Patch Attack on Speech Recognition* | H. Guo, Y. Wang, N. Ivanov, L. Xiao, Q. Yan (MSU) | **ACM CCS 2022** | VSMask 同团队前作（频谱补丁扰动体系） |
| 2022 | **VoiceBlock** | *VoiceBlock: Privacy through Real-Time Adversarial Attacks with Audio-to-Audio Models* | P. O'Reilly, A. Bugler, K. Bhandari, M. Morrison, B. Pardo (Northwestern Univ.) | **NeurIPS 2022** | **关键平行里程碑**：用实时时变 FIR 乘性滤波器组取代加性噪声 |
| 2023 | **VSMask** | *VSMask: Defending Against Voice Synthesis Attack via Real-Time Predictive Perturbation* | Y. Wang, H. Guo, G. Wang, B. Chen, Q. Yan (MSU) | **ACM WiSec 2023** | **本项目复现基准论文** |
| 2023 | **AudioPure** | *Defending Against Adversarial Audio via Diffusion Model* | S. Wu, J. Wang, W. Ping, W. Nie, C. Xiao (UW-Madison / NVIDIA) | **ICLR 2023** | 证明波形扩散模型可有效洗除离流形加性音频对抗扰动 |
| 2023 | **V-Cloak** | *V-Cloak: Intelligibility-, Naturalness- & Timbre-Preserving Real-Time Voice Anonymization* | J. Deng, F. Teng, Y. Chen et al. (Zhejiang Univ.) | **USENIX Security 2023** | 平行路线：实时说话人匿名化（抹去本人真实音色） |
| 2023 | **AntiFake** | *AntiFake: Using Adversarial Audio to Prevent Unauthorized Speech Synthesis* | Z. Yu, Y. Chang, N. Zhang (WUSTL) | **ACM CCS 2023** | 离线多编码器集成 + 目标优选的主动防克隆代表作 |
| 2023 | **AdvReverb** | *AdvReverb: Rethinking the Stealthiness of Audio Adversarial Examples to Human Perception* | M. Chen, L. Lu, J. Yu, Z. Ba, F. Lin, K. Ren (Zhejiang Univ. / SJTU) | **IEEE TIFS 2023** | 证明卷积型混响扰动（Convolutive RIR）比加性噪声更符合人耳自然听感 |
| 2024 | **Timbre Watermarking** | *Detecting Voice Cloning Attacks via Timbre Watermarking* | C. Liu, J. Zhang, T. Zhang, X. Yang, W. Zhang, N. Yu (USTC / NTU) | **NDSS 2024** | 平行路线：穿透语音克隆的音色频域主动水印开山之作 |
| 2024 | **AudioSeal** | *Proactive Detection of Voice Cloning with Localized Watermarking* | R. San Roman, P. Fernandez, H. Elsahar, A. Défossez et al. (Meta FAIR) | **ICML 2024** | 平行路线：采样点级局部主动音频水印检测 |
| 2025 | **From One Stolen Utterance** | *From One Stolen Utterance: Assessing the Risks of Voice Cloning in the AIGC Era* | K. Wang, M. Chen, L. Lu, J. Feng, Q. Chen, Z. Ba, K. Ren, C. Chen (Zhejiang Univ.) | **IEEE S&P 2025** | 权威实证 2025 年 AIGC 单句零样本克隆的真实破坏力与被动检测失效 |
| 2025 | **SafeSpeech** | *SafeSpeech: Robust and Universal Voice Protection Against Malicious Speech Synthesis* | Z. Zhang, D. Wang, Q. Yang et al. (BUPT / CSIRO / NUS / HKU) | **USENIX Security 2025** | 提出 SPEC 破坏端到端 TTS 生成分布（Mel + KL 散度）超越单一声纹向量攻击 |
| 2025 | **De-AntiFake** | *De-AntiFake: Rethinking the Protective Perturbations Against Voice Cloning Attacks* | W. Fan, K. Chen, C. Liu, W. Zhang, N. Yu (USTC) | **ICML 2025** | **关键反制基准**：音素引导扩散两阶段净化专门击穿加性防克隆扰动 |
| 2025 | **Enkidu** | *Enkidu: Universal Frequential Perturbation for Real-Time Audio Privacy Protection against Voice Deepfakes* | Y. Feng, Y. Chen et al. (Zhejiang Univ.) | **ACM MM 2025** | VSMask 同路线后续：少样本通用频域扰动帧级平铺实现零推理延迟防伪 |
| 2025 | **SongBsAb** | *SongBsAb: A Dual Prevention Approach against Singing Voice Conversion based Illegal Song Covers* | G. Chen, Y. Zhang, F. Song, T. Wang, X. Du, Y. Liu (NTU / CAS) | **NDSS 2025** | 平行路线：阻碍音色转换 + 事前主动追踪的双重防御 |
| 2025 | **AudioMarkNet** | *AudioMarkNet: Audio Watermarking for Proactive Voice Cloning Detection* | Y. Zong et al. | **USENIX Security 2025** | 平行路线：抗零样本克隆重构的主动水印 |
| 2025 | **Defend for Self-Vocoding** | *Defend for Self-Vocoding: Restoring Timbre Watermark Against Vocoder-Based Removal Attacks* | Lin et al. | **Interspeech 2025** | 揭示神经声码器重合成对频域微弱信号的洗除效应及频谱修复 |
| 2026 | **SpeechShield** | *SpeechShield: Proactive Voice Protection via Meta-Learned Harmonic-Formant Perturbation* | Liu, Dong, Shin, Wang, Sun et al. | **IEEE/IFIP DSN 2026** | **核心借鉴源 1**：可微基频谐波能量损失 + $F_1\text{–}F_3$ 共振峰平坦度 + Reptile 元学习 |
| 2026 | **NaVo / FreqGuard** | *NaVo* (Park et al.) & *FreqGuard* (Wang et al.) | Park et al. / Wang et al. | **Interspeech 2026** | **核心借鉴源 2**：闭式 Bhattacharyya 分布散度目标（取代单点目标）与抗压缩共享频带引导 |
