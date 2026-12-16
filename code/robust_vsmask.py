"""
Robust-VSMask: Upgrading Real-Time VSMask for 2024-2026 Voice Cloning & Lossy Channels.

Zero extra inference latency (~4 ms/chunk, identical Table 4 PredictiveNet backbone!).
Three modular training-time & causal-gating upgrades driven by Exp 3.1/3.2 findings:
  1. Multi-Encoder Ensemble Surrogate (inspired by AntiFake, CCS 2023):
       Jointly optimizes L2-normalized cosine embedding loss across:
         - AdaIN-VC SpeakerEncoder (24 kHz, 512-Mel)
         - OpenVoice V2 ref_enc    (22.05 kHz, full linear STFT)
       NOTE: Evaluation ASV (SpeechBrain ECAPA-TDNN) & AutoVC are strictly excluded
       from training to preserve 100% black-box evaluation integrity.
  2. Differentiable Channel & Purification EoT (inspired by SafeSpeech, USENIX 2025):
       Applies randomized differentiable transformations during training:
         - Band-limiting resample roundtrip (24k -> 12k/16k -> 24k, matching Opus 16k / MetricGAN+)
         - Mild additive quantization/codec noise + temporal/spectral smoothing
         - Random onset/tail crop (mitigating attacker VAD trim shift found in Exp 1)
  3. Causal Speech-Energy Adaptive Gating + Mild L2 Perceptual Regularization:
       Scales perturbation smoothly with per-frame speech energy so quiet/pause
       regions avoid audible hiss, boosting STOI & SQUIM-PESQ at eps=0.10.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from constraints import AdaINSpectralTransform
from predictive_net import VSMaskPredictiveNet
from protect_audio import save_vsmask_checkpoint
from target_models import AdaINVCWrapper, OpenVoiceV2Wrapper
from train_header import HEADER_FRAMES, HEADER_SAMPLES, load_trimmed_24k
from train_predictive import IN_FRAMES, OUT_FRAMES, build_streaming_perturbation


def compute_causal_energy_gate(wav_24k: torch.Tensor, n_frames: int, min_gate: float = 0.35, hop_length: int = 300, win_length: int = 1200) -> torch.Tensor:
    """
    Compute 100% causal, volume-invariant per-frame speech energy gate in [min_gate, 1.0]
    directly from 24 kHz waveform RMS (zero future lookahead!).

    - Computes causal frame RMS over [t - win_length, t] aligned to STFT frames (hop=300).
    - Tracks a causal exponential moving average (0.8s past context) as adaptive speech reference.
    - Quiet/pause frames (ratio < 0.12) attenuate smoothly to `min_gate` (eliminating audible pause hiss
      and lifting STOI & SQUIM-PESQ), while active speech frames (ratio >= 0.50) retain 1.00 full budget.
    """
    x = wav_24k.unsqueeze(1) if wav_24k.ndim == 2 else wav_24k  # (B, 1, N)
    # Causal frame RMS aligned to hop_length
    rms = torch.sqrt(
        F.avg_pool1d(F.pad(x * x, (win_length - 1, 0)), kernel_size=win_length, stride=hop_length) + 1e-10
    )  # (B, 1, T_rms)
    if rms.shape[-1] > n_frames:
        rms = rms[..., :n_frames]
    elif rms.shape[-1] < n_frames:
        rms = F.pad(rms, (0, n_frames - rms.shape[-1]), mode="replicate")

    # Vectorized causal EMA kernel (alpha=0.04, 64 frames = 0.8s past window)
    k_len = 64
    k = torch.arange(k_len, device=rms.device, dtype=rms.dtype)
    w = 0.04 * ((1.0 - 0.04) ** k)
    w = (w / w.sum()).flip(0).view(1, 1, k_len)  # causal conv1d reverses kernel
    ema = F.conv1d(F.pad(rms, (k_len - 1, 0), mode="replicate"), w).clamp(min=0.015)

    ratio = rms / ema
    gate = torch.clamp((ratio - 0.12) / 0.38, min=0.0, max=1.0)
    return min_gate + (1.0 - min_gate) * gate


class DifferentiableChannelEoT(nn.Module):
    """Differentiable Expectation-over-Transformation simulating Opus 16k, MetricGAN+ 16k, and VAD crop."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.down16 = torchaudio.transforms.Resample(24000, 16000).to(device)
        self.up16 = torchaudio.transforms.Resample(16000, 24000).to(device)
        self.down12 = torchaudio.transforms.Resample(24000, 12000).to(device)
        self.up12 = torchaudio.transforms.Resample(12000, 24000).to(device)

    def forward(self, wav_24k: torch.Tensor, rng: np.random.RandomState, allow_crop: bool = True) -> torch.Tensor:
        """wav_24k: (B, N) -> transformed (B, N')."""
        y = wav_24k
        B, N = y.shape

        # 1. Differentiable bandwidth limitation (simulates Opus 16k & 16kHz MetricGAN+)
        r_bw = rng.rand()
        if r_bw < 0.45:
            y = self.up16(self.down16(y))
        elif r_bw < 0.80:
            y = self.up12(self.down12(y))
        # Match length N
        if y.shape[-1] > N:
            y = y[..., :N]
        elif y.shape[-1] < N:
            y = F.pad(y, (0, N - y.shape[-1]))

        # 2. Mild quantization / codec / denoiser residual noise
        if rng.rand() < 0.65:
            sigma = float(rng.uniform(0.002, 0.008))
            y = y + torch.randn_like(y) * sigma

        # 3. Mild random gain jitter
        if rng.rand() < 0.5:
            gain = float(rng.uniform(0.85, 1.15))
            y = y * gain

        # 4. Random slight onset/tail crop (simulates attacker VAD/trim shift)
        if allow_crop and N > 24000 * 2.2 and rng.rand() < 0.4:
            max_crop = min(int(0.30 * 24000), N - int(1.8 * 24000))
            if max_crop > 300:
                c_start = int(rng.randint(0, max_crop))
                y = y[..., c_start:]

        return torch.clamp(y, -1.0, 1.0)


class MultiEncoderSurrogate(nn.Module):
    """
    Differentiable 2-Architecture Heterogeneous Ensemble Surrogate (Pareto-optimal from v1-v5 tuning):
      1. AdaIN-VC SpeakerEncoder (24 kHz -> 512-Mel 1D-Conv -> 128-d)
      2. OpenVoice V2 ref_enc    (24 kHz -> 22.05 kHz Linear STFT 2D-Conv+GRU -> 256-d)
    Strictly excludes AutoVC (80-Mel GRU) and SpeechBrain ECAPA-TDNN (SE-Res2Net) for 100% black-box eval.
    """

    def __init__(
        self,
        adain: AdaINVCWrapper,
        ov2: OpenVoiceV2Wrapper,
        spec_tfm: AdaINSpectralTransform,
        device: torch.device,
    ):
        super().__init__()
        self.adain = adain
        self.ov2 = ov2
        self.spec_tfm = spec_tfm
        self.resampler_ov2 = torchaudio.transforms.Resample(24000, 22050).to(device)

    def embed_all(self, wav_24k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. AdaIN-VC (24 kHz, 512-Mel)
        mel_r, _, _ = self.spec_tfm.wav_to_raw_mel(wav_24k)
        e_ad = F.normalize(self.adain.extract_speaker_embedding_from_raw_mel(mel_r), dim=-1)

        # 2. OpenVoice V2 (22.05 kHz, full Linear STFT + GRU, dropout=0.0 -> enable cuDNN RNN kernel)
        wav_22k = self.resampler_ov2(wav_24k)
        self.ov2.converter.model.ref_enc.gru.train()
        e_ov = F.normalize(self.ov2.extract_se_differentiable(wav_22k).squeeze(-1), dim=-1)

        return e_ad, e_ov

    def compute_centroid(self, wav_paths: List[str | Path], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        ads, ovs = [], []
        with torch.no_grad():
            for p in wav_paths[:5]:
                y = load_trimmed_24k(p, top_db=30)
                wt = torch.from_numpy(y).unsqueeze(0).to(device)
                ea, eo = self.embed_all(wt)
                ads.append(ea)
                ovs.append(eo)
        return (
            F.normalize(torch.stack(ads, dim=0).mean(dim=0), dim=-1),
            F.normalize(torch.stack(ovs, dim=0).mean(dim=0), dim=-1),
        )


def _cone_norm_loss(ep: torch.Tensor, ex: torch.Tensor, ey: torch.Tensor, lam: float, gap_min: float = 0.15) -> torch.Tensor:
    xy = F.cosine_similarity(ex, ey, dim=-1).detach()
    gap = torch.clamp(1.0 - xy, min=gap_min)
    return ((1.0 - F.cosine_similarity(ep, ey, dim=-1)) + lam * (F.cosine_similarity(ep, ex, dim=-1) - xy)) / gap


def _ensemble_loss(
    e_p: Tuple[torch.Tensor, torch.Tensor],
    e_x: Tuple[torch.Tensor, torch.Tensor],
    e_y: Tuple[torch.Tensor, torch.Tensor],
    w_adain: float = 1.5,
    w_ov2: float = 1.0,
    lam: float = 1.2,
) -> torch.Tensor:
    """
    Cone-Normalized Dual-Encoder Push-Pull Loss.
    Normalizing each encoder's push-pull cosine distance by its clean victim-to-target separation
    equalizes gradient magnitudes across AdaIN-VC (narrow cone) and OpenVoice V2 (wide cone).
    """
    loss_ad = _cone_norm_loss(e_p[0], e_x[0], e_y[0], lam, gap_min=0.15).mean()
    loss_ov = _cone_norm_loss(e_p[1], e_x[1], e_y[1], lam, gap_min=0.25).mean()
    return w_adain * loss_ad + w_ov2 * loss_ov


def train_robust_vsmask(
    surrogate: MultiEncoderSurrogate,
    spec_tfm: AdaINSpectralTransform,
    eot: DifferentiableChannelEoT,
    victim_train_paths: List[str | Path],
    target_paths: List[str | Path],
    ckpt_path: Path,
    meta_base: dict,
    eps: float = 0.10,
    w_adain: float = 1.5,
    w_ov2: float = 1.0,
    lam: float = 1.2,
    use_eot: bool = True,
    use_energy_gate: bool = True,
    min_gate: float = 0.25,
    reg_l2: float = 0.12,
    header_steps: int = 120,
    pred_epochs: int = 25,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[VSMaskPredictiveNet, torch.Tensor, dict]:
    """Train Robust-VSMask (Header + Table 4 PredictiveNet) with Cone-Norm Ensemble + EoT + Causal Energy Gating."""
    device = spec_tfm.window.device
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    e_ad_y, e_ov_y = surrogate.compute_centroid(target_paths, device)

    # -------------------------------------------------------------------------
    # Stage A: Universal Header PGD (1.65s = 132 frames)
    # -------------------------------------------------------------------------
    clips_wav, clips_mel, clips_ad_x, clips_ov_x = [], [], [], []
    with torch.no_grad():
        for p in victim_train_paths:
            y = load_trimmed_24k(p, top_db=30)
            if len(y) < HEADER_SAMPLES:
                y = np.pad(y, (0, HEADER_SAMPLES - len(y)))
            starts = [0]
            if len(y) >= HEADER_SAMPLES + 12000:
                starts.append((len(y) - HEADER_SAMPLES) // 2)
            for st in starts:
                seg = y[st : st + HEADER_SAMPLES]
                wt = torch.from_numpy(seg).unsqueeze(0).to(device)
                mel, _, _ = spec_tfm.wav_to_raw_mel(wt)
                if mel.shape[-1] < HEADER_FRAMES:
                    continue
                mel = mel[..., :HEADER_FRAMES]
                ea, eo = surrogate.embed_all(wt)
                clips_wav.append(wt)
                clips_mel.append(mel)
                clips_ad_x.append(ea)
                clips_ov_x.append(eo)

    all_wav = torch.cat(clips_wav, dim=0)
    all_mel = torch.cat(clips_mel, dim=0)
    all_ad_x = torch.cat(clips_ad_x, dim=0)
    all_ov_x = torch.cat(clips_ov_x, dim=0)
    n_clips = len(clips_wav)

    delta_h = torch.zeros(1, 512, HEADER_FRAMES, device=device).uniform_(-eps * 0.1, eps * 0.1)
    delta_h = spec_tfm.clamp_perturbation_(delta_h, eps=eps, weighted=True)
    step_size = eps * 0.08

    for step in range(1, header_steps + 1):
        idx = torch.from_numpy(rng.choice(n_clips, size=min(6, n_clips), replace=False)).long().to(device)
        b_wav, b_mel = all_wav[idx], all_mel[idx]
        b_x = (all_ad_x[idx], all_ov_x[idx])
        b_y = (e_ad_y.expand(len(idx), -1), e_ov_y.expand(len(idx), -1))

        dvar = delta_h.detach().clone().requires_grad_(True)
        d_apply = dvar.expand(len(idx), -1, -1)
        if use_energy_gate:
            d_apply = d_apply * compute_causal_energy_gate(b_wav, HEADER_FRAMES, min_gate=min_gate)

        wav_p, _ = spec_tfm.inject_mel_perturbation_to_wav(b_wav, d_apply)
        e_p = surrogate.embed_all(wav_p)
        loss = _ensemble_loss(e_p, b_x, b_y, w_adain, w_ov2, lam)
        if use_eot:
            wav_eot = eot(wav_p, rng, allow_crop=False)
            e_e = surrogate.embed_all(wav_eot)
            loss = 0.5 * loss + 0.5 * _ensemble_loss(e_e, b_x, b_y, w_adain, w_ov2, lam)
        if reg_l2 > 0:
            loss = loss + reg_l2 * (dvar.pow(2).mean() / (eps ** 2))
        loss.backward()

        with torch.no_grad():
            lr_now = step_size * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / header_steps)))
            delta_h = spec_tfm.clamp_perturbation_(dvar - lr_now * dvar.grad.sign(), eps=eps, weighted=True)

        if verbose and (step == 1 or step % 40 == 0 or step == header_steps):
            print(
                f"  [Robust-Hdr {step:3d}/{header_steps}] loss={loss.item():.3f} | "
                f"ad_x={F.cosine_similarity(e_p[0], b_x[0]).mean().item():.3f} | "
                f"ov_x={F.cosine_similarity(e_p[1], b_x[1]).mean().item():.3f}",
                flush=True,
            )

    t_hdr = time.time() - t0

    # -------------------------------------------------------------------------
    # Stage B: Real-Time Predictive Network Training (identical Table 4 arch)
    # -------------------------------------------------------------------------
    t1 = time.time()
    train_items = []
    with torch.no_grad():
        for p in victim_train_paths:
            y = load_trimmed_24k(p, top_db=30)
            if len(y) < (HEADER_FRAMES + OUT_FRAMES) * 300:
                continue
            y = y[: 24000 * 5]
            wt = torch.from_numpy(y).unsqueeze(0).to(device)
            mel, _, _ = spec_tfm.wav_to_raw_mel(wt)
            if mel.shape[-1] < HEADER_FRAMES + OUT_FRAMES:
                continue
            e_x = surrogate.embed_all(wt)
            train_items.append((wt, mel, e_x))

    net = VSMaskPredictiveNet(512, IN_FRAMES, OUT_FRAMES).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pred_epochs, eta_min=lr * 0.05)

    dh_fixed = delta_h.detach()
    e_y = (e_ad_y, e_ov_y)
    last_stats = {}

    for ep in range(1, pred_epochs + 1):
        net.train()
        ad_cxs, ov_cxs, ov_cys, losses = [], [], [], []
        for idx in rng.permutation(len(train_items)):
            wt, mel_clean, e_x = train_items[idx]
            opt.zero_grad()

            dfull = build_streaming_perturbation(net, spec_tfm, mel_clean, dh_fixed, eps=eps, weighted=True, use_header=True)
            if use_energy_gate:
                dfull = dfull * compute_causal_energy_gate(wt, mel_clean.shape[-1], min_gate=min_gate)

            wav_p, _ = spec_tfm.inject_mel_perturbation_to_wav(wt, dfull)
            e_p = surrogate.embed_all(wav_p)
            loss = _ensemble_loss(e_p, e_x, e_y, w_adain, w_ov2, lam)

            if use_eot:
                wav_eot = eot(wav_p, rng, allow_crop=True)
                e_e = surrogate.embed_all(wav_eot)
                loss = 0.5 * loss + 0.5 * _ensemble_loss(e_e, e_x, e_y, w_adain, w_ov2, lam)

            # Tail standalone protection
            if wav_p.shape[-1] > HEADER_SAMPLES + 16000:
                e_t = surrogate.embed_all(wav_p[:, HEADER_SAMPLES:])
                loss = loss + 0.4 * _ensemble_loss(e_t, e_x, e_y, w_adain, w_ov2, lam)

            if reg_l2 > 0:
                loss = loss + reg_l2 * (dfull.pow(2).mean() / (eps ** 2))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

            losses.append(loss.item())
            ad_cxs.append(F.cosine_similarity(e_p[0], e_x[0]).item())
            ov_cxs.append(F.cosine_similarity(e_p[1], e_x[1]).item())
            ov_cys.append(F.cosine_similarity(e_p[1], e_y[1]).item())

        sch.step()
        last_stats = {
            "epoch": ep,
            "loss": round(float(np.mean(losses)), 4),
            "ad_cos_x": round(float(np.mean(ad_cxs)), 4),
            "ov_cos_x": round(float(np.mean(ov_cxs)), 4),
            "ov_cos_y": round(float(np.mean(ov_cys)), 4),
        }
        if verbose and (ep == 1 or ep % 10 == 0 or ep == pred_epochs):
            print(
                f"  [Robust-Pred ep {ep:2d}/{pred_epochs}] loss={last_stats['loss']:.3f} | "
                f"ad_x={last_stats['ad_cos_x']:.3f} | ov_x={last_stats['ov_cos_x']:.3f} | ov_y={last_stats['ov_cos_y']:.3f}",
                flush=True,
            )

    net.eval()
    t_pred = time.time() - t1
    meta = {
        **meta_base,
        "variant": "robust_vsmask_cone2",
        "eps": eps,
        "weighted": True,
        "use_eot": use_eot,
        "use_energy_gate": use_energy_gate,
        "min_gate": min_gate,
        "w_adain": w_adain,
        "w_ov2": w_ov2,
        "reg_l2": reg_l2,
        "n_mels": 512,
        "in_frames": IN_FRAMES,
        "out_frames": OUT_FRAMES,
        "train_header_s": round(t_hdr, 2),
        "train_pred_s": round(t_pred, 2),
        "train_total_s": round(t_hdr + t_pred, 2),
        "final": last_stats,
    }
    save_vsmask_checkpoint(ckpt_path, net, delta_h, meta)
    return net, delta_h, meta


@torch.no_grad()
def protect_waveform_robust(
    wav_24k: np.ndarray,
    net: VSMaskPredictiveNet,
    delta_h: torch.Tensor,
    spec_tfm: AdaINSpectralTransform,
    eps: float = 0.10,
    use_energy_gate: bool = True,
    min_gate: float = 0.35,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Real-time causal inference for Robust-VSMask (zero extra neural latency!)."""
    device = delta_h.device
    net.eval()
    wt = torch.from_numpy(wav_24k.astype(np.float32)).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    mel_clean, _, _ = spec_tfm.wav_to_raw_mel(wt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    _, F_dim, T = mel_clean.shape
    rem = max(0, T - HEADER_FRAMES)
    n_chunks = (rem + OUT_FRAMES - 1) // OUT_FRAMES if rem > 0 else 0
    if n_chunks > 0:
        chunks = []
        for k in range(n_chunks):
            st = k * OUT_FRAMES
            ed = st + IN_FRAMES
            win = mel_clean[..., st:ed].unsqueeze(1) if ed <= T else F.pad(mel_clean[..., st:T], (0, ed - T), mode="replicate").unsqueeze(1)
            u = net(win).squeeze(1)
            chunks.append(spec_tfm.constrain_perturbation(u, eps=eps, weighted=True))
        delta_tail = torch.cat(chunks, dim=-1)[..., :rem]
        delta_full = torch.cat([delta_h[..., :HEADER_FRAMES], delta_tail], dim=-1)
    else:
        delta_full = delta_h[..., :T]

    if use_energy_gate:
        delta_full = delta_full * compute_causal_energy_gate(wt, T, min_gate=min_gate)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    wav_prot, _ = spec_tfm.inject_mel_perturbation_to_wav(wt, delta_full, use_exact_scipy_deemph=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t3 = time.perf_counter()

    dur_s = len(wav_24k) / 24000.0
    total_ms = (t3 - t0) * 1000.0
    pred_ms = (t2 - t1) * 1000.0
    return wav_prot.squeeze(0).cpu().numpy().astype(np.float32), {
        "audio_dur_s": round(dur_s, 3),
        "n_chunks": int(n_chunks),
        "predict_per_chunk_ms": round(pred_ms / max(n_chunks, 1), 2),
        "total_ms": round(total_ms, 2),
        "rtf": round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
    }
