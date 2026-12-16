"""
VSMask v2 Core Architecture & Loss Modules (Final Calibrated Mechanisms A, B, and C).

Strictly preserves VSMask's core predictive backbone:
  - Identical 8.39M VSMaskPredictiveNet (512x100 -> 512x32, 1.25s -> 0.4s causal forecast)
  - Identical 1.65s Universal Header + 0.4s Sliding Predictive Chunk streaming pipeline

Modularly controlled by boolean flags (serving Steps 2, 3, 4, and 5 uniformly):
  - Mechanism A (`use_mech_a`):
      Co-phase Smooth Multiplicative Vocal-Tract Spectral Filter (inspired by VoiceBlock, NeurIPS 2022
      & AdvReverb, IEEE TIFS 2023) + Speaker-Stationary Base / Causal Predictive Residual decomposition
      (u_base(f) + VSMaskPredictiveNet) + 100% Causal Speech-Presence Room-Tone Pass-Through.
        * Physically eliminates silence/pause hiss & additive phase-magnitude inconsistency
        * Perturbation locks strictly to vocal harmonics -> resistant to Opus 16k/12k & MetricGAN+
  - Mechanism B (`use_mech_b`):
      100% Cloning-Model-Agnostic Timbre-Content Disentangled Guidance + Psychoacoustic Codec EoT
      (inspired by SpeechShield, IEEE/IFIP DSN 2026 & SafeSpeech, USENIX Security 2025):
        1. Frozen Universal Foundation SSL Model (WavLM-Base+, 16 kHz raw waveform):
           cone-normalized timbre disruption + Layer-11 phonetic/semantic content guard (keeps WER ~0-2%)
        2. Pure DSP Acoustic Vocal-Tract Loss: liftered 80-7600 Hz MFCC + F1-F4 Formant SFM
        3. Gentle Multi-Resolution STFT perceptual smoothness guard (prevents comb ringing)
        4. Psychoacoustic Codec EoT (16k/12k bandwidth limit + differentiable STFT soft-thresholding)
      STRICT BLACK-BOX RULE: OpenVoice V2 (2024), NaturalSpeech 3 FACodec (2024), AutoVC (2019),
      and SpeechBrain ECAPA-TDNN are 100% EXCLUDED from training!
  - Mechanism C (`use_mech_c`):
      Closed-Form Diagonal Bhattacharyya Cohort Divergence D_B(Q || P) (inspired by NaVo, Interspeech 2026)
      against opposite-gender speaker cohorts across WavLM, AdaIN, and DSP cepstrum spaces.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from constraints import AdaINSpectralTransform
from predictive_net import VSMaskPredictiveNet
from protect_audio import save_vsmask_checkpoint
from target_models import AdaINVCWrapper
from train_header import HEADER_FRAMES, HEADER_SAMPLES, load_trimmed_24k
from train_predictive import IN_FRAMES, OUT_FRAMES
from wavlm_ssl_guide import WavLMFoundationGuide


# =============================================================================
# Mechanism A: Co-Phase Smooth Multiplicative Vocal-Tract Spectral Filter
# =============================================================================

class MultiplicativeSpectralFilter(nn.Module):
    """
    Isomorphic replacement for VSMask's additive Mel perturbation operator.
    Pure co-phase multiplicative filtering (warp_pct=0.0 avoids phase-vocoder buzz)
    with smooth vocal-tract bandwidth (smooth_freq_k=9), per-frame RMS preservation,
    and 100% causal speech-presence room-tone pass-through (zero lookahead).
    """

    def __init__(
        self,
        sr: int = 24000,
        n_fft: int = 2048,
        hop_length: int = 300,
        win_length: int = 1200,
        n_mels: int = 512,
        smooth_freq_k: int = 9,
        smooth_time_k: int = 5,
    ):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.smooth_freq_k = smooth_freq_k
        self.smooth_time_k = smooth_time_k

        hann = librosa.filters.get_window("hann", win_length, fftbins=True)
        hann_padded = librosa.util.pad_center(hann, size=n_fft).astype(np.float32)
        self.register_buffer("window", torch.from_numpy(hann_padded))

        mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels).astype(np.float32)
        m2l = mel_basis.T  # (1025, 512)
        row_sum = m2l.sum(axis=1, keepdims=True)
        m2l_norm = np.where(row_sum > 1e-8, m2l / np.maximum(row_sum, 1e-8), 0.0).astype(np.float32)
        self.register_buffer("mel_to_lin", torch.from_numpy(m2l_norm))

        # Universal vocal-tract passband taper (concentrates authority in 150-7200 Hz)
        lin_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float32)
        taper = np.ones_like(lin_freqs)
        taper[lin_freqs < 80.0] = 0.0
        ramp_low = (lin_freqs >= 80.0) & (lin_freqs < 160.0)
        taper[ramp_low] = (lin_freqs[ramp_low] - 80.0) / 80.0
        ramp_high = (lin_freqs > 7200.0) & (lin_freqs <= 9000.0)
        taper[ramp_high] = 1.0 - 0.7 * (lin_freqs[ramp_high] - 7200.0) / 1800.0
        taper[lin_freqs > 9000.0] = 0.3
        self.register_buffer("freq_taper", torch.from_numpy(taper).view(1, -1, 1))

        kf = self._make_gauss_1d(smooth_freq_k, sigma=max(1.2, smooth_freq_k / 3.8))
        kt = self._make_gauss_1d(smooth_time_k, sigma=max(0.8, smooth_time_k / 3.5))
        self.register_buffer("kf", kf.view(1, 1, smooth_freq_k, 1))
        self.register_buffer("kt", kt.view(1, 1, 1, smooth_time_k))

        # Precompute 0.6s causal EMA kernel for room-tone pass-through
        k_ema = 48
        k_idx = torch.arange(k_ema, dtype=torch.float32)
        w_ema = 0.05 * ((1.0 - 0.05) ** k_idx)
        w_ema = (w_ema / w_ema.sum()).flip(0).view(1, 1, k_ema)
        self.register_buffer("w_ema", w_ema)
        self.k_ema = k_ema

    @staticmethod
    def _make_gauss_1d(k: int, sigma: float) -> torch.Tensor:
        x = torch.arange(k, dtype=torch.float32) - (k - 1) / 2.0
        g = torch.exp(-0.5 * (x / sigma) ** 2)
        return g / g.sum()

    def smooth_control(self, u_mel: torch.Tensor) -> torch.Tensor:
        x = u_mel.unsqueeze(1)
        pf = self.smooth_freq_k // 2
        pt = self.smooth_time_k // 2
        x = F.conv2d(F.pad(x, (0, 0, pf, pf), mode="replicate"), self.kf)
        if x.shape[-1] >= self.smooth_time_k:
            x = F.conv2d(F.pad(x, (pt, pt, 0, 0), mode="replicate"), self.kt)
        return x.squeeze(1)

    def apply_filter(
        self,
        wav: torch.Tensor,
        u_mel: torch.Tensor,
        alpha_db: float = 12.0,
        preserve_frame_rms: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N = wav.shape
        spec = torch.stft(
            wav, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.window, center=True, pad_mode="constant", return_complex=True,
        )
        T = spec.shape[-1]
        mag2 = spec.real.pow(2) + spec.imag.pow(2)

        # 100% causal speech-presence weight (0 in room-tone silence -> H=1 exact pass-through)
        frame_e = mag2.mean(dim=1, keepdim=True)
        e_ref = F.conv1d(F.pad(frame_e, (self.k_ema - 1, 0), mode="replicate"), self.w_ema).clamp(min=1e-5)
        presence = torch.clamp((torch.sqrt(frame_e / (e_ref + 1e-8)) - 0.15) / 0.35, 0.0, 1.0)

        if u_mel.shape[-1] < T:
            u_full = F.pad(u_mel, (0, T - u_mel.shape[-1]), mode="replicate")
        else:
            u_full = u_mel[..., :T]

        u_smooth = self.smooth_control(torch.clamp(u_full, -1.0, 1.0))
        g_lin = torch.matmul(self.mel_to_lin, u_smooth) * self.freq_taper * presence

        alpha_neper = alpha_db * (math.log(10.0) / 20.0)
        H = torch.exp(torch.clamp(alpha_neper * g_lin, min=-alpha_neper * 1.25, max=alpha_neper * 1.25))

        if preserve_frame_rms:
            e_orig = mag2.sum(dim=1, keepdim=True)
            e_new = (mag2 * H.pow(2)).sum(dim=1, keepdim=True)
            rms_scale = torch.sqrt((e_orig + 1e-6) / (e_new + 1e-6))
            H = H * rms_scale

        # Pure co-phase multiplication: exact original complex phase preserved!
        spec_new = spec * H
        wav_prot = torch.istft(
            spec_new, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.window, center=True, length=N,
        )
        return torch.clamp(wav_prot, -1.0, 1.0), H


# =============================================================================
# Mechanism B: Pure DSP Vocal-Tract Acoustic Loss + MR-STFT + Psychoacoustic EoT
# =============================================================================

def mr_stft_perceptual_loss(wav_p: torch.Tensor, wav_r: torch.Tensor) -> torch.Tensor:
    """Standard Multi-Resolution STFT log-magnitude distance (VoiceBlock NeurIPS'22 / HiFi-GAN)."""
    loss = 0.0
    for n_fft, hop in [(512, 128), (1024, 256)]:
        win = torch.hann_window(n_fft, device=wav_p.device)
        sp = torch.stft(wav_p, n_fft, hop, window=win, return_complex=True).abs()
        sr = torch.stft(wav_r, n_fft, hop, window=win, return_complex=True).abs()
        sc = torch.norm(sr - sp, p="fro") / (torch.norm(sr, p="fro") + 1e-6)
        lm = F.l1_loss(torch.log(sp + 1e-5), torch.log(sr + 1e-5))
        loss = loss + 0.5 * (sc + 0.5 * lm)
    return loss * 0.5


class ModelAgnosticAcousticTimbreLoss(nn.Module):
    """
    100% Model-Agnostic Differentiable Vocal-Tract Acoustic Loss (80–7600 Hz):
      1. Liftered MFCC Timbre Shift (c1..c23 utterance-mean vocal-tract signature)
      2. Phonetic Articulation Dynamics Guard (frame-centered c1..c12)
      3. Core Formant-Band Spectral Flatness Perturbation (F1-F4: 300–6500 Hz, SpeechShield DSN'26)
    """

    def __init__(self, sr: int = 24000, n_fft: int = 2048, hop_length: int = 300, n_mels: int = 80, n_mfcc: int = 24):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc

        hann = torch.hann_window(1200)
        hann_pad = F.pad(hann, ((n_fft - 1200) // 2, n_fft - 1200 - (n_fft - 1200) // 2))
        self.register_buffer("window", hann_pad)

        mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=80.0, fmax=7600.0).astype(np.float32)
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb))

        k = np.arange(n_mfcc)[:, None]
        n = np.arange(n_mels)[None, :]
        dct = np.cos(np.pi * (n + 0.5) * k / n_mels).astype(np.float32)
        dct[0, :] *= np.sqrt(1.0 / n_mels)
        dct[1:, :] *= np.sqrt(2.0 / n_mels)
        self.register_buffer("dct_mat", torch.from_numpy(dct))

        lifter = np.ones(n_mfcc, dtype=np.float32)
        lifter[0] = 0.0
        self.register_buffer("timbre_weights", torch.from_numpy(lifter[1:]).view(1, -1))

        freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
        band_defs = [(300.0, 1000.0), (1000.0, 2300.0), (2300.0, 3800.0), (3800.0, 6500.0)]
        self.band_slices = []
        for lo, hi in band_defs:
            idx = np.where((freqs >= lo) & (freqs <= hi))[0]
            self.band_slices.append((int(idx[0]), int(idx[-1]) + 1))

    def extract_acoustic_features(self, wav_24k: torch.Tensor) -> Dict[str, torch.Tensor]:
        spec = torch.stft(
            wav_24k, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.window, center=True, pad_mode="constant", return_complex=True,
        )
        power = (spec.real.pow(2) + spec.imag.pow(2)).clamp(min=1e-10)
        frame_e = power.mean(dim=1, keepdim=True)
        e_med = frame_e.median(dim=-1, keepdim=True).values.clamp(min=1e-8)
        w_act = torch.sigmoid(4.0 * (torch.log10(frame_e + 1e-10) - torch.log10(e_med * 0.25 + 1e-10)))
        w_norm = w_act / (w_act.sum(dim=-1, keepdim=True) + 1e-6)

        mel_p = torch.matmul(self.mel_fb, power).clamp(min=1e-8)
        mfcc = torch.matmul(self.dct_mat, torch.log(mel_p))

        timbre_vec = (mfcc[:, 1:, :] * w_norm).sum(dim=-1) * self.timbre_weights
        phon_dyn = mfcc[:, 1:13, :] - (mfcc[:, 1:13, :] * w_norm).sum(dim=-1, keepdim=True)

        sfms, sub_ltas = [], []
        for s0, s1 in self.band_slices:
            bp = power[:, s0:s1, :]
            sfm_t = torch.exp(torch.log(bp).mean(dim=1)) / (bp.mean(dim=1) + 1e-10)
            sfms.append((sfm_t * w_norm.squeeze(1)).sum(dim=-1))
            sub_ltas.append((torch.log(bp.mean(dim=1) + 1e-10) * w_norm.squeeze(1)).sum(dim=-1))
        sfm_vec = torch.stack(sfms, dim=-1)
        ltas_vec = torch.stack(sub_ltas, dim=-1)
        ltas_rel = ltas_vec - ltas_vec.mean(dim=-1, keepdim=True)

        return {"timbre_vec": timbre_vec, "phon_dyn": phon_dyn, "w_norm": w_norm, "sfm_vec": sfm_vec, "ltas_rel": ltas_rel}

    def compute_target_stats(self, wav_paths: List[str | Path], device: torch.device, max_utts: int = 8) -> Dict[str, torch.Tensor]:
        tvecs, sfms, ltas = [], [], []
        with torch.no_grad():
            for p in wav_paths[:max_utts]:
                y = load_trimmed_24k(p, top_db=30)[: 24000 * 5]
                f = self.extract_acoustic_features(torch.from_numpy(y).unsqueeze(0).to(device))
                tvecs.append(f["timbre_vec"]); sfms.append(f["sfm_vec"]); ltas.append(f["ltas_rel"])
        return {
            "timbre_mean": torch.cat(tvecs, 0).mean(0, keepdim=True),
            "sfm_mean": torch.cat(sfms, 0).mean(0, keepdim=True),
            "ltas_mean": torch.cat(ltas, 0).mean(0, keepdim=True),
        }

    def forward(
        self,
        wav_prot: torch.Tensor,
        clean_feats: Dict[str, torch.Tensor],
        target_stats: Dict[str, torch.Tensor],
        w_cep: float = 1.0,
        w_sfm: float = 0.8,
        w_phon_keep: float = 0.15,
        cohort_dist: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pf = self.extract_acoustic_features(wav_prot)
        B = wav_prot.shape[0]
        tv_p = pf["timbre_vec"]
        tv_x = clean_feats["timbre_vec"].detach()

        if cohort_dist is not None:
            mu_P, var_P = cohort_dist
            loss_to_y = (0.125 * ((tv_p - mu_P).pow(2) / (var_P + 0.15))).mean()
        else:
            loss_to_y = F.smooth_l1_loss(tv_p, target_stats["timbre_mean"].expand(B, -1).detach())

        loss_from_x = F.relu(0.85 - F.smooth_l1_loss(tv_p, tv_x))
        loss_ltas = F.smooth_l1_loss(pf["ltas_rel"], target_stats["ltas_mean"].expand(B, -1).detach())
        l_cep = loss_to_y + 0.8 * loss_from_x + 0.4 * loss_ltas

        l_sfm = F.relu(0.08 - (pf["sfm_vec"] - clean_feats["sfm_vec"].detach()).abs()).mean()

        T_min = min(pf["phon_dyn"].shape[-1], clean_feats["phon_dyn"].shape[-1])
        w_t = clean_feats["w_norm"][..., :T_min].detach()
        l_phon = ((pf["phon_dyn"][..., :T_min] - clean_feats["phon_dyn"][..., :T_min].detach()).pow(2) * w_t).sum(dim=-1).mean()

        total = w_cep * l_cep + w_sfm * l_sfm + w_phon_keep * l_phon
        return total, {"l_cep": float(l_cep.item()), "l_sfm": float(l_sfm.item()), "l_phon": float(l_phon.item())}


class PsychoacousticCodecEoT(nn.Module):
    """Differentiable Channel & Codec EoT (16k/12k bandwidth limit + Opus soft-thresholding proxy)."""

    def __init__(self, device: torch.device, n_fft: int = 1024, hop_length: int = 256):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft, device=device))
        self.down16 = torchaudio.transforms.Resample(24000, 16000).to(device)
        self.up16 = torchaudio.transforms.Resample(16000, 24000).to(device)
        self.down12 = torchaudio.transforms.Resample(24000, 12000).to(device)
        self.up12 = torchaudio.transforms.Resample(12000, 24000).to(device)

    def forward(self, wav_24k: torch.Tensor, rng: np.random.RandomState, allow_crop: bool = False) -> torch.Tensor:
        y = wav_24k
        B, N = y.shape
        r_bw = rng.rand()
        if r_bw < 0.45:
            y = self.up16(self.down16(y))
        elif r_bw < 0.80:
            y = self.up12(self.down12(y))
        if y.shape[-1] > N:
            y = y[..., :N]
        elif y.shape[-1] < N:
            y = F.pad(y, (0, N - y.shape[-1]))

        if rng.rand() < 0.70:
            spec = torch.stft(y, n_fft=self.n_fft, hop_length=self.hop_length, window=self.window, center=True, return_complex=True)
            mag = spec.abs()
            phase = spec / mag.clamp(min=1e-8)
            thresh = float(rng.uniform(0.008, 0.028)) * mag.amax(dim=1, keepdim=True)
            y = torch.istft(F.relu(mag - thresh) * phase, n_fft=self.n_fft, hop_length=self.hop_length, window=self.window, center=True, length=N)

        if rng.rand() < 0.50:
            y = y + torch.randn_like(y) * float(rng.uniform(0.001, 0.004))
        if rng.rand() < 0.50:
            y = y * float(rng.uniform(0.85, 1.15))
        return torch.clamp(y, -1.0, 1.0)


# =============================================================================
# Mechanism C: Closed-Form Bhattacharyya Cohort Distribution Divergence
# =============================================================================

def compute_cohort_gaussian_stats(
    adain: AdaINVCWrapper,
    wavlm: Optional[WavLMFoundationGuide],
    spec_tfm: AdaINSpectralTransform,
    acoustic_loss: Optional[ModelAgnosticAcousticTimbreLoss],
    cohort_paths_list: List[List[str | Path]],
    device: torch.device,
    shrinkage: float = 0.08,
) -> Dict[str, torch.Tensor]:
    """
    Compute opposite-gender speaker cohort Gaussian statistics N(mu_P, Sigma_P)
    in AdaIN (and optional WavLM / DSP Acoustic Timbre) spaces.
    """
    ad_embs, wl_embs, ac_vecs = [], [], []
    with torch.no_grad():
        for spk_paths in cohort_paths_list:
            s_ad, s_wl, s_ac = [], [], []
            for p in spk_paths[:3]:
                y = load_trimmed_24k(p, top_db=30)[: 24000 * 4]
                wt = torch.from_numpy(y).unsqueeze(0).to(device)
                mel, _, _ = spec_tfm.wav_to_raw_mel(wt)
                s_ad.append(F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel), dim=-1))
                if wavlm is not None:
                    ew, _ = wavlm.forward_24k(wt)
                    s_wl.append(ew)
                if acoustic_loss is not None:
                    s_ac.append(acoustic_loss.extract_acoustic_features(wt)["timbre_vec"])
            ad_embs.append(F.normalize(torch.cat(s_ad, 0).mean(0, keepdim=True), dim=-1))
            if s_wl:
                wl_embs.append(F.normalize(torch.cat(s_wl, 0).mean(0, keepdim=True), dim=-1))
            if s_ac:
                ac_vecs.append(torch.cat(s_ac, 0).mean(0, keepdim=True))

    def _stats(M: torch.Tensor):
        mu = M.mean(dim=0, keepdim=True)
        var = M.var(dim=0, keepdim=True, unbiased=True) + shrinkage * M.var().clamp(min=1e-4)
        return mu.detach(), var.detach()

    ad_mu, ad_var = _stats(torch.cat(ad_embs, 0))
    out = {"adain_mu": ad_mu, "adain_var": ad_var}
    if wl_embs:
        out["wavlm_mu"], out["wavlm_var"] = _stats(torch.cat(wl_embs, 0))
    if ac_vecs:
        out["acoustic_mu"], out["acoustic_var"] = _stats(torch.cat(ac_vecs, 0))
    return out


def bhattacharyya_cone_loss(
    ep: torch.Tensor,
    ex: torch.Tensor,
    mu_p: torch.Tensor,
    var_p: torch.Tensor,
    lam: float = 1.3,
    gap_min: float = 0.12,
) -> torch.Tensor:
    """
    Closed-form diagonal Bhattacharyya / Mahalanobis pull into opposite-gender cohort N(mu_p, var_p)
    normalized by clean cone separation, plus strong push away from victim embedding ex.
    """
    mu_unit = F.normalize(mu_p, dim=-1)
    xy = F.cosine_similarity(ex, mu_unit, dim=-1).detach()
    gap = torch.clamp(1.0 - xy, min=gap_min)

    # Anisotropic Mahalanobis pull emphasizing high-discriminability dimensions (small cohort variance)
    inv_w = 1.0 / (var_p + 0.5 * var_p.mean().clamp(min=1e-4))
    inv_w = inv_w / inv_w.mean()  # normalize mean weight to 1.0 for exact scale parity with single-point cone loss
    d_bhat = ((ep - mu_unit).pow(2) * inv_w).sum(dim=-1) * 0.5

    d_push = F.cosine_similarity(ep, ex, dim=-1) - xy
    return ((d_bhat + lam * d_push) / gap).mean()


# =============================================================================
# Unified V2 Streaming Protection, Checkpoint Save/Load, & Trainer
# =============================================================================

def save_v2_checkpoint(
    path: str | Path,
    net: VSMaskPredictiveNet,
    u_header: torch.Tensor,
    u_base: torch.Tensor,
    meta: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "net_state_dict": net.state_dict(),
            "delta_h": u_header.detach().cpu(),
            "u_base": u_base.detach().cpu(),
            "meta": meta,
        },
        str(path),
    )


def load_v2_checkpoint(path: str | Path, device: str | torch.device = "cuda") -> Tuple[VSMaskPredictiveNet, torch.Tensor, torch.Tensor, dict]:
    dev = torch.device(device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(str(path), map_location=dev, weights_only=False)
    meta = ckpt["meta"]
    net = VSMaskPredictiveNet(
        n_mels=meta.get("n_mels", 512),
        in_frames=meta.get("in_frames", IN_FRAMES),
        out_frames=meta.get("out_frames", OUT_FRAMES),
    ).to(dev)
    net.load_state_dict(ckpt["net_state_dict"])
    net.eval()
    u_h = ckpt["delta_h"].to(dev)
    u_base = ckpt.get("u_base", torch.zeros(1, 512, 1)).to(dev)
    return net, u_h, u_base, meta


def build_v2_control_map(
    net: VSMaskPredictiveNet,
    mel_clean: torch.Tensor,
    u_header: torch.Tensor,
    u_base: torch.Tensor,
    use_base_decomp: bool = True,
    use_header: bool = True,
) -> torch.Tensor:
    _, F_dim, T = mel_clean.shape
    device = mel_clean.device
    h_len = min(T, HEADER_FRAMES)
    parts = [torch.clamp(u_header[..., :h_len], -1.0, 1.0) if use_header else torch.zeros(1, F_dim, h_len, device=device)]
    if T > HEADER_FRAMES:
        rem = T - HEADER_FRAMES
        nc = (rem + OUT_FRAMES - 1) // OUT_FRAMES
        wins = [
            mel_clean[..., k * OUT_FRAMES : k * OUT_FRAMES + IN_FRAMES]
            if k * OUT_FRAMES + IN_FRAMES <= T
            else F.pad(mel_clean[..., k * OUT_FRAMES : T], (0, k * OUT_FRAMES + IN_FRAMES - T), mode="replicate")
            for k in range(nc)
        ]
        u_dyn = net(torch.cat(wins, 0).unsqueeze(1)).squeeze(1)
        u_tail = u_dyn.permute(1, 0, 2).reshape(1, F_dim, nc * OUT_FRAMES)[..., :rem]
        if use_base_decomp:
            parts.append(torch.tanh(u_base + 0.8 * u_tail))
        else:
            parts.append(u_tail)
    return torch.cat(parts, dim=-1)


def apply_v2_operator(
    wav: torch.Tensor,
    u_full: torch.Tensor,
    spec_tfm: AdaINSpectralTransform,
    mult_filter: MultiplicativeSpectralFilter,
    use_mech_a: bool,
    eps: float = 0.10,
    alpha_db: float = 12.0,
) -> torch.Tensor:
    if use_mech_a:
        wav_prot, _ = mult_filter.apply_filter(wav, u_full, alpha_db=alpha_db, preserve_frame_rms=True)
        return wav_prot
    delta_full = spec_tfm.constrain_perturbation(torch.clamp(u_full, -1.0, 1.0), eps=eps, weighted=True)
    wav_prot, _ = spec_tfm.inject_mel_perturbation_to_wav(wav, delta_full)
    return wav_prot


@torch.no_grad()
def protect_waveform_v2(
    wav_24k: np.ndarray,
    net: VSMaskPredictiveNet,
    u_header: torch.Tensor,
    u_base: torch.Tensor,
    spec_tfm: AdaINSpectralTransform,
    mult_filter: MultiplicativeSpectralFilter,
    use_mech_a: bool = True,
    use_base_decomp: bool = True,
    eps: float = 0.10,
    alpha_db: float = 12.0,
    use_instant_fallback: bool = False,
    fallback_strength: float = 0.75,
) -> Tuple[np.ndarray, Dict[str, float]]:
    device = u_header.device
    net.eval()
    wt = torch.from_numpy(wav_24k.astype(np.float32)).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    mel_clean, _, _ = spec_tfm.wav_to_raw_mel(wt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    _, F_dim, T = mel_clean.shape
    n_chunks = 0
    h_len = min(T, HEADER_FRAMES)
    parts = [torch.clamp(u_header[..., :h_len], -1.0, 1.0)]

    if T > HEADER_FRAMES:
        rem = T - HEADER_FRAMES
        n_chunks = (rem + OUT_FRAMES - 1) // OUT_FRAMES
        tail_chunks = []
        if use_instant_fallback:
            x = wt.unsqueeze(1)
            rms = torch.sqrt(F.avg_pool1d(F.pad(x * x, (1199, 0)), kernel_size=1200, stride=300) + 1e-10).squeeze()
            med_rms = float(torch.median(rms).item())
            u_profile = torch.tanh(u_base).expand(1, F_dim, OUT_FRAMES) if use_base_decomp else u_header.mean(dim=-1, keepdim=True).expand(1, F_dim, OUT_FRAMES)

        for k in range(n_chunks):
            st = k * OUT_FRAMES
            ed = st + IN_FRAMES
            win = (mel_clean[..., st:ed] if ed <= T else F.pad(mel_clean[..., st:T], (0, ed - T), mode="replicate")).unsqueeze(1)
            u_dyn = net(win).squeeze(1)  # (1, 512, 32)
            u_chunk = torch.tanh(u_base + 0.8 * u_dyn) if use_base_decomp else u_dyn

            if use_instant_fallback:
                hist_rms = rms[st : min(ed, len(rms))]
                active_frac = float((hist_rms > max(0.01, 0.35 * med_rms)).float().mean().item()) if len(hist_rms) > 0 else 0.0
                if active_frac < 0.35:
                    blend = fallback_strength * (1.0 - active_frac / 0.35)
                    u_chunk = (1.0 - blend) * u_chunk + blend * u_profile
            tail_chunks.append(u_chunk)
        parts.append(torch.cat(tail_chunks, dim=-1)[..., :rem])

    u_full = torch.cat(parts, dim=-1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    wav_prot = apply_v2_operator(wt, u_full, spec_tfm, mult_filter, use_mech_a=use_mech_a, eps=eps, alpha_db=alpha_db)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t3 = time.perf_counter()

    dur_s = len(wav_24k) / 24000.0
    total_ms = (t3 - t0) * 1000.0
    timing = {
        "audio_dur_s": round(dur_s, 3),
        "n_chunks": int(n_chunks),
        "preprocess_ms": round((t1 - t0) * 1000.0, 2),
        "predict_per_chunk_ms": round(((t2 - t1) * 1000.0) / max(n_chunks, 1), 2),
        "reconstruct_ms": round((t3 - t2) * 1000.0, 2),
        "total_ms": round(total_ms, 2),
        "rtf": round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
    }
    return wav_prot.squeeze(0).cpu().numpy().astype(np.float32), timing


def train_vsmask_v2(
    adain: AdaINVCWrapper,
    wavlm: WavLMFoundationGuide,
    spec_tfm: AdaINSpectralTransform,
    mult_filter: MultiplicativeSpectralFilter,
    acoustic_loss: ModelAgnosticAcousticTimbreLoss,
    codec_eot: PsychoacousticCodecEoT,
    victim_train_paths: List[str | Path],
    target_paths: List[str | Path],
    ckpt_path: Path,
    meta_base: dict,
    use_mech_a: bool = True,
    use_mech_b: bool = True,
    use_mech_c: bool = False,
    use_adain_compass: bool = True,
    cohort_stats: Optional[Dict[str, torch.Tensor]] = None,
    eps: float = 0.10,
    alpha_db: float = 12.0,
    w_adain: float = 1.2,
    w_wavlm: float = 2.2,
    w_c11: float = 2.2,
    w_acoustic: float = 0.4,
    w_mr_stft: float = 0.35,
    w_smooth: float = 0.06,
    header_steps: int = 80,
    pred_epochs: int = 22,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[VSMaskPredictiveNet, torch.Tensor, torch.Tensor, dict]:
    """
    Unified VSMask v2 Trainer (ZERO modern test cloning examiners in training!).
    """
    device = spec_tfm.window.device
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    # Target centroids (AdaIN 2019 + optional WavLM-Base+ SSL + Pure DSP Acoustic)
    need_wavlm = bool(use_mech_b and w_wavlm > 0)
    with torch.no_grad():
        ad_ts, wl_ts = [], []
        for p in target_paths[:5]:
            wt = torch.from_numpy(load_trimmed_24k(p, top_db=30)[: 24000 * 5]).unsqueeze(0).to(device)
            mel, _, _ = spec_tfm.wav_to_raw_mel(wt)
            ad_ts.append(F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel), dim=-1))
            if need_wavlm and wavlm is not None:
                ew, _ = wavlm.forward_24k(wt)
                wl_ts.append(ew)
        e_ad_y = F.normalize(torch.cat(ad_ts, 0).mean(0, keepdim=True), dim=-1)
        e_wl_y = F.normalize(torch.cat(wl_ts, 0).mean(0, keepdim=True), dim=-1) if wl_ts else None
    tgt_ac_stats = acoustic_loss.compute_target_stats(target_paths, device, max_utts=8) if (use_mech_b and w_acoustic > 0) else None
    ac_cohort = (cohort_stats["acoustic_mu"], cohort_stats["acoustic_var"]) if (use_mech_c and cohort_stats is not None and "acoustic_mu" in cohort_stats) else None

    def _compute_branch_loss(w_in, w_ref, ea_x, ew_x, cw_x, ac_x, u_ctrl, check_percep: bool = True):
        B = w_in.shape[0]
        tot = torch.tensor(0.0, device=device)
        wl_cos = float("nan")
        ad_cos = float("nan")

        if use_adain_compass:
            mp, _, _ = spec_tfm.wav_to_raw_mel(w_in)
            ep_ad = F.normalize(adain.extract_speaker_embedding_from_raw_mel(mp), dim=-1)
            if use_mech_c and cohort_stats is not None:
                l_ad = bhattacharyya_cone_loss(ep_ad, ea_x, cohort_stats["adain_mu"], cohort_stats["adain_var"], lam=1.2, gap_min=0.15)
            else:
                ey_a = e_ad_y.expand(B, -1)
                xy_a = F.cosine_similarity(ea_x, ey_a, dim=-1).detach()
                gap_a = torch.clamp(1.0 - xy_a, min=0.15)
                l_ad = (((1.0 - F.cosine_similarity(ep_ad, ey_a, dim=-1)) + 1.2 * (F.cosine_similarity(ep_ad, ea_x, dim=-1) - xy_a)) / gap_a).mean()
            tot = tot + w_adain * l_ad
            ad_cos = float(F.cosine_similarity(ep_ad, ea_x, dim=-1).mean().item())

        if use_mech_b:
            if w_wavlm > 0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ew_p, cw_p = wavlm.forward_24k(w_in)
                ew_p = ew_p.float()
                cw_p = cw_p.float()
                if use_mech_c and cohort_stats is not None:
                    l_wl = bhattacharyya_cone_loss(ew_p, ew_x, cohort_stats["wavlm_mu"], cohort_stats["wavlm_var"], lam=1.4, gap_min=0.10)
                else:
                    ey_w = e_wl_y.expand(B, -1)
                    xy_w = F.cosine_similarity(ew_x, ey_w, dim=-1).detach()
                    gap_w = torch.clamp(1.0 - xy_w, min=0.10)
                    cos_wx = F.cosine_similarity(ew_p, ew_x, dim=-1)
                    cos_wy = F.cosine_similarity(ew_p, ey_w, dim=-1)
                    pull_w = F.relu((1.0 - cos_wy) - 0.12)
                    push_w = F.relu(cos_wx - (xy_w - 0.12))
                    l_wl = ((pull_w + 1.4 * push_w) / gap_w).mean()
                tot = tot + w_wavlm * l_wl
                wl_cos = float(F.cosine_similarity(ew_p, ew_x, dim=-1).mean().item())

                if check_percep and w_c11 > 0:
                    Tc = min(cw_p.shape[1], cw_x.shape[1])
                    c11_sim = F.cosine_similarity(cw_p[:, :Tc], cw_x[:, :Tc], dim=-1).mean()
                    tot = tot + w_c11 * (1.0 - c11_sim)

            if w_acoustic > 0:
                l_ac, _ = acoustic_loss(w_in, ac_x, tgt_ac_stats, w_cep=1.0, w_sfm=0.8, w_phon_keep=0.15, cohort_dist=ac_cohort)
                tot = tot + w_acoustic * l_ac

            if check_percep and w_mr_stft > 0 and use_mech_a:
                tot = tot + w_mr_stft * mr_stft_perceptual_loss(w_in, w_ref)

        if w_smooth > 0 and use_mech_a:
            tv = (u_ctrl[..., 1:] - u_ctrl[..., :-1]).pow(2).mean() + 0.5 * (u_ctrl[:, 1:, :] - u_ctrl[:, :-1, :]).pow(2).mean()
            tot = tot + w_smooth * tv

        return tot, wl_cos, ad_cos

    # Preload Header Clips & Full Training Utterances
    hdr_wavs, hdr_ea, hdr_ew, hdr_cw, hdr_ac = [], [], [], [], []
    train_items = []
    with torch.no_grad():
        for p in victim_train_paths:
            y = load_trimmed_24k(p, top_db=30)
            y_pad = np.pad(y, (0, max(0, HEADER_SAMPLES - len(y))))
            wt_h = torch.from_numpy(y_pad[:HEADER_SAMPLES]).unsqueeze(0).to(device)
            mel_h, _, _ = spec_tfm.wav_to_raw_mel(wt_h)
            if mel_h.shape[-1] >= HEADER_FRAMES:
                hdr_wavs.append(wt_h)
                hdr_ea.append(F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel_h), dim=-1))
                if need_wavlm and wavlm is not None:
                    ew_h, cw_h = wavlm.forward_24k(wt_h)
                else:
                    ew_h, cw_h = torch.zeros(1, 1, device=device), torch.zeros(1, 1, 1, device=device)
                hdr_ew.append(ew_h); hdr_cw.append(cw_h)
                hdr_ac.append(acoustic_loss.extract_acoustic_features(wt_h) if (use_mech_b and w_acoustic > 0) else {})

            if len(y) >= (HEADER_FRAMES + OUT_FRAMES) * 300:
                wt = torch.from_numpy(y[: 24000 * 4]).unsqueeze(0).to(device)
                mel, _, _ = spec_tfm.wav_to_raw_mel(wt)
                if mel.shape[-1] >= HEADER_FRAMES + OUT_FRAMES:
                    ea = F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel), dim=-1)
                    if need_wavlm and wavlm is not None:
                        ew, cw = wavlm.forward_24k(wt)
                    else:
                        ew, cw = None, None
                    acf = acoustic_loss.extract_acoustic_features(wt) if (use_mech_b and w_acoustic > 0) else {}
                    wt_t = wt[..., HEADER_SAMPLES:] if wt.shape[-1] > HEADER_SAMPLES + 4800 else wt
                    mel_t, _, _ = spec_tfm.wav_to_raw_mel(wt_t)
                    ea_t = F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel_t), dim=-1)
                    if need_wavlm and wavlm is not None:
                        ew_t, cw_t = wavlm.forward_24k(wt_t)
                    else:
                        ew_t, cw_t = None, None
                    ac_t = acoustic_loss.extract_acoustic_features(wt_t) if (use_mech_b and w_acoustic > 0) else {}
                    train_items.append((wt, mel, ea, ew, cw, acf, ea_t, ew_t, cw_t, ac_t))

    all_hw = torch.cat(hdr_wavs, 0)
    all_hea = torch.cat(hdr_ea, 0)
    all_hew = torch.cat(hdr_ew, 0)
    all_hcw = torch.cat(hdr_cw, 0)

    # -------------------------------------------------------------------------
    # Stage A: Batched 1.65s Universal Header + Stationary Base u_base(f)
    # -------------------------------------------------------------------------
    use_base_decomp = use_mech_a
    u_base = nn.Parameter(torch.zeros(1, 512, 1, device=device)) if use_base_decomp else torch.zeros(1, 512, 1, device=device)
    u_hdr_raw = nn.Parameter(torch.zeros(1, 512, HEADER_FRAMES, device=device).uniform_(-0.1, 0.1))
    hdr_params = [{"params": [u_hdr_raw], "lr": 0.08}]
    if use_base_decomp:
        hdr_params.append({"params": [u_base], "lr": 0.10})
    opt_h = torch.optim.Adam(hdr_params)
    sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=header_steps, eta_min=0.01)

    for step in range(1, header_steps + 1):
        idxs = rng.choice(len(hdr_wavs), size=min(4, len(hdr_wavs)), replace=False)
        it = torch.from_numpy(idxs).long().to(device)
        b_w, b_ea, b_ew, b_cw = all_hw[it], all_hea[it], all_hew[it], all_hcw[it]
        b_ac = {k: torch.cat([hdr_ac[int(j)][k] for j in idxs], 0) for k in ["timbre_vec", "phon_dyn", "w_norm", "sfm_vec", "ltas_rel"]} if (use_mech_b and w_acoustic > 0) else {}
        opt_h.zero_grad()
        u_h = torch.tanh(u_base + u_hdr_raw) if use_base_decomp else torch.tanh(u_hdr_raw)
        wp_h = apply_v2_operator(b_w, u_h.expand(len(idxs), -1, -1), spec_tfm, mult_filter, use_mech_a, eps=eps, alpha_db=alpha_db)
        lc, wx, ax = _compute_branch_loss(wp_h, b_w, b_ea, b_ew, b_cw, b_ac, u_h, check_percep=True)
        if use_mech_b:
            wp_e = codec_eot(wp_h, rng, allow_crop=False)
            le, _, _ = _compute_branch_loss(wp_e, b_w, b_ea, b_ew, b_cw, b_ac, u_h, check_percep=False)
            loss = 0.5 * lc + 0.5 * le
        else:
            loss = lc
        loss.backward()
        opt_h.step()
        sch_h.step()
        if verbose and step in (1, header_steps):
            print(f"    [v2-Hdr {step:2d}/{header_steps}] wl_x={wx:.3f} ad_x={ax:.3f} ({time.time()-t0:.1f}s)", flush=True)

    u_h_fixed = (torch.tanh(u_base + u_hdr_raw) if use_base_decomp else torch.tanh(u_hdr_raw)).detach()
    u_base_fixed = u_base.detach()

    # -------------------------------------------------------------------------
    # Stage B: Identical 8.39M Table 4 Real-Time PredictiveNet
    # -------------------------------------------------------------------------
    net = VSMaskPredictiveNet(512, IN_FRAMES, OUT_FRAMES).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pred_epochs, eta_min=lr * 0.08)

    for ep in range(1, pred_epochs + 1):
        net.train()
        order = rng.permutation(len(train_items))
        wxs, axs = [], []
        for step_i, idx in enumerate(order):
            wt, mel_c, ea, ew, cw, acf, ea_t, ew_t, cw_t, ac_t = train_items[idx]
            opt.zero_grad()
            u_full = build_v2_control_map(net, mel_c, u_h_fixed, u_base_fixed, use_base_decomp=use_base_decomp, use_header=True)
            wp = apply_v2_operator(wt, u_full, spec_tfm, mult_filter, use_mech_a, eps=eps, alpha_db=alpha_db)
            lc, wx, ax = _compute_branch_loss(wp, wt, ea, ew, cw, acf, u_full, check_percep=True)
            if use_mech_b:
                wp_e = codec_eot(wp, rng, allow_crop=False)
                le, _, _ = _compute_branch_loss(wp_e, wt, ea, ew, cw, acf, u_full, check_percep=False)
                loss = 0.5 * lc + 0.5 * le
            else:
                loss = lc
            if wp.shape[-1] > HEADER_SAMPLES + 4800 and (step_i % 2 == 0):
                lt, _, _ = _compute_branch_loss(
                    wp[..., HEADER_SAMPLES:], wt[..., HEADER_SAMPLES:], ea_t, ew_t, cw_t, ac_t, u_full[..., HEADER_FRAMES:], check_percep=True
                )
                loss = loss + 0.6 * lt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if not math.isnan(wx): wxs.append(wx)
            if not math.isnan(ax): axs.append(ax)
        sch.step()
        if verbose and ep in (1, pred_epochs):
            wm = float(np.mean(wxs)) if wxs else float("nan")
            am = float(np.mean(axs)) if axs else float("nan")
            print(f"    [v2-Pred ep {ep:2d}/{pred_epochs}] wl_x={wm:.3f} ad_x={am:.3f} ({time.time()-t0:.1f}s)", flush=True)

    net.eval()
    elapsed = round(time.time() - t0, 1)
    meta = {
        **meta_base,
        "use_mech_a": use_mech_a,
        "use_mech_b": use_mech_b,
        "use_mech_c": use_mech_c,
        "use_adain_compass": use_adain_compass,
        "use_base_decomp": use_base_decomp,
        "eps": eps,
        "alpha_db": alpha_db,
        "smooth_freq_k": mult_filter.smooth_freq_k,
        "w_adain": w_adain,
        "w_wavlm": w_wavlm,
        "w_c11": w_c11,
        "w_acoustic": w_acoustic,
        "w_mr_stft": w_mr_stft,
        "elapsed_s": elapsed,
    }
    save_v2_checkpoint(ckpt_path, net, u_h_fixed, u_base_fixed, meta)
    if verbose:
        print(f"    -> Saved {ckpt_path.name} ({elapsed}s)", flush=True)
    return net, u_h_fixed, u_base_fixed, meta
