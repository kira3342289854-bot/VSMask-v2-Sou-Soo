"""
Exp 2 Step 3: Full 3x3 Cross-Model Transfer Matrix (Paper Table 2) &
3-Model In-Model Defense Comparison (Paper Figure 7).

Models covered (100% Paper coverage):
  1. AdaIN-VC (VCTK 48k -> 24k, 512-mel)
  2. AutoVC + HiFi-GAN (VCTK 48k -> 22.05k 80-mel GRU embedder / 16k VC)
  3. SV2TTS (LibriSpeech 16k + VCTK resampled 16k, 40-mel GE2E LSTM)

Architecture note:
  - Uses our exact same VSMask framework (Universal Header + PredictiveNet + ISO-226
    weighting + differentiable waveform projection) to train source VSMask models
    directly against:
      (a) AdaIN-VC (already trained for all 20 VCTK speakers in Step 1)
      (b) AutoVC   (trained on 6 VCTK speakers: 3M + 3F, 24kHz VSMask -> differentiable 22.05k GRU embedder)
      (c) SV2TTS   (trained on 6 LibriSpeech speakers: 3M + 3F for Fig. 7 in-model,
                    and 6 VCTK speakers: 3M + 3F for full 3x3 Table 2 transfer to AdaIN-VC & AutoVC!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from constraints import AdaINSpectralTransform
from predictive_net import VSMaskPredictiveNet
from protect_audio import (
    load_vsmask_checkpoint,
    protect_waveform_vsmask,
    save_vsmask_checkpoint,
)
from target_models import AdaINVCWrapper, AutoVCWrapper, ECAPAEvaluator, SV2TTSWrapper
from train_header import HEADER_FRAMES, HEADER_SAMPLES, load_trimmed_24k
from train_predictive import IN_FRAMES, OUT_FRAMES, build_streaming_perturbation

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ADAIN = PROJECT_ROOT / "code" / "checkpoints" / "exp2_vctk_eps015" / "iso"
CKPT_XMODEL = PROJECT_ROOT / "code" / "checkpoints" / "exp2_cross_model"
PROT_ADAIN_DIR = PROJECT_ROOT / "outputs" / "exp2_main" / "protected_wavs"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp2_main"

EPS = 0.15
TTS_PROMPTS = [
    "Please protect my voice from synthesis.",
    "Real time speech privacy is essential.",
]


# =============================================================================
# Differentiable Speaker Embedding Bridges for AutoVC (GRU) and SV2TTS (GE2E)
# =============================================================================
class DiffAutoVCEncoder(nn.Module):
    """Differentiable 24 kHz waveform -> 22.05 kHz 80-mel -> AutoVC GRU embedding (B, 256)."""

    def __init__(self, autovc: AutoVCWrapper, device: torch.device):
        super().__init__()
        self.sse = autovc.sse
        self.resampler = torchaudio.transforms.Resample(24000, 22050).to(device)
        stft_mod = autovc.sse.melspec_tfm.stft
        self.register_buffer("mel_basis", stft_mod.mel_basis.clone().to(device))
        self.register_buffer("window", torch.hann_window(1024, device=device))
        self.min_log = float(autovc.sse.hparams.min_log_value)

    def forward(self, wav_24k: torch.Tensor) -> torch.Tensor:
        y = self.resampler(wav_24k).clamp(-1.0, 1.0)
        spec = torch.stft(y, n_fft=1024, hop_length=256, win_length=1024, window=self.window, center=True, return_complex=True)
        mag = torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-10)
        mel = torch.matmul(self.mel_basis, mag)
        log_mel = torch.log(torch.clamp(mel, min=1e-5))  # (B, 80, T)
        normer = -self.min_log / 2.0
        x = (log_mel.transpose(1, 2) + normer) / normer  # (B, T, 80)
        # Disable cuDNN RNN optimization so backward works cleanly in eval mode
        with torch.backends.cudnn.flags(enabled=False):
            emb = self.sse.model(x)
        return F.normalize(emb, dim=-1)


class DiffSV2TTSEncoder(nn.Module):
    """Differentiable 24 kHz waveform -> 16 kHz 40-mel -> SV2TTS GE2E LSTM embedding (B, 256)."""

    def __init__(self, sv2tts: SV2TTSWrapper, device: torch.device):
        super().__init__()
        self.ge2e = sv2tts.speaker_encoder
        self.resampler = torchaudio.transforms.Resample(24000, 16000).to(device)
        mel_fb = librosa.filters.mel(sr=16000, n_fft=400, n_mels=40).astype(np.float32)
        self.register_buffer("mel_basis", torch.from_numpy(mel_fb).to(device))
        self.register_buffer("window", torch.hann_window(400, device=device))

    def forward(self, wav_24k: torch.Tensor) -> torch.Tensor:
        y = self.resampler(wav_24k)
        # Match RTVC volume normalization roughly (avoid div by 0)
        rms = torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + 1e-8)
        y = torch.clamp(y / (rms / 0.03162 + 1e-6), -1.0, 1.0)
        spec = torch.stft(y, n_fft=400, hop_length=160, win_length=400, window=self.window, center=True, return_complex=True)
        power = spec.real ** 2 + spec.imag ** 2
        mel = torch.matmul(self.mel_basis, power).transpose(1, 2)  # (B, T, 40)
        with torch.backends.cudnn.flags(enabled=False):
            emb = self.ge2e(mel)
        return F.normalize(emb, dim=-1)


def train_vsmask_for_encoder(
    enc_fn: nn.Module,
    spec_tfm: AdaINSpectralTransform,
    victim_train_paths: list[str],
    target_paths: list[str],
    ckpt_path: Path,
    meta_base: dict,
    eps: float = EPS,
    header_steps: int = 100,
    pred_epochs: int = 25,
    seed: int = 42,
) -> tuple[VSMaskPredictiveNet, torch.Tensor]:
    """Generic VSMask trainer (Header + Table 4 PredictiveNet) targeting any differentiable 24kHz speaker encoder."""
    device = next(spec_tfm.parameters()).device if list(spec_tfm.parameters()) else spec_tfm.window.device
    if ckpt_path.exists():
        net, dh, _ = load_vsmask_checkpoint(ckpt_path, device=device)
        print(f"  [SKIP] Loaded {ckpt_path}", flush=True)
        return net, dh

    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    # Target centroid
    t_embs = []
    with torch.no_grad():
        for p in target_paths[:5]:
            y = load_trimmed_24k(p, top_db=30)
            t_embs.append(enc_fn(torch.from_numpy(y).unsqueeze(0).to(device)))
    emb_target = F.normalize(torch.stack(t_embs, dim=0).mean(dim=0), dim=-1)  # (1, D)

    # 1. Train Universal Header (1.65s = 132 frames)
    clips_wav, clips_emb = [], []
    with torch.no_grad():
        for p in victim_train_paths:
            y = load_trimmed_24k(p, top_db=30)
            if len(y) < HEADER_SAMPLES:
                y = np.pad(y, (0, HEADER_SAMPLES - len(y)))
            seg = y[:HEADER_SAMPLES]
            wt = torch.from_numpy(seg).unsqueeze(0).to(device)
            clips_wav.append(wt)
            clips_emb.append(enc_fn(wt))
    all_wav = torch.cat(clips_wav, dim=0)
    all_emb = torch.cat(clips_emb, dim=0)
    n_clips = len(clips_wav)

    delta_h = torch.zeros(1, 512, HEADER_FRAMES, device=device).uniform_(-eps * 0.1, eps * 0.1)
    delta_h = spec_tfm.clamp_perturbation_(delta_h, eps=eps, weighted=True)
    step_size = eps * 0.08

    for step in range(1, header_steps + 1):
        idx = torch.from_numpy(rng.choice(n_clips, size=min(6, n_clips), replace=False)).long().to(device)
        b_wav, b_ex = all_wav[idx], all_emb[idx]
        b_ey = emb_target.expand(len(idx), -1)
        dvar = delta_h.detach().clone().requires_grad_(True)
        wav_p, _ = spec_tfm.inject_mel_perturbation_to_wav(b_wav, dvar.expand(len(idx), -1, -1))
        ep = enc_fn(wav_p)
        loss = F.mse_loss(ep, b_ey) - 1.0 * F.mse_loss(ep, b_ex)
        loss.backward()
        with torch.no_grad():
            lr_now = step_size * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / header_steps)))
            delta_h = spec_tfm.clamp_perturbation_(dvar - lr_now * dvar.grad.sign(), eps=eps, weighted=True)

    # 2. Train Predictive Network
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
            ex = enc_fn(wt)
            train_items.append((wt, mel, ex))

    net = VSMaskPredictiveNet(512, IN_FRAMES, OUT_FRAMES).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pred_epochs, eta_min=5e-5)

    for ep_i in range(1, pred_epochs + 1):
        net.train()
        for idx in rng.permutation(len(train_items)):
            wt, mel_clean, ex = train_items[idx]
            opt.zero_grad()
            dfull = build_streaming_perturbation(net, spec_tfm, mel_clean, delta_h, eps=eps, weighted=True, use_header=True)
            wav_p, _ = spec_tfm.inject_mel_perturbation_to_wav(wt, dfull)
            ep_emb = enc_fn(wav_p)
            loss = F.mse_loss(ep_emb, emb_target) - 1.0 * F.mse_loss(ep_emb, ex)
            if wav_p.shape[-1] > HEADER_SAMPLES + 16000:
                ep_tail = enc_fn(wav_p[:, HEADER_SAMPLES:])
                loss = loss + 0.5 * (F.mse_loss(ep_tail, emb_target) - 1.0 * F.mse_loss(ep_tail, ex))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sch.step()

    net.eval()
    meta = {**meta_base, "eps": eps, "weighted": True, "n_mels": 512, "in_frames": IN_FRAMES, "out_frames": OUT_FRAMES, "train_s": round(time.time() - t0, 1)}
    save_vsmask_checkpoint(ckpt_path, net, delta_h, meta)
    print(f"  [DONE] Trained {ckpt_path.name} in {meta['train_s']:.1f}s (loss={loss.item():.4f})", flush=True)
    return net, delta_h


def _agg(vals: list[float], k: float = 0.25) -> dict:
    a = np.array(vals, dtype=np.float64)
    return {"n": int(len(a)), "score": round(float(a.mean()), 4), "asr_pct": round(float((a > k).mean() * 100.0), 2)} if len(a) else {}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_XMODEL.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ecapa = ECAPAEvaluator()
    k = ecapa.default_threshold
    adain = AdaINVCWrapper()
    autovc = AutoVCWrapper()
    sv2tts = SV2TTSWrapper()
    spec_iso = AdaINSpectralTransform(use_iso226_weight=True).to(device)

    diff_autovc = DiffAutoVCEncoder(autovc, device).to(device).eval()
    diff_sv2tts = DiffSV2TTSEncoder(sv2tts, device).to(device).eval()

    # 6 balanced VCTK speakers (3M + 3F) for AutoVC & SV2TTS source VSMask training + full 3x3 matrix
    vctk_sub = splits["vctk"]["males"][:3] + splits["vctk"]["females"][:3]
    libri_sub = splits["librispeech"]["males"][:3] + splits["librispeech"]["females"][:3]

    # Enrollment embeddings
    v_enroll = {}
    for spk in splits["vctk"]["males"] + splits["vctk"]["females"]:
        embs = [ecapa.embed(p) for p in splits["vctk"]["speakers"][spk]["enroll"]]
        m = sum(embs) / len(embs)
        v_enroll[spk] = m / m.norm()

    l_enroll = {}
    for spk in libri_sub:
        embs = [ecapa.embed(p) for p in splits["librispeech"]["speakers"][spk]["enroll"]]
        m = sum(embs) / len(embs)
        l_enroll[spk] = m / m.norm()

    results = {"table2_matrix": {}, "figure7_in_model": {}}

    # =========================================================================
    # ROW 1: Source = AdaIN-VC (reuse all 20 VCTK speakers' protected wavs!)
    # =========================================================================
    print("\n=== Row 1: Source = AdaIN-VC -> Target = AutoVC (20 spks) & SV2TTS (6 spks) ===", flush=True)
    ad2av_raw, ad2av_prot = [], []
    for spk in splits["vctk"]["males"] + splits["vctk"]["females"]:
        info = splits["vctk"]["speakers"][spk]
        src_same = info["src_same_gender"]
        for i in range(2):  # 40 intra-gender pairs across 20 speakers
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]
            raw_p = PROT_ADAIN_DIR / spk / f"utt{i}_raw.wav"
            vm_p = PROT_ADAIN_DIR / spk / f"utt{i}_vsmask.wav"
            w_r, sr_av = autovc.convert(s_path, raw_p, None)
            w_p, _ = autovc.convert(s_path, vm_p, None)
            ad2av_raw.append(ecapa.similarity(w_r, v_enroll[spk], sr_a=sr_av))
            ad2av_prot.append(ecapa.similarity(w_p, v_enroll[spk], sr_a=sr_av))

    ad2sv_raw, ad2sv_prot = [], []
    for spk in vctk_sub:
        for i in range(2):  # 12 TTS samples across 6 VCTK speakers
            raw_p = PROT_ADAIN_DIR / spk / f"utt{i}_raw.wav"
            vm_p = PROT_ADAIN_DIR / spk / f"utt{i}_vsmask.wav"
            w_r, sr_sv = sv2tts.synthesize(TTS_PROMPTS[i % len(TTS_PROMPTS)], raw_p, None, seed=42 + i)
            w_p, _ = sv2tts.synthesize(TTS_PROMPTS[i % len(TTS_PROMPTS)], vm_p, None, seed=42 + i)
            ad2sv_raw.append(ecapa.similarity(w_r, v_enroll[spk], sr_a=sr_sv))
            ad2sv_prot.append(ecapa.similarity(w_p, v_enroll[spk], sr_a=sr_sv))

    results["table2_matrix"]["AdaIN-VC"] = {
        "to_AutoVC_raw": _agg(ad2av_raw, k),
        "to_AutoVC": _agg(ad2av_prot, k),
        "to_SV2TTS_raw": _agg(ad2sv_raw, k),
        "to_SV2TTS": _agg(ad2sv_prot, k),
    }
    print("  Row 1 (Source=AdaIN-VC):", json.dumps(results["table2_matrix"]["AdaIN-VC"]), flush=True)

    # =========================================================================
    # ROW 2: Source = AutoVC (train 6 VCTK speakers -> eval AutoVC, AdaIN-VC, SV2TTS)
    # =========================================================================
    print("\n=== Row 2: Train Source = AutoVC VSMask (6 VCTK spks) & Evaluate 3 Targets ===", flush=True)
    av_in_raw, av_in_prot, av2ad_prot, av2sv_prot = [], [], [], []
    for spk in vctk_sub:
        info = splits["vctk"]["speakers"][spk]
        trg_spk = info["target_opp_gender"]
        src_same = info["src_same_gender"]
        net_av, dh_av = train_vsmask_for_encoder(
            diff_autovc, spec_iso,
            info["train"], splits["vctk"]["speakers"][trg_spk]["train"],
            CKPT_XMODEL / f"autovc_{spk}.pt",
            {"source_model": "AutoVC", "speaker_id": spk, "target_speaker": trg_spk},
        )
        for i in range(4):  # 24 pairs for AutoVC & AdaIN-VC
            raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
            prot_24k, _ = protect_waveform_vsmask(raw_24k, net_av, dh_av, spec_iso, eps=EPS, weighted=True, mode="vsmask")
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]

            w_r, sr_av = autovc.convert(s_path, raw_24k, None, ref_sr=24000)
            w_p, _ = autovc.convert(s_path, prot_24k, None, ref_sr=24000)
            av_in_raw.append(ecapa.similarity(w_r, v_enroll[spk], sr_a=sr_av))
            av_in_prot.append(ecapa.similarity(w_p, v_enroll[spk], sr_a=sr_av))

            w_ad, sr_ad = adain.convert(s_path, prot_24k, None, ref_sr=24000, n_iter=60)
            av2ad_prot.append(ecapa.similarity(w_ad, v_enroll[spk], sr_a=sr_ad))

            if i < 2:  # 12 TTS samples
                w_sv, sr_sv = sv2tts.synthesize(TTS_PROMPTS[i % len(TTS_PROMPTS)], prot_24k, None, ref_sr=24000, seed=42 + i)
                av2sv_prot.append(ecapa.similarity(w_sv, v_enroll[spk], sr_a=sr_sv))

    results["figure7_in_model"]["AutoVC_raw"] = _agg(av_in_raw, k)
    results["figure7_in_model"]["AutoVC_vsmask"] = _agg(av_in_prot, k)
    results["table2_matrix"]["AutoVC"] = {
        "in_AutoVC": _agg(av_in_prot, k),
        "to_AdaIN-VC": _agg(av2ad_prot, k),
        "to_SV2TTS": _agg(av2sv_prot, k),
    }
    print("  Row 2 (Source=AutoVC):", json.dumps(results["table2_matrix"]["AutoVC"]), flush=True)

    # =========================================================================
    # ROW 3: Source = SV2TTS
    #   (a) LibriSpeech 16 kHz (6 spks) -> SV2TTS in-model (Paper Figure 7!)
    #   (b) VCTK 48k->24k (6 spks)      -> SV2TTS in-model + AdaIN-VC + AutoVC (Paper Table 2!)
    # =========================================================================
    print("\n=== Row 3a: Train Source = SV2TTS VSMask on LibriSpeech 16k (6 spks, Fig. 7) ===", flush=True)
    sv_ls_raw, sv_ls_prot = [], []
    for spk in libri_sub:
        info = splits["librispeech"]["speakers"][spk]
        trg_spk = info["target_opp_gender"]
        net_sv, dh_sv = train_vsmask_for_encoder(
            diff_sv2tts, spec_iso,
            info["train"], splits["librispeech"]["speakers"][trg_spk]["train"],
            CKPT_XMODEL / f"sv2tts_libri_{spk}.pt",
            {"source_model": "SV2TTS_Libri", "speaker_id": spk, "target_speaker": trg_spk},
        )
        for i in range(2):  # 12 TTS samples
            raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
            prot_24k, _ = protect_waveform_vsmask(raw_24k, net_sv, dh_sv, spec_iso, eps=EPS, weighted=True, mode="vsmask")
            w_r, sr_sv = sv2tts.synthesize(TTS_PROMPTS[i % len(TTS_PROMPTS)], raw_24k, None, ref_sr=24000, seed=42 + i)
            w_p, _ = sv2tts.synthesize(TTS_PROMPTS[i % len(TTS_PROMPTS)], prot_24k, None, ref_sr=24000, seed=42 + i)
            sv_ls_raw.append(ecapa.similarity(w_r, l_enroll[spk], sr_a=sr_sv))
            sv_ls_prot.append(ecapa.similarity(w_p, l_enroll[spk], sr_a=sr_sv))

    results["figure7_in_model"]["SV2TTS_Libri_raw"] = _agg(sv_ls_raw, k)
    results["figure7_in_model"]["SV2TTS_Libri_vsmask"] = _agg(sv_ls_prot, k)
    print("  Row 3a (SV2TTS LibriSpeech Fig 7):", json.dumps({"raw": _agg(sv_ls_raw, k), "vsmask": _agg(sv_ls_prot, k)}), flush=True)

    print("\n=== Row 3b: Train Source = SV2TTS VSMask on VCTK (6 spks) -> AdaIN-VC & AutoVC (Table 2) ===", flush=True)
    sv_vctk_in, sv2ad_prot, sv2av_prot = [], [], []
    for spk in vctk_sub:
        info = splits["vctk"]["speakers"][spk]
        trg_spk = info["target_opp_gender"]
        src_same = info["src_same_gender"]
        net_sv2, dh_sv2 = train_vsmask_for_encoder(
            diff_sv2tts, spec_iso,
            info["train"], splits["vctk"]["speakers"][trg_spk]["train"],
            CKPT_XMODEL / f"sv2tts_vctk_{spk}.pt",
            {"source_model": "SV2TTS_VCTK", "speaker_id": spk, "target_speaker": trg_spk},
        )
        for i in range(4):
            raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
            prot_24k, _ = protect_waveform_vsmask(raw_24k, net_sv2, dh_sv2, spec_iso, eps=EPS, weighted=True, mode="vsmask")
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]

            w_ad, sr_ad = adain.convert(s_path, prot_24k, None, ref_sr=24000, n_iter=60)
            sv2ad_prot.append(ecapa.similarity(w_ad, v_enroll[spk], sr_a=sr_ad))

            w_av, sr_av = autovc.convert(s_path, prot_24k, None, ref_sr=24000)
            sv2av_prot.append(ecapa.similarity(w_av, v_enroll[spk], sr_a=sr_av))

            if i < 2:
                w_sv, sr_sv = sv2tts.synthesize(TTS_PROMPTS[i % len(TTS_PROMPTS)], prot_24k, None, ref_sr=24000, seed=42 + i)
                sv_vctk_in.append(ecapa.similarity(w_sv, v_enroll[spk], sr_a=sr_sv))

    results["table2_matrix"]["SV2TTS"] = {
        "in_SV2TTS_VCTK": _agg(sv_vctk_in, k),
        "in_SV2TTS_Libri": _agg(sv_ls_prot, k),
        "to_AdaIN-VC": _agg(sv2ad_prot, k),
        "to_AutoVC": _agg(sv2av_prot, k),
    }
    print("  Row 3b (Source=SV2TTS):", json.dumps(results["table2_matrix"]["SV2TTS"]), flush=True)

    out_path = OUT_DIR / "exp2_table2_cross_model.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n=== EXP 2 TABLE 2 & FIG 7 COMPLETE! Saved {out_path} ===")


if __name__ == "__main__":
    main()
