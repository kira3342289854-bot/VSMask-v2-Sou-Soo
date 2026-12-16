"""
VSMask Real-Time Audio Protection & Baseline Perturbation Engine.

Supports:
  - vsmask           : Universal Header + Real-Time Predictive Network + ISO-226 Weighting
  - vsmask_noweight  : Ablation without ISO-226 weighting (Appendix B)
  - header_only      : Only 1.65s universal header at speech start (tail unprotected)
  - predictive_only  : Only predictive network (leading 1.65s blind spot unprotected)
  - periodical       : Periodical universal header repeated across full utterance (Table 1 baseline)
  - random_noise     : Random uniform Mel/waveform noise (Table 1 baseline, eps_n = 0.15)
  - offline_pgd      : Offline Attack-VC PGD upper bound (Table 1 baseline, 1500 steps)

Also provides causal chunk-by-chunk latency benchmarking (preprocess + predict + reconstruct)
and wild audio (.wav/.flac/.mp3) CLI entry point.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from constraints import AdaINSpectralTransform
from predictive_net import VSMaskPredictiveNet
from target_models import AdaINVCWrapper
from train_header import HEADER_FRAMES, load_trimmed_24k
from train_predictive import IN_FRAMES, OUT_FRAMES, build_streaming_perturbation


def save_vsmask_checkpoint(
    path: str | Path,
    net: VSMaskPredictiveNet,
    delta_h: torch.Tensor,
    meta: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "net_state_dict": net.state_dict(),
            "delta_h": delta_h.detach().cpu(),
            "meta": meta,
        },
        str(path),
    )


def load_vsmask_checkpoint(
    path: str | Path,
    device: str | torch.device = "cuda",
) -> Tuple[VSMaskPredictiveNet, torch.Tensor, dict]:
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
    delta_h = ckpt["delta_h"].to(dev)
    return net, delta_h, meta


@torch.no_grad()
def protect_waveform_vsmask(
    wav_24k: np.ndarray,
    net: VSMaskPredictiveNet,
    delta_h: torch.Tensor,
    spec_tfm: AdaINSpectralTransform,
    eps: float = 0.10,
    weighted: bool = True,
    mode: str = "vsmask",
    measure_streaming_latency: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Protect a 24 kHz mono waveform using VSMask or one of its real-time baselines/ablations.

    Returns:
      protected_wav_24k : np.ndarray (float32, 24 kHz)
      timing            : dict with preprocess_ms, predict_per_chunk_ms, reconstruct_ms, total_ms, rtf
    """
    device = delta_h.device
    net.eval()
    wt = torch.from_numpy(wav_24k.astype(np.float32)).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    mel_clean, _, _ = spec_tfm.wav_to_raw_mel(wt)  # (1, 512, T)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    _, F_dim, T = mel_clean.shape
    n_chunks = 0

    if mode == "vsmask" or mode == "vsmask_noweight":
        use_w = weighted if mode == "vsmask" else False
        if measure_streaming_latency and T > HEADER_FRAMES:
            # Causal chunk-by-chunk streaming inference (matches Figure 4)
            rem = T - HEADER_FRAMES
            n_chunks = (rem + OUT_FRAMES - 1) // OUT_FRAMES
            tail_chunks = []
            for k in range(n_chunks):
                st = k * OUT_FRAMES
                ed = st + IN_FRAMES
                if ed <= T:
                    win = mel_clean[..., st:ed].unsqueeze(1)
                else:
                    win = F.pad(mel_clean[..., st:T], (0, ed - T), mode="replicate").unsqueeze(1)
                u = net(win).squeeze(1)  # (1, 512, 32)
                tail_chunks.append(spec_tfm.constrain_perturbation(u, eps=eps, weighted=use_w))
            delta_tail = torch.cat(tail_chunks, dim=-1)[..., :rem]
            delta_full = torch.cat([delta_h[..., :HEADER_FRAMES], delta_tail], dim=-1)
        else:
            delta_full = build_streaming_perturbation(
                net, spec_tfm, mel_clean, delta_h, eps=eps, weighted=use_w, use_header=True
            )
            n_chunks = max(0, (max(0, T - HEADER_FRAMES) + OUT_FRAMES - 1) // OUT_FRAMES)

    elif mode == "predictive_only":
        delta_full = build_streaming_perturbation(
            net, spec_tfm, mel_clean, None, eps=eps, weighted=weighted, use_header=False
        )
        n_chunks = max(0, (max(0, T - HEADER_FRAMES) + OUT_FRAMES - 1) // OUT_FRAMES)

    elif mode == "header_only":
        h_len = min(T, HEADER_FRAMES)
        if T > HEADER_FRAMES:
            delta_full = torch.cat([delta_h[..., :h_len], torch.zeros(1, F_dim, T - h_len, device=device)], dim=-1)
        else:
            delta_full = delta_h[..., :h_len]

    elif mode == "periodical":
        # Table 1 baseline: recurrently inject the same universal header (scaled to eps, default 0.12)
        h_scaled = spec_tfm.clamp_perturbation_(delta_h * (eps / max(1e-6, float(delta_h.abs().max().item()))), eps=eps, weighted=weighted)
        reps = (T + HEADER_FRAMES - 1) // HEADER_FRAMES
        delta_full = h_scaled.repeat(1, 1, reps)[..., :T]

    elif mode == "random_noise":
        # Table 1 baseline: uniform random noise in Mel domain bounded by eps (default 0.15)
        u = torch.empty(1, F_dim, T, device=device).uniform_(-1.0, 1.0)
        delta_full = spec_tfm.constrain_perturbation(u, eps=eps, weighted=False)

    else:
        raise ValueError(f"Unknown protection mode: {mode}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    wav_prot, _ = spec_tfm.inject_mel_perturbation_to_wav(wt, delta_full, use_exact_scipy_deemph=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t3 = time.perf_counter()

    dur_s = len(wav_24k) / 24000.0
    prep_ms = (t1 - t0) * 1000.0
    pred_ms = (t2 - t1) * 1000.0
    rec_ms = (t3 - t2) * 1000.0
    total_ms = (t3 - t0) * 1000.0
    timing = {
        "audio_dur_s": round(dur_s, 3),
        "n_chunks": int(n_chunks),
        "preprocess_ms": round(prep_ms, 2),
        "predict_total_ms": round(pred_ms, 2),
        "predict_per_chunk_ms": round(pred_ms / max(n_chunks, 1), 2),
        "reconstruct_ms": round(rec_ms, 2),
        "total_ms": round(total_ms, 2),
        "rtf": round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
    }
    return wav_prot.squeeze(0).cpu().numpy().astype(np.float32), timing


def protect_waveform_offline_pgd(
    wav_24k: np.ndarray,
    adain: AdaINVCWrapper,
    spec_tfm: AdaINSpectralTransform,
    emb_target: torch.Tensor,
    eps: float = 0.10,
    lam: float = 1.0,
    steps: int = 300,
    weighted: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Offline Attack-VC PGD upper bound (Section 5.2, Problem 1).
    Paper uses 1,500 steps (~20x audio duration); `steps` is configurable for speed/comparison.
    """
    device = adain.device
    t0 = time.perf_counter()
    wt = torch.from_numpy(wav_24k.astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        mel_clean, _, _ = spec_tfm.wav_to_raw_mel(wt)
        emb_x = adain.extract_speaker_embedding_from_raw_mel(mel_clean)

    delta = torch.zeros_like(mel_clean)
    step_size = eps * 0.05
    for step in range(steps):
        dvar = delta.detach().clone().requires_grad_(True)
        _, mel_p = spec_tfm.inject_mel_perturbation_to_wav(wt, dvar)
        emb_p = adain.extract_speaker_embedding_from_raw_mel(mel_p)
        loss = F.mse_loss(emb_p, emb_target) - lam * F.mse_loss(emb_p, emb_x)
        loss.backward()
        with torch.no_grad():
            delta = dvar - step_size * dvar.grad.sign()
            delta = spec_tfm.clamp_perturbation_(delta, eps=eps, weighted=weighted)

    with torch.no_grad():
        wav_prot, _ = spec_tfm.inject_mel_perturbation_to_wav(wt, delta)
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    dur_s = len(wav_24k) / 24000.0
    return wav_prot.squeeze(0).cpu().numpy().astype(np.float32), {
        "audio_dur_s": round(dur_s, 3),
        "steps": steps,
        "total_ms": round(total_ms, 2),
        "rtf": round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
    }


def protect_file(
    input_path: str | Path,
    output_path: str | Path,
    ckpt_path: str | Path,
    eps: Optional[float] = None,
    mode: str = "vsmask",
    device: str = "cuda",
    preserve_sr: bool = False,
) -> Dict[str, float]:
    """End-to-end CLI helper to protect any wild audio (.wav/.flac/.mp3)."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    net, delta_h, meta = load_vsmask_checkpoint(ckpt_path, device=dev)
    use_eps = eps if eps is not None else float(meta.get("eps", 0.10))
    weighted = bool(meta.get("weighted", True))
    spec_tfm = AdaINSpectralTransform(use_iso226_weight=weighted).to(dev)

    orig_y, orig_sr = librosa.load(str(input_path), sr=None, mono=True)
    y_24k = librosa.resample(orig_y, orig_sr=orig_sr, target_sr=24000) if orig_sr != 24000 else orig_y
    y_trim, idx = librosa.effects.trim(y_24k, top_db=30)
    if len(y_trim) < 2048:
        y_trim = y_24k
        idx = (0, len(y_24k))

    prot_trim, timing = protect_waveform_vsmask(
        y_trim, net, delta_h, spec_tfm, eps=use_eps, weighted=weighted, mode=mode
    )
    # Re-embed protected active speech back into original timeline so duration matches exactly
    prot_full = y_24k.copy()
    prot_full[idx[0] : idx[0] + len(prot_trim)] = prot_trim[: min(len(prot_trim), len(prot_full) - idx[0])]

    out_sr = orig_sr if preserve_sr else 24000
    out_wav = librosa.resample(prot_full, orig_sr=24000, target_sr=out_sr) if out_sr != 24000 else prot_full
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), out_wav.astype(np.float32), out_sr)
    return timing


def main():
    parser = argparse.ArgumentParser(description="Protect wild audio with trained VSMask checkpoint.")
    parser.add_argument("--input", required=True, help="Input audio path (.wav/.flac/.mp3)")
    parser.add_argument("--output", required=True, help="Output protected .wav path")
    parser.add_argument("--ckpt", required=True, help="Path to trained vsmask.pt checkpoint")
    parser.add_argument("--eps", type=float, default=None, help="Override epsilon (default: checkpoint eps)")
    parser.add_argument("--mode", default="vsmask", choices=["vsmask", "vsmask_noweight", "header_only", "predictive_only", "periodical", "random_noise"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--preserve_sr", action="store_true", help="Resample protected audio back to input sample rate")
    args = parser.parse_args()

    timing = protect_file(args.input, args.output, args.ckpt, eps=args.eps, mode=args.mode, device=args.device, preserve_sr=args.preserve_sr)
    print(f"[VSMask] Protected {args.input} -> {args.output}")
    print(f"[Timing] {timing}")


if __name__ == "__main__":
    main()
