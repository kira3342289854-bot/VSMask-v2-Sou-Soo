"""
VSMask Universal Perturbation Header Trainer (Section 4.3, Eq. 4).

Optimizes a universal perturbation header delta_h of length t + delta_t = 1.65s
(132 frames @ 80 fps for AdaIN-VC) via PGD over clipped speech segments from the
victim speaker x, pushing E_s(x_i + delta_h) toward opposite-gender target speaker
E_s(y) and away from victim E_s(x_i):

    min_{delta_h} sum_{x_i in D} [ MSE(E_s(x_i + delta_h), E_s(y))
                                   - lambda * MSE(E_s(x_i + delta_h), E_s(x_i)) ]
    s.t. weighted L_inf constraint (Eq. 5).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from constraints import AdaINSpectralTransform
from target_models import AdaINVCWrapper

HEADER_FRAMES = 132  # (t + delta_t) = (1.25 + 0.40)s = 1.65s -> 132 frames @ 12.5 ms hop
HEADER_SAMPLES = (HEADER_FRAMES - 1) * 300  # ~39,300 samples @ 24 kHz (yields exactly 132 STFT frames)


def load_trimmed_24k(wav_path: str | Path, top_db: int = 30) -> np.ndarray:
    y, _ = librosa.load(str(wav_path), sr=24000, mono=True)
    y_trim, _ = librosa.effects.trim(y, top_db=top_db)
    if len(y_trim) >= 2048:
        y = y_trim
    return y.astype(np.float32)


def compute_speaker_centroid(
    adain: AdaINVCWrapper,
    spec_tfm: AdaINSpectralTransform,
    wav_paths: List[str | Path],
    device: torch.device,
) -> torch.Tensor:
    """Compute average AdaIN-VC speaker embedding (1, 128) across multiple utterances."""
    embs = []
    with torch.no_grad():
        for p in wav_paths:
            y = load_trimmed_24k(p)
            wt = torch.from_numpy(y).unsqueeze(0).to(device)
            mel, _, _ = spec_tfm.wav_to_raw_mel(wt)
            emb = adain.extract_speaker_embedding_from_raw_mel(mel)
            embs.append(emb)
    return torch.stack(embs, dim=0).mean(dim=0)  # (1, 128)


def train_universal_header(
    adain: AdaINVCWrapper,
    spec_tfm: AdaINSpectralTransform,
    victim_train_paths: List[str | Path],
    target_paths: List[str | Path],
    eps: float = 0.10,
    lam: float = 1.0,
    steps: int = 120,
    step_size: float | None = None,
    weighted: bool = True,
    waveform_roundtrip: bool = True,
    batch_clips: int = 8,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[torch.Tensor, dict]:
    """
    Train universal perturbation header delta_h of shape (1, 512, 132).

    Returns:
      delta_h: detached tensor (1, 512, 132) on device, already obeying weighted L_inf bound.
      stats  : training diagnostics dictionary.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    device = adain.device

    if step_size is None:
        step_size = eps * 0.08  # smooth PGD step size (~12-15 steps to traverse full bound)

    # Target speaker embedding centroid E_s(y)
    emb_target = compute_speaker_centroid(adain, spec_tfm, target_paths[:5], device)  # (1, 128)

    # Pre-clip all victim training audio to exact header length (t + delta_t = 1.65s -> 132 frames)
    clips_wav = []
    clips_mel = []
    clips_emb = []
    with torch.no_grad():
        for p in victim_train_paths:
            y = load_trimmed_24k(p)
            if len(y) < HEADER_SAMPLES:
                y = np.pad(y, (0, HEADER_SAMPLES - len(y)))
            # Take leading clip (true speech onset) + optionally a mid-utterance clip for universality
            starts = [0]
            if len(y) >= HEADER_SAMPLES + 12000:
                starts.append((len(y) - HEADER_SAMPLES) // 2)
            for st in starts:
                seg = y[st : st + HEADER_SAMPLES]
                wt = torch.from_numpy(seg).unsqueeze(0).to(device)
                mel, _, _ = spec_tfm.wav_to_raw_mel(wt)  # (1, 512, 132)
                if mel.shape[-1] < HEADER_FRAMES:
                    continue
                mel = mel[..., :HEADER_FRAMES]
                emb = adain.extract_speaker_embedding_from_raw_mel(mel)
                clips_wav.append(wt)
                clips_mel.append(mel)
                clips_emb.append(emb)

    n_clips = len(clips_wav)
    assert n_clips > 0, "No valid training clips found for universal header!"
    all_wav = torch.cat(clips_wav, dim=0)   # (N, L)
    all_mel = torch.cat(clips_mel, dim=0)   # (N, 512, 132)
    all_emb = torch.cat(clips_emb, dim=0)   # (N, 128)

    # Initialize delta_h with small uniform noise inside bound
    delta_h = torch.zeros(1, 512, HEADER_FRAMES, device=device)
    delta_h.uniform_(-eps * 0.1, eps * 0.1)
    delta_h = spec_tfm.clamp_perturbation_(delta_h, eps=eps, weighted=weighted)

    history = []
    for step in range(1, steps + 1):
        idx = rng.choice(n_clips, size=min(batch_clips, n_clips), replace=False)
        idx_t = torch.from_numpy(idx).long().to(device)
        b_wav = all_wav[idx_t]
        b_mel = all_mel[idx_t]
        b_emb_x = all_emb[idx_t]
        b_emb_y = emb_target.expand(len(idx), -1)

        delta_var = delta_h.detach().clone().requires_grad_(True)
        delta_rep = delta_var.expand(len(idx), -1, -1)

        if waveform_roundtrip:
            _, mel_pert = spec_tfm.inject_mel_perturbation_to_wav(b_wav, delta_rep)
        else:
            mel_pert = torch.clamp(b_mel + delta_rep, min=1e-8, max=1.0)

        emb_pert = adain.extract_speaker_embedding_from_raw_mel(mel_pert)
        loss_to_y = F.mse_loss(emb_pert, b_emb_y)
        loss_from_x = F.mse_loss(emb_pert, b_emb_x)
        loss = loss_to_y - lam * loss_from_x
        loss.backward()

        with torch.no_grad():
            grad = delta_var.grad
            # PGD L_inf sign update (or Adam-like normalized sign) with cosine decay
            lr_now = step_size * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / max(steps, 1))))
            delta_h = delta_var - lr_now * grad.sign()
            delta_h = spec_tfm.clamp_perturbation_(delta_h, eps=eps, weighted=weighted)

        if step == 1 or step % 30 == 0 or step == steps:
            cos_x = F.cosine_similarity(emb_pert, b_emb_x, dim=-1).mean().item()
            cos_y = F.cosine_similarity(emb_pert, b_emb_y, dim=-1).mean().item()
            history.append({"step": step, "loss": round(loss.item(), 4), "cos_x": round(cos_x, 4), "cos_y": round(cos_y, 4)})
            if verbose:
                print(f"  [Header step {step:3d}/{steps}] loss={loss.item():.4f} | cos(pert,x)={cos_x:.3f} | cos(pert,y)={cos_y:.3f}", flush=True)

    elapsed = time.time() - t0
    stats = {
        "n_clips": n_clips,
        "steps": steps,
        "eps": eps,
        "weighted": weighted,
        "waveform_roundtrip": waveform_roundtrip,
        "elapsed_s": round(elapsed, 2),
        "final": history[-1],
        "history": history,
    }
    return delta_h.detach(), stats
