"""
VSMask Real-Time Predictive Network Trainer (Section 4.2, Eq. 3 & Figure 4).

Workflow (exact match with Paper Section 4.2 & 4.3):
  - Pre-trained universal header delta_h covers frames [0 : 132] (1.65s).
  - For each causal sliding window k = 0, 1, ..., K-1:
      Input  : clean speech Mel frames [32*k : 32*k + 100]  (t = 1.25s)
      Output : predicted perturbation delta_k of shape (512, 32)  (gamma = 0.40s)
      Applied: future frames [132 + 32*k : 132 + 32*(k+1)]  (delay delta_t = 0.40s)
  - Concatenated full perturbation delta = [delta_h, delta_0, delta_1, ...] is
    injected into the waveform via differentiable phase-preserving projection,
    then evaluated by AdaIN-VC SpeakerEncoder E_s using Eq. (3):
      min_theta  MSE(E_s(x + delta), E_s(y)) - lambda * MSE(E_s(x + delta), E_s(x)).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from constraints import AdaINSpectralTransform
from predictive_net import VSMaskPredictiveNet
from target_models import AdaINVCWrapper
from train_header import HEADER_FRAMES, compute_speaker_centroid, load_trimmed_24k

IN_FRAMES = 100   # t = 1.25s @ 80 fps
OUT_FRAMES = 32   # gamma = 0.40s @ 80 fps
DELAY_FRAMES = 32 # delta_t = 0.40s @ 80 fps (HEADER_FRAMES = IN_FRAMES + DELAY_FRAMES = 132)


def build_streaming_perturbation(
    net: VSMaskPredictiveNet,
    spec_tfm: AdaINSpectralTransform,
    mel_clean: torch.Tensor,
    delta_h: torch.Tensor | None,
    eps: float,
    weighted: bool = True,
    use_header: bool = True,
) -> torch.Tensor:
    """
    Apply VSMask causally to a single utterance Mel spectrogram (1, 512, T).
    Returns delta_full of shape (1, 512, T).
    """
    _, F_dim, T = mel_clean.shape
    device = mel_clean.device

    # Leading blind-spot header [0 : min(T, 132)]
    parts = []
    if use_header and delta_h is not None:
        h_len = min(T, HEADER_FRAMES)
        parts.append(delta_h[..., :h_len])
    else:
        h_len = min(T, HEADER_FRAMES)
        parts.append(torch.zeros(1, F_dim, h_len, device=device, dtype=mel_clean.dtype))

    if T > HEADER_FRAMES:
        rem = T - HEADER_FRAMES
        n_chunks = (rem + OUT_FRAMES - 1) // OUT_FRAMES
        windows = []
        for k in range(n_chunks):
            st = k * OUT_FRAMES
            ed = st + IN_FRAMES
            if ed <= T:
                win = mel_clean[..., st:ed]
            else:
                win = F.pad(mel_clean[..., st:T], (0, ed - T), mode="replicate")
            windows.append(win)
        # Batch all causal windows (n_chunks, 1, 512, 100) -> (n_chunks, 1, 512, 32)
        batch_in = torch.cat(windows, dim=0).unsqueeze(1)
        u_out = net(batch_in).squeeze(1)  # (n_chunks, 512, 32) in (-1, 1)
        delta_chunks = spec_tfm.constrain_perturbation(u_out, eps=eps, weighted=weighted)  # (n_chunks, 512, 32)
        delta_tail = delta_chunks.permute(1, 0, 2).reshape(1, F_dim, n_chunks * OUT_FRAMES)[..., :rem]
        parts.append(delta_tail)

    return torch.cat(parts, dim=-1)  # (1, 512, T)


def train_predictive_network(
    adain: AdaINVCWrapper,
    spec_tfm: AdaINSpectralTransform,
    delta_h: torch.Tensor,
    victim_train_paths: List[str | Path],
    target_paths: List[str | Path],
    eps: float = 0.10,
    lam: float = 1.0,
    epochs: int = 25,
    lr: float = 1e-3,
    weighted: bool = True,
    waveform_roundtrip: bool = True,
    tail_loss_weight: float = 0.5,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[VSMaskPredictiveNet, dict]:
    """
    Train VSMaskPredictiveNet f_theta for a single victim speaker.

    Note on tail_loss_weight:
      In addition to the full-utterance Eq. (3) loss on [header + predicted tail],
      we include an auxiliary loss evaluated directly on the predicted tail region
      (frames [132:]) so the predictive network learns strong standalone protection
      even if an attacker clips out the first 1.65s!
    """
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    device = adain.device

    emb_target = compute_speaker_centroid(adain, spec_tfm, target_paths[:5], device)  # (1, 128)

    # Preload training waveforms & clean speaker embeddings
    train_items = []
    with torch.no_grad():
        for p in victim_train_paths:
            y = load_trimmed_24k(p)
            # Need > 1.65s so predictive network actually activates on trailing frames
            if len(y) < (HEADER_FRAMES + OUT_FRAMES) * 300:
                continue
            # Cap single training utterance at 6.0s to keep VRAM low & training fast
            if len(y) > 24000 * 6:
                y = y[: 24000 * 6]
            wt = torch.from_numpy(y).unsqueeze(0).to(device)
            mel, _, _ = spec_tfm.wav_to_raw_mel(wt)
            if mel.shape[-1] < HEADER_FRAMES + OUT_FRAMES:
                continue
            emb_x = adain.extract_speaker_embedding_from_raw_mel(mel)
            emb_tail_x = adain.extract_speaker_embedding_from_raw_mel(mel[..., HEADER_FRAMES:])
            train_items.append((wt, mel, emb_x, emb_tail_x))

    assert len(train_items) > 0, "No training utterances long enough (>2.05s) for predictive network!"

    net = VSMaskPredictiveNet(n_mels=512, in_frames=IN_FRAMES, out_frames=OUT_FRAMES).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    delta_h_fixed = delta_h.detach().to(device)
    history = []

    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(train_items))
        ep_losses, ep_cos_x, ep_cos_y, ep_tail_cos_x = [], [], [], []

        for idx in order:
            wt, mel_clean, emb_x, emb_tail_x = train_items[idx]
            optimizer.zero_grad()

            delta_full = build_streaming_perturbation(
                net, spec_tfm, mel_clean, delta_h_fixed, eps=eps, weighted=weighted, use_header=True
            )

            if waveform_roundtrip:
                _, mel_pert = spec_tfm.inject_mel_perturbation_to_wav(wt, delta_full)
            else:
                mel_pert = torch.clamp(mel_clean + delta_full, min=1e-8, max=1.0)

            emb_pert = adain.extract_speaker_embedding_from_raw_mel(mel_pert)
            loss_full = F.mse_loss(emb_pert, emb_target) - lam * F.mse_loss(emb_pert, emb_x)

            # Auxiliary tail-only loss ensures predictive net itself strongly fools E_s (not relying only on header!)
            if tail_loss_weight > 0 and mel_pert.shape[-1] >= HEADER_FRAMES + OUT_FRAMES:
                emb_tail_pert = adain.extract_speaker_embedding_from_raw_mel(mel_pert[..., HEADER_FRAMES:])
                loss_tail = F.mse_loss(emb_tail_pert, emb_target) - lam * F.mse_loss(emb_tail_pert, emb_tail_x)
                loss = loss_full + tail_loss_weight * loss_tail
                t_cx = F.cosine_similarity(emb_tail_pert, emb_tail_x, dim=-1).item()
            else:
                loss = loss_full
                t_cx = 0.0

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()

            ep_losses.append(loss.item())
            ep_cos_x.append(F.cosine_similarity(emb_pert, emb_x, dim=-1).item())
            ep_cos_y.append(F.cosine_similarity(emb_pert, emb_target, dim=-1).item())
            ep_tail_cos_x.append(t_cx)

        scheduler.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            rec = {
                "epoch": ep,
                "loss": round(float(np.mean(ep_losses)), 4),
                "cos_x": round(float(np.mean(ep_cos_x)), 4),
                "cos_y": round(float(np.mean(ep_cos_y)), 4),
                "tail_cos_x": round(float(np.mean(ep_tail_cos_x)), 4),
            }
            history.append(rec)
            if verbose:
                print(
                    f"  [Pred epoch {ep:2d}/{epochs}] loss={rec['loss']:.4f} | "
                    f"cos(pert,x)={rec['cos_x']:.3f} | cos(pert,y)={rec['cos_y']:.3f} | tail_cos_x={rec['tail_cos_x']:.3f}",
                    flush=True,
                )

    net.eval()
    elapsed = time.time() - t0
    stats = {
        "n_utts": len(train_items),
        "epochs": epochs,
        "eps": eps,
        "weighted": weighted,
        "waveform_roundtrip": waveform_roundtrip,
        "elapsed_s": round(elapsed, 2),
        "final": history[-1],
        "history": history,
    }
    return net, stats
