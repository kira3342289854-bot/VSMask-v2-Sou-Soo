"""
VSMask v2 — Stage 1 Attribution Diagnostic Experiment (Teacher Obsolescence vs. Mechanism Obsolescence).

Strictly isolates the training teacher variable while keeping 100% of Original VSMask's
mechanism UNCHANGED (original Table 4 VSMaskPredictiveNet, additive Mel perturbation M+delta,
static ISO-226 3-band clamp 1.15/0.85/1.0, 1.65s PGD universal header, NO EoT, NO Energy Gate):

  - D_Raw          : Unprotected clean speech baseline
  - D0_OldTeacher  : 100% Original VSMask trained on 2019 AdaIN-VC ONLY
  - D1_NewTeacher  : 100% Original VSMask trained on 2024 OpenVoice V2 ONLY
  - D2_DualTeacher : 100% Original VSMask trained on AdaIN-VC + OpenVoice V2 (NO EoT, NO Gate)

Evaluated across 2 eras / 4 cloning examiners (including 100% unseen 2024 NaturalSpeech 3 FACodec),
lossy channels (Opus 16k, Opus 12k, MetricGAN+), Whisper WER, SQUIM-PESQ, quiet-frame hiss,
and unit-normalized directional cosine cos_dir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from constraints import AdaINSpectralTransform
from predictive_net import VSMaskPredictiveNet
from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask, save_vsmask_checkpoint
from robust_vsmask import MultiEncoderSurrogate, _cone_norm_loss
from train_header import HEADER_FRAMES, HEADER_SAMPLES, load_trimmed_24k
from train_predictive import IN_FRAMES, OUT_FRAMES, build_streaming_perturbation
from v2_eval_harness import DIAG4, SUB8, V2BenchmarkSuite

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ROOT = PROJECT_ROOT / "code" / "checkpoints" / "v2_step1_diag"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp_v2_diag"


def _embed_for_teacher(
    teacher_mode: str,
    surrogate: MultiEncoderSurrogate,
    wav_24k: torch.Tensor,
) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
    e_ad, e_ov = None, None
    if teacher_mode in ("adain", "dual"):
        mel_r, _, _ = surrogate.spec_tfm.wav_to_raw_mel(wav_24k)
        e_ad = F.normalize(surrogate.adain.extract_speaker_embedding_from_raw_mel(mel_r), dim=-1)
    if teacher_mode in ("ov2", "dual"):
        wav_22k = surrogate.resampler_ov2(wav_24k)
        surrogate.ov2.converter.model.ref_enc.gru.train()
        e_ov = F.normalize(surrogate.ov2.extract_se_differentiable(wav_22k).squeeze(-1), dim=-1)
    return e_ad, e_ov


def _teacher_loss(
    teacher_mode: str,
    e_p: Tuple[torch.Tensor | None, torch.Tensor | None],
    e_x: Tuple[torch.Tensor | None, torch.Tensor | None],
    e_y: Tuple[torch.Tensor | None, torch.Tensor | None],
    lam: float = 1.0,
) -> torch.Tensor:
    """
    Pure VSMask Eq. (3) push-pull objective switched solely by teacher_mode:
      - 'adain' : 2019 AdaIN-VC only (standard unit-sphere push-pull)
      - 'ov2'   : 2024 OpenVoice V2 only
      - 'dual'  : Cone-normalized AdaIN-VC + OpenVoice V2 (no EoT, no Gate)
    """
    if teacher_mode == "adain":
        return F.mse_loss(e_p[0], e_y[0]) - lam * F.mse_loss(e_p[0], e_x[0])
    elif teacher_mode == "ov2":
        return F.mse_loss(e_p[1], e_y[1]) - lam * F.mse_loss(e_p[1], e_x[1])
    elif teacher_mode == "dual":
        l_ad = _cone_norm_loss(e_p[0], e_x[0], e_y[0], lam=1.2, gap_min=0.15).mean()
        l_ov = _cone_norm_loss(e_p[1], e_x[1], e_y[1], lam=1.2, gap_min=0.25).mean()
        return 1.3 * l_ad + 1.4 * l_ov
    else:
        raise ValueError(f"Unknown teacher_mode: {teacher_mode}")


def train_original_vsmask_with_teacher(
    teacher_mode: str,
    surrogate: MultiEncoderSurrogate,
    spec_tfm: AdaINSpectralTransform,
    victim_train_paths: List[str | Path],
    target_paths: List[str | Path],
    ckpt_path: Path,
    meta_base: dict,
    eps: float = 0.10,
    lam: float = 1.0,
    header_steps: int = 120,
    pred_epochs: int = 25,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[VSMaskPredictiveNet, torch.Tensor]:
    """
    Train 100% Original VSMask mechanism (Header PGD + Table 4 PredictiveNet,
    additive Mel M+delta, ISO-226 3-band clamp, NO EoT, NO Energy Gate, NO L2 reg)
    changing ONLY the supervision teacher (`adain` | `ov2` | `dual`).
    """
    device = spec_tfm.window.device
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    e_ad_y, e_ov_y = surrogate.compute_centroid(target_paths, device)

    # --- Stage A: 1.65s Universal Header PGD ---
    clips_wav, clips_ad_x, clips_ov_x = [], [], []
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
                ea, eo = surrogate.embed_all(wt)
                clips_wav.append(wt)
                clips_ad_x.append(ea)
                clips_ov_x.append(eo)

    all_wav = torch.cat(clips_wav, dim=0)
    all_ad_x = torch.cat(clips_ad_x, dim=0)
    all_ov_x = torch.cat(clips_ov_x, dim=0)
    n_clips = len(clips_wav)

    delta_h = torch.zeros(1, 512, HEADER_FRAMES, device=device).uniform_(-eps * 0.1, eps * 0.1)
    delta_h = spec_tfm.clamp_perturbation_(delta_h, eps=eps, weighted=True)
    step_size = eps * 0.08

    for step in range(1, header_steps + 1):
        idx = torch.from_numpy(rng.choice(n_clips, size=min(6, n_clips), replace=False)).long().to(device)
        b_wav = all_wav[idx]
        b_x = (all_ad_x[idx], all_ov_x[idx])
        b_y = (e_ad_y.expand(len(idx), -1), e_ov_y.expand(len(idx), -1))

        dvar = delta_h.detach().clone().requires_grad_(True)
        wav_p, _ = spec_tfm.inject_mel_perturbation_to_wav(b_wav, dvar.expand(len(idx), -1, -1))
        e_p = _embed_for_teacher(teacher_mode, surrogate, wav_p)
        loss = _teacher_loss(teacher_mode, e_p, b_x, b_y, lam=lam)
        loss.backward()

        with torch.no_grad():
            lr_now = step_size * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / header_steps)))
            delta_h = spec_tfm.clamp_perturbation_(dvar - lr_now * dvar.grad.sign(), eps=eps, weighted=True)

        if step == 1 or step == header_steps:
            ad_s = F.cosine_similarity(e_p[0], b_x[0]).mean().item() if e_p[0] is not None else float("nan")
            ov_s = F.cosine_similarity(e_p[1], b_x[1]).mean().item() if e_p[1] is not None else float("nan")
            print(
                f"    [{teacher_mode} Hdr {step:3d}/{header_steps}] loss={loss.item():.4f} | "
                f"ad_x={ad_s:.3f} | ov_x={ov_s:.3f}",
                flush=True,
            )

    # --- Stage B: Table 4 Real-Time PredictiveNet ---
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
            e_x = _embed_for_teacher(teacher_mode, surrogate, wt)
            e_tail_x = _embed_for_teacher(teacher_mode, surrogate, wt[..., HEADER_SAMPLES:]) if wt.shape[-1] > HEADER_SAMPLES + 4800 else e_x
            train_items.append((wt, mel, e_x, e_tail_x))

    net = VSMaskPredictiveNet(512, IN_FRAMES, OUT_FRAMES).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pred_epochs, eta_min=lr * 0.05)

    dh_fixed = delta_h.detach()
    e_y = (e_ad_y, e_ov_y)

    for ep in range(1, pred_epochs + 1):
        net.train()
        order = rng.permutation(len(train_items))
        ad_xs, ov_xs = [], []
        for idx in order:
            wt, mel_clean, e_x, e_tail_x = train_items[idx]
            opt.zero_grad()
            delta_full = build_streaming_perturbation(
                net, spec_tfm, mel_clean, dh_fixed, eps=eps, weighted=True, use_header=True
            )
            wav_p, _ = spec_tfm.inject_mel_perturbation_to_wav(wt, delta_full)
            e_p = _embed_for_teacher(teacher_mode, surrogate, wav_p)
            loss = _teacher_loss(teacher_mode, e_p, e_x, e_y, lam=lam)

            if wav_p.shape[-1] > HEADER_SAMPLES + 4800:
                e_tail_p = _embed_for_teacher(teacher_mode, surrogate, wav_p[..., HEADER_SAMPLES:])
                loss = loss + 0.5 * _teacher_loss(teacher_mode, e_tail_p, e_tail_x, e_y, lam=lam)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

            if e_p[0] is not None:
                ad_xs.append(F.cosine_similarity(e_p[0], e_x[0]).item())
            if e_p[1] is not None:
                ov_xs.append(F.cosine_similarity(e_p[1], e_x[1]).item())
        sch.step()
        if ep in (1, pred_epochs):
            ad_m = float(np.mean(ad_xs)) if ad_xs else float("nan")
            ov_m = float(np.mean(ov_xs)) if ov_xs else float("nan")
            print(
                f"    [{teacher_mode} Pred ep {ep:2d}/{pred_epochs}] "
                f"ad_x={ad_m:.3f} | ov_x={ov_m:.3f}",
                flush=True,
            )

    net.eval()
    meta = {
        **meta_base,
        "teacher_mode": teacher_mode,
        "eps": eps,
        "elapsed_s": round(time.time() - t0, 1),
    }
    save_vsmask_checkpoint(ckpt_path, net, dh_fixed, meta)
    print(f"    -> Saved {ckpt_path.name} ({meta['elapsed_s']}s)", flush=True)
    return net, dh_fixed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speakers", choices=["diag4", "sub8"], default="diag4")
    parser.add_argument("--eps", type=float, default=0.10)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--n_utts", type=int, default=3)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    speakers = DIAG4 if args.speakers == "diag4" else SUB8
    print(f"=== VSMask v2 Step 1 Attribution Diagnostic ({args.speakers}: {speakers}, eps={args.eps}) ===", flush=True)

    suite = V2BenchmarkSuite(splits)
    surrogate = MultiEncoderSurrogate(suite.adain, suite.ov2, suite.spec_tfm, suite.device)

    results = {
        "stage": "v2_step1_attribution_diagnostic",
        "eps": args.eps,
        "speakers": speakers,
        "n_utts_per_speaker": args.n_utts,
    }

    # 1. Raw baseline
    print("\n--- Evaluating D_Raw (Unprotected Baseline) ---", flush=True)
    raw_fns = {spk: (lambda w: (w.copy(), {})) for spk in speakers}
    results["D_Raw"] = suite.evaluate_variant(
        "D_Raw", speakers, raw_fns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=False
    )

    # 2. Three controlled teacher variants (100% Original VSMask mechanism!)
    variants = [
        ("D0_OldTeacher", "adain"),
        ("D1_NewTeacher", "ov2"),
        ("D2_DualTeacher", "dual"),
    ]

    for vname, tmode in variants:
        print(f"\n--- Preparing & Evaluating {vname} (100% Orig VSMask Mechanism, Teacher={tmode}) ---", flush=True)
        protect_fns = {}
        for spk in speakers:
            info = splits["vctk"]["speakers"][spk]
            tgt_spk = info["target_opp_gender"]
            tgt_paths = splits["vctk"]["speakers"][tgt_spk]["train"]
            ckpt_path = CKPT_ROOT / vname / f"{spk}.pt"
            if args.retrain or not ckpt_path.exists():
                print(f"  Training {vname} for {spk} (target={tgt_spk})...", flush=True)
                net, dh = train_original_vsmask_with_teacher(
                    teacher_mode=tmode,
                    surrogate=surrogate,
                    spec_tfm=suite.spec_tfm,
                    victim_train_paths=info["train"],
                    target_paths=tgt_paths,
                    ckpt_path=ckpt_path,
                    meta_base={"speaker": spk, "target": tgt_spk, "n_mels": 512, "in_frames": IN_FRAMES, "out_frames": OUT_FRAMES},
                    eps=args.eps,
                )
            else:
                print(f"  Loading cached {ckpt_path}", flush=True)
                net, dh, _ = load_vsmask_checkpoint(ckpt_path, device=suite.device)

            def _make_fn(n_mod, d_h):
                return lambda w: protect_waveform_vsmask(w, n_mod, d_h, suite.spec_tfm, eps=args.eps, weighted=True, mode="vsmask")

            protect_fns[spk] = _make_fn(net, dh)

        results[vname] = suite.evaluate_variant(
            vname, speakers, protect_fns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=True
        )

        # Incremental checkpoint save after each variant
        out_json = OUT_DIR / f"step1_teacher_vs_mechanism_{args.speakers}.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Summary print
    print("\n================ STEP 1 DIAGNOSTIC SUMMARY ================", flush=True)
    header = f"{'Variant':<16} | {'STOI':>5} {'PESQ':>5} {'WER%':>5} {'QL1':>5} | {'AdaIN':>6} {'AutoVC':>6} {'OV2_Cl':>6} {'OV2_Op16':>8} {'OV2_MG':>6} | {'NS3_Cl':>6} {'NS3_Op16':>8} | {'Op16_cos':>8}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for kname in ["D_Raw", "D0_OldTeacher", "D1_NewTeacher", "D2_DualTeacher"]:
        r = results[kname]
        q = r["quality"]
        d = r["defense"]
        op_cos = r.get("band_cos_dir", {}).get("Opus16k", {}).get("all_cos_dir", 0.0)
        print(
            f"{kname:<16} | {q['stoi']:>5.3f} {q['squim_pesq']:>5.2f} {q['whisper_wer_pct']:>5.1f} {q['quiet_frame_mel_l1']:>5.3f} | "
            f"{d['AdaIN_clean']['asr_pct']:>5.1f}% {d['AutoVC_clean']['asr_pct']:>5.1f}% "
            f"{d['OV2_clean']['asr_pct']:>5.1f}% {d['OV2_Opus16k']['asr_pct']:>7.1f}% {d['OV2_MetricGAN']['asr_pct']:>5.1f}% | "
            f"{d['NS3_clean']['asr_pct']:>5.1f}% {d['NS3_Opus16k']['asr_pct']:>7.1f}% | {op_cos:>8.3f}",
            flush=True,
        )
    print(f"\nSaved full diagnostic JSON to: {OUT_DIR / f'step1_teacher_vs_mechanism_{args.speakers}.json'}", flush=True)


if __name__ == "__main__":
    main()
