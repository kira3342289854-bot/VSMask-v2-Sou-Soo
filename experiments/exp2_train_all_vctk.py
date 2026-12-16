"""
Exp 2 Step 1: Train VSMask checkpoints for all 20 VCTK speakers (10M + 10F)
with ISO-226 three-band equal-loudness weighting (eps=0.15, calibrated to
Table 1 effective waveform budget & STOI ~0.85-0.88), plus 6 speakers (3M + 3F)
without weighting (Uniform) for Appendix B ablation.

Resumable: automatically skips any speaker whose checkpoint already exists.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from constraints import AdaINSpectralTransform
from protect_audio import save_vsmask_checkpoint
from target_models import AdaINVCWrapper
from train_header import train_universal_header
from train_predictive import train_predictive_network

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ROOT = PROJECT_ROOT / "code" / "checkpoints" / "exp2_vctk_eps015"
OUT_LOG = PROJECT_ROOT / "outputs" / "exp2_main" / "train_20spk_summary.json"

EPS = 0.15
HEADER_STEPS = 120
PRED_EPOCHS = 30


def train_one(
    spk: str,
    weighted: bool,
    splits: dict,
    adain: AdaINVCWrapper,
    spec_tfm: AdaINSpectralTransform,
) -> dict:
    info = splits["vctk"]["speakers"][spk]
    trg_spk = info["target_opp_gender"]
    train_paths = info["train"]
    target_paths = splits["vctk"]["speakers"][trg_spk]["train"]

    subdir = "iso" if weighted else "unif"
    ckpt_path = CKPT_ROOT / subdir / f"{spk}.pt"
    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        print(f"[SKIP] {subdir}/{spk}.pt already exists.", flush=True)
        return ckpt["meta"]

    print(f"\n=== Training [{subdir}] {spk} ({info['gender']}) -> target {trg_spk} ===", flush=True)
    delta_h, hdr_stats = train_universal_header(
        adain, spec_tfm, train_paths, target_paths,
        eps=EPS, lam=1.0, steps=HEADER_STEPS, weighted=weighted,
        waveform_roundtrip=True, verbose=False,
    )
    net, pred_stats = train_predictive_network(
        adain, spec_tfm, delta_h, train_paths, target_paths,
        eps=EPS, lam=1.0, epochs=PRED_EPOCHS, lr=1e-3, weighted=weighted,
        waveform_roundtrip=True, tail_loss_weight=0.5, verbose=False,
    )

    meta = {
        "speaker_id": spk,
        "gender": info["gender"],
        "target_speaker": trg_spk,
        "eps": EPS,
        "weighted": weighted,
        "n_mels": 512,
        "in_frames": 100,
        "out_frames": 32,
        "header_steps": HEADER_STEPS,
        "pred_epochs": PRED_EPOCHS,
        "train_header_s": hdr_stats["elapsed_s"],
        "train_pred_s": pred_stats["elapsed_s"],
        "train_total_s": round(hdr_stats["elapsed_s"] + pred_stats["elapsed_s"], 2),
        "header_final": hdr_stats["final"],
        "pred_final": pred_stats["final"],
    }
    save_vsmask_checkpoint(ckpt_path, net, delta_h, meta)
    print(
        f"  [DONE] {subdir}/{spk} in {meta['train_total_s']:.1f}s | "
        f"hdr cos_x={meta['header_final']['cos_x']:.3f} cos_y={meta['header_final']['cos_y']:.3f} | "
        f"pred cos_x={meta['pred_final']['cos_x']:.3f} cos_y={meta['pred_final']['cos_y']:.3f} "
        f"tail_cos_x={meta['pred_final']['tail_cos_x']:.3f}",
        flush=True,
    )
    return meta


def main():
    OUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    adain = AdaINVCWrapper()
    spec_iso = AdaINSpectralTransform(use_iso226_weight=True).to(adain.device)
    spec_unif = AdaINSpectralTransform(use_iso226_weight=False).to(adain.device)

    all_spks = splits["vctk"]["males"] + splits["vctk"]["females"]
    ablation_spks = splits["vctk"]["males"][:3] + splits["vctk"]["females"][:3]

    t0 = time.time()
    iso_metas = []
    for i, spk in enumerate(all_spks, 1):
        print(f"\n[ISO {i}/{len(all_spks)}] speaker={spk}", flush=True)
        iso_metas.append(train_one(spk, True, splits, adain, spec_iso))

    unif_metas = []
    for i, spk in enumerate(ablation_spks, 1):
        print(f"\n[UNIF Ablation {i}/{len(ablation_spks)}] speaker={spk}", flush=True)
        unif_metas.append(train_one(spk, False, splits, adain, spec_unif))

    summary = {
        "total_wall_s": round(time.time() - t0, 1),
        "eps": EPS,
        "header_steps": HEADER_STEPS,
        "pred_epochs": PRED_EPOCHS,
        "iso_speakers": iso_metas,
        "unif_ablation_speakers": unif_metas,
    }
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n=== ALL 26 VSMASK CHECKPOINTS TRAINED in {summary['total_wall_s']/60:.1f} min! Saved {OUT_LOG} ===")


if __name__ == "__main__":
    main()
