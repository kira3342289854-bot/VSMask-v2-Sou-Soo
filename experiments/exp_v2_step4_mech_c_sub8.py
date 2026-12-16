"""
VSMask v2 — Stage 4 Full 8-Speaker Benchmark (SUB8, 24 unseen utterances):
Evaluating Mechanism C (Closed-Form Diagonal Bhattacharyya Cohort Divergence, NaVo Interspeech'26)
on top of the Stage 3 Ablation-Winning Mechanism A Champion Base!

Compares strictly apples-to-apples across ALL 8 balanced speakers (4M + 4F, 24 unseen test utterances):
  1. D_Raw            : Unprotected clean speech
  2. Orig_VSMask      : 100% Original Additive VSMask (2019 AdaIN-VC, eps=0.10)
  3. V2_MechA         : Mechanism A Champion (Co-Phase Smooth Multiplicative Vocal-Tract Filter
                        + u_base(f) + Causal PredictiveNet + Room-Tone Pass-Through, single-point target)
  4. V2_MechA_plus_C  : Mechanism A + Mechanism C (Opposite-gender cohort Gaussian Bhattacharyya Divergence)

STRICT ZERO-EXAMINER GUARANTEE:
  - OpenVoice V2 (2024), NaturalSpeech 3 FACodec (2024), AutoVC (2019), and ECAPA-TDNN are
    100% EXCLUDED from training — and ZERO extra neural models (not even WavLM!) are used!
  - Also evaluates per-speaker variance (std across 8 speakers) & worst-case speakers (p225, p252).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask
from train_predictive import IN_FRAMES, OUT_FRAMES
from v2_eval_harness import SUB8, V2BenchmarkSuite
from vsmask_v2_core import (
    MultiplicativeSpectralFilter,
    compute_cohort_gaussian_stats,
    load_v2_checkpoint,
    protect_waveform_v2,
    train_vsmask_v2,
)

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ORIG_SUB8 = PROJECT_ROOT / "code" / "checkpoints" / "exp3_robust_eps010" / "orig_eps010"
CKPT_ROOT = PROJECT_ROOT / "code" / "checkpoints" / "v2_step4_sub8"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp_v2_step4"


def speaker_variance_summary(res: dict, metric_key: str) -> dict:
    spk_asrs = [m[metric_key]["asr_pct"] for m in res["per_speaker"].values()]
    spk_scores = [m[metric_key]["score"] for m in res["per_speaker"].values()]
    worst_spk = max(res["per_speaker"].items(), key=lambda kv: kv[1][metric_key]["score"])
    return {
        "mean_asr_pct": round(float(np.mean(spk_asrs)), 2),
        "std_asr_pct": round(float(np.std(spk_asrs)), 2),
        "std_score": round(float(np.std(spk_scores)), 4),
        "worst_speaker": worst_spk[0],
        "worst_score": worst_spk[1][metric_key]["score"],
        "worst_asr_pct": worst_spk[1][metric_key]["asr_pct"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha_db", type=float, default=12.5)
    parser.add_argument("--smooth_k", type=int, default=7)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--n_utts", type=int, default=3)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    speakers = SUB8
    suite = V2BenchmarkSuite(splits)
    mult_filter = MultiplicativeSpectralFilter(smooth_freq_k=args.smooth_k, smooth_time_k=5).to(suite.device).eval()

    # Precompute opposite-gender cohort Gaussian stats (10 females / 10 males in VCTK)
    print("Precomputing opposite-gender cohort Gaussian distributions (10M / 10F)...", flush=True)
    cohort_by_gender = {}
    for target_gender, key in [("F", "females"), ("M", "males")]:
        cohort_spks = splits["vctk"][key]
        paths_list = [splits["vctk"]["speakers"][s]["train"] for s in cohort_spks]
        cohort_by_gender[target_gender] = compute_cohort_gaussian_stats(
            suite.adain, None, suite.spec_tfm, None, paths_list, suite.device, shrinkage=0.08
        )

    out_json = OUT_DIR / "step4_mech_c_sub8.json"
    results = {
        "stage": "v2_step4_mech_c_full_sub8",
        "speakers": speakers,
        "n_utts": args.n_utts,
        "alpha_db": args.alpha_db,
        "smooth_k": args.smooth_k,
    }

    # 1. Raw baseline
    print("\n--- [1/4] Evaluating D_Raw (8 speakers, 24 utts) ---", flush=True)
    raw_fns = {spk: (lambda w: (w.copy(), {})) for spk in speakers}
    results["D_Raw"] = suite.evaluate_variant(
        "D_Raw", speakers, raw_fns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=False
    )

    # 2. Original Additive VSMask (reusing existing eps=0.10 checkpoints trained on 2019 AdaIN-VC)
    print("\n--- [2/4] Evaluating Orig_VSMask (2019 AdaIN-VC additive baseline, eps=0.10) ---", flush=True)
    orig_fns = {}
    for spk in speakers:
        ckpt_p = CKPT_ORIG_SUB8 / f"{spk}.pt"
        net_o, dh_o, _ = load_vsmask_checkpoint(ckpt_p, device=suite.device)

        def _mk_orig(nm, dh):
            return lambda w: protect_waveform_vsmask(w, nm, dh, suite.spec_tfm, eps=0.10, weighted=True, mode="vsmask")

        orig_fns[spk] = _mk_orig(net_o, dh_o)
    results["Orig_VSMask"] = suite.evaluate_variant(
        "Orig_VSMask", speakers, orig_fns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=True
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 3 & 4: V2_MechA (Single-Point Target) vs V2_MechA_plus_C (Cohort Bhattacharyya Target)
    for tag, use_c in [("V2_MechA", False), ("V2_MechA_plus_C", True)]:
        print(f"\n--- Running [{tag}] (use_mech_c={use_c}, 8 speakers, ZERO modern models in training!) ---", flush=True)
        pfns = {}
        for spk in speakers:
            info = splits["vctk"]["speakers"][spk]
            tgt_spk = info["target_opp_gender"]
            tgt_gender = "F" if info["gender"] == "M" else "M"
            tgt_paths = splits["vctk"]["speakers"][tgt_spk]["train"]
            ckpt_p = CKPT_ROOT / tag / f"{spk}.pt"

            if args.retrain or not ckpt_p.exists():
                print(f"  Training [{tag}] for {spk} (target={'cohort_'+tgt_gender if use_c else tgt_spk})...", flush=True)
                net, u_h, u_b, _ = train_vsmask_v2(
                    adain=suite.adain,
                    wavlm=None,
                    spec_tfm=suite.spec_tfm,
                    mult_filter=mult_filter,
                    acoustic_loss=None,
                    codec_eot=None,
                    victim_train_paths=info["train"],
                    target_paths=tgt_paths,
                    ckpt_path=ckpt_p,
                    meta_base={"speaker": spk, "target": tgt_spk, "n_mels": 512, "in_frames": IN_FRAMES, "out_frames": OUT_FRAMES},
                    use_mech_a=True,
                    use_mech_b=False,
                    use_mech_c=use_c,
                    use_adain_compass=True,
                    cohort_stats=cohort_by_gender[tgt_gender] if use_c else None,
                    alpha_db=args.alpha_db,
                    w_adain=2.6,
                    w_wavlm=0.0,
                    w_c11=0.0,
                    w_acoustic=0.0,
                    w_mr_stft=0.0,
                    w_smooth=0.06,
                    header_steps=80,
                    pred_epochs=22,
                )
            else:
                print(f"  Loading cached {ckpt_p}", flush=True)
                net, u_h, u_b, _ = load_v2_checkpoint(ckpt_p, device=suite.device)

            def _mk_v2(nm, uh, ub):
                return lambda w: protect_waveform_v2(
                    w, nm, uh, ub, suite.spec_tfm, mult_filter,
                    use_mech_a=True, use_base_decomp=True, alpha_db=args.alpha_db, use_instant_fallback=False
                )

            pfns[spk] = _mk_v2(net, u_h, u_b)

        results[tag] = suite.evaluate_variant(
            tag, speakers, pfns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=True
        )
        results[tag]["variance_analysis"] = {
            mk: speaker_variance_summary(results[tag], mk)
            for mk in ["OV2_clean", "OV2_Opus16k", "NS3_clean", "NS3_Opus16k", "AdaIN_clean", "AutoVC_clean"]
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Print full 8-speaker summary table
    print("\n" + "=" * 140, flush=True)
    hdr = f"{'Variant (8 spk, 24 utt)':<22} | {'STOI':>5} {'PESQ':>5} {'WER%':>5} {'NSim':>5} {'QL1':>5} {'SNR':>5} | {'AdaIN':>6} {'AutoVC':>6} {'OV2_Cl':>6} {'OV2_Op16':>8} {'OV2_MG':>6} {'OV2_MC':>6} | {'NS3_Cl':>6} {'NS3_Op16':>8} | {'Op16c':>5} {'MGc':>5}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k in ["D_Raw", "Orig_VSMask", "V2_MechA", "V2_MechA_plus_C"]:
        r = results[k]
        q, d = r["quality"], r["defense"]
        op_c = r.get("band_cos_dir", {}).get("Opus16k", {}).get("all_cos_dir", 0.0)
        mg_c = r.get("band_cos_dir", {}).get("MetricGAN", {}).get("all_cos_dir", 0.0)
        print(
            f"{k:<22} | {q['stoi']:>5.3f} {q['squim_pesq']:>5.2f} {q['whisper_wer_pct']:>5.1f} {q['non_syn_sim']:>5.2f} {q['quiet_frame_mel_l1']:>5.3f} {q['wav_snr_db']:>+5.1f} | "
            f"{d['AdaIN_clean']['asr_pct']:>5.1f}% {d['AutoVC_clean']['asr_pct']:>5.1f}% "
            f"{d['OV2_clean']['asr_pct']:>5.1f}% {d['OV2_Opus16k']['asr_pct']:>7.1f}% {d['OV2_MetricGAN']['asr_pct']:>5.1f}% {d['OV2_MidCrop']['asr_pct']:>5.1f}% | "
            f"{d['NS3_clean']['asr_pct']:>5.1f}% {d['NS3_Opus16k']['asr_pct']:>7.1f}% | {op_c:>5.3f} {mg_c:>5.3f}",
            flush=True,
        )
    print("=" * 140, flush=True)

    print("\n--- Cross-Speaker Variance & Worst-Case Speaker (V2_MechA vs V2_MechA_plus_C) ---", flush=True)
    for mk in ["OV2_clean", "OV2_Opus16k", "NS3_clean", "NS3_Opus16k", "AdaIN_clean"]:
        va = results["V2_MechA"]["variance_analysis"][mk]
        vc = results["V2_MechA_plus_C"]["variance_analysis"][mk]
        print(
            f"  {mk:<14} | MechA: mean={va['mean_asr_pct']:5.1f}% std={va['std_asr_pct']:5.1f}% (worst {va['worst_speaker']}={va['worst_score']:.3f}) "
            f"|| +MechC: mean={vc['mean_asr_pct']:5.1f}% std={vc['std_asr_pct']:5.1f}% (worst {vc['worst_speaker']}={vc['worst_score']:.3f})",
            flush=True,
        )
    print(f"\nSaved full Stage 4 JSON to: {out_json}", flush=True)


if __name__ == "__main__":
    main()
