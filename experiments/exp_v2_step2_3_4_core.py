"""
VSMask v2 — Stage 2 Joint A+B, Stage 3 Controlled Ablation, & Stage 4 Mechanism C Runner.

STRICT ZERO-SHOT BLACK-BOX PROTOCOL:
  OpenVoice V2 (2024), NaturalSpeech 3 FACodec (2024), AutoVC (2019), and ECAPA-TDNN
  are 100% EXCLUDED from training!

Modes:
  --mode step2_ab   : Joint A + B validation on DIAG4 (compare directly against Step 1 D0/D1/D2!)
  --mode step3_abl  : Full orthogonal ablation (Only-A, Only-B, Zero-Clone-Examiner A+B, Joint A+B)
  --mode step4_c    : Mechanism C (Bhattacharyya cohort distribution) vs Joint A+B on DIAG4 or SUB8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from train_predictive import IN_FRAMES, OUT_FRAMES
from v2_eval_harness import DIAG4, SUB8, V2BenchmarkSuite
from vsmask_v2_core import (
    ModelAgnosticAcousticTimbreLoss,
    MultiplicativeSpectralFilter,
    PsychoacousticCodecEoT,
    compute_cohort_gaussian_stats,
    load_v2_checkpoint,
    protect_waveform_v2,
    train_vsmask_v2,
)
from wavlm_ssl_guide import WavLMFoundationGuide

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ROOT = PROJECT_ROOT / "code" / "checkpoints" / "v2_models"
OUT_ROOT = PROJECT_ROOT / "outputs" / "exp_v2_core"


def run_config(
    tag: str,
    speakers: list[str],
    splits: dict,
    suite: V2BenchmarkSuite,
    wavlm: WavLMFoundationGuide,
    mult_filter: MultiplicativeSpectralFilter,
    acoustic_loss: ModelAgnosticAcousticTimbreLoss,
    codec_eot: PsychoacousticCodecEoT,
    cfg: dict,
    out_dir: Path,
    retrain: bool = False,
    n_utts: int = 3,
    save_wavs: bool = True,
) -> dict:
    print(f"\n=== Running Variant [{tag}] | cfg={cfg} ===", flush=True)
    protect_fns = {}

    cohort_by_gender = {}
    if cfg.get("use_mech_c", False):
        print("  Precomputing opposite-gender cohort Gaussian distributions (AdaIN + WavLM + DSP)...", flush=True)
        for target_gender, key in [("F", "females"), ("M", "males")]:
            cohort_spks = splits["vctk"][key]
            paths_list = [splits["vctk"]["speakers"][s]["train"] for s in cohort_spks]
            cohort_by_gender[target_gender] = compute_cohort_gaussian_stats(
                suite.adain, wavlm, suite.spec_tfm, acoustic_loss, paths_list, suite.device
            )

    for spk in speakers:
        info = splits["vctk"]["speakers"][spk]
        tgt_spk = info["target_opp_gender"]
        tgt_gender = "F" if info["gender"] == "M" else "M"
        tgt_paths = splits["vctk"]["speakers"][tgt_spk]["train"]
        ckpt_path = CKPT_ROOT / tag / f"{spk}.pt"

        if retrain or not ckpt_path.exists():
            print(f"  Training [{tag}] for {spk} (target={tgt_spk})...", flush=True)
            net, u_h, u_b, _ = train_vsmask_v2(
                adain=suite.adain,
                wavlm=wavlm,
                spec_tfm=suite.spec_tfm,
                mult_filter=mult_filter,
                acoustic_loss=acoustic_loss,
                codec_eot=codec_eot,
                victim_train_paths=info["train"],
                target_paths=tgt_paths,
                ckpt_path=ckpt_path,
                meta_base={"speaker": spk, "target": tgt_spk, "n_mels": 512, "in_frames": IN_FRAMES, "out_frames": OUT_FRAMES},
                use_mech_a=cfg["use_mech_a"],
                use_mech_b=cfg["use_mech_b"],
                use_mech_c=cfg.get("use_mech_c", False),
                use_adain_compass=cfg.get("use_adain_compass", True),
                cohort_stats=cohort_by_gender.get(tgt_gender),
                eps=cfg.get("eps", 0.10),
                alpha_db=cfg.get("alpha_db", 12.0),
                w_adain=cfg.get("w_adain", 1.2),
                w_wavlm=cfg.get("w_wavlm", 2.2),
                w_c11=cfg.get("w_c11", 2.2),
                w_acoustic=cfg.get("w_acoustic", 0.4),
                w_mr_stft=cfg.get("w_mr_stft", 0.35),
                w_smooth=cfg.get("w_smooth", 0.06),
                header_steps=cfg.get("header_steps", 80),
                pred_epochs=cfg.get("pred_epochs", 22),
            )
        else:
            print(f"  Loading cached {ckpt_path}", flush=True)
            net, u_h, u_b, _ = load_v2_checkpoint(ckpt_path, device=suite.device)

        def _make_fn(n_mod, uh, ub, use_a, eps_v, adb, fb):
            return lambda w: protect_waveform_v2(
                w, n_mod, uh, ub, suite.spec_tfm, mult_filter,
                use_mech_a=use_a, use_base_decomp=use_a, eps=eps_v, alpha_db=adb, use_instant_fallback=fb
            )

        protect_fns[spk] = _make_fn(
            net, u_h, u_b, cfg["use_mech_a"], cfg.get("eps", 0.10), cfg.get("alpha_db", 12.0), cfg.get("use_instant_fallback", False)
        )

    res = suite.evaluate_variant(
        tag, speakers, protect_fns, out_dir,
        n_utts=n_utts, save_wavs=save_wavs, eval_mid_crop=True, eval_band_retention=True
    )
    res["config"] = cfg
    return res


def print_table(results: dict, keys: list[str]):
    print("\n" + "=" * 136, flush=True)
    hdr = f"{'Variant':<22} | {'STOI':>5} {'PESQ':>5} {'WER%':>5} {'NSim':>5} {'QL1':>5} {'SNR':>5} | {'AdaIN':>6} {'AutoVC':>6} {'OV2_Cl':>6} {'OV2_Op16':>8} {'OV2_MG':>6} | {'NS3_Cl':>6} {'NS3_Op16':>8} | {'Op16c':>5} {'MGc':>5}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k in keys:
        if k not in results:
            continue
        r = results[k]
        q = r["quality"]
        d = r["defense"]
        op_c = r.get("band_cos_dir", {}).get("Opus16k", {}).get("all_cos_dir", 0.0)
        mg_c = r.get("band_cos_dir", {}).get("MetricGAN", {}).get("all_cos_dir", 0.0)
        print(
            f"{k:<22} | {q['stoi']:>5.3f} {q['squim_pesq']:>5.2f} {q['whisper_wer_pct']:>5.1f} {q['non_syn_sim']:>5.2f} {q['quiet_frame_mel_l1']:>5.3f} {q['wav_snr_db']:>+5.1f} | "
            f"{d['AdaIN_clean']['asr_pct']:>5.1f}% {d['AutoVC_clean']['asr_pct']:>5.1f}% "
            f"{d['OV2_clean']['asr_pct']:>5.1f}% {d['OV2_Opus16k']['asr_pct']:>7.1f}% {d['OV2_MetricGAN']['asr_pct']:>5.1f}% | "
            f"{d['NS3_clean']['asr_pct']:>5.1f}% {d['NS3_Opus16k']['asr_pct']:>7.1f}% | {op_c:>5.3f} {mg_c:>5.3f}",
            flush=True,
        )
    print("=" * 136, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["step2_ab", "step3_abl", "step4_c"], required=True)
    parser.add_argument("--speakers", choices=["diag4", "sub8"], default="diag4")
    parser.add_argument("--alpha_db", type=float, default=12.0)
    parser.add_argument("--smooth_k", type=int, default=9)
    parser.add_argument("--w_mr_stft", type=float, default=0.35)
    parser.add_argument("--w_c11", type=float, default=2.2)
    parser.add_argument("--w_wavlm", type=float, default=2.2)
    parser.add_argument("--w_adain", type=float, default=1.2)
    parser.add_argument("--tag_suffix", type=str, default="final")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--n_utts", type=int, default=3)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    speakers = DIAG4 if args.speakers == "diag4" else SUB8
    suite = V2BenchmarkSuite(splits)
    wavlm = WavLMFoundationGuide(suite.device)
    mult_filter = MultiplicativeSpectralFilter(smooth_freq_k=args.smooth_k, smooth_time_k=5).to(suite.device).eval()
    acoustic_loss = ModelAgnosticAcousticTimbreLoss().to(suite.device).eval()
    codec_eot = PsychoacousticCodecEoT(suite.device).to(suite.device).eval()

    base_cfg = {
        "eps": 0.10,
        "alpha_db": args.alpha_db,
        "smooth_k": args.smooth_k,
        "w_adain": args.w_adain,
        "w_wavlm": args.w_wavlm,
        "w_c11": args.w_c11,
        "w_acoustic": 0.4,
        "w_mr_stft": args.w_mr_stft,
        "w_smooth": 0.06,
        "header_steps": 80,
        "pred_epochs": 22,
    }

    sfx = f"_{args.tag_suffix}" if args.tag_suffix else ""
    out_json = OUT_ROOT / f"{args.mode}_{args.speakers}{sfx}.json"
    results = {"mode": args.mode, "speakers": speakers, "n_utts": args.n_utts}

    if args.mode == "step2_ab":
        tag = f"V2_AB{sfx}"
        cfg = {**base_cfg, "use_mech_a": True, "use_mech_b": True, "use_mech_c": False, "use_adain_compass": True}
        results[tag] = run_config(tag, speakers, splits, suite, wavlm, mult_filter, acoustic_loss, codec_eot, cfg, OUT_ROOT, retrain=args.retrain, n_utts=args.n_utts)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print_table(results, [tag])

    elif args.mode == "step3_abl":
        configs = [
            (f"V2_OnlyA{sfx}", {**base_cfg, "use_mech_a": True, "use_mech_b": False, "use_mech_c": False, "use_adain_compass": True}),
            (f"V2_OnlyB{sfx}", {**base_cfg, "use_mech_a": False, "use_mech_b": True, "use_mech_c": False, "use_adain_compass": True}),
            (f"V2_ZeroClone_AB{sfx}", {**base_cfg, "use_mech_a": True, "use_mech_b": True, "use_mech_c": False, "use_adain_compass": False}),
            (f"V2_AB{sfx}", {**base_cfg, "use_mech_a": True, "use_mech_b": True, "use_mech_c": False, "use_adain_compass": True}),
        ]
        order = []
        for tag, cfg in configs:
            # Reuse already-trained V2_AB if present and not --retrain
            results[tag] = run_config(tag, speakers, splits, suite, wavlm, mult_filter, acoustic_loss, codec_eot, cfg, OUT_ROOT, retrain=args.retrain, n_utts=args.n_utts)
            order.append(tag)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        print_table(results, order)

    elif args.mode == "step4_c":
        configs = [
            (f"V2_AB{sfx}", {**base_cfg, "use_mech_a": True, "use_mech_b": True, "use_mech_c": False, "use_adain_compass": True}),
            (f"V2_ABC{sfx}", {**base_cfg, "use_mech_a": True, "use_mech_b": True, "use_mech_c": True, "use_adain_compass": True}),
        ]
        order = []
        for tag, cfg in configs:
            results[tag] = run_config(tag, speakers, splits, suite, wavlm, mult_filter, acoustic_loss, codec_eot, cfg, OUT_ROOT, retrain=args.retrain, n_utts=args.n_utts)
            order.append(tag)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        print_table(results, order)

    print(f"Saved results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
