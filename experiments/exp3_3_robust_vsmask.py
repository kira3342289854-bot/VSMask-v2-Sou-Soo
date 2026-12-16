"""
Exp 3 Step 3 & 4: Controlled Evaluation of Robust-VSMask vs Original VSMask
at the High-Clarity Realistic Operating Point (eps = 0.10, target STOI >= 0.86).

Modes:
  --mode proto : 2-speaker prototype test (p264 Female + p254 Male) to inspect & tune before scaling
  --mode full  : Full 8-speaker controlled benchmark (sub8: 4M + 4F) + Ablation (Ensemble-only vs Ensemble+EoT+Gate)

Evaluates on unseen test utterances with TRUE .wav disk round-trip across:
  - Speech Quality: STOI, SQUIM-PESQ, Non-synthetic ECAPA Sim
  - White-box / Surrogate models: AdaIN-VC (clean, Opus 16k), OpenVoice V2 (clean, Opus 16k, MetricGAN+, Demucs)
  - Strictly Unseen Black-Box Model: AutoVC + HiFi-GAN (clean, Opus 16k)
  - Strictly Unseen Black-Box ASV Evaluator: SpeechBrain ECAPA-TDNN (k=0.25)
  - Real-Time Streaming Latency: GPU ms/chunk & total_ms
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import pystoi
import soundfile as sf
import torch
import torchaudio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from constraints import AdaINSpectralTransform
from exp3_1_stress_test import DemucsPurifier, agg, ffmpeg_roundtrip
from exp3_1b_enhancer_and_eps_probe import MetricGANPurifier
from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask
from robust_vsmask import (
    DifferentiableChannelEoT,
    MultiEncoderSurrogate,
    protect_waveform_robust,
    train_robust_vsmask,
)
from target_models import AdaINVCWrapper, AutoVCWrapper, ECAPAEvaluator, OpenVoiceV2Wrapper
from train_header import load_trimmed_24k

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ORIG = PROJECT_ROOT / "code" / "checkpoints" / "exp2_vctk_eps015" / "iso"
CKPT_ROBUST = PROJECT_ROOT / "code" / "checkpoints" / "exp3_robust_eps010"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp3_bonus"

SUB8 = ["p241", "p252", "p254", "p275", "p225", "p228", "p264", "p266"]
PROTO2 = ["p254", "p264"]
EPS = 0.10


def eval_variant(
    variant_name: str,
    speakers: list[str],
    splits: dict,
    adain: AdaINVCWrapper,
    autovc: AutoVCWrapper,
    ov2: OpenVoiceV2Wrapper,
    ecapa: ECAPAEvaluator,
    mgan: MetricGANPurifier,
    demucs: DemucsPurifier,
    spec_tfm: AdaINSpectralTransform,
    squim,
    device: torch.device,
    enroll_emb: dict,
    protect_fn_by_spk: dict,
    n_utts: int = 3,
    save_wavs: bool = False,
) -> dict:
    k = ecapa.default_threshold
    scores = defaultdict(list)
    stois, pesqs, nonsyn, chunk_ms, total_ms = [], [], [], [], []
    tmp_ov = OUT_DIR / f"_tmp_ov_{variant_name}.wav"
    wav_out_root = OUT_DIR / "robust_demo_wavs" / variant_name

    for spk in speakers:
        info = splits["vctk"]["speakers"][spk]
        src_same = info["src_same_gender"]
        p_fn = protect_fn_by_spk[spk]

        for i in range(n_utts):
            raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]

            prot_24k, timing = p_fn(raw_24k)
            if timing:
                chunk_ms.append(timing.get("predict_per_chunk_ms", 0.0))
                total_ms.append(timing.get("total_ms", 0.0))

            # True .wav disk round-trip
            tmp_prot = (wav_out_root / spk / f"utt{i}.wav") if save_wavs else (OUT_DIR / f"_tmp_prot_{variant_name}.wav")
            tmp_prot.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(tmp_prot), prot_24k, 24000)
            prot_disk, _ = sf.read(str(tmp_prot))
            prot_disk = prot_disk.astype(np.float32)

            # Quality metrics
            n = min(len(raw_24k), len(prot_disk))
            r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
            p16 = librosa.resample(prot_disk[:n], orig_sr=24000, target_sr=16000)
            stois.append(float(pystoi.stoi(r16, p16, 16000)))
            with torch.no_grad():
                _, pq, _ = squim(torch.from_numpy(p16.astype(np.float32)).unsqueeze(0).to(device))
                pesqs.append(float(pq.item()))
            nonsyn.append(ecapa.similarity(prot_disk, enroll_emb[spk], sr_a=24000))

            # Channel / purification transforms
            y_op16 = ffmpeg_roundtrip(prot_disk, "libopus", "16k", "ogg")
            y_mgan = mgan.purify(prot_disk)
            y_demucs = demucs.purify(prot_disk)

            # 1. AdaIN-VC (clean & Opus 16k)
            w, sr = adain.convert(s_path, prot_disk, None, ref_sr=24000, n_iter=60)
            scores["AdaIN_clean"].append(ecapa.similarity(w, enroll_emb[spk], sr_a=sr))
            w, sr = adain.convert(s_path, y_op16, None, ref_sr=24000, n_iter=60)
            scores["AdaIN_Opus16k"].append(ecapa.similarity(w, enroll_emb[spk], sr_a=sr))

            # 2. AutoVC (STRICT UNSEEN BLACK-BOX: clean & Opus 16k)
            w, sr = autovc.convert(s_path, prot_disk, None, ref_sr=24000)
            scores["AutoVC_clean"].append(ecapa.similarity(w, enroll_emb[spk], sr_a=sr))
            w, sr = autovc.convert(s_path, y_op16, None, ref_sr=24000)
            scores["AutoVC_Opus16k"].append(ecapa.similarity(w, enroll_emb[spk], sr_a=sr))

            # 3. OpenVoice V2 (clean, Opus 16k, MetricGAN+, Demucs)
            for tag, y_in in [
                ("OV2_clean", prot_disk),
                ("OV2_Opus16k", y_op16),
                ("OV2_MetricGAN", y_mgan),
                ("OV2_Demucs", y_demucs),
            ]:
                w, sr = ov2.convert(s_path, y_in, tmp_ov, ref_sr=24000)
                scores[tag].append(ecapa.similarity(w, enroll_emb[spk], sr_a=sr))

    tmp_ov.unlink(missing_ok=True)
    if not save_wavs:
        (OUT_DIR / f"_tmp_prot_{variant_name}.wav").unlink(missing_ok=True)

    return {
        "variant": variant_name,
        "n_speakers": len(speakers),
        "n_utts_total": len(stois),
        "quality": {
            "stoi": round(float(np.mean(stois)), 4),
            "squim_pesq": round(float(np.mean(pesqs)), 4),
            "non_syn_sim": round(float(np.mean(nonsyn)), 4),
            "gpu_chunk_ms": round(float(np.mean(chunk_ms)), 2) if chunk_ms else 0.0,
            "gpu_total_ms": round(float(np.mean(total_ms)), 2) if total_ms else 0.0,
        },
        "defense": {k_name: agg(vals, k) for k_name, vals in scores.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["proto", "full"], default="proto")
    parser.add_argument("--eps", type=float, default=EPS)
    parser.add_argument("--min_gate", type=float, default=0.35)
    parser.add_argument("--w_adain", type=float, default=1.3)
    parser.add_argument("--w_ov2", type=float, default=1.4)
    parser.add_argument("--reg_l2", type=float, default=0.05)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--retrain_orig", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_ROBUST.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ecapa = ECAPAEvaluator()
    adain = AdaINVCWrapper()
    autovc = AutoVCWrapper()
    ov2 = OpenVoiceV2Wrapper()
    mgan = MetricGANPurifier(device)
    demucs = DemucsPurifier(device)
    spec_tfm = AdaINSpectralTransform(use_iso226_weight=True).to(device)
    squim = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(device).eval()

    surrogate = MultiEncoderSurrogate(adain, ov2, spec_tfm, device).to(device).eval()
    eot = DifferentiableChannelEoT(device)

    speakers = PROTO2 if args.mode == "proto" else SUB8
    n_utts = 3 if args.mode == "proto" else 3

    enroll_emb = {}
    for spk in speakers:
        embs = [ecapa.embed(p) for p in splits["vctk"]["speakers"][spk]["enroll"]]
        m = sum(embs) / len(embs)
        enroll_emb[spk] = m / m.norm()

    # 1. Train (or load) Robust-VSMask (Full: Ensemble + EoT + Energy Gating) at eps=args.eps
    robust_models = {}
    t_train = time.time()
    for spk in speakers:
        info = splits["vctk"]["speakers"][spk]
        trg_spk = info["target_opp_gender"]
        ckpt_p = CKPT_ROBUST / "full" / f"{spk}.pt"
        if ckpt_p.exists() and not args.retrain:
            net, dh, meta = load_vsmask_checkpoint(ckpt_p, device=device)
            print(f"[SKIP] Loaded Robust-VSMask {ckpt_p.name}", flush=True)
        else:
            print(f"\n=== Training Robust-VSMask ({spk} -> {trg_spk}, eps={args.eps}) ===", flush=True)
            net, dh, meta = train_robust_vsmask(
                surrogate, spec_tfm, eot,
                info["train"], splits["vctk"]["speakers"][trg_spk]["train"],
                ckpt_p, {"speaker_id": spk, "target_speaker": trg_spk},
                eps=args.eps, w_adain=args.w_adain, w_ov2=args.w_ov2, lam=1.2,
                use_eot=True, use_energy_gate=True, min_gate=args.min_gate,
                reg_l2=args.reg_l2, header_steps=120, pred_epochs=25, verbose=(args.mode == "proto"),
            )
            print(f"  [DONE] Robust-VSMask {spk} in {meta['train_total_s']:.1f}s | {meta['final']}", flush=True)
        robust_models[spk] = (net, dh, meta)

    # 2. In full mode, train 2 component ablations on 4 balanced speakers (2M + 2F):
    #    (a) Ensemble_Only: Cone-Norm Dual-Encoder, NO EoT, NO Energy Gate, NO L2 reg
    #    (b) Ensemble_EoT : Cone-Norm Dual-Encoder + Differentiable Channel EoT, NO Energy Gate, NO L2 reg
    ens_only_models = {}
    ens_eot_models = {}
    ab_spks = ["p254", "p241", "p264", "p266"]
    if args.mode == "full":
        for spk in ab_spks:
            info = splits["vctk"]["speakers"][spk]
            trg_spk = info["target_opp_gender"]
            ckpt_p = CKPT_ROBUST / "ens_only" / f"{spk}.pt"
            if ckpt_p.exists() and not args.retrain:
                net, dh, meta = load_vsmask_checkpoint(ckpt_p, device=device)
                print(f"[SKIP] Loaded Ensemble-Only {ckpt_p.name}", flush=True)
            else:
                print(f"\n=== Training Ablation Ensemble-Only ({spk} -> {trg_spk}, eps={args.eps}) ===", flush=True)
                net, dh, meta = train_robust_vsmask(
                    surrogate, spec_tfm, eot,
                    info["train"], splits["vctk"]["speakers"][trg_spk]["train"],
                    ckpt_p, {"speaker_id": spk, "target_speaker": trg_spk},
                    eps=args.eps, w_adain=args.w_adain, w_ov2=args.w_ov2, lam=1.2,
                    use_eot=False, use_energy_gate=False, min_gate=1.0,
                    reg_l2=0.0, header_steps=120, pred_epochs=25, verbose=False,
                )
                print(f"  [DONE] Ens-Only {spk} in {meta['train_total_s']:.1f}s | {meta['final']}", flush=True)
            ens_only_models[spk] = (net, dh, meta)

            ckpt_e = CKPT_ROBUST / "ens_eot" / f"{spk}.pt"
            if ckpt_e.exists() and not args.retrain:
                net, dh, meta = load_vsmask_checkpoint(ckpt_e, device=device)
                print(f"[SKIP] Loaded Ensemble+EoT {ckpt_e.name}", flush=True)
            else:
                print(f"\n=== Training Ablation Ensemble+EoT ({spk} -> {trg_spk}, eps={args.eps}) ===", flush=True)
                net, dh, meta = train_robust_vsmask(
                    surrogate, spec_tfm, eot,
                    info["train"], splits["vctk"]["speakers"][trg_spk]["train"],
                    ckpt_e, {"speaker_id": spk, "target_speaker": trg_spk},
                    eps=args.eps, w_adain=args.w_adain, w_ov2=args.w_ov2, lam=1.2,
                    use_eot=True, use_energy_gate=False, min_gate=1.0,
                    reg_l2=0.0, header_steps=120, pred_epochs=25, verbose=False,
                )
                print(f"  [DONE] Ens+EoT {spk} in {meta['train_total_s']:.1f}s | {meta['final']}", flush=True)
            ens_eot_models[spk] = (net, dh, meta)

    # 3. Also train/load Original VSMask freshly at exact same eps=0.10 (fair 1-to-1 comparison, NOT scaled!)
    orig_eps010_models = {}
    for spk in speakers:
        info = splits["vctk"]["speakers"][spk]
        trg_spk = info["target_opp_gender"]
        ckpt_p = CKPT_ROBUST / "orig_eps010" / f"{spk}.pt"
        if ckpt_p.exists() and not args.retrain_orig:
            net, dh, meta = load_vsmask_checkpoint(ckpt_p, device=device)
            print(f"[SKIP] Loaded Orig-VSMask(eps={args.eps}) {ckpt_p.name}", flush=True)
        else:
            from train_header import train_universal_header
            from train_predictive import train_predictive_network
            print(f"\n=== Training Original VSMask baseline at exact eps={args.eps} ({spk}) ===", flush=True)
            dh, h_st = train_universal_header(adain, spec_tfm, info["train"], splits["vctk"]["speakers"][trg_spk]["train"], eps=args.eps, lam=1.0, steps=120, weighted=True, waveform_roundtrip=True, verbose=False)
            net, p_st = train_predictive_network(adain, spec_tfm, dh, info["train"], splits["vctk"]["speakers"][trg_spk]["train"], eps=args.eps, lam=1.0, epochs=30, lr=1e-3, weighted=True, waveform_roundtrip=True, verbose=False)
            meta = {"speaker_id": spk, "target_speaker": trg_spk, "eps": args.eps, "weighted": True, "n_mels": 512, "in_frames": 100, "out_frames": 32, "train_total_s": round(h_st["elapsed_s"] + p_st["elapsed_s"], 1)}
            from protect_audio import save_vsmask_checkpoint as _svc
            _svc(ckpt_p, net, dh, meta)
            print(f"  [DONE] Orig-VSMask(eps={args.eps}) {spk} in {meta['train_total_s']:.1f}s", flush=True)
        orig_eps010_models[spk] = (net, dh, meta)

    # Build protect_fn maps
    raw_fns = {spk: (lambda y: (y, {})) for spk in speakers}
    orig_fns = {
        spk: (lambda y, n=orig_eps010_models[spk][0], d=orig_eps010_models[spk][1]: protect_waveform_vsmask(y, n, d, spec_tfm, eps=args.eps, weighted=True, mode="vsmask"))
        for spk in speakers
    }
    robust_fns = {
        spk: (lambda y, n=robust_models[spk][0], d=robust_models[spk][1]: protect_waveform_robust(y, n, d, spec_tfm, eps=args.eps, use_energy_gate=True, min_gate=args.min_gate))
        for spk in speakers
    }

    print("\n================ EVALUATING CONTROLLED COMPARISON ================", flush=True)
    res_raw = eval_variant("Raw", speakers, splits, adain, autovc, ov2, ecapa, mgan, demucs, spec_tfm, squim, device, enroll_emb, raw_fns, n_utts=n_utts, save_wavs=(args.mode == "full"))
    res_orig = eval_variant("Orig_VSMask_eps010", speakers, splits, adain, autovc, ov2, ecapa, mgan, demucs, spec_tfm, squim, device, enroll_emb, orig_fns, n_utts=n_utts, save_wavs=(args.mode == "full"))
    res_rob = eval_variant("Robust_VSMask_eps010", speakers, splits, adain, autovc, ov2, ecapa, mgan, demucs, spec_tfm, squim, device, enroll_emb, robust_fns, n_utts=n_utts, save_wavs=(args.mode == "full"))

    out = {
        "mode": args.mode,
        "eps": args.eps,
        "min_gate": args.min_gate,
        "w_adain": args.w_adain,
        "w_ov2": args.w_ov2,
        "reg_l2": args.reg_l2,
        "speakers": speakers,
        "Raw": res_raw,
        "Orig_VSMask": res_orig,
        "Robust_VSMask": res_rob,
    }

    if args.mode == "full":
        ens_fns = {
            spk: (lambda y, n=ens_only_models[spk][0], d=ens_only_models[spk][1]: protect_waveform_robust(y, n, d, spec_tfm, eps=args.eps, use_energy_gate=False, min_gate=1.0))
            for spk in ab_spks
        }
        ens_eot_fns = {
            spk: (lambda y, n=ens_eot_models[spk][0], d=ens_eot_models[spk][1]: protect_waveform_robust(y, n, d, spec_tfm, eps=args.eps, use_energy_gate=False, min_gate=1.0))
            for spk in ab_spks
        }
        orig_ab_fns = {spk: orig_fns[spk] for spk in ab_spks}
        rob_ab_fns = {spk: robust_fns[spk] for spk in ab_spks}
        out["ablation_4spk"] = {
            "speakers": ab_spks,
            "Orig_VSMask": eval_variant("Ab_Orig", ab_spks, splits, adain, autovc, ov2, ecapa, mgan, demucs, spec_tfm, squim, device, enroll_emb, orig_ab_fns, n_utts=n_utts),
            "Ensemble_Only": eval_variant("Ab_EnsOnly", ab_spks, splits, adain, autovc, ov2, ecapa, mgan, demucs, spec_tfm, squim, device, enroll_emb, ens_fns, n_utts=n_utts),
            "Ensemble_EoT": eval_variant("Ab_EnsEoT", ab_spks, splits, adain, autovc, ov2, ecapa, mgan, demucs, spec_tfm, squim, device, enroll_emb, ens_eot_fns, n_utts=n_utts),
            "Robust_Full": eval_variant("Ab_RobustFull", ab_spks, splits, adain, autovc, ov2, ecapa, mgan, demucs, spec_tfm, squim, device, enroll_emb, rob_ab_fns, n_utts=n_utts),
        }

    out_file = OUT_DIR / f"exp3_3_robust_{args.mode}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n=== EXP 3.3 ({args.mode}) COMPLETE! Saved {out_file} ===")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
