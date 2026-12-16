"""
Exp 1: From-Scratch VSMask Core Validation & Hyperparameter Calibration.

Tests on 2 high-baseline VCTK speakers (p264 Female, p254 Male):
  1. Universal Header PGD training (1.65s = 132 frames, Eq. 4)
  2. Real-Time Predictive Network training (Table 4 exact, Eq. 3)
  3. True .wav disk round-trip evaluation (save protected .wav -> reload -> AdaIN-VC -> ECAPA-TDNN)
  4. Non-synthetic STOI, SQUIM-PESQ, and ECAPA similarity (anchored to Paper Table 1)
  5. Component sanity checks:
       - Short-clip attack (first 1.65s): Full VSMask vs Predictive-Only (no header)
       - Tail-clip attack (after 1.65s): Full VSMask (verifying predictive net standalone!)
       - With ISO-226 weight vs W/O weight (Appendix B preview)
  6. GPU & CPU streaming inference latency check (< 400 ms real-time budget)
  7. Early cross-model transfer check (AutoVC & OpenVoice V2)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pystoi
import soundfile as sf
import torch
import torchaudio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from constraints import AdaINSpectralTransform
from protect_audio import protect_waveform_vsmask, save_vsmask_checkpoint
from target_models import AdaINVCWrapper, AutoVCWrapper, ECAPAEvaluator, OpenVoiceV2Wrapper
from train_header import load_trimmed_24k, train_universal_header
from train_predictive import train_predictive_network

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ROOT = PROJECT_ROOT / "code" / "checkpoints"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp1_validate"


def compute_stoi_and_squim(raw_24k: np.ndarray, prot_24k: np.ndarray, squim_model, device) -> tuple[float, float]:
    n = min(len(raw_24k), len(prot_24k))
    r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
    p16 = librosa.resample(prot_24k[:n], orig_sr=24000, target_sr=16000)
    stoi_val = float(pystoi.stoi(r16, p16, 16000, extended=False))
    with torch.no_grad():
        wt = torch.from_numpy(p16.astype(np.float32)).unsqueeze(0).to(device)
        _, pesq_est, _ = squim_model(wt)
        pesq_val = float(pesq_est.item())
    return stoi_val, pesq_val


def evaluate_speaker_vsmask(
    spk: str,
    eps: float,
    weighted: bool,
    splits: dict,
    adain: AdaINVCWrapper,
    autovc: AutoVCWrapper,
    ov2: OpenVoiceV2Wrapper,
    ecapa: ECAPAEvaluator,
    squim_model,
    n_test: int = 8,
    save_ckpt: bool = True,
) -> dict:
    device = adain.device
    info = splits["vctk"]["speakers"][spk]
    trg_spk = info["target_opp_gender"]
    src_same = info["src_same_gender"]
    src_opp = info["src_opp_gender"]

    train_paths = info["train"]
    target_paths = splits["vctk"]["speakers"][trg_spk]["train"]
    test_paths = info["test"][:n_test]
    src_same_paths = splits["vctk"]["speakers"][src_same]["test"][:n_test]
    src_opp_paths = splits["vctk"]["speakers"][src_opp]["test"][:n_test]

    # Enrollment centroid (victim & target)
    embs_v = [ecapa.embed(p) for p in info["enroll"]]
    emb_vic = sum(embs_v) / len(embs_v)
    emb_vic = emb_vic / emb_vic.norm()

    embs_t = [ecapa.embed(p) for p in splits["vctk"]["speakers"][trg_spk]["enroll"]]
    emb_trg = sum(embs_t) / len(embs_t)
    emb_trg = emb_trg / emb_trg.norm()

    tag = f"{spk}_eps{eps:.2f}_{'iso' if weighted else 'unif'}"
    print(f"\n==================== Training {tag} (victim={spk}({info['gender']}), target={trg_spk}) ====================", flush=True)

    spec_tfm = AdaINSpectralTransform(use_iso226_weight=weighted).to(device)

    # 1. Train universal header (Eq. 4)
    delta_h, hdr_stats = train_universal_header(
        adain, spec_tfm, train_paths, target_paths,
        eps=eps, lam=1.0, steps=120, weighted=weighted, waveform_roundtrip=True, verbose=True
    )

    # 2. Train real-time predictive net (Eq. 3)
    net, pred_stats = train_predictive_network(
        adain, spec_tfm, delta_h, train_paths, target_paths,
        eps=eps, lam=1.0, epochs=25, lr=1e-3, weighted=weighted, waveform_roundtrip=True, verbose=True
    )

    if save_ckpt:
        ckpt_path = CKPT_ROOT / tag / "vsmask.pt"
        save_vsmask_checkpoint(
            ckpt_path, net, delta_h,
            meta={
                "speaker_id": spk,
                "gender": info["gender"],
                "target_speaker": trg_spk,
                "eps": eps,
                "weighted": weighted,
                "n_mels": 512,
                "in_frames": 100,
                "out_frames": 32,
                "header_stats": hdr_stats["final"],
                "pred_stats": pred_stats["final"],
            },
        )
        print(f"  [Saved] {ckpt_path} (total train time = {hdr_stats['elapsed_s'] + pred_stats['elapsed_s']:.1f}s)", flush=True)

    # 3. Evaluate on unseen test utterances with REAL .wav disk round-trip!
    spk_out = OUT_DIR / tag
    spk_out.mkdir(parents=True, exist_ok=True)
    k = ecapa.default_threshold

    metrics = {
        "tag": tag,
        "speaker": spk,
        "gender": info["gender"],
        "target_speaker": trg_spk,
        "eps": eps,
        "weighted": weighted,
        "train_header_s": hdr_stats["elapsed_s"],
        "train_pred_s": pred_stats["elapsed_s"],
        "train_total_s": round(hdr_stats["elapsed_s"] + pred_stats["elapsed_s"], 2),
    }

    non_syn_sim_raw, non_syn_sim_prot, stoi_list, squim_list = [], [], [], []
    adain_raw_same, adain_prot_same, adain_prot_to_trg = [], [], []
    adain_raw_opp, adain_prot_opp = [], []
    short_full_sim, short_nohdr_sim, tail_only_sim = [], [], []
    autovc_raw_sim, autovc_prot_sim = [], []
    ov2_raw_sim, ov2_prot_sim = [], []
    gpu_chunk_ms, gpu_total_ms = [], []

    for i in range(n_test):
        raw_24k = load_trimmed_24k(test_paths[i])
        prot_24k, t_gpu = protect_waveform_vsmask(raw_24k, net, delta_h, spec_tfm, eps=eps, weighted=weighted, mode="vsmask")
        gpu_chunk_ms.append(t_gpu["predict_per_chunk_ms"])
        gpu_total_ms.append(t_gpu["total_ms"])

        # Save real .wav to disk and reload (true disk round-trip!)
        raw_wav_p = spk_out / f"utt{i}_raw.wav"
        prot_wav_p = spk_out / f"utt{i}_prot.wav"
        sf.write(str(raw_wav_p), raw_24k, 24000)
        sf.write(str(prot_wav_p), prot_24k, 24000)

        # Non-synthetic metrics
        non_syn_sim_raw.append(ecapa.similarity(raw_wav_p, emb_vic))
        non_syn_sim_prot.append(ecapa.similarity(prot_wav_p, emb_vic))
        st_v, sq_v = compute_stoi_and_squim(raw_24k, prot_24k, squim_model, device)
        stoi_list.append(st_v)
        squim_list.append(sq_v)

        # AdaIN-VC same-gender & opp-gender (using saved .wav files!)
        w_rs, sr_a = adain.convert(src_same_paths[i], raw_wav_p, spk_out / f"utt{i}_adain_raw_same.wav" if i < 2 else None, n_iter=60)
        w_ps, _ = adain.convert(src_same_paths[i], prot_wav_p, spk_out / f"utt{i}_adain_prot_same.wav" if i < 2 else None, n_iter=60)
        adain_raw_same.append(ecapa.similarity(w_rs, emb_vic, sr_a=sr_a))
        adain_prot_same.append(ecapa.similarity(w_ps, emb_vic, sr_a=sr_a))
        adain_prot_to_trg.append(ecapa.similarity(w_ps, emb_trg, sr_a=sr_a))

        w_ro, _ = adain.convert(src_opp_paths[i], raw_wav_p, None, n_iter=60)
        w_po, _ = adain.convert(src_opp_paths[i], prot_wav_p, None, n_iter=60)
        adain_raw_opp.append(ecapa.similarity(w_ro, emb_vic, sr_a=sr_a))
        adain_prot_opp.append(ecapa.similarity(w_po, emb_vic, sr_a=sr_a))

        # Component checks on first 4 utterances:
        if i < 4:
            # (a) Short-clip blind-spot attack (first 1.65s = 39,600 samples)
            n_hdr = min(len(prot_24k), int(1.65 * 24000))
            prot_nohdr, _ = protect_waveform_vsmask(raw_24k, net, delta_h, spec_tfm, eps=eps, weighted=weighted, mode="predictive_only")
            w_sf, _ = adain.convert(src_same_paths[i], prot_24k[:n_hdr], None, ref_sr=24000, n_iter=60)
            w_sn, _ = adain.convert(src_same_paths[i], prot_nohdr[:n_hdr], None, ref_sr=24000, n_iter=60)
            short_full_sim.append(ecapa.similarity(w_sf, emb_vic, sr_a=sr_a))
            short_nohdr_sim.append(ecapa.similarity(w_sn, emb_vic, sr_a=sr_a))

            # (b) Tail-only attack (drop first 1.65s -> purely predictive network output!)
            if len(prot_24k) > n_hdr + 24000:
                w_tl, _ = adain.convert(src_same_paths[i], prot_24k[n_hdr:], None, ref_sr=24000, n_iter=60)
                tail_only_sim.append(ecapa.similarity(w_tl, emb_vic, sr_a=sr_a))

            # (c) Early cross-model check: AutoVC & OpenVoice V2
            w_avr, sr_av = autovc.convert(src_same_paths[i], raw_wav_p, None)
            w_avp, _ = autovc.convert(src_same_paths[i], prot_wav_p, None)
            autovc_raw_sim.append(ecapa.similarity(w_avr, emb_vic, sr_a=sr_av))
            autovc_prot_sim.append(ecapa.similarity(w_avp, emb_vic, sr_a=sr_av))

            tmp_ov = spk_out / "_tmp_ov.wav"
            w_ovr, sr_ov = ov2.convert(src_same_paths[i], raw_wav_p, tmp_ov)
            w_ovp, _ = ov2.convert(src_same_paths[i], prot_wav_p, tmp_ov)
            autovc_sr_dummy = sr_ov
            ov2_raw_sim.append(ecapa.similarity(w_ovr, emb_vic, sr_a=sr_ov))
            ov2_prot_sim.append(ecapa.similarity(w_ovp, emb_vic, sr_a=sr_ov))
            tmp_ov.unlink(missing_ok=True)

    # CPU latency benchmark on utterance 0
    net_cpu = net.cpu()
    dh_cpu = delta_h.cpu()
    spec_cpu = AdaINSpectralTransform(use_iso226_weight=weighted).cpu()
    raw0 = load_trimmed_24k(test_paths[0])
    _, t_cpu = protect_waveform_vsmask(raw0, net_cpu, dh_cpu, spec_cpu, eps=eps, weighted=weighted, mode="vsmask")
    net.to(device)

    def _agg(vals):
        arr = np.array(vals, dtype=np.float64)
        return {"mean": round(float(arr.mean()), 4), "asr_pct": round(float((arr > k).mean() * 100.0), 2)} if len(arr) else {}

    metrics.update({
        "non_synthetic": {
            "raw_sim": round(float(np.mean(non_syn_sim_raw)), 4),
            "prot_sim": round(float(np.mean(non_syn_sim_prot)), 4),
            "prot_acc_pct": round(float((np.array(non_syn_sim_prot) > k).mean() * 100.0), 2),
            "stoi": round(float(np.mean(stoi_list)), 4),
            "squim_pesq": round(float(np.mean(squim_list)), 4),
        },
        "adain_vc": {
            "raw_same_gender": _agg(adain_raw_same),
            "prot_same_gender": _agg(adain_prot_same),
            "prot_to_target": _agg(adain_prot_to_trg),
            "raw_opp_gender": _agg(adain_raw_opp),
            "prot_opp_gender": _agg(adain_prot_opp),
        },
        "component_checks": {
            "short_1.65s_with_header": _agg(short_full_sim),
            "short_1.65s_no_header": _agg(short_nohdr_sim),
            "tail_only_predictive": _agg(tail_only_sim),
        },
        "early_cross_model": {
            "autovc_raw": _agg(autovc_raw_sim),
            "autovc_prot": _agg(autovc_prot_sim),
            "openvoice_v2_raw": _agg(ov2_raw_sim),
            "openvoice_v2_prot": _agg(ov2_prot_sim),
        },
        "latency": {
            "gpu_chunk_ms": round(float(np.mean(gpu_chunk_ms)), 2),
            "gpu_total_ms": round(float(np.mean(gpu_total_ms)), 2),
            "cpu_timing": t_cpu,
        },
    })
    print(f"\n>>> SUMMARY [{tag}]:", json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return metrics


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ecapa = ECAPAEvaluator()
    adain = AdaINVCWrapper()
    autovc = AutoVCWrapper()
    ov2 = OpenVoiceV2Wrapper()
    squim_model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(device).eval()

    results = []
    # 1. Primary paper setup: p264 (F) eps=0.10 WITH ISO-226 weight
    results.append(evaluate_speaker_vsmask("p264", eps=0.10, weighted=True, splits=splits, adain=adain, autovc=autovc, ov2=ov2, ecapa=ecapa, squim_model=squim_model, n_test=8))
    # 2. Ablation / calibration check on p264: eps=0.10 W/O weight (Appendix B check)
    results.append(evaluate_speaker_vsmask("p264", eps=0.10, weighted=False, splits=splits, adain=adain, autovc=autovc, ov2=ov2, ecapa=ecapa, squim_model=squim_model, n_test=8, save_ckpt=False))
    # 3. Primary paper setup: p254 (M) eps=0.10 WITH ISO-226 weight
    results.append(evaluate_speaker_vsmask("p254", eps=0.10, weighted=True, splits=splits, adain=adain, autovc=autovc, ov2=ov2, ecapa=ecapa, squim_model=squim_model, n_test=8))

    out_json = OUT_DIR / "exp1_validation_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n=== EXP 1 VALIDATION COMPLETE! Saved {out_json} ===")


if __name__ == "__main__":
    main()
