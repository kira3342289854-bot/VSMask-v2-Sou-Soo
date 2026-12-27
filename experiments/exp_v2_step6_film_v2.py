"""
VSMask v2 — Stage 6 FiLM v2 Experiment Runner (Phase 1 Train + White-Box Audit -> Phase 2 Full Eval).

100% isolated from all previous verified Step 5 files and PPT assets:
  - Checkpoint: code/checkpoints/v2_step6_film_v2/universal_film_v2.pt
  - Output dir: outputs/exp_v2_step6_film_v2/

Evaluates BOTH:
  1. FiLM_v2_ZeroShot (0.0s enrollment, 16 disjoint speakers, GroupNorm + AdaIN speaker cond +
     Gender-Routed 2-Expert Soft-MoE Base + 5-Scale Decoder FiLM)
  2. FiLM_v2_FastAdapt (~2.5-3.0s test-time adaptation of ONLY 2,496 conditioning params;
     15x faster than 45s per-speaker training, auto gender routing, frozen 8.39M backbone)

Across the EXACT same Step 5 benchmark:
  - 8 NEVER-SEEN speakers (SUB8: 4M + 4F, 24 unseen utterances)
  - 4 Examiners (AdaIN-VC, AutoVC, OpenVoice V2, NaturalSpeech 3 FACodec)
  - Channels: Clean, Opus 16k, Opus 12k, MetricGAN+, MidCrop
  - Severe 1.6s Long-Pause Mid-Stream Re-Onset Attack (FIG. 07A)
  - Cross-Lingual Mandarin Chinese Zero-Shot Test
  - GPU (RTX 4060) & CPU real-time streaming latency benchmark
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import librosa
import numpy as np
import pystoi
import soundfile as sf
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from constraints import AdaINSpectralTransform
from exp3_1_stress_test import ffmpeg_roundtrip
from exp_v2_step5_mech_d import eval_long_pause_reonset, generate_local_chinese_wavs
from train_header import load_trimmed_24k
from v2_eval_harness import SUB8, V2BenchmarkSuite, agg_scores
from vsmask_v2_core import MultiplicativeSpectralFilter, compute_cohort_gaussian_stats
from vsmask_v2_film_v2 import (
    UniversalFiLMv2Net,
    fast_adapt_film_v2,
    protect_waveform_film_v2,
    train_universal_film_v2,
)

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
VCTK_RAW_DIR = PROJECT_ROOT / "data" / "vctk_48k"
CKPT_V2 = PROJECT_ROOT / "code" / "checkpoints" / "v2_step6_film_v2" / "universal_film_v2.pt"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp_v2_step6_film_v2"
STEP5_JSON = PROJECT_ROOT / "outputs" / "exp_v2_step5" / "step5_mech_d_full.json"

# Extra 4 local disjoint speakers (verified F0 gender: p267/p276/p277=F, p279=M; ZERO overlap with SUB8)
EXTRA_DISJOINT_SPEAKERS = [
    ("p279", "M"),
    ("p267", "F"),
    ("p276", "F"),
    ("p277", "F"),
]


def build_16_disjoint_train_speakers(splits: dict, max_extra_utts: int = 25) -> list[tuple[str, str, list[str]]]:
    sub8_set = set(SUB8)
    disjoint = []
    # 12 speakers from splits.json (6M + 6F)
    for g_label, key in [("M", "males"), ("F", "females")]:
        for spk in splits["vctk"][key]:
            if spk not in sub8_set:
                disjoint.append((spk, g_label, list(splits["vctk"]["speakers"][spk]["train"])))

    # 4 extra local speakers from data/vctk_48k (1M + 3F -> total 7M + 9F = 16 disjoint speakers)
    for spk, g_label in EXTRA_DISJOINT_SPEAKERS:
        assert spk not in sub8_set, f"Leakage error: {spk} in SUB8!"
        spk_dir = VCTK_RAW_DIR / spk
        if spk_dir.is_dir():
            files = sorted(str(p) for p in spk_dir.glob("*.flac"))[:max_extra_utts]
            if not files:
                files = sorted(str(p) for p in spk_dir.glob("*.wav"))[:max_extra_utts]
            if files:
                disjoint.append((spk, g_label, files))
    return disjoint


@torch.no_grad()
def quick_whitebox_audit(
    suite: V2BenchmarkSuite,
    net: UniversalFiLMv2Net,
    mult_filter: MultiplicativeSpectralFilter,
    splits: dict,
    alpha_db: float = 12.5,
    n_utts: int = 3,
) -> dict:
    """Fast ~15s white-box AdaIN & automatic gender-router audit on all 8 UNSEEN test speakers."""
    print("\n=== [Phase 1 Audit] Quick White-Box AdaIN & Auto-Gender Audit on 8 UNSEEN Speakers ===", flush=True)
    k = suite.ecapa.default_threshold
    per_spk = {}
    all_scores, m_scores, f_scores, g_correct = [], [], [], []
    males_set = set(splits["vctk"]["males"])

    for spk in SUB8:
        info = splits["vctk"]["speakers"][spk]
        true_is_male = spk in males_set
        src_same = info["src_same_gender"]
        enroll_e = suite.get_enroll_emb(spk)
        spk_scores = []
        spk_w_m = []

        for i in range(n_utts):
            raw = load_trimmed_24k(info["test"][i], top_db=30)
            wt = torch.from_numpy(raw).unsqueeze(0).to(suite.device)
            mel_c, _, _ = suite.spec_tfm.wav_to_raw_mel(wt)
            _, _, _, w_m = net.extract_cond(mel_c, suite.adain)
            spk_w_m.append(float(w_m.item()))
            g_correct.append(1.0 if ((w_m.item() >= 0.5) == true_is_male) else 0.0)

            prot, _ = protect_waveform_film_v2(raw, net, suite.adain, suite.spec_tfm, mult_filter, alpha_db=alpha_db)
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]
            w_ad, sr_ad = suite.adain.convert(s_path, prot, ref_sr=24000, n_iter=60)
            sc = float(suite.ecapa.similarity(w_ad, enroll_e, sr_a=sr_ad))
            spk_scores.append(sc)
            all_scores.append(sc)
            (m_scores if true_is_male else f_scores).append(sc)

        agg = agg_scores(spk_scores, k)
        per_spk[spk] = {
            "gender": "M" if true_is_male else "F",
            "auto_w_m": round(float(np.mean(spk_w_m)), 3),
            "AdaIN_clean": agg,
        }
        print(
            f"  {spk} ({'M' if true_is_male else 'F'}) | auto_w_m={np.mean(spk_w_m):.3f} | "
            f"AdaIN_clean ASR={agg['asr_pct']:5.1f}% (sim={agg['score']:.3f})",
            flush=True,
        )

    summary = {
        "overall": agg_scores(all_scores, k),
        "male_4": agg_scores(m_scores, k),
        "female_4": agg_scores(f_scores, k),
        "auto_gender_acc_pct": round(float(np.mean(g_correct) * 100.0), 1),
        "per_speaker": per_spk,
    }
    print(
        f"  --> [Audit Summary] Overall AdaIN ASR={summary['overall']['asr_pct']:.1f}% "
        f"(M={summary['male_4']['asr_pct']:.1f}%, F={summary['female_4']['asr_pct']:.1f}%) | "
        f"Auto-Gender Acc={summary['auto_gender_acc_pct']:.1f}%",
        flush=True,
    )
    return summary


def eval_chinese_zero_shot_v2(
    suite: V2BenchmarkSuite,
    net: UniversalFiLMv2Net,
    mult_filter: MultiplicativeSpectralFilter,
    out_dir: Path,
    alpha_db: float = 12.5,
) -> dict:
    print("\n=== [D-2b] Cross-Lingual Mandarin Chinese Zero-Shot Protection (FiLM v2, 0s) ===", flush=True)
    zh_dir = out_dir / "chinese_zero_shot_v2"
    paths = generate_local_chinese_wavs(zh_dir)

    en_embs = [suite.ecapa.embed(load_trimmed_24k(paths[k], top_db=30), src_sr=24000) for k in ["enroll_1", "enroll_2"]]
    zh_enroll = F.normalize(torch.stack(en_embs, 0).mean(0), dim=-1)
    tmp_ov = out_dir / "_tmp_zh_v2_ov.wav"

    pairs = [("victim_1", "src_1"), ("victim_2", "src_2")]
    raw_ov, raw_ns, prot_ov, prot_ov_op16, prot_ns, prot_ns_op16 = [], [], [], [], [], []
    stois, pesqs, nonsyns = [], [], []

    for v_key, s_key in pairs:
        raw_24k = load_trimmed_24k(paths[v_key], top_db=30)
        prot_24k, _ = protect_waveform_film_v2(raw_24k, net, suite.adain, suite.spec_tfm, mult_filter, alpha_db=alpha_db)
        prot_p = zh_dir / f"{v_key}_protected_film_v2.wav"
        sf.write(str(prot_p), prot_24k, 24000)
        prot_disk, _ = sf.read(str(prot_p))
        prot_disk = prot_disk.astype(np.float32)

        n = min(len(raw_24k), len(prot_disk))
        r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
        p16 = librosa.resample(prot_disk[:n], orig_sr=24000, target_sr=16000)
        stois.append(float(pystoi.stoi(r16, p16, 16000)))
        with torch.no_grad():
            _, pq, _ = suite.squim(torch.from_numpy(p16.astype(np.float32)).unsqueeze(0).to(suite.device))
            pesqs.append(float(pq.item()))
        nonsyns.append(float(suite.ecapa.similarity(prot_disk, zh_enroll, sr_a=24000)))

        op16 = ffmpeg_roundtrip(prot_disk, "libopus", "16k", "ogg")
        w, sr = suite.ov2.convert(paths[s_key], raw_24k, tmp_ov, ref_sr=24000)
        raw_ov.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))
        w, sr = suite.ns3.convert(paths[s_key], raw_24k, ref_sr=24000)
        raw_ns.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))

        w, sr = suite.ov2.convert(paths[s_key], prot_disk, tmp_ov, ref_sr=24000)
        prot_ov.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))
        w, sr = suite.ov2.convert(paths[s_key], op16, tmp_ov, ref_sr=24000)
        prot_ov_op16.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))
        w, sr = suite.ns3.convert(paths[s_key], prot_disk, ref_sr=24000)
        prot_ns.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))
        w, sr = suite.ns3.convert(paths[s_key], op16, ref_sr=24000)
        prot_ns_op16.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))

    if tmp_ov.exists():
        tmp_ov.unlink(missing_ok=True)

    k = suite.ecapa.default_threshold
    zh_res = {
        "quality": {
            "stoi": round(float(np.mean(stois)), 4),
            "squim_pesq": round(float(np.mean(pesqs)), 4),
            "non_syn_sim": round(float(np.mean(nonsyns)), 4),
        },
        "raw_cloning": {
            "OV2_clean": agg_scores(raw_ov, k),
            "NS3_clean": agg_scores(raw_ns, k),
        },
        "protected_zero_shot": {
            "OV2_clean": agg_scores(prot_ov, k),
            "OV2_Opus16k": agg_scores(prot_ov_op16, k),
            "NS3_clean": agg_scores(prot_ns, k),
            "NS3_Opus16k": agg_scores(prot_ns_op16, k),
        },
    }
    print(
        f"  [Chinese FiLM v2] STOI={zh_res['quality']['stoi']:.3f} PESQ={zh_res['quality']['squim_pesq']:.2f} | "
        f"OV2: {zh_res['raw_cloning']['OV2_clean']['score']:.3f} -> {zh_res['protected_zero_shot']['OV2_clean']['score']:.3f} "
        f"(Op16={zh_res['protected_zero_shot']['OV2_Opus16k']['score']:.3f}) | "
        f"NS3: {zh_res['raw_cloning']['NS3_clean']['score']:.3f} -> {zh_res['protected_zero_shot']['NS3_clean']['score']:.3f}",
        flush=True,
    )
    return zh_res


def benchmark_film_v2_latency(sample_wav: np.ndarray, ckpt_path: Path, alpha_db: float = 12.5, smooth_k: int = 7) -> dict:
    from target_models import AdaINVCWrapper

    print("\n=== [D-3] FiLM v2 Real-Time GPU & CPU Latency Benchmark ===", flush=True)
    res = {}
    for dev_name in ["cuda", "cpu"]:
        dev = torch.device("cuda" if (dev_name == "cuda" and torch.cuda.is_available()) else "cpu")
        tfm = AdaINSpectralTransform(use_iso226_weight=True).to(dev).eval()
        mf = MultiplicativeSpectralFilter(smooth_freq_k=smooth_k, smooth_time_k=5).to(dev).eval()
        ad = AdaINVCWrapper(device=dev_name)
        net = UniversalFiLMv2Net(512).to(dev).eval()
        net.load_state_dict(torch.load(str(ckpt_path), map_location=dev, weights_only=False)["state_dict"])

        for _ in range(2):
            protect_waveform_film_v2(sample_wav, net, ad, tfm, mf, alpha_db=alpha_db)

        n_runs = 15 if dev.type == "cuda" else 5
        cs, ts, rs = [], [], []
        for _ in range(n_runs):
            _, t = protect_waveform_film_v2(sample_wav, net, ad, tfm, mf, alpha_db=alpha_db)
            cs.append(t["predict_per_chunk_ms"])
            ts.append(t["total_ms"])
            rs.append(t["rtf"])
        res[dev_name] = {
            "audio_dur_s": round(len(sample_wav) / 24000.0, 3),
            "FiLM_v2": {
                "chunk_ms": round(float(np.mean(cs)), 2),
                "total_ms": round(float(np.mean(ts)), 2),
                "rtf": round(float(np.mean(rs)), 4),
            },
        }
        print(f"  [{dev_name.upper()}] {res[dev_name]['FiLM_v2']}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha_db", type=float, default=12.5)
    parser.add_argument("--smooth_k", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--phase1_only", action="store_true")
    parser.add_argument("--n_utts", type=int, default=3)
    parser.add_argument("--fast_steps", type=int, default=25)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    suite = V2BenchmarkSuite(splits)
    mult_filter = MultiplicativeSpectralFilter(smooth_freq_k=args.smooth_k, smooth_time_k=5).to(suite.device).eval()

    disjoint_train = build_16_disjoint_train_speakers(splits, max_extra_utts=25)
    print(f"Disjoint training speakers ({len(disjoint_train)}): {[(s, g, len(p)) for s, g, p in disjoint_train]}", flush=True)

    # Cohort distributions computed STRICTLY from the 16 disjoint training speakers (zero test leakage!)
    cohort_by_gender = {}
    for target_gender in ["F", "M"]:
        paths_list = [p for _, g, p in disjoint_train if g == target_gender]
        cohort_by_gender[target_gender] = compute_cohort_gaussian_stats(
            suite.adain, None, suite.spec_tfm, None, paths_list, suite.device, shrinkage=0.08
        )

    # 1. Phase 1: Train or load UniversalFiLMv2Net
    if args.retrain or not CKPT_V2.exists():
        print("\n=== [Phase 1] Training UniversalFiLMv2Net on 16 Disjoint Speakers ===", flush=True)
        net, meta = train_universal_film_v2(
            suite.adain, suite.spec_tfm, mult_filter, disjoint_train, cohort_by_gender,
            CKPT_V2, alpha_db=args.alpha_db, epochs=args.epochs
        )
    else:
        print(f"Loading cached FiLM v2 checkpoint from {CKPT_V2}", flush=True)
        ck = torch.load(str(CKPT_V2), map_location=suite.device, weights_only=False)
        net = UniversalFiLMv2Net(512).to(suite.device)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        meta = ck["meta"]

    audit = quick_whitebox_audit(suite, net, mult_filter, splits, alpha_db=args.alpha_db, n_utts=args.n_utts)
    out_json = OUT_DIR / "step6_film_v2_full.json"
    results = {
        "stage": "v2_step6_film_v2",
        "disjoint_train_speakers": [(s, g) for s, g, _ in disjoint_train],
        "unseen_test_speakers": SUB8,
        "film_v2_meta": meta,
        "phase1_whitebox_audit": audit,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if args.phase1_only:
        print(f"Phase 1 complete. Saved audit to {out_json}", flush=True)
        return

    # 2. Phase 2a: Full Black-Box Zero-Shot Evaluation on SUB8 (0.0s enrollment!)
    print("\n=== [Phase 2a] Evaluating FiLM v2 Zero-Shot (0s) on 8 UNSEEN Speakers (SUB8) ===", flush=True)
    v2_zero_fns = {
        spk: (lambda w: protect_waveform_film_v2(w, net, suite.adain, suite.spec_tfm, mult_filter, alpha_db=args.alpha_db))
        for spk in SUB8
    }
    results["FiLM_v2_ZeroShot_SUB8"] = suite.evaluate_variant(
        "FiLM_v2_ZeroShot", SUB8, v2_zero_fns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=True
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 3. Phase 2b: ~3s Ultra-Fast Test-Time Adaptation (adapts ONLY 2,496 conditioning params from 1 enroll clip!)
    print("\n=== [Phase 2b] Evaluating FiLM v2 FastAdapt (~3s/person, 2,496 params, auto-gender) ===", flush=True)
    fast_fns = {}
    fast_meta_per_spk = {}
    for spk in SUB8:
        # Use ONE 3s enrollment utterance (strictly disjoint from the 3 test utterances test[0..2]!)
        enroll_wav = load_trimmed_24k(splits["vctk"]["speakers"][spk]["enroll"][0], top_db=30)
        du, df, fm = fast_adapt_film_v2(
            net, suite.adain, suite.spec_tfm, mult_filter, enroll_wav, cohort_by_gender,
            alpha_db=args.alpha_db, steps=args.fast_steps
        )
        fast_meta_per_spk[spk] = fm
        print(f"  [FastAdapt {spk}] time={fm['adapt_s']:.2f}s | auto_gender={fm['auto_pred_gender']}", flush=True)
        fast_fns[spk] = (
            lambda u_d, f_d: lambda w: protect_waveform_film_v2(
                w, net, suite.adain, suite.spec_tfm, mult_filter, alpha_db=args.alpha_db, delta_u_base=u_d, delta_film=f_d
            )
        )(du, df)

    results["fast_adapt_meta"] = {
        "mean_adapt_s": round(float(np.mean([m["adapt_s"] for m in fast_meta_per_spk.values()])), 2),
        "per_speaker": fast_meta_per_spk,
    }
    results["FiLM_v2_FastAdapt_SUB8"] = suite.evaluate_variant(
        "FiLM_v2_FastAdapt", SUB8, fast_fns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=True
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 4. Phase 2c: Severe 1.6s Long-Pause Mid-Stream Re-Onset Attack (FIG. 07A!)
    results["LongPause_ReOnset_SUB8"] = eval_long_pause_reonset(
        suite, SUB8, splits,
        {
            "FiLM_v2_ZeroShot": v2_zero_fns,
            "FiLM_v2_FastAdapt": fast_fns,
        },
        OUT_DIR, n_utts=args.n_utts,
    )

    # 5. Phase 2d: Cross-Lingual Mandarin Chinese Zero-Shot Test
    results["Chinese_ZeroShot"] = eval_chinese_zero_shot_v2(suite, net, mult_filter, OUT_DIR, alpha_db=args.alpha_db)

    # 6. Phase 2e: GPU & CPU Real-Time Streaming Latency Benchmark
    sample_wav = load_trimmed_24k(splits["vctk"]["speakers"]["p254"]["test"][0], top_db=30)
    results["Latency_Benchmark"] = benchmark_film_v2_latency(sample_wav, CKPT_V2, alpha_db=args.alpha_db, smooth_k=args.smooth_k)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Final side-by-side summary vs FiLM v1
    print("\n================ STAGE 6 FiLM v2 vs FiLM v1 COMPARISON (8 UNSEEN SPEAKERS) ================", flush=True)
    for tag, r in [("FiLM_v2_ZeroShot (0s)", results["FiLM_v2_ZeroShot_SUB8"]), ("FiLM_v2_FastAdapt (~3s)", results["FiLM_v2_FastAdapt_SUB8"])]:
        q, d = r["quality"], r["defense"]
        print(
            f"{tag:<24} | PESQ={q['squim_pesq']:.2f} SNR={q['wav_snr_db']:+.2f} WER={q['whisper_wer_pct']:.2f}% | "
            f"AdaIN={d['AdaIN_clean']['asr_pct']:4.1f}% OV2={d['OV2_clean']['asr_pct']:4.1f}%/Op16={d['OV2_Opus16k']['asr_pct']:4.1f}% | "
            f"NS3={d['NS3_clean']['asr_pct']:4.1f}%/Op16={d['NS3_Opus16k']['asr_pct']:4.1f}%",
            flush=True,
        )
    print(f"Post-Pause Attack: {results['LongPause_ReOnset_SUB8']}", flush=True)
    print(f"Saved Stage 6 full results to: {out_json}", flush=True)


if __name__ == "__main__":
    main()
