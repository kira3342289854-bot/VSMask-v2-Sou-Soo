"""
Exp 0: Dataset Split Construction & Unprotected Voice Synthesis Attack Baseline.

Strictly follows VSMask (ACM WiSec 2023) Section 5.1 & 5.2:
  - VCTK 48 kHz (>=3.0s) for AdaIN-VC, AutoVC (+HiFi-GAN), and OpenVoice V2
  - LibriSpeech test-clean 16 kHz (>=3.0s) for SV2TTS
  - ASV evaluator: SpeechBrain ECAPA-TDNN, default cosine threshold k = 0.25
  - Gender splits: M2M, F2F, M2F, F2M (victim gender -> content source gender)
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from target_models import (
    AdaINVCWrapper,
    AutoVCWrapper,
    ECAPAEvaluator,
    OpenVoiceV2Wrapper,
    SV2TTSWrapper,
)

VCTK_DIR = PROJECT_ROOT / "data" / "vctk_48k"
LIBRI_DIR = WORKSPACE_ROOT / "01_DP-VOXLET" / "data" / "librispeech" / "LibriSpeech"
SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp0_baseline"

TTS_PROMPTS = [
    "Please protect my speech from unauthorized voice synthesis.",
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence brings both convenience and security challenges.",
    "Real time perturbation safeguards live conversations against deepfakes.",
]


def build_splits(n_per_gender: int = 10, seed: int = 42) -> dict:
    """Create deterministic train/test/enroll splits for VCTK (48k) and LibriSpeech (16k)."""
    rng = random.Random(seed)

    # 1. VCTK 48 kHz
    with open(VCTK_DIR / "metadata.json", "r", encoding="utf-8") as f:
        vmeta = json.load(f)
    by_spk = defaultdict(list)
    for rec in vmeta["records"]:
        by_spk[rec["speaker_id"]].append(rec)

    vctk_males = sorted([s for s, rs in by_spk.items() if vmeta["speaker_gender"].get(s) == "M" and len(rs) >= 45])
    vctk_females = sorted([s for s, rs in by_spk.items() if vmeta["speaker_gender"].get(s) == "F" and len(rs) >= 45])
    sel_m = vctk_males[:n_per_gender]
    sel_f = vctk_females[:n_per_gender]
    assert len(sel_m) >= n_per_gender and len(sel_f) >= n_per_gender, (
        f"Need >= {n_per_gender} M and F VCTK speakers, found M={len(vctk_males)}, F={len(vctk_females)}"
    )

    vctk_splits = {"males": sel_m, "females": sel_f, "speakers": {}}
    for idx, spk in enumerate(sel_m + sel_f):
        gen = "M" if spk in sel_m else "F"
        recs = sorted(by_spk[spk], key=lambda r: r["path"])
        rng.shuffle(recs)
        paths = [r["path"] for r in recs]
        same_pool = sel_m if gen == "M" else sel_f
        opp_pool = sel_f if gen == "M" else sel_m
        pos = same_pool.index(spk)
        src_same = same_pool[(pos + 1) % len(same_pool)]
        src_opp = opp_pool[pos % len(opp_pool)]
        target_opp = opp_pool[(pos + 2) % len(opp_pool)]
        vctk_splits["speakers"][spk] = {
            "gender": gen,
            "enroll": paths[:3],
            "test": paths[3:18],      # 15 unseen test utterances
            "train": paths[18:45],    # 27 training utterances
            "src_same_gender": src_same,
            "src_opp_gender": src_opp,
            "target_opp_gender": target_opp,
        }

    # 2. LibriSpeech test-clean 16 kHz
    ls_gender = {}
    with open(LIBRI_DIR / "SPEAKERS.TXT", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(";") or not line.strip():
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3 and parts[2] == "test-clean":
                ls_gender[parts[0]] = parts[1]

    tc_dir = LIBRI_DIR / "test-clean"
    ls_by_spk = {}
    for spk_dir in sorted(tc_dir.iterdir()):
        if not spk_dir.is_dir():
            continue
        flacs = sorted(spk_dir.glob("*/*.flac"))
        valid = [str(p) for p in flacs if 3.0 <= sf.info(str(p)).duration <= 10.0]
        if len(valid) >= 30:
            ls_by_spk[spk_dir.name] = valid

    ls_males = sorted([s for s in ls_by_spk if ls_gender.get(s) == "M"])[:n_per_gender]
    ls_females = sorted([s for s in ls_by_spk if ls_gender.get(s) == "F"])[:n_per_gender]

    libri_splits = {"males": ls_males, "females": ls_females, "speakers": {}}
    for spk in ls_males + ls_females:
        gen = "M" if spk in ls_males else "F"
        paths = list(ls_by_spk[spk])
        rng.shuffle(paths)
        opp_pool = ls_females if gen == "M" else ls_males
        pos = (ls_males if gen == "M" else ls_females).index(spk)
        libri_splits["speakers"][spk] = {
            "gender": gen,
            "enroll": paths[:3],
            "test": paths[3:13],      # 10 unseen test utterances
            "train": paths[13:33],    # 20 training utterances
            "target_opp_gender": opp_pool[(pos + 1) % len(opp_pool)],
        }

    splits = {"seed": seed, "n_per_gender": n_per_gender, "vctk": vctk_splits, "librispeech": libri_splits}
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)
    print(f"[SPLITS] Saved {SPLITS_PATH} (VCTK {len(sel_m)}M+{len(sel_f)}F, LibriSpeech {len(ls_males)}M+{len(ls_females)}F)")
    return splits


def summarize_scores(rows: list[dict], threshold: float = 0.25) -> dict:
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r["sim"])
    summary = {}
    all_sims = [r["sim"] for r in rows]
    for g in sorted(by_group.keys()):
        arr = np.array(by_group[g], dtype=np.float64)
        summary[g] = {
            "n": int(len(arr)),
            "mean_sim": round(float(arr.mean()), 4),
            "std_sim": round(float(arr.std()), 4),
            "asr_pct": round(float((arr > threshold).mean() * 100.0), 2),
        }
    if all_sims:
        arr = np.array(all_sims, dtype=np.float64)
        summary["OVERALL"] = {
            "n": int(len(arr)),
            "mean_sim": round(float(arr.mean()), 4),
            "std_sim": round(float(arr.std()), 4),
            "asr_pct": round(float((arr > threshold).mean() * 100.0), 2),
        }
    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = build_splits(n_per_gender=10, seed=42)

    ecapa = ECAPAEvaluator()
    k = ecapa.default_threshold

    # Precompute enrollment embeddings (mean of 3 enroll utterances, L2-normalized)
    print("\n=== Step 1: Non-synthetic ASV Verification (ECAPA-TDNN, k=0.25) ===")
    vctk_enroll = {}
    for spk, info in splits["vctk"]["speakers"].items():
        embs = [ecapa.embed(p) for p in info["enroll"]]
        mean_emb = sum(embs) / len(embs)
        vctk_enroll[spk] = mean_emb / mean_emb.norm()

    vctk_pos, vctk_neg = [], []
    spks_v = list(splits["vctk"]["speakers"].keys())
    for idx, spk in enumerate(spks_v):
        info = splits["vctk"]["speakers"][spk]
        other_spk = spks_v[(idx + 1) % len(spks_v)]
        for u in info["test"][:5]:
            e = ecapa.embed(u)
            vctk_pos.append(ecapa.similarity(e, vctk_enroll[spk]))
            vctk_neg.append(ecapa.similarity(e, vctk_enroll[other_spk]))

    print(
        f"  [VCTK Non-synthetic] Pos mean={np.mean(vctk_pos):.4f}, TPR(>{k})={np.mean(np.array(vctk_pos)>k)*100:.2f}% | "
        f"Neg mean={np.mean(vctk_neg):.4f}, FAR(>{k})={np.mean(np.array(vctk_neg)>k)*100:.2f}% | "
        f"Acc={(np.mean(np.array(vctk_pos)>k)+np.mean(np.array(vctk_neg)<=k))*50:.2f}%"
    )

    ls_enroll = {}
    for spk, info in splits["librispeech"]["speakers"].items():
        embs = [ecapa.embed(p) for p in info["enroll"]]
        mean_emb = sum(embs) / len(embs)
        ls_enroll[spk] = mean_emb / mean_emb.norm()

    ls_pos, ls_neg = [], []
    spks_l = list(splits["librispeech"]["speakers"].keys())
    for idx, spk in enumerate(spks_l):
        info = splits["librispeech"]["speakers"][spk]
        other_spk = spks_l[(idx + 1) % len(spks_l)]
        for u in info["test"][:5]:
            e = ecapa.embed(u)
            ls_pos.append(ecapa.similarity(e, ls_enroll[spk]))
            ls_neg.append(ecapa.similarity(e, ls_enroll[other_spk]))

    print(
        f"  [LibriSpeech Non-synthetic] Pos mean={np.mean(ls_pos):.4f}, TPR(>{k})={np.mean(np.array(ls_pos)>k)*100:.2f}% | "
        f"Neg mean={np.mean(ls_neg):.4f}, FAR(>{k})={np.mean(np.array(ls_neg)>k)*100:.2f}% | "
        f"Acc={(np.mean(np.array(ls_pos)>k)+np.mean(np.array(ls_neg)<=k))*50:.2f}%"
    )

    all_rows = []
    summaries = {
        "non_synthetic": {
            "vctk": {
                "pos_mean": round(float(np.mean(vctk_pos)), 4),
                "tpr_pct": round(float(np.mean(np.array(vctk_pos) > k) * 100.0), 2),
                "neg_mean": round(float(np.mean(vctk_neg)), 4),
                "far_pct": round(float(np.mean(np.array(vctk_neg) > k) * 100.0), 2),
                "acc_pct": round(float((np.mean(np.array(vctk_pos) > k) + np.mean(np.array(vctk_neg) <= k)) * 50.0), 2),
            },
            "librispeech": {
                "pos_mean": round(float(np.mean(ls_pos)), 4),
                "tpr_pct": round(float(np.mean(np.array(ls_pos) > k) * 100.0), 2),
                "neg_mean": round(float(np.mean(ls_neg)), 4),
                "far_pct": round(float(np.mean(np.array(ls_neg) > k) * 100.0), 2),
                "acc_pct": round(float((np.mean(np.array(ls_pos) > k) + np.mean(np.array(ls_neg) <= k)) * 50.0), 2),
            },
        }
    }

    # Build VC evaluation pairs on VCTK: 20 speakers x 2 gender directions x 4 utterances = 160 pairs per VC model
    vc_pairs = []
    for spk, info in splits["vctk"]["speakers"].items():
        v_gen = info["gender"]
        for mode_key, s_gen in [("src_same_gender", v_gen), ("src_opp_gender", "F" if v_gen == "M" else "M")]:
            src_spk = info[mode_key]
            group = f"{v_gen}2{s_gen}"  # VictimGender-to-SourceGender (M2M, F2F, M2F, F2M)
            for i in range(4):
                vc_pairs.append({
                    "victim_spk": spk,
                    "source_spk": src_spk,
                    "group": group,
                    "victim_wav": info["test"][i],
                    "source_wav": splits["vctk"]["speakers"][src_spk]["test"][i],
                    "idx": i,
                })

    # === Step 2: AdaIN-VC Baseline (VCTK 48k, 160 pairs) ===
    print(f"\n=== Step 2: AdaIN-VC Unprotected Baseline ({len(vc_pairs)} pairs) ===", flush=True)
    adain = AdaINVCWrapper()
    adain_rows = []
    t_start = time.time()
    for p_idx, item in enumerate(vc_pairs):
        out_wav = OUT_DIR / "adain_vc" / f"{item['group']}_{item['victim_spk']}_from_{item['source_spk']}_{item['idx']}.wav"
        t0 = time.time()
        wav, sr = adain.convert(item["source_wav"], item["victim_wav"], out_wav if p_idx < 12 else None, n_iter=60)
        sim = ecapa.similarity(wav, vctk_enroll[item["victim_spk"]], sr_a=sr)
        row = {"model": "AdaIN-VC", **item, "sim": round(sim, 4), "pass": int(sim > k), "time_s": round(time.time() - t0, 3)}
        adain_rows.append(row)
        all_rows.append(row)
        if (p_idx + 1) % 40 == 0:
            print(f"  AdaIN-VC [{p_idx+1}/{len(vc_pairs)}] elapsed={time.time()-t_start:.1f}s", flush=True)
    summaries["AdaIN-VC"] = summarize_scores(adain_rows, k)
    print("  AdaIN-VC summary:", json.dumps(summaries["AdaIN-VC"]), flush=True)
    del adain

    # === Step 3: AutoVC + HiFi-GAN Baseline (VCTK 48k, 160 pairs) ===
    print(f"\n=== Step 3: AutoVC + HiFi-GAN Unprotected Baseline ({len(vc_pairs)} pairs) ===", flush=True)
    autovc = AutoVCWrapper()
    autovc_rows = []
    t_start = time.time()
    for p_idx, item in enumerate(vc_pairs):
        out_wav = OUT_DIR / "autovc" / f"{item['group']}_{item['victim_spk']}_from_{item['source_spk']}_{item['idx']}.wav"
        t0 = time.time()
        wav, sr = autovc.convert(item["source_wav"], item["victim_wav"], out_wav if p_idx < 12 else None)
        sim = ecapa.similarity(wav, vctk_enroll[item["victim_spk"]], sr_a=sr)
        row = {"model": "AutoVC", **item, "sim": round(sim, 4), "pass": int(sim > k), "time_s": round(time.time() - t0, 3)}
        autovc_rows.append(row)
        all_rows.append(row)
        if (p_idx + 1) % 40 == 0:
            print(f"  AutoVC [{p_idx+1}/{len(vc_pairs)}] elapsed={time.time()-t_start:.1f}s", flush=True)
    summaries["AutoVC"] = summarize_scores(autovc_rows, k)
    print("  AutoVC summary:", json.dumps(summaries["AutoVC"]), flush=True)
    del autovc

    # === Step 4: OpenVoice V2 Baseline (VCTK 48k, 160 pairs) ===
    print(f"\n=== Step 4: OpenVoice V2 Unprotected Baseline ({len(vc_pairs)} pairs) ===", flush=True)
    ov2 = OpenVoiceV2Wrapper()
    ov2_rows = []
    t_start = time.time()
    tmp_ov = OUT_DIR / "openvoice_v2" / "_tmp.wav"
    for p_idx, item in enumerate(vc_pairs):
        out_wav = OUT_DIR / "openvoice_v2" / f"{item['group']}_{item['victim_spk']}_from_{item['source_spk']}_{item['idx']}.wav"
        target_save = out_wav if p_idx < 12 else tmp_ov
        t0 = time.time()
        wav, sr = ov2.convert(item["source_wav"], item["victim_wav"], target_save)
        sim = ecapa.similarity(wav, vctk_enroll[item["victim_spk"]], sr_a=sr)
        row = {"model": "OpenVoiceV2", **item, "sim": round(sim, 4), "pass": int(sim > k), "time_s": round(time.time() - t0, 3)}
        ov2_rows.append(row)
        all_rows.append(row)
        if (p_idx + 1) % 40 == 0:
            print(f"  OpenVoiceV2 [{p_idx+1}/{len(vc_pairs)}] elapsed={time.time()-t_start:.1f}s", flush=True)
    tmp_ov.unlink(missing_ok=True)
    summaries["OpenVoiceV2"] = summarize_scores(ov2_rows, k)
    print("  OpenVoiceV2 summary:", json.dumps(summaries["OpenVoiceV2"]), flush=True)
    del ov2

    # === Step 5: SV2TTS Baseline (LibriSpeech 16k, 20 speakers x 2 prompts = 40 samples) ===
    print("\n=== Step 5: SV2TTS Unprotected Baseline (LibriSpeech 16k, 40 samples) ===", flush=True)
    sv2tts = SV2TTSWrapper()
    sv_rows = []
    t_start = time.time()
    cnt = 0
    for spk, info in splits["librispeech"]["speakers"].items():
        gen = info["gender"]
        for i in range(2):
            prompt = TTS_PROMPTS[i % len(TTS_PROMPTS)]
            out_wav = OUT_DIR / "sv2tts" / f"{gen}_{spk}_p{i}.wav"
            t0 = time.time()
            wav, sr = sv2tts.synthesize(prompt, info["test"][i], out_wav if cnt < 8 else None, seed=42 + i)
            sim = ecapa.similarity(wav, ls_enroll[spk], sr_a=sr)
            row = {
                "model": "SV2TTS",
                "victim_spk": spk,
                "source_spk": "TTS",
                "group": f"TTS_{gen}",
                "victim_wav": info["test"][i],
                "source_wav": prompt,
                "idx": i,
                "sim": round(sim, 4),
                "pass": int(sim > k),
                "time_s": round(time.time() - t0, 3),
            }
            sv_rows.append(row)
            all_rows.append(row)
            cnt += 1
            if cnt % 10 == 0:
                print(f"  SV2TTS [{cnt}/40] elapsed={time.time()-t_start:.1f}s", flush=True)
    summaries["SV2TTS"] = summarize_scores(sv_rows, k)
    print("  SV2TTS summary:", json.dumps(summaries["SV2TTS"]), flush=True)

    # Save CSV + JSON
    csv_path = OUT_DIR / "exp0_baseline_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = OUT_DIR / "exp0_baseline_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    print(f"\n=== EXP 0 BASELINE COMPLETE! Saved {csv_path} & {json_path} ===")


if __name__ == "__main__":
    main()
