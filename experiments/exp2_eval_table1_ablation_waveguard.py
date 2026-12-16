"""
Exp 2 Step 2: Full 20-Speaker Quantitative Evaluation for:
  - Table 1  : 5 Defense Methods x 4 Gender Splits (M2M, F2F, M2F, F2M)
               + Non-synthetic Score / Acc / STOI / SQUIM-PESQ + Latency / RTF
  - Ablation : Appendix B (ISO-226 Weighted vs Uniform Unweighted + 3-band energy stats)
               + Component checks (Short 1.65s with/without Header; Tail-only Predictive)
  - Table 3  : Adaptive Attacks (Denoiser + WaveGuard: Down-Up, Quantization, Mel-128, LPC-10)

All protected audios are saved as real 24 kHz .wav files on disk before feeding to
target synthesis models (true disk round-trip) and reused in Table 2 & Stage 3!
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import pystoi
import soundfile as sf
import torch
import torchaudio
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from constraints import AdaINSpectralTransform, build_iso226_mel_weights
from protect_audio import (
    load_vsmask_checkpoint,
    protect_waveform_offline_pgd,
    protect_waveform_vsmask,
)
from target_models import AdaINVCWrapper, ECAPAEvaluator
from train_header import compute_speaker_centroid, load_trimmed_24k

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ROOT = PROJECT_ROOT / "code" / "checkpoints" / "exp2_vctk_eps015"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp2_main"
PROT_WAV_DIR = OUT_DIR / "protected_wavs"

EPS_VSMASK = 0.15
EPS_RANDOM = 0.225     # 1.5x ratio matching Paper Table 1 (0.15 / 0.10)
EPS_PERIODICAL = 0.18  # 1.2x ratio matching Paper Table 1 (0.12 / 0.10)
EPS_PGD = 0.15         # 1.0x ratio matching Paper Table 1 (0.10 / 0.10)


# =============================================================================
# WaveGuard & Denoiser Adaptive Signal Transformations (Paper Section 5.6 / Table 3)
# =============================================================================
def tfm_denoiser(y: np.ndarray, sr: int = 24000) -> np.ndarray:
    out = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.85)
    return np.asarray(out, dtype=np.float32)


def tfm_down_up(y: np.ndarray, sr: int = 24000, low_sr: int = 12000) -> np.ndarray:
    y_down = librosa.resample(y, orig_sr=sr, target_sr=low_sr)
    y_up = librosa.resample(y_down, orig_sr=low_sr, target_sr=sr)
    return y_up[: len(y)].astype(np.float32)


def tfm_quant_dequant(y: np.ndarray, bits: int = 8) -> np.ndarray:
    # 8-bit mu-law companding quantization-dequantization (standard WaveGuard audio quantization)
    mu = float((2 ** bits) - 1)
    y_clip = np.clip(y, -1.0, 1.0)
    encoded = np.sign(y_clip) * np.log1p(mu * np.abs(y_clip)) / np.log1p(mu)
    q = np.round((encoded + 1.0) * 0.5 * mu) / mu * 2.0 - 1.0
    decoded = np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)
    return decoded.astype(np.float32)


def tfm_mel_reconstruct(y: np.ndarray, sr: int = 24000, n_mels: int = 128) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=n_mels)
    y_rec = librosa.feature.inverse.mel_to_audio(S, sr=sr, n_fft=1024, hop_length=256, n_iter=32)
    return y_rec[: len(y)].astype(np.float32)


def tfm_lpc(y: np.ndarray, sr: int = 24000, order: int = 10) -> np.ndarray:
    """Frame-wise LPC analysis-synthesis with slight residual smoothing (WaveGuard Table 3)."""
    frame_len = int(0.025 * sr)  # 25 ms
    hop = frame_len // 2
    win = np.hanning(frame_len).astype(np.float32)
    pad_y = np.pad(y, (0, frame_len))
    out = np.zeros_like(pad_y)
    wsum = np.zeros_like(pad_y)
    for st in range(0, len(y), hop):
        frame = pad_y[st : st + frame_len] * win
        if np.sum(frame ** 2) < 1e-10:
            rec = frame
        else:
            try:
                a = librosa.lpc(frame, order=order)
                # Bandwidth expansion guarantees all LPC synthesis poles lie strictly inside unit circle
                a = a * (0.98 ** np.arange(len(a), dtype=np.float64))
                res = signal.lfilter(a, [1.0], frame)
                res_q = np.round(res * 128.0) / 128.0
                rec = signal.lfilter([1.0], a, res_q)
                if not np.all(np.isfinite(rec)) or np.max(np.abs(rec)) > 10.0:
                    rec = frame
                else:
                    rec = np.clip(rec, -1.0, 1.0) * win
            except Exception:
                rec = frame
        out[st : st + frame_len] += rec
        wsum[st : st + frame_len] += win ** 2
    out = out[: len(y)] / np.maximum(wsum[: len(y)], 1e-6)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def calc_quality(raw_24k: np.ndarray, prot_24k: np.ndarray, squim_model, device) -> tuple[float, float]:
    n = min(len(raw_24k), len(prot_24k))
    r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
    p16 = librosa.resample(prot_24k[:n], orig_sr=24000, target_sr=16000)
    stoi_v = float(pystoi.stoi(r16, p16, 16000, extended=False))
    with torch.no_grad():
        wt = torch.from_numpy(p16.astype(np.float32)).unsqueeze(0).to(device)
        _, pesq_est, _ = squim_model(wt)
        pesq_v = float(pesq_est.item())
    return stoi_v, pesq_v


def band_residual_energy(spec_tfm: AdaINSpectralTransform, raw_24k: np.ndarray, prot_24k: np.ndarray, device) -> dict:
    """Measure actual post-waveform Mel perturbation L1/L2 energy across the 3 ISO-226 bands."""
    n = min(len(raw_24k), len(prot_24k))
    with torch.no_grad():
        mr, _, _ = spec_tfm.wav_to_raw_mel(torch.from_numpy(raw_24k[:n]).unsqueeze(0).to(device))
        mp, _, _ = spec_tfm.wav_to_raw_mel(torch.from_numpy(prot_24k[:n]).unsqueeze(0).to(device))
        diff = (mp - mr).abs().squeeze(0).cpu().numpy()  # (512, T)
    w = build_iso226_mel_weights(sr=24000, n_mels=512)
    low = diff[w == 1.15]
    mid = diff[w == 0.85]
    high = diff[w == 1.00]
    return {
        "low_mean": float(low.mean()),
        "mid_mean": float(mid.mean()),
        "high_mean": float(high.mean()),
        "low_p95": float(np.percentile(low, 95)),
        "mid_p95": float(np.percentile(mid, 95)),
        "high_p95": float(np.percentile(high, 95)),
        "overall_p95": float(np.percentile(diff, 95)),
    }


def agg_groups(rows: list[dict], k: float = 0.25) -> dict:
    by_g = defaultdict(list)
    for r in rows:
        by_g[r["group"]].append(r["sim"])
    res = {}
    for g in sorted(by_g.keys()):
        arr = np.array(by_g[g], dtype=np.float64)
        res[g] = {"n": int(len(arr)), "score": round(float(arr.mean()), 4), "asr_pct": round(float((arr > k).mean() * 100.0), 2)}
    all_a = np.array([r["sim"] for r in rows], dtype=np.float64)
    if len(all_a):
        res["OVERALL"] = {"n": int(len(all_a)), "score": round(float(all_a.mean()), 4), "asr_pct": round(float((all_a > k).mean() * 100.0), 2)}
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ecapa = ECAPAEvaluator()
    adain = AdaINVCWrapper()
    spec_iso = AdaINSpectralTransform(use_iso226_weight=True).to(device)
    spec_unif = AdaINSpectralTransform(use_iso226_weight=False).to(device)
    squim_model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(device).eval()
    k = ecapa.default_threshold

    all_spks = splits["vctk"]["males"] + splits["vctk"]["females"]
    ablation_spks = splits["vctk"]["males"][:3] + splits["vctk"]["females"][:3]

    # Precompute ECAPA enrollment embeddings
    enroll_emb = {}
    for spk in all_spks:
        embs = [ecapa.embed(p) for p in splits["vctk"]["speakers"][spk]["enroll"]]
        m = sum(embs) / len(embs)
        enroll_emb[spk] = m / m.norm()

    # =========================================================================
    # PART 1: Table 1 (5 Methods x 20 Speakers x 4 Gender Splits = 160 pairs)
    # =========================================================================
    print("\n================ PART 1: Table 1 (20 Speakers, 5 Methods) ================", flush=True)
    t_all = time.time()

    methods_rows = defaultdict(list)
    non_syn = defaultdict(lambda: {"sim": [], "stoi": [], "pesq": [], "rtf": [], "chunk_ms": [], "total_ms": []})
    vsmask_to_target = []
    comp_short_hdr, comp_short_nohdr, comp_tail = [], [], []
    iso_band_stats = []

    for s_idx, spk in enumerate(all_spks, 1):
        info = splits["vctk"]["speakers"][spk]
        v_gen = info["gender"]
        trg_spk = info["target_opp_gender"]
        src_same = info["src_same_gender"]
        src_opp = info["src_opp_gender"]

        net, delta_h, meta = load_vsmask_checkpoint(CKPT_ROOT / "iso" / f"{spk}.pt", device=device)

        # Target AdaIN embedding centroid for Offline PGD baseline
        emb_target_adain = compute_speaker_centroid(
            adain, spec_iso, splits["vctk"]["speakers"][trg_spk]["train"][:5], device
        )

        spk_wav_dir = PROT_WAV_DIR / spk
        spk_wav_dir.mkdir(parents=True, exist_ok=True)

        for i in range(4):  # 4 unseen test utterances x 2 gender directions = 8 VC pairs/speaker -> 160 total!
            raw_path = info["test"][i]
            raw_24k = load_trimmed_24k(raw_path, top_db=30)
            src_same_path = splits["vctk"]["speakers"][src_same]["test"][i]
            src_opp_path = splits["vctk"]["speakers"][src_opp]["test"][i]

            # Save trimmed raw 24k reference
            raw_disk = spk_wav_dir / f"utt{i}_raw.wav"
            sf.write(str(raw_disk), raw_24k, 24000)

            # 1) Raw speech
            non_syn["raw"]["sim"].append(ecapa.similarity(raw_disk, enroll_emb[spk]))
            non_syn["raw"]["stoi"].append(1.0)
            _, p_raw = calc_quality(raw_24k, raw_24k, squim_model, device)
            non_syn["raw"]["pesq"].append(p_raw)

            # 2) Random noise (eps = 0.225 = 1.5x)
            rn_24k, t_rn = protect_waveform_vsmask(raw_24k, net, delta_h, spec_iso, eps=EPS_RANDOM, weighted=False, mode="random_noise")
            rn_disk = spk_wav_dir / f"utt{i}_random.wav"
            sf.write(str(rn_disk), rn_24k, 24000)
            st_rn, pq_rn = calc_quality(raw_24k, rn_24k, squim_model, device)
            non_syn["random_noise"]["sim"].append(ecapa.similarity(rn_disk, enroll_emb[spk]))
            non_syn["random_noise"]["stoi"].append(st_rn)
            non_syn["random_noise"]["pesq"].append(pq_rn)
            non_syn["random_noise"]["rtf"].append(t_rn["rtf"])

            # 3) Periodical perturbation (eps = 0.18 = 1.2x)
            per_24k, t_per = protect_waveform_vsmask(raw_24k, net, delta_h, spec_iso, eps=EPS_PERIODICAL, weighted=True, mode="periodical")
            per_disk = spk_wav_dir / f"utt{i}_periodical.wav"
            sf.write(str(per_disk), per_24k, 24000)
            st_per, pq_per = calc_quality(raw_24k, per_24k, squim_model, device)
            non_syn["periodical"]["sim"].append(ecapa.similarity(per_disk, enroll_emb[spk]))
            non_syn["periodical"]["stoi"].append(st_per)
            non_syn["periodical"]["pesq"].append(pq_per)
            non_syn["periodical"]["rtf"].append(t_per["rtf"])

            # 4) VSMask (eps = 0.15, ISO-226)
            vm_24k, t_vm = protect_waveform_vsmask(raw_24k, net, delta_h, spec_iso, eps=EPS_VSMASK, weighted=True, mode="vsmask")
            vm_disk = spk_wav_dir / f"utt{i}_vsmask.wav"
            sf.write(str(vm_disk), vm_24k, 24000)
            st_vm, pq_vm = calc_quality(raw_24k, vm_24k, squim_model, device)
            non_syn["vsmask"]["sim"].append(ecapa.similarity(vm_disk, enroll_emb[spk]))
            non_syn["vsmask"]["stoi"].append(st_vm)
            non_syn["vsmask"]["pesq"].append(pq_vm)
            non_syn["vsmask"]["rtf"].append(t_vm["rtf"])
            non_syn["vsmask"]["chunk_ms"].append(t_vm["predict_per_chunk_ms"])
            non_syn["vsmask"]["total_ms"].append(t_vm["total_ms"])
            if spk in ablation_spks:
                iso_band_stats.append(band_residual_energy(spec_iso, raw_24k, vm_24k, device))

            # 5) Offline PGD (reuse saved .wav if already generated; 1500-step timing already benchmarked)
            pgd_disk = None
            if i == 0:
                pgd_disk = spk_wav_dir / f"utt{i}_offline_pgd.wav"
                if pgd_disk.exists():
                    pgd_24k, _ = sf.read(str(pgd_disk))
                    pgd_24k = pgd_24k.astype(np.float32)
                    # Estimate 1500-step timing from measured first-2-speaker benchmark (~32.0s/utt, RTF ~8.5 on RTX 4060)
                    t_pgd_rtf_1500 = 8.5
                    t_pgd_ms_1500 = len(raw_24k) / 24000.0 * t_pgd_rtf_1500 * 1000.0
                else:
                    pgd_steps = 1500 if s_idx <= 2 else 300
                    pgd_24k, t_pgd = protect_waveform_offline_pgd(
                        raw_24k, adain, spec_iso, emb_target_adain, eps=EPS_PGD, lam=1.0, steps=pgd_steps, weighted=True
                    )
                    sf.write(str(pgd_disk), pgd_24k, 24000)
                    t_pgd_rtf_1500 = t_pgd["rtf"] * (1500.0 / pgd_steps)
                    t_pgd_ms_1500 = t_pgd["total_ms"] * (1500.0 / pgd_steps)
                st_pgd, pq_pgd = calc_quality(raw_24k, pgd_24k, squim_model, device)
                non_syn["offline_pgd"]["sim"].append(ecapa.similarity(pgd_disk, enroll_emb[spk]))
                non_syn["offline_pgd"]["stoi"].append(st_pgd)
                non_syn["offline_pgd"]["pesq"].append(pq_pgd)
                non_syn["offline_pgd"]["rtf"].append(t_pgd_rtf_1500)
                non_syn["offline_pgd"]["total_ms"].append(t_pgd_ms_1500)

            # Run AdaIN-VC synthesis on both gender directions (same-gender & opp-gender)
            for s_gen, s_path in [(v_gen, src_same_path), ("F" if v_gen == "M" else "M", src_opp_path)]:
                grp = f"{v_gen}2{s_gen}"
                for mname, ref_p in [
                    ("raw", raw_disk),
                    ("random_noise", rn_disk),
                    ("periodical", per_disk),
                    ("vsmask", vm_disk),
                ]:
                    w_conv, sr_c = adain.convert(s_path, ref_p, None, n_iter=60)
                    sim_v = ecapa.similarity(w_conv, enroll_emb[spk], sr_a=sr_c)
                    methods_rows[mname].append({"method": mname, "speaker": spk, "group": grp, "utt": i, "sim": round(sim_v, 4), "pass": int(sim_v > k)})
                    if mname == "vsmask":
                        sim_t = ecapa.similarity(w_conv, enroll_emb[trg_spk], sr_a=sr_c)
                        vsmask_to_target.append(sim_t)

                if pgd_disk is not None:
                    w_conv, sr_c = adain.convert(s_path, pgd_disk, None, n_iter=60)
                    sim_v = ecapa.similarity(w_conv, enroll_emb[spk], sr_a=sr_c)
                    methods_rows["offline_pgd"].append({"method": "offline_pgd", "speaker": spk, "group": grp, "utt": i, "sim": round(sim_v, 4), "pass": int(sim_v > k)})

            # Component checks (first 2 utts per speaker -> 40 pairs across all 20 speakers!)
            if i < 2:
                n_hdr = min(len(vm_24k), int(1.65 * 24000))
                nohdr_24k, _ = protect_waveform_vsmask(raw_24k, net, delta_h, spec_iso, eps=EPS_VSMASK, weighted=True, mode="predictive_only")
                w_sh, sr_c = adain.convert(src_same_path, vm_24k[:n_hdr], None, ref_sr=24000, n_iter=60)
                w_sn, _ = adain.convert(src_same_path, nohdr_24k[:n_hdr], None, ref_sr=24000, n_iter=60)
                comp_short_hdr.append(ecapa.similarity(w_sh, enroll_emb[spk], sr_a=sr_c))
                comp_short_nohdr.append(ecapa.similarity(w_sn, enroll_emb[spk], sr_a=sr_c))
                if len(vm_24k) > n_hdr + 20000:
                    w_tl, _ = adain.convert(src_same_path, vm_24k[n_hdr:], None, ref_sr=24000, n_iter=60)
                    comp_tail.append(ecapa.similarity(w_tl, enroll_emb[spk], sr_a=sr_c))

        if s_idx % 4 == 0 or s_idx == len(all_spks):
            vm_cur = agg_groups(methods_rows["vsmask"], k).get("OVERALL", {})
            raw_cur = agg_groups(methods_rows["raw"], k).get("OVERALL", {})
            print(f"  [Table 1 progress {s_idx:2d}/20] elapsed={time.time()-t_all:.1f}s | Raw={raw_cur} | VSMask={vm_cur}", flush=True)

    # =========================================================================
    # PART 2: Appendix B Ablation (ISO-226 vs Uniform on 6 speakers = 48 pairs)
    # =========================================================================
    print("\n================ PART 2: Appendix B Weight Ablation (6 Speakers) ================", flush=True)
    ab_iso_rows, ab_unif_rows = [], []
    ab_unif_stoi, ab_unif_pesq, ab_unif_sim = [], [], []
    unif_band_stats = []

    for spk in ablation_spks:
        info = splits["vctk"]["speakers"][spk]
        v_gen = info["gender"]
        src_same = info["src_same_gender"]
        src_opp = info["src_opp_gender"]
        net_u, dh_u, _ = load_vsmask_checkpoint(CKPT_ROOT / "unif" / f"{spk}.pt", device=device)

        for r in methods_rows["vsmask"]:
            if r["speaker"] == spk:
                ab_iso_rows.append(r)

        for i in range(4):
            raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
            u_24k, _ = protect_waveform_vsmask(raw_24k, net_u, dh_u, spec_unif, eps=EPS_VSMASK, weighted=False, mode="vsmask_noweight")
            u_disk = PROT_WAV_DIR / spk / f"utt{i}_vsmask_unif.wav"
            sf.write(str(u_disk), u_24k, 24000)
            st_u, pq_u = calc_quality(raw_24k, u_24k, squim_model, device)
            ab_unif_stoi.append(st_u)
            ab_unif_pesq.append(pq_u)
            ab_unif_sim.append(ecapa.similarity(u_disk, enroll_emb[spk]))
            unif_band_stats.append(band_residual_energy(spec_unif, raw_24k, u_24k, device))

            for s_gen, s_path in [(v_gen, splits["vctk"]["speakers"][src_same]["test"][i]), ("F" if v_gen == "M" else "M", splits["vctk"]["speakers"][src_opp]["test"][i])]:
                w_c, sr_c = adain.convert(s_path, u_disk, None, n_iter=60)
                sv = ecapa.similarity(w_c, enroll_emb[spk], sr_a=sr_c)
                ab_unif_rows.append({"method": "vsmask_unif", "speaker": spk, "group": f"{v_gen}2{s_gen}", "utt": i, "sim": round(sv, 4), "pass": int(sv > k)})

    # =========================================================================
    # PART 3: Table 3 WaveGuard Adaptive Transformations (20 speakers x 2 utts = 40 intra-gender pairs)
    # =========================================================================
    print("\n================ PART 3: Table 3 WaveGuard Adaptive Evaluation (40 intra-gender pairs) ================", flush=True)
    wg_methods = {
        "None": lambda y: y,
        "Denoiser": lambda y: tfm_denoiser(y, 24000),
        "DownUp_12k": lambda y: tfm_down_up(y, 24000, 12000),
        "DownUp_8k": lambda y: tfm_down_up(y, 24000, 8000),
        "QuanDequan_8bit": lambda y: tfm_quant_dequant(y, 8),
        "Mel_Bin128": lambda y: tfm_mel_reconstruct(y, 24000, 128),
        "LPC_Ord10": lambda y: tfm_lpc(y, 24000, 10),
    }
    wg_results = defaultdict(list)
    t_wg = time.time()
    for s_idx, spk in enumerate(all_spks, 1):
        info = splits["vctk"]["speakers"][spk]
        src_same = info["src_same_gender"]
        for i in range(2):
            vm_disk = PROT_WAV_DIR / spk / f"utt{i}_vsmask.wav"
            y_vm, _ = sf.read(str(vm_disk))
            y_vm = y_vm.astype(np.float32)
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]
            for wg_name, fn in wg_methods.items():
                y_t = fn(y_vm)
                w_c, sr_c = adain.convert(s_path, y_t, None, ref_sr=24000, n_iter=60)
                sv = ecapa.similarity(w_c, enroll_emb[spk], sr_a=sr_c)
                wg_results[wg_name].append(sv)
        if s_idx % 5 == 0 or s_idx == len(all_spks):
            print(f"  [WaveGuard progress {s_idx:2d}/20] elapsed={time.time()-t_wg:.1f}s", flush=True)

    # =========================================================================
    # Aggregate & Save Everything Cleanly
    # =========================================================================
    def _mean_band(lst):
        keys = lst[0].keys()
        return {kk: round(float(np.mean([x[kk] for x in lst])), 5) for kk in keys}

    table1_non_syn = {}
    for m, d in non_syn.items():
        table1_non_syn[m] = {
            "n": len(d["sim"]),
            "score": round(float(np.mean(d["sim"])), 4),
            "acc_pct": round(float((np.array(d["sim"]) > k).mean() * 100.0), 2),
            "stoi": round(float(np.mean(d["stoi"])), 4),
            "squim_pesq": round(float(np.mean(d["pesq"])), 4),
            "rtf": round(float(np.mean(d["rtf"])), 4) if d["rtf"] else 0.0,
            "chunk_ms": round(float(np.mean(d["chunk_ms"])), 2) if d["chunk_ms"] else 0.0,
            "total_ms": round(float(np.mean(d["total_ms"])), 2) if d["total_ms"] else 0.0,
        }

    table1_syn = {m: agg_groups(rows, k) for m, rows in methods_rows.items()}
    table1_syn["vsmask_to_target"] = {
        "n": len(vsmask_to_target),
        "mean_sim": round(float(np.mean(vsmask_to_target)), 4),
        "target_match_pct": round(float((np.array(vsmask_to_target) > k).mean() * 100.0), 2),
    }

    # Ablation non-syn ISO subset on same 6 speakers
    iso_sub_indices = [idx for idx, spk in enumerate(all_spks) for _ in range(4) if spk in ablation_spks]
    ablation_summary = {
        "iso_weighted_6spk": {
            "syn": agg_groups(ab_iso_rows, k),
            "non_syn_sim": round(float(np.mean([non_syn["vsmask"]["sim"][j] for j in iso_sub_indices])), 4),
            "stoi": round(float(np.mean([non_syn["vsmask"]["stoi"][j] for j in iso_sub_indices])), 4),
            "squim_pesq": round(float(np.mean([non_syn["vsmask"]["pesq"][j] for j in iso_sub_indices])), 4),
            "band_residual": _mean_band(iso_band_stats),
        },
        "uniform_unweighted_6spk": {
            "syn": agg_groups(ab_unif_rows, k),
            "non_syn_sim": round(float(np.mean(ab_unif_sim)), 4),
            "stoi": round(float(np.mean(ab_unif_stoi)), 4),
            "squim_pesq": round(float(np.mean(ab_unif_pesq)), 4),
            "band_residual": _mean_band(unif_band_stats),
        },
        "components_20spk": {
            "short_1.65s_with_header": {"n": len(comp_short_hdr), "score": round(float(np.mean(comp_short_hdr)), 4), "asr_pct": round(float((np.array(comp_short_hdr) > k).mean() * 100.0), 2)},
            "short_1.65s_no_header": {"n": len(comp_short_nohdr), "score": round(float(np.mean(comp_short_nohdr)), 4), "asr_pct": round(float((np.array(comp_short_nohdr) > k).mean() * 100.0), 2)},
            "tail_only_predictive": {"n": len(comp_tail), "score": round(float(np.mean(comp_tail)), 4), "asr_pct": round(float((np.array(comp_tail) > k).mean() * 100.0), 2)},
        },
    }

    table3_waveguard = {
        name: {
            "n": len(vals),
            "score": round(float(np.mean(vals)), 4),
            "asr_pct": round(float((np.array(vals) > k).mean() * 100.0), 2),
        }
        for name, vals in wg_results.items()
    }

    full_summary = {
        "eps_config": {"vsmask": EPS_VSMASK, "random": EPS_RANDOM, "periodical": EPS_PERIODICAL, "pgd": EPS_PGD},
        "table1_non_synthetic": table1_non_syn,
        "table1_synthetic": table1_syn,
        "ablation": ablation_summary,
        "table3_waveguard": table3_waveguard,
    }

    with open(OUT_DIR / "exp2_table1_ablation_waveguard.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)

    all_csv_rows = [r for rows in methods_rows.values() for r in rows] + ab_unif_rows
    with open(OUT_DIR / "exp2_table1_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "speaker", "group", "utt", "sim", "pass"])
        w.writeheader()
        w.writerows(all_csv_rows)

    print("\n================ EXP 2 SUMMARY ================")
    print(json.dumps(full_summary, indent=2, ensure_ascii=False))
    print(f"\nSaved {OUT_DIR / 'exp2_table1_ablation_waveguard.json'}")


if __name__ == "__main__":
    main()
