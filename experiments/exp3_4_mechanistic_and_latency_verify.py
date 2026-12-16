"""
Exp 3 Step 4: Mechanistic Verification & Real-Time Latency Proof for Robust-VSMask.

Compares Orig_VSMask (eps=0.10) vs Robust_VSMask (eps=0.10) on the 8-speaker benchmark (24 utterances):
  1. Frequency-Band Perturbation Retention under Opus 16k & MetricGAN+ (<1.6k / 1.6-4k / >4k / All)
  2. Embedding Space Rebound (cos_to_raw: Clean vs Opus 16k vs MetricGAN+) across AdaIN / OpenVoiceV2 / ECAPA
  3. Causal Energy Gating Redistribution (Active-speech vs Quiet-frame perturbation RMS ratio)
  4. Real-Time Streaming Latency Benchmark on BOTH GPU and CPU (proving ZERO neural overhead!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from constraints import AdaINSpectralTransform
from exp3_1_stress_test import ffmpeg_roundtrip, measure_band_retention
from exp3_1b_enhancer_and_eps_probe import MetricGANPurifier
from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask
from robust_vsmask import protect_waveform_robust
from target_models import AdaINVCWrapper, ECAPAEvaluator, OpenVoiceV2Wrapper
from train_header import load_trimmed_24k

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp3_bonus"
DEMO_DIR = OUT_DIR / "robust_demo_wavs"
CKPT_ROBUST = PROJECT_ROOT / "code" / "checkpoints" / "exp3_robust_eps010"
SUB8 = ["p241", "p252", "p254", "p275", "p225", "p228", "p264", "p266"]


def _mean_dict(dicts: list[dict]) -> dict:
    keys = dicts[0].keys()
    return {k: round(float(np.mean([d[k] for d in dicts])), 4) for k in keys}


def _active_quiet_energy_stats(raw_24k: np.ndarray, prot_24k: np.ndarray, spec_tfm: AdaINSpectralTransform, device: torch.device) -> dict:
    n = min(len(raw_24k), len(prot_24k))
    wt_r = torch.from_numpy(raw_24k[:n].astype(np.float32)).unsqueeze(0).to(device)
    wt_p = torch.from_numpy(prot_24k[:n].astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        mel_r, _, _ = spec_tfm.wav_to_raw_mel(wt_r)
        mel_p, _, _ = spec_tfm.wav_to_raw_mel(wt_p)
    diff = (mel_p - mel_r).abs().squeeze(0).cpu().numpy()  # (512, T)
    # Classify quiet vs active frames by true waveform frame RMS (consistent with causal RMS gate)
    x = wt_r.unsqueeze(1)
    rms = torch.sqrt(
        F.avg_pool1d(F.pad(x * x, (1199, 0)), kernel_size=1200, stride=300) + 1e-10
    ).squeeze().cpu().numpy()
    T = diff.shape[-1]
    rms = rms[:T] if len(rms) >= T else np.pad(rms, (0, T - len(rms)), mode="edge")
    med_rms = float(np.median(rms))
    quiet_mask = rms < max(0.008, 0.35 * med_rms)
    active_mask = rms >= max(0.020, 1.0 * med_rms)
    q_l1 = float(diff[:, quiet_mask].mean()) if quiet_mask.any() else float(diff.mean())
    a_l1 = float(diff[:, active_mask].mean()) if active_mask.any() else float(diff.mean())
    all_l1 = float(diff.mean())
    wav_snr = 10.0 * np.log10((np.mean(raw_24k[:n] ** 2) + 1e-12) / (np.mean((prot_24k[:n] - raw_24k[:n]) ** 2) + 1e-12))
    return {
        "quiet_frame_mel_l1": q_l1,
        "active_frame_mel_l1": a_l1,
        "quiet_to_active_ratio": q_l1 / max(a_l1, 1e-8),
        "overall_mel_l1": all_l1,
        "wav_snr_db": float(wav_snr),
    }


def benchmark_latency(spec_tfm_gpu, device_gpu, sample_wav_24k: np.ndarray, min_gate: float = 0.35) -> dict:
    ckpt_orig = CKPT_ROBUST / "orig_eps010" / "p254.pt"
    ckpt_rob = CKPT_ROBUST / "full" / "p254.pt"
    results = {}

    for dev_name in ["cuda", "cpu"]:
        dev = torch.device("cuda" if (dev_name == "cuda" and torch.cuda.is_available()) else "cpu")
        tfm = AdaINSpectralTransform(use_iso226_weight=True).to(dev).eval()
        net_o, dh_o, _ = load_vsmask_checkpoint(ckpt_orig, device=dev)
        net_r, dh_r, _ = load_vsmask_checkpoint(ckpt_rob, device=dev)

        # Warmup
        for _ in range(3):
            protect_waveform_vsmask(sample_wav_24k, net_o, dh_o, tfm, eps=0.10, weighted=True, mode="vsmask")
            protect_waveform_robust(sample_wav_24k, net_r, dh_r, tfm, eps=0.10, use_energy_gate=True, min_gate=min_gate)

        n_runs = 20 if dev.type == "cuda" else 6
        o_chunk, o_tot, o_rtf = [], [], []
        r_chunk, r_tot, r_rtf = [], [], []
        for _ in range(n_runs):
            _, to = protect_waveform_vsmask(sample_wav_24k, net_o, dh_o, tfm, eps=0.10, weighted=True, mode="vsmask")
            _, tr = protect_waveform_robust(sample_wav_24k, net_r, dh_r, tfm, eps=0.10, use_energy_gate=True, min_gate=min_gate)
            o_chunk.append(to["predict_per_chunk_ms"])
            o_tot.append(to["total_ms"])
            o_rtf.append(to["rtf"])
            r_chunk.append(tr["predict_per_chunk_ms"])
            r_tot.append(tr["total_ms"])
            r_rtf.append(tr["rtf"])

        results[dev_name] = {
            "audio_dur_s": round(len(sample_wav_24k) / 24000.0, 3),
            "Orig_VSMask": {
                "chunk_ms": round(float(np.mean(o_chunk)), 2),
                "total_ms": round(float(np.mean(o_tot)), 2),
                "rtf": round(float(np.mean(o_rtf)), 4),
            },
            "Robust_VSMask": {
                "chunk_ms": round(float(np.mean(r_chunk)), 2),
                "total_ms": round(float(np.mean(r_tot)), 2),
                "rtf": round(float(np.mean(r_rtf)), 4),
            },
        }
    return results


def main():
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec_tfm = AdaINSpectralTransform(use_iso226_weight=True).to(device).eval()
    adain = AdaINVCWrapper()
    ov2 = OpenVoiceV2Wrapper()
    ecapa = ECAPAEvaluator()
    mgan = MetricGANPurifier(device)

    variants = {
        "Orig_VSMask": DEMO_DIR / "Orig_VSMask_eps010",
        "Robust_VSMask": DEMO_DIR / "Robust_VSMask_eps010",
    }

    band_ret = {v: {"Opus16k": [], "MetricGAN": []} for v in variants}
    drift = {v: {m: {"Clean": [], "Opus16k": [], "MetricGAN": []} for m in ["adain", "openvoice", "ecapa"]} for v in variants}
    energy_stats = {v: [] for v in variants}

    sample_wav = None
    for spk in SUB8:
        info = splits["vctk"]["speakers"][spk]
        for i in range(3):
            raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
            if sample_wav is None and len(raw_24k) >= 24000 * 3.5:
                sample_wav = raw_24k

            # Clean reference embeddings
            with torch.no_grad():
                wt_r = torch.from_numpy(raw_24k).unsqueeze(0).to(device)
                mel_r, _, _ = spec_tfm.wav_to_raw_mel(wt_r)
                e_ad_r = F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel_r), dim=-1)
                e_ov_r = F.normalize(ov2.extract_se(raw_24k, src_sr=24000).squeeze(-1), dim=-1)
                e_ec_r = ecapa.embed(raw_24k, src_sr=24000).unsqueeze(0)

            for vname, vdir in variants.items():
                p_path = vdir / spk / f"utt{i}.wav"
                prot_24k, _ = sf.read(str(p_path))
                prot_24k = prot_24k.astype(np.float32)

                energy_stats[vname].append(_active_quiet_energy_stats(raw_24k, prot_24k, spec_tfm, device))

                y_op16 = ffmpeg_roundtrip(prot_24k, "libopus", "16k", "ogg")
                y_mgan = mgan.purify(prot_24k)

                band_ret[vname]["Opus16k"].append(measure_band_retention(spec_tfm, raw_24k, prot_24k, y_op16, device))
                band_ret[vname]["MetricGAN"].append(measure_band_retention(spec_tfm, raw_24k, prot_24k, y_mgan, device))

                for cname, y_cur in [("Clean", prot_24k), ("Opus16k", y_op16), ("MetricGAN", y_mgan)]:
                    with torch.no_grad():
                        wt_c = torch.from_numpy(y_cur).unsqueeze(0).to(device)
                        mel_c, _, _ = spec_tfm.wav_to_raw_mel(wt_c)
                        e_ad_c = F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel_c), dim=-1)
                        e_ov_c = F.normalize(ov2.extract_se(y_cur, src_sr=24000).squeeze(-1), dim=-1)
                        e_ec_c = ecapa.embed(y_cur, src_sr=24000).unsqueeze(0)
                    drift[vname]["adain"][cname].append(float(F.cosine_similarity(e_ad_c, e_ad_r).item()))
                    drift[vname]["openvoice"][cname].append(float(F.cosine_similarity(e_ov_c, e_ov_r).item()))
                    drift[vname]["ecapa"][cname].append(float(F.cosine_similarity(e_ec_c, e_ec_r).item()))

    if sample_wav is None:
        sample_wav = load_trimmed_24k(splits["vctk"]["speakers"]["p254"]["test"][0], top_db=30)

    latency = benchmark_latency(spec_tfm, device, sample_wav, min_gate=0.35)

    out = {
        "n_speakers": len(SUB8),
        "n_utts": len(SUB8) * 3,
        "band_retention": {
            v: {ch: _mean_dict(lst) for ch, lst in ch_map.items()}
            for v, ch_map in band_ret.items()
        },
        "embedding_cos_to_raw": {
            v: {m: {ch: round(float(np.mean(vals)), 4) for ch, vals in ch_map.items()} for m, ch_map in m_map.items()}
            for v, m_map in drift.items()
        },
        "energy_gating_stats": {v: _mean_dict(lst) for v, lst in energy_stats.items()},
        "latency_benchmark": latency,
    }

    out_path = OUT_DIR / "exp3_4_mechanistic_and_latency.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"=== EXP 3.4 MECHANISTIC & LATENCY VERIFICATION COMPLETE! Saved {out_path} ===")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
