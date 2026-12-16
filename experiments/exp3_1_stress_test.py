"""
Exp 3 Step 1 & 2: Real-World Threat Stress Test & Mechanistic Data Collection
on all 20 VCTK speakers' original VSMask protected audios (from Exp 2).

Tests 3 modern threat axes:
  A. Cross-generation zero-shot cloning: OpenVoice V2 (20 speakers, 40 intra-gender pairs)
  B. Real-world lossy compression: FFmpeg Opus (32k / 16k / 12k) & AAC (32k)
  C. Modern deep neural purification: Demucs (htdemucs vocals stem extraction)

Simultaneously collects mechanistic evidence (Tier 3):
  1. Three-band Mel perturbation energy retention (<1.6kHz / 1.6-4kHz / >4kHz)
     before vs after Opus compression and Demucs purification.
  2. Multi-space speaker embeddings (AdaIN-VC 128-d, OpenVoice V2 256-d, ECAPA 192-d)
     for Raw, VSMask, VSMask+Opus16k, VSMask+Demucs, and Target Speaker -> saved to .npz
     for geometric drift / PCA / t-SNE analysis.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from constraints import AdaINSpectralTransform, build_iso226_mel_weights
from target_models import AdaINVCWrapper, AutoVCWrapper, ECAPAEvaluator, OpenVoiceV2Wrapper

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
PROT_DIR = PROJECT_ROOT / "outputs" / "exp2_main" / "protected_wavs"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp3_bonus"
PURIFIED_DIR = OUT_DIR / "transformed_wavs"


def ffmpeg_roundtrip(wav_24k: np.ndarray, codec: str, bitrate: str, ext: str) -> np.ndarray:
    """Encode 24 kHz mono wav with FFmpeg lossy codec and decode back to 24 kHz float32."""
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        enc_p = Path(td) / f"enc.{ext}"
        out_p = Path(td) / "out.wav"
        sf.write(str(in_p), np.clip(wav_24k, -1.0, 1.0), 24000)

        cmd_enc = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_p), "-ac", "1", "-c:a", codec, "-b:a", bitrate, str(enc_p)]
        r1 = subprocess.run(cmd_enc, capture_output=True, text=True)
        if r1.returncode != 0:
            raise RuntimeError(f"ffmpeg encode ({codec} {bitrate}) failed: {r1.stderr}")

        cmd_dec = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(enc_p), "-ar", "24000", "-ac", "1", str(out_p)]
        r2 = subprocess.run(cmd_dec, capture_output=True, text=True)
        if r2.returncode != 0:
            raise RuntimeError(f"ffmpeg decode ({codec} {bitrate}) failed: {r2.stderr}")

        y, _ = sf.read(str(out_p))
        y = np.asarray(y, dtype=np.float32).squeeze()
        # Match length safely
        if len(y) > len(wav_24k):
            y = y[: len(wav_24k)]
        elif len(y) < len(wav_24k):
            y = np.pad(y, (0, len(wav_24k) - len(y)))
        return y


class DemucsPurifier:
    """Deep neural audio purifier using pretrained Demucs (htdemucs) vocal stem separation."""

    def __init__(self, device: torch.device):
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        self.device = device
        self.apply_model = apply_model
        print("[Demucs] Loading htdemucs ...", flush=True)
        self.model = get_model("htdemucs").to(device)
        self.model.eval()
        self.sr = int(self.model.samplerate)  # 44100
        self.vocals_idx = list(self.model.sources).index("vocals")
        print(f"[Demucs] Ready! sr={self.sr}, sources={self.model.sources}, vocals_idx={self.vocals_idx}", flush=True)

    @torch.no_grad()
    def purify(self, wav_24k: np.ndarray) -> np.ndarray:
        y_44k = librosa.resample(wav_24k.astype(np.float32), orig_sr=24000, target_sr=self.sr)
        # Demucs expects (B, 2, T) stereo tensor
        stereo = np.stack([y_44k, y_44k], axis=0)
        x = torch.from_numpy(stereo).unsqueeze(0).to(self.device)
        # Normalize like demucs CLI
        ref = x.mean(1, keepdim=True)
        std = ref.std(dim=-1, keepdim=True) + 1e-6
        mean = ref.mean(dim=-1, keepdim=True)
        x_norm = (x - mean) / std
        sources = self.apply_model(self.model, x_norm, shifts=1, split=True, overlap=0.25, progress=False)
        vocals = (sources[0, self.vocals_idx] * std[0] + mean[0]).mean(dim=0).cpu().numpy()
        y_24k = librosa.resample(vocals.astype(np.float32), orig_sr=self.sr, target_sr=24000)
        if len(y_24k) > len(wav_24k):
            y_24k = y_24k[: len(wav_24k)]
        elif len(y_24k) < len(wav_24k):
            y_24k = np.pad(y_24k, (0, len(wav_24k) - len(y_24k)))
        return np.clip(y_24k, -1.0, 1.0).astype(np.float32)


def measure_band_retention(
    spec_tfm: AdaINSpectralTransform,
    raw_24k: np.ndarray,
    prot_24k: np.ndarray,
    tfm_24k: np.ndarray,
    device: torch.device,
) -> dict:
    """Measure residual perturbation energy relative to raw across ISO-226 bands."""
    n = min(len(raw_24k), len(prot_24k), len(tfm_24k))
    with torch.no_grad():
        mr, _, _ = spec_tfm.wav_to_raw_mel(torch.from_numpy(raw_24k[:n]).unsqueeze(0).to(device))
        mp, _, _ = spec_tfm.wav_to_raw_mel(torch.from_numpy(prot_24k[:n]).unsqueeze(0).to(device))
        mt, _, _ = spec_tfm.wav_to_raw_mel(torch.from_numpy(tfm_24k[:n]).unsqueeze(0).to(device))
        d_orig = (mp - mr).squeeze(0).cpu().numpy()     # original perturbation in Mel
        d_after = (mt - mr).squeeze(0).cpu().numpy()    # residual difference from raw after transform
        # Signed projection of d_after onto d_orig measures how much of the EXACT adversarial direction survives!
        w = build_iso226_mel_weights(sr=24000, n_mels=512)
        out = {}
        for name, mask in [("low", w == 1.15), ("mid", w == 0.85), ("high", w == 1.00), ("all", np.ones(512, dtype=bool))]:
            a = d_orig[mask].reshape(-1)
            b = d_after[mask].reshape(-1)
            cos_dir = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            proj_ratio = float(np.dot(a, b) / (np.dot(a, a) + 1e-8))
            l1_orig = float(np.mean(np.abs(a)))
            l1_after = float(np.mean(np.abs(b)))
            out[f"{name}_cos_dir"] = cos_dir
            out[f"{name}_proj_ratio"] = proj_ratio
            out[f"{name}_l1_orig"] = l1_orig
            out[f"{name}_l1_after"] = l1_after
        return out


def agg(vals: list[float], k: float = 0.25) -> dict:
    a = np.array(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "score": round(float(a.mean()), 4),
        "std": round(float(a.std()), 4),
        "asr_pct": round(float((a > k).mean() * 100.0), 2),
    } if len(a) else {}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PURIFIED_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ecapa = ECAPAEvaluator()
    k = ecapa.default_threshold
    adain = AdaINVCWrapper()
    autovc = AutoVCWrapper()
    ov2 = OpenVoiceV2Wrapper()
    demucs = DemucsPurifier(device)
    spec_tfm = AdaINSpectralTransform(use_iso226_weight=True).to(device)

    all_spks = splits["vctk"]["males"] + splits["vctk"]["females"]

    # Enrollment embeddings
    enroll_emb = {}
    for spk in all_spks:
        embs = [ecapa.embed(p) for p in splits["vctk"]["speakers"][spk]["enroll"]]
        m = sum(embs) / len(embs)
        enroll_emb[spk] = m / m.norm()

    # Conditions to evaluate across all 20 speakers x 2 utterances = 40 intra-gender pairs
    # Format: cond_name -> transform_fn(wav_24k)
    transforms = {
        "Raw": None,
        "Raw+Demucs": lambda y: demucs.purify(y),
        "VSMask": lambda y: y,
        "VSMask+Opus32k": lambda y: ffmpeg_roundtrip(y, "libopus", "32k", "ogg"),
        "VSMask+Opus16k": lambda y: ffmpeg_roundtrip(y, "libopus", "16k", "ogg"),
        "VSMask+Opus12k": lambda y: ffmpeg_roundtrip(y, "libopus", "12k", "ogg"),
        "VSMask+AAC32k": lambda y: ffmpeg_roundtrip(y, "aac", "32k", "m4a"),
        "VSMask+Demucs": lambda y: demucs.purify(y),
        "VSMask+Opus16k+Demucs": lambda y: demucs.purify(ffmpeg_roundtrip(y, "libopus", "16k", "ogg")),
    }

    scores = defaultdict(lambda: defaultdict(list))  # scores[model][cond] -> list of sims
    csv_rows = []
    retention_stats = defaultdict(list)  # cond -> list of band retention dicts

    # Embedding trajectory storage for mechanistic PCA/t-SNE (first 6 speakers, utt 0 & 1)
    emb_records = {"speaker": [], "gender": [], "cond": [], "adain": [], "openvoice": [], "ecapa": []}
    mech_spks = set(splits["vctk"]["males"][:3] + splits["vctk"]["females"][:3])

    tmp_ov = OUT_DIR / "_tmp_ov.wav"
    t0 = time.time()

    for s_idx, spk in enumerate(all_spks, 1):
        info = splits["vctk"]["speakers"][spk]
        src_same = info["src_same_gender"]
        trg_spk = info["target_opp_gender"]
        spk_out = PURIFIED_DIR / spk
        spk_out.mkdir(parents=True, exist_ok=True)

        for i in range(2):
            raw_p = PROT_DIR / spk / f"utt{i}_raw.wav"
            vm_p = PROT_DIR / spk / f"utt{i}_vsmask.wav"
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]

            raw_24k, _ = sf.read(str(raw_p))
            raw_24k = raw_24k.astype(np.float32)
            vm_24k, _ = sf.read(str(vm_p))
            vm_24k = vm_24k.astype(np.float32)

            # Generate all transformed waveforms once per utterance
            wav_map = {}
            for cname, fn in transforms.items():
                if cname == "Raw":
                    wav_map[cname] = raw_24k
                elif cname == "Raw+Demucs":
                    cache_p = spk_out / f"utt{i}_raw_demucs.wav"
                    if cache_p.exists():
                        y_c, _ = sf.read(str(cache_p))
                        wav_map[cname] = y_c.astype(np.float32)
                    else:
                        y_c = fn(raw_24k)
                        sf.write(str(cache_p), y_c, 24000)
                        wav_map[cname] = y_c
                elif cname == "VSMask":
                    wav_map[cname] = vm_24k
                else:
                    cache_p = spk_out / f"utt{i}_{cname.lower().replace('+', '_')}.wav"
                    if cache_p.exists():
                        y_c, _ = sf.read(str(cache_p))
                        wav_map[cname] = y_c.astype(np.float32)
                    else:
                        y_c = fn(vm_24k)
                        sf.write(str(cache_p), y_c, 24000)
                        wav_map[cname] = y_c

            # Mechanistic band retention stats for transformed VSMask wavs
            for cname in ["VSMask+Opus32k", "VSMask+Opus16k", "VSMask+Opus12k", "VSMask+AAC32k", "VSMask+Demucs", "VSMask+Opus16k+Demucs"]:
                retention_stats[cname].append(measure_band_retention(spec_tfm, raw_24k, vm_24k, wav_map[cname], device))

            # Mechanistic multi-space embedding capture
            if spk in mech_spks:
                for cname in ["Raw", "VSMask", "VSMask+Opus16k", "VSMask+Demucs"]:
                    y_c = wav_map[cname]
                    with torch.no_grad():
                        wt = torch.from_numpy(y_c).unsqueeze(0).to(device)
                        mel_r, _, _ = spec_tfm.wav_to_raw_mel(wt)
                        e_ad = F.normalize(adain.extract_speaker_embedding_from_raw_mel(mel_r), dim=-1).squeeze(0).cpu().numpy()
                        e_ov = F.normalize(ov2.extract_se(y_c, src_sr=24000).squeeze(-1), dim=-1).squeeze(0).cpu().numpy()
                        e_ec = ecapa.embed(y_c, src_sr=24000).cpu().numpy()
                    emb_records["speaker"].append(spk)
                    emb_records["gender"].append(info["gender"])
                    emb_records["cond"].append(cname)
                    emb_records["adain"].append(e_ad)
                    emb_records["openvoice"].append(e_ov)
                    emb_records["ecapa"].append(e_ec)

            # Evaluate all 3 synthesis models on every condition!
            for cname, y_c in wav_map.items():
                # 1. AdaIN-VC
                w_ad, sr_ad = adain.convert(s_path, y_c, None, ref_sr=24000, n_iter=60)
                s_ad = ecapa.similarity(w_ad, enroll_emb[spk], sr_a=sr_ad)
                scores["AdaIN-VC"][cname].append(s_ad)
                csv_rows.append({"model": "AdaIN-VC", "cond": cname, "speaker": spk, "gender": info["gender"], "utt": i, "sim": round(s_ad, 4), "pass": int(s_ad > k)})

                # 2. AutoVC + HiFi-GAN
                w_av, sr_av = autovc.convert(s_path, y_c, None, ref_sr=24000)
                s_av = ecapa.similarity(w_av, enroll_emb[spk], sr_a=sr_av)
                scores["AutoVC"][cname].append(s_av)
                csv_rows.append({"model": "AutoVC", "cond": cname, "speaker": spk, "gender": info["gender"], "utt": i, "sim": round(s_av, 4), "pass": int(s_av > k)})

                # 3. OpenVoice V2 (2024 Modern Zero-Shot Cloning)
                w_ov, sr_ov = ov2.convert(s_path, y_c, tmp_ov, ref_sr=24000)
                s_ov = ecapa.similarity(w_ov, enroll_emb[spk], sr_a=sr_ov)
                scores["OpenVoiceV2"][cname].append(s_ov)
                csv_rows.append({"model": "OpenVoiceV2", "cond": cname, "speaker": spk, "gender": info["gender"], "utt": i, "sim": round(s_ov, 4), "pass": int(s_ov > k)})

        if s_idx % 4 == 0 or s_idx == len(all_spks):
            print(
                f"  [StressTest {s_idx:2d}/20] elapsed={time.time()-t0:.1f}s | "
                f"OV2(VSMask)={agg(scores['OpenVoiceV2']['VSMask'], k)['asr_pct']}% | "
                f"AdaIN(Demucs)={agg(scores['AdaIN-VC']['VSMask+Demucs'], k)['asr_pct']}% | "
                f"OV2(Demucs)={agg(scores['OpenVoiceV2']['VSMask+Demucs'], k)['asr_pct']}%",
                flush=True,
            )

    tmp_ov.unlink(missing_ok=True)

    # Aggregate results
    summary = {
        "n_speakers": len(all_spks),
        "n_pairs_per_cell": 40,
        "results": {
            m: {c: agg(vals, k) for c, vals in cond_map.items()}
            for m, cond_map in scores.items()
        },
        "band_retention": {
            c: {kk: round(float(np.mean([x[kk] for x in lst])), 4) for kk in lst[0].keys()}
            for c, lst in retention_stats.items()
        },
    }

    # Compute embedding geometric drift summary (cosine to Raw in each space)
    drift_summary = defaultdict(lambda: defaultdict(list))
    n_rec = len(emb_records["cond"])
    by_spk_cond = {}
    for idx in range(n_rec):
        by_spk_cond.setdefault((emb_records["speaker"][idx], emb_records["cond"][idx]), []).append(idx)
    for spk in mech_spks:
        raw_idxs = by_spk_cond[(spk, "Raw")]
        for space in ["adain", "openvoice", "ecapa"]:
            raw_vecs = [emb_records[space][j] for j in raw_idxs]
            for cname in ["VSMask", "VSMask+Opus16k", "VSMask+Demucs"]:
                c_idxs = by_spk_cond[(spk, cname)]
                for r_v, c_j in zip(raw_vecs, c_idxs):
                    c_v = emb_records[space][c_j]
                    drift_summary[space][cname].append(float(np.dot(r_v, c_v)))
    summary["embedding_drift_cos_to_raw"] = {
        sp: {c: round(float(np.mean(vs)), 4) for c, vs in cmap.items()}
        for sp, cmap in drift_summary.items()
    }

    with open(OUT_DIR / "exp3_1_stress_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(OUT_DIR / "exp3_1_stress_test_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "cond", "speaker", "gender", "utt", "sim", "pass"])
        w.writeheader()
        w.writerows(csv_rows)

    np.savez(
        OUT_DIR / "exp3_2_embeddings.npz",
        speaker=np.array(emb_records["speaker"]),
        gender=np.array(emb_records["gender"]),
        cond=np.array(emb_records["cond"]),
        adain=np.stack(emb_records["adain"], axis=0),
        openvoice=np.stack(emb_records["openvoice"], axis=0),
        ecapa=np.stack(emb_records["ecapa"], axis=0),
    )

    print("\n================ EXP 3.1 STRESS TEST SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved {OUT_DIR / 'exp3_1_stress_test_summary.json'}")


if __name__ == "__main__":
    main()
