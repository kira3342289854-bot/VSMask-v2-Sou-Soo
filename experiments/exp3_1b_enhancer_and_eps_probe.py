"""
Exp 3 Step 1b: Follow-up Stress Test driven by Step 3.1 findings.

Step 3.1 revealed:
  - Music-separator Demucs (htdemucs) retains 90.1% of VSMask perturbation (passes speech-band noise into vocals).
  - WeChat-grade Opus 16k strips 36-43% of mid/high-band perturbation, raising OpenVoice V2 ASR from 7.5% -> 20.0% even at heavy eps=0.15 (STOI=0.786).

Now we test TWO critical missing pieces:
  1. A TRUE neural speech enhancement denoiser: SpeechBrain MetricGAN+ (speechbrain/metricgan-plus-voicebank),
     specifically trained to remove background noise from human speech (unlike music-separator htdemucs),
     evaluated on all 20 speakers' eps=0.15 VSMask wavs.
  2. The Usability-Robustness Cliff at realistic high-clarity budget (eps=0.08 & eps=0.10, STOI > 0.85)
     on 8 speakers (4M + 4F) under AdaIN-VC, AutoVC, OpenVoice V2 + Opus 16k + MetricGAN+.
"""

from __future__ import annotations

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
from exp3_1_stress_test import agg, ffmpeg_roundtrip, measure_band_retention
from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask
from target_models import AdaINVCWrapper, AutoVCWrapper, ECAPAEvaluator, OpenVoiceV2Wrapper
from train_header import load_trimmed_24k

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ISO = PROJECT_ROOT / "code" / "checkpoints" / "exp2_vctk_eps015" / "iso"
PROT_DIR = PROJECT_ROOT / "outputs" / "exp2_main" / "protected_wavs"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp3_bonus"
MGAN_DIR = PROJECT_ROOT / "code" / "target_models" / "weights" / "metricgan_plus"


class MetricGANPurifier:
    """True neural speech enhancer (SpeechBrain MetricGAN+ VoiceBank, 16 kHz)."""

    def __init__(self, device: torch.device):
        from speechbrain.inference.enhancement import SpectralMaskEnhancement
        from speechbrain.utils.fetching import LocalStrategy

        self.device = device
        dev_str = "cuda:0" if device.type == "cuda" else "cpu"
        MGAN_DIR.mkdir(parents=True, exist_ok=True)
        print("[MetricGAN+] Loading speechbrain/metricgan-plus-voicebank ...", flush=True)
        self.model = SpectralMaskEnhancement.from_hparams(
            source="speechbrain/metricgan-plus-voicebank",
            savedir=str(MGAN_DIR),
            run_opts={"device": dev_str},
            local_strategy=LocalStrategy.COPY,
        )
        self.model.eval()
        print("[MetricGAN+] Ready!", flush=True)

    @torch.no_grad()
    def purify(self, wav_24k: np.ndarray) -> np.ndarray:
        y_16k = librosa.resample(wav_24k.astype(np.float32), orig_sr=24000, target_sr=16000)
        x = torch.from_numpy(y_16k).unsqueeze(0).to(self.device)
        lengths = torch.tensor([1.0], device=self.device)
        enh_16k = self.model.enhance_batch(x, lengths=lengths).squeeze(0).cpu().numpy()
        y_24k = librosa.resample(enh_16k.astype(np.float32), orig_sr=16000, target_sr=24000)
        if len(y_24k) > len(wav_24k):
            y_24k = y_24k[: len(wav_24k)]
        elif len(y_24k) < len(wav_24k):
            y_24k = np.pad(y_24k, (0, len(wav_24k) - len(y_24k)))
        return np.clip(y_24k, -1.0, 1.0).astype(np.float32)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ecapa = ECAPAEvaluator()
    k = ecapa.default_threshold
    adain = AdaINVCWrapper()
    autovc = AutoVCWrapper()
    ov2 = OpenVoiceV2Wrapper()
    mgan = MetricGANPurifier(device)
    spec_tfm = AdaINSpectralTransform(use_iso226_weight=True).to(device)
    squim = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(device).eval()

    all_spks = splits["vctk"]["males"] + splits["vctk"]["females"]
    enroll_emb = {}
    for spk in all_spks:
        embs = [ecapa.embed(p) for p in splits["vctk"]["speakers"][spk]["enroll"]]
        m = sum(embs) / len(embs)
        enroll_emb[spk] = m / m.norm()

    tmp_ov = OUT_DIR / "_tmp_ov_b.wav"

    # -------------------------------------------------------------------------
    # Part 1: MetricGAN+ Neural Speech Enhancer across ALL 20 speakers (eps=0.15)
    # -------------------------------------------------------------------------
    print("\n=== Part 1: MetricGAN+ Neural Speech Enhancer (20 speakers, eps=0.15) ===", flush=True)
    mgan_scores = defaultdict(lambda: defaultdict(list))
    mgan_ret = []
    t0 = time.time()
    for s_idx, spk in enumerate(all_spks, 1):
        info = splits["vctk"]["speakers"][spk]
        src_same = info["src_same_gender"]
        for i in range(2):
            raw_24k, _ = sf.read(str(PROT_DIR / spk / f"utt{i}_raw.wav"))
            vm_24k, _ = sf.read(str(PROT_DIR / spk / f"utt{i}_vsmask.wav"))
            raw_24k = raw_24k.astype(np.float32)
            vm_24k = vm_24k.astype(np.float32)
            s_path = splits["vctk"]["speakers"][src_same]["test"][i]

            raw_mg = mgan.purify(raw_24k)
            vm_mg = mgan.purify(vm_24k)
            vm_op_mg = mgan.purify(ffmpeg_roundtrip(vm_24k, "libopus", "16k", "ogg"))
            mgan_ret.append(measure_band_retention(spec_tfm, raw_24k, vm_24k, vm_mg, device))

            for cname, y_c in [("Raw+MetricGAN", raw_mg), ("VSMask+MetricGAN", vm_mg), ("VSMask+Opus16k+MetricGAN", vm_op_mg)]:
                w_ad, sr_ad = adain.convert(s_path, y_c, None, ref_sr=24000, n_iter=60)
                mgan_scores["AdaIN-VC"][cname].append(ecapa.similarity(w_ad, enroll_emb[spk], sr_a=sr_ad))
                w_av, sr_av = autovc.convert(s_path, y_c, None, ref_sr=24000)
                mgan_scores["AutoVC"][cname].append(ecapa.similarity(w_av, enroll_emb[spk], sr_a=sr_av))
                w_ov, sr_ov = ov2.convert(s_path, y_c, tmp_ov, ref_sr=24000)
                mgan_scores["OpenVoiceV2"][cname].append(ecapa.similarity(w_ov, enroll_emb[spk], sr_a=sr_ov))
        if s_idx % 5 == 0 or s_idx == len(all_spks):
            print(f"  [MetricGAN+ {s_idx:2d}/20] elapsed={time.time()-t0:.1f}s | OV2(MGAN)={agg(mgan_scores['OpenVoiceV2']['VSMask+MetricGAN'], k)['asr_pct']}%", flush=True)

    # -------------------------------------------------------------------------
    # Part 2: Usability-Robustness Cliff across eps in {0.06, 0.08, 0.10, 0.12, 0.15}
    # on 8 representative speakers (4M + 4F, including high-baseline p254, p264, p266, p228)
    # -------------------------------------------------------------------------
    sub8 = ["p241", "p252", "p254", "p275", "p225", "p228", "p264", "p266"]
    print(f"\n=== Part 2: Usability-Robustness Trade-off Curve (8 spks: {sub8}) ===", flush=True)
    eps_curve = {}
    for eps_val in [0.06, 0.08, 0.10, 0.12, 0.15]:
        stois, pesqs = [], []
        ad_clean, ov_clean, ov_opus, ov_mgan = [], [], [], []
        for spk in sub8:
            info = splits["vctk"]["speakers"][spk]
            src_same = info["src_same_gender"]
            net, dh, _ = load_vsmask_checkpoint(CKPT_ISO / f"{spk}.pt", device=device)
            # Scale header proportionally to eps_val
            dh_scaled = dh * (eps_val / 0.15)
            for i in range(2):
                raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
                prot_24k, _ = protect_waveform_vsmask(raw_24k, net, dh_scaled, spec_tfm, eps=eps_val, weighted=True, mode="vsmask")
                s_path = splits["vctk"]["speakers"][src_same]["test"][i]

                n = min(len(raw_24k), len(prot_24k))
                r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
                p16 = librosa.resample(prot_24k[:n], orig_sr=24000, target_sr=16000)
                stois.append(float(pystoi.stoi(r16, p16, 16000)))
                with torch.no_grad():
                    _, pq, _ = squim(torch.from_numpy(p16.astype(np.float32)).unsqueeze(0).to(device))
                    pesqs.append(float(pq.item()))

                w_ad, sr_ad = adain.convert(s_path, prot_24k, None, ref_sr=24000, n_iter=60)
                ad_clean.append(ecapa.similarity(w_ad, enroll_emb[spk], sr_a=sr_ad))

                w_ov, sr_ov = ov2.convert(s_path, prot_24k, tmp_ov, ref_sr=24000)
                ov_clean.append(ecapa.similarity(w_ov, enroll_emb[spk], sr_a=sr_ov))

                y_op = ffmpeg_roundtrip(prot_24k, "libopus", "16k", "ogg")
                w_ov_op, sr_ov = ov2.convert(s_path, y_op, tmp_ov, ref_sr=24000)
                ov_opus.append(ecapa.similarity(w_ov_op, enroll_emb[spk], sr_a=sr_ov))

                y_mg = mgan.purify(prot_24k)
                w_ov_mg, sr_ov = ov2.convert(s_path, y_mg, tmp_ov, ref_sr=24000)
                ov_mgan.append(ecapa.similarity(w_ov_mg, enroll_emb[spk], sr_a=sr_ov))

        eps_curve[f"{eps_val:.2f}"] = {
            "stoi": round(float(np.mean(stois)), 4),
            "squim_pesq": round(float(np.mean(pesqs)), 4),
            "AdaIN_clean": agg(ad_clean, k),
            "OpenVoiceV2_clean": agg(ov_clean, k),
            "OpenVoiceV2_Opus16k": agg(ov_opus, k),
            "OpenVoiceV2_MetricGAN": agg(ov_mgan, k),
        }
        print(f"  eps={eps_val:.2f} | STOI={eps_curve[f'{eps_val:.2f}']['stoi']:.3f} PESQ={eps_curve[f'{eps_val:.2f}']['squim_pesq']:.2f} | "
              f"AdaIN={eps_curve[f'{eps_val:.2f}']['AdaIN_clean']['asr_pct']}% | "
              f"OV2={eps_curve[f'{eps_val:.2f}']['OpenVoiceV2_clean']['asr_pct']}% | "
              f"OV2+Opus16k={eps_curve[f'{eps_val:.2f}']['OpenVoiceV2_Opus16k']['asr_pct']}% | "
              f"OV2+MetricGAN={eps_curve[f'{eps_val:.2f}']['OpenVoiceV2_MetricGAN']['asr_pct']}%", flush=True)

    tmp_ov.unlink(missing_ok=True)

    out = {
        "metricgan_20spk": {m: {c: agg(v, k) for c, v in cm.items()} for m, cm in mgan_scores.items()},
        "metricgan_band_retention": {kk: round(float(np.mean([x[kk] for x in mgan_ret])), 4) for kk in mgan_ret[0].keys()},
        "eps_tradeoff_8spk": eps_curve,
        "sub8_speakers": sub8,
    }
    with open(OUT_DIR / "exp3_1b_enhancer_and_eps.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n=== EXP 3.1b COMPLETE ===")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
