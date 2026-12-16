"""
Shared V2 Evaluation Harness for VSMask Next-Generation Experiments (Steps 1–5).

Provides a strictly uniform, apples-to-apples benchmark across ALL 5 stages:
  - 4 Voice Cloning Examiners spanning 2 eras (2019 vs 2024 AIGC):
      1. AdaIN-VC (2019, 24 kHz 512-Mel 1D-Conv)
      2. AutoVC + HiFi-GAN (2019, 22.05 kHz 80-Mel GRU)
      3. OpenVoice V2 (2024, 22.05 kHz 1025-bin Linear STFT + GRU)
      4. NaturalSpeech 3 FACodec (2024, 16 kHz Discrete Factorized RVQ Codec)
  - Independent Third-Party ASV Verifier: SpeechBrain ECAPA-TDNN (threshold k = 0.25)
  - Real Channels & Purifiers: Clean, Opus 16 kbps, Opus 12 kbps, MetricGAN+
  - Audio Quality & Intelligibility Redlines:
      STOI, SQUIM-PESQ, Whisper WER (vs raw transcript), Non-Syn ECAPA Sim,
      Quiet-Frame vs Active-Frame Mel L1, Unit-Normalized Directional Cosine cos_dir
  - Optional Mid-Stream 3s Random Crop evaluation (for Stage 5 D-1).

Zero modification to any existing Phase 1–3 files.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
_CONDA_LIB_BIN = r"C:\Users\administer\miniforge3\envs\vsmask\Library\bin"
if os.path.isdir(_CONDA_LIB_BIN) and _CONDA_LIB_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")

import librosa
import numpy as np
import pystoi
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "code"))
if str(PROJECT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

# Allow importing cached ns3_codec from sibling dp-voxlet conda env without installing new packages
_DPVOX_SITE = r"C:\Users\administer\miniforge3\envs\dp-voxlet\Lib\site-packages"
if os.path.isdir(_DPVOX_SITE) and _DPVOX_SITE not in sys.path:
    sys.path.append(_DPVOX_SITE)

from constraints import AdaINSpectralTransform
from exp3_1_stress_test import ffmpeg_roundtrip
from exp3_1b_enhancer_and_eps_probe import MetricGANPurifier
from target_models import AdaINVCWrapper, AutoVCWrapper, ECAPAEvaluator, OpenVoiceV2Wrapper
from train_header import load_trimmed_24k


DIAG4 = ["p254", "p241", "p264", "p266"]  # 2M + 2F gender-balanced fast diagnostic set
SUB8 = ["p241", "p252", "p254", "p275", "p225", "p228", "p264", "p266"]  # 4M + 4F full benchmark


class NS3FACodecWrapper:
    """
    2024 NaturalSpeech 3 FACodec Zero-Shot Voice Conversion Examiner (16 kHz RVQ + Timbre).
    Strictly offline loaded from local HuggingFace cache.
    """

    def __init__(self, device: Optional[torch.device] = None):
        from huggingface_hub import hf_hub_download
        from ns3_codec import FACodecDecoderV2, FACodecEncoderV2

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fa_encoder = FACodecEncoderV2(
            ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256
        ).to(self.device)
        self.fa_decoder = FACodecDecoderV2(
            in_channels=256,
            upsample_initial_channel=1024,
            ngf=32,
            up_ratios=[5, 5, 4, 2],
            vq_num_q_c=2,
            vq_num_q_p=1,
            vq_num_q_r=3,
            vq_dim=256,
            codebook_dim=8,
            codebook_size_prosody=10,
            codebook_size_content=10,
            codebook_size_residual=10,
            use_gr_x_timbre=True,
            use_gr_residual_f0=True,
            use_gr_residual_phone=True,
        ).to(self.device)

        enc_ckpt = hf_hub_download(
            repo_id="amphion/naturalspeech3_facodec",
            filename="ns3_facodec_encoder_v2.bin",
            local_files_only=True,
        )
        dec_ckpt = hf_hub_download(
            repo_id="amphion/naturalspeech3_facodec",
            filename="ns3_facodec_decoder_v2.bin",
            local_files_only=True,
        )
        self.fa_encoder.load_state_dict(torch.load(enc_ckpt, map_location=self.device, weights_only=True))
        self.fa_decoder.load_state_dict(torch.load(dec_ckpt, map_location=self.device, weights_only=True))
        self.fa_encoder.eval()
        self.fa_decoder.eval()
        self._src_cache: Dict[str, torch.Tensor] = {}

    def _prep_16k(self, wav: np.ndarray, src_sr: int) -> torch.Tensor:
        if src_sr != 16000:
            wav = librosa.resample(wav.astype(np.float32), orig_sr=src_sr, target_sr=16000)
        rem = len(wav) % 200
        if rem != 0:
            wav = np.pad(wav, (0, 200 - rem))
        return torch.from_numpy(wav.astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(0)

    @torch.no_grad()
    def extract_embedding(self, wav: np.ndarray, src_sr: int = 24000) -> torch.Tensor:
        wt = self._prep_16k(wav, src_sr)
        enc_out = self.fa_encoder(wt)
        prosody = self.fa_encoder.get_prosody_feature(wt)
        _, _, _, _, spk_emb = self.fa_decoder(enc_out, prosody, eval_vq=False, vq=True)
        return spk_emb.squeeze(-1)  # (1, 256)

    @torch.no_grad()
    def convert(self, src_path: str | Path, ref_wav: np.ndarray, ref_sr: int = 24000) -> Tuple[np.ndarray, int]:
        src_key = str(src_path)
        if src_key not in self._src_cache:
            s_wav, s_sr = librosa.load(src_key, sr=16000, mono=True)
            s_wav, _ = librosa.effects.trim(s_wav, top_db=30)
            st = self._prep_16k(s_wav, 16000)
            enc_s = self.fa_encoder(st)
            pros_s = self.fa_encoder.get_prosody_feature(st)
            _, vq_id_s, _, _, _ = self.fa_decoder(enc_s, pros_s, eval_vq=False, vq=True)
            vq_post = self.fa_decoder.vq2emb(vq_id_s, use_residual=False)
            self._src_cache[src_key] = vq_post

        spk_emb = self.extract_embedding(ref_wav, src_sr=ref_sr)
        recon = self.fa_decoder.inference(self._src_cache[src_key], spk_emb)
        return recon[0, 0].cpu().numpy().astype(np.float32), 16000


def _normalize_text(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return [w for w in text.split() if w]


def _word_error_rate(ref_words: List[str], hyp_words: List[str]) -> float:
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    n, m = len(ref_words), len(hyp_words)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[n, m]) / float(n)


class WhisperWEREvaluator:
    """Offline faster-whisper base.en evaluator measuring transcription degradation WER vs clean speech."""

    def __init__(self, device: str = "cuda"):
        from faster_whisper import WhisperModel

        dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        ctype = "float16" if dev == "cuda" else "int8"
        self.model = WhisperModel("base.en", device=dev, compute_type=ctype, local_files_only=True)
        self._raw_cache: Dict[str, List[str]] = {}

    def transcribe_words(self, wav_16k: np.ndarray) -> List[str]:
        segs, _ = self.model.transcribe(wav_16k.astype(np.float32), beam_size=1, language="en", vad_filter=False)
        text = " ".join(s.text for s in segs)
        return _normalize_text(text)

    def wer_vs_raw(self, utt_key: str, raw_16k: np.ndarray, prot_16k: np.ndarray) -> float:
        if utt_key not in self._raw_cache:
            self._raw_cache[utt_key] = self.transcribe_words(raw_16k)
        ref = self._raw_cache[utt_key]
        hyp = self.transcribe_words(prot_16k)
        return _word_error_rate(ref, hyp)


def compute_quiet_active_stats(
    raw_24k: np.ndarray,
    prot_24k: np.ndarray,
    spec_tfm: AdaINSpectralTransform,
    device: torch.device,
) -> dict:
    n = min(len(raw_24k), len(prot_24k))
    wt_r = torch.from_numpy(raw_24k[:n].astype(np.float32)).unsqueeze(0).to(device)
    wt_p = torch.from_numpy(prot_24k[:n].astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        mel_r, _, _ = spec_tfm.wav_to_raw_mel(wt_r)
        mel_p, _, _ = spec_tfm.wav_to_raw_mel(wt_p)
    diff = (mel_p - mel_r).abs().squeeze(0).cpu().numpy()  # (512, T)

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
    wav_snr = 10.0 * np.log10(
        (np.mean(raw_24k[:n] ** 2) + 1e-12) / (np.mean((prot_24k[:n] - raw_24k[:n]) ** 2) + 1e-12)
    )
    return {
        "quiet_frame_mel_l1": q_l1,
        "active_frame_mel_l1": a_l1,
        "quiet_to_active_ratio": q_l1 / max(a_l1, 1e-8),
        "overall_mel_l1": all_l1,
        "wav_snr_db": float(wav_snr),
    }


def compute_unit_band_cos_dir(
    raw_24k: np.ndarray,
    prot_24k: np.ndarray,
    after_24k: np.ndarray,
    spec_tfm: AdaINSpectralTransform,
    device: torch.device,
) -> dict:
    """
    Strictly unit-normalized directional cosine similarity cos_dir between
    delta_orig = M(prot) - M(raw) and delta_after = M(after) - M(raw),
    eliminating the amplitude-inflation artifact of unnormalized proj_ratio.
    """
    n = min(len(raw_24k), len(prot_24k), len(after_24k))
    wt_r = torch.from_numpy(raw_24k[:n].astype(np.float32)).unsqueeze(0).to(device)
    wt_p = torch.from_numpy(prot_24k[:n].astype(np.float32)).unsqueeze(0).to(device)
    wt_a = torch.from_numpy(after_24k[:n].astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        mr, _, _ = spec_tfm.wav_to_raw_mel(wt_r)
        mp, _, _ = spec_tfm.wav_to_raw_mel(wt_p)
        ma, _, _ = spec_tfm.wav_to_raw_mel(wt_a)
    d_orig = (mp - mr).squeeze(0).cpu().numpy()   # (512, T)
    d_after = (ma - mr).squeeze(0).cpu().numpy()  # (512, T)

    freqs = librosa.mel_frequencies(n_mels=512, fmin=0.0, fmax=12000.0)
    masks = {
        "low": freqs < 1600.0,
        "mid": (freqs >= 1600.0) & (freqs <= 4000.0),
        "high": freqs > 4000.0,
        "all": np.ones(512, dtype=bool),
    }
    out = {}
    for name, m in masks.items():
        v1 = d_orig[m].reshape(-1)
        v2 = d_after[m].reshape(-1)
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        cos_val = float(np.dot(v1, v2) / (n1 * n2 + 1e-12)) if (n1 > 1e-9 and n2 > 1e-9) else 0.0
        out[f"{name}_cos_dir"] = cos_val
    return out


def agg_scores(vals: List[float], threshold: float = 0.25) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "score": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "asr_pct": round(float((arr >= threshold).mean() * 100.0), 2),
    }


def extract_mid_stream_crop(wav_24k: np.ndarray, header_samples: int = 132 * 300, crop_s: float = 2.5) -> np.ndarray:
    """Simulate an attacker stripping the 1.65s leading header and grabbing a mid-stream voiced segment."""
    crop_len = int(crop_s * 24000)
    if len(wav_24k) > header_samples + int(1.0 * 24000):
        tail = wav_24k[header_samples:]
    else:
        tail = wav_24k[len(wav_24k) // 3 :]
    if len(tail) > crop_len:
        start = (len(tail) - crop_len) // 2
        return tail[start : start + crop_len].astype(np.float32)
    return tail.astype(np.float32)


class V2BenchmarkSuite:
    """Reusable full-matrix evaluator shared across Steps 1–5."""

    def __init__(self, splits: dict, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.splits = splits
        self.spec_tfm = AdaINSpectralTransform(use_iso226_weight=True).to(self.device).eval()
        self.adain = AdaINVCWrapper()
        self.autovc = AutoVCWrapper()
        self.ov2 = OpenVoiceV2Wrapper()
        self.ns3 = NS3FACodecWrapper(device=self.device)
        self.ecapa = ECAPAEvaluator()
        self.mgan = MetricGANPurifier(self.device)
        self.whisper = WhisperWEREvaluator(device="cuda" if self.device.type == "cuda" else "cpu")
        self.squim = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(self.device).eval()
        self._enroll_cache: Dict[str, torch.Tensor] = {}

    def get_enroll_emb(self, spk: str) -> torch.Tensor:
        if spk not in self._enroll_cache:
            paths = self.splits["vctk"]["speakers"][spk]["enroll"]
            embs = [self.ecapa.embed(load_trimmed_24k(p, top_db=30), src_sr=24000) for p in paths]
            self._enroll_cache[spk] = F.normalize(torch.stack(embs, dim=0).mean(dim=0), dim=-1)
        return self._enroll_cache[spk]

    def evaluate_variant(
        self,
        variant_name: str,
        speakers: List[str],
        protect_fn_by_spk: Dict[str, Callable[[np.ndarray], Tuple[np.ndarray, dict]]],
        out_dir: Path,
        n_utts: int = 3,
        save_wavs: bool = False,
        eval_mid_crop: bool = False,
        eval_band_retention: bool = True,
    ) -> dict:
        k = self.ecapa.default_threshold
        scores = defaultdict(list)
        per_spk_scores = {spk: defaultdict(list) for spk in speakers}

        stois, pesqs, wers, nonsyn = [], [], [], []
        chunk_ms, total_ms, rtfs = [], [], []
        qa_stats = []
        band_ret = {"Opus16k": [], "Opus12k": [], "MetricGAN": []}

        tmp_ov = out_dir / f"_tmp_ov_{variant_name}.wav"
        wav_root = out_dir / "demo_wavs" / variant_name

        for spk in speakers:
            info = self.splits["vctk"]["speakers"][spk]
            src_same = info["src_same_gender"]
            enroll_e = self.get_enroll_emb(spk)
            p_fn = protect_fn_by_spk[spk]

            for i in range(n_utts):
                utt_key = f"{spk}_utt{i}"
                raw_24k = load_trimmed_24k(info["test"][i], top_db=30)
                s_path = self.splits["vctk"]["speakers"][src_same]["test"][i]

                prot_24k, timing = p_fn(raw_24k)
                if timing:
                    chunk_ms.append(float(timing.get("predict_per_chunk_ms", 0.0)))
                    total_ms.append(float(timing.get("total_ms", 0.0)))
                    rtfs.append(float(timing.get("rtf", 0.0)))

                # True .wav disk round-trip
                tmp_prot = (wav_root / spk / f"utt{i}.wav") if save_wavs else (out_dir / f"_tmp_prot_{variant_name}.wav")
                tmp_prot.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(tmp_prot), prot_24k, 24000)
                prot_disk, _ = sf.read(str(tmp_prot))
                prot_disk = prot_disk.astype(np.float32)

                # Quality & Content Redlines
                n = min(len(raw_24k), len(prot_disk))
                r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
                p16 = librosa.resample(prot_disk[:n], orig_sr=24000, target_sr=16000)
                stois.append(float(pystoi.stoi(r16, p16, 16000)))
                with torch.no_grad():
                    _, pq, _ = self.squim(torch.from_numpy(p16.astype(np.float32)).unsqueeze(0).to(self.device))
                    pesqs.append(float(pq.item()))
                wers.append(self.whisper.wer_vs_raw(utt_key, r16, p16) * 100.0)
                nonsyn.append(float(self.ecapa.similarity(prot_disk, enroll_e, sr_a=24000)))
                qa_stats.append(compute_quiet_active_stats(raw_24k, prot_disk, self.spec_tfm, self.device))

                # Channel & Purification Transforms
                y_op16 = ffmpeg_roundtrip(prot_disk, "libopus", "16k", "ogg")
                y_op12 = ffmpeg_roundtrip(prot_disk, "libopus", "12k", "ogg")
                y_mgan = self.mgan.purify(prot_disk)

                if eval_band_retention and variant_name != "D_Raw":
                    band_ret["Opus16k"].append(compute_unit_band_cos_dir(raw_24k, prot_disk, y_op16, self.spec_tfm, self.device))
                    band_ret["Opus12k"].append(compute_unit_band_cos_dir(raw_24k, prot_disk, y_op12, self.spec_tfm, self.device))
                    band_ret["MetricGAN"].append(compute_unit_band_cos_dir(raw_24k, prot_disk, y_mgan, self.spec_tfm, self.device))

                def _record(tag: str, sim_val: float):
                    scores[tag].append(float(sim_val))
                    per_spk_scores[spk][tag].append(float(sim_val))

                # 1. AdaIN-VC (2019)
                w, sr = self.adain.convert(s_path, prot_disk, None, ref_sr=24000, n_iter=60)
                _record("AdaIN_clean", self.ecapa.similarity(w, enroll_e, sr_a=sr))
                w, sr = self.adain.convert(s_path, y_op16, None, ref_sr=24000, n_iter=60)
                _record("AdaIN_Opus16k", self.ecapa.similarity(w, enroll_e, sr_a=sr))

                # 2. AutoVC + HiFi-GAN (2019)
                w, sr = self.autovc.convert(s_path, prot_disk, None, ref_sr=24000)
                _record("AutoVC_clean", self.ecapa.similarity(w, enroll_e, sr_a=sr))
                w, sr = self.autovc.convert(s_path, y_op16, None, ref_sr=24000)
                _record("AutoVC_Opus16k", self.ecapa.similarity(w, enroll_e, sr_a=sr))

                # 3. OpenVoice V2 (2024)
                for tag, y_in in [
                    ("OV2_clean", prot_disk),
                    ("OV2_Opus16k", y_op16),
                    ("OV2_Opus12k", y_op12),
                    ("OV2_MetricGAN", y_mgan),
                ]:
                    w, sr = self.ov2.convert(s_path, y_in, tmp_ov, ref_sr=24000)
                    _record(tag, self.ecapa.similarity(w, enroll_e, sr_a=sr))

                # 4. NaturalSpeech 3 FACodec (2024 Discrete Neural Codec — 100% Unseen Modern Black-Box!)
                w, sr = self.ns3.convert(s_path, prot_disk, ref_sr=24000)
                _record("NS3_clean", self.ecapa.similarity(w, enroll_e, sr_a=sr))
                w, sr = self.ns3.convert(s_path, y_op16, ref_sr=24000)
                _record("NS3_Opus16k", self.ecapa.similarity(w, enroll_e, sr_a=sr))

                # 5. Optional Mid-Stream 3s Random Crop (strip 1.65s header!)
                if eval_mid_crop:
                    crop_wav = extract_mid_stream_crop(prot_disk)
                    w, sr = self.ov2.convert(s_path, crop_wav, tmp_ov, ref_sr=24000)
                    _record("OV2_MidCrop", self.ecapa.similarity(w, enroll_e, sr_a=sr))
                    w, sr = self.ns3.convert(s_path, crop_wav, ref_sr=24000)
                    _record("NS3_MidCrop", self.ecapa.similarity(w, enroll_e, sr_a=sr))

        # Cleanup temp files
        for p in [tmp_ov, out_dir / f"_tmp_prot_{variant_name}.wav"]:
            if p.exists():
                p.unlink(missing_ok=True)

        qa_mean = {
            key: round(float(np.mean([d[key] for d in qa_stats])), 4)
            for key in qa_stats[0].keys()
        }
        band_mean = {}
        for ch_name, rows in band_ret.items():
            if rows:
                band_mean[ch_name] = {
                    key: round(float(np.mean([d[key] for d in rows])), 4)
                    for key in rows[0].keys()
                }

        per_spk_summary = {}
        for spk in speakers:
            per_spk_summary[spk] = {
                tag: agg_scores(vals, k) for tag, vals in per_spk_scores[spk].items()
            }

        return {
            "variant": variant_name,
            "n_speakers": len(speakers),
            "n_utts_total": len(speakers) * n_utts,
            "quality": {
                "stoi": round(float(np.mean(stois)), 4),
                "squim_pesq": round(float(np.mean(pesqs)), 4),
                "whisper_wer_pct": round(float(np.mean(wers)), 2),
                "non_syn_sim": round(float(np.mean(nonsyn)), 4),
                **qa_mean,
                "gpu_chunk_ms": round(float(np.mean(chunk_ms)), 2) if chunk_ms else 0.0,
                "gpu_total_ms": round(float(np.mean(total_ms)), 2) if total_ms else 0.0,
                "rtf": round(float(np.mean(rtfs)), 4) if rtfs else 0.0,
            },
            "defense": {tag: agg_scores(vals, k) for tag, vals in scores.items()},
            "band_cos_dir": band_mean,
            "per_speaker": per_spk_summary,
        }
