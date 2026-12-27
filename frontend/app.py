"""VSMask & VSMask v2 FastAPI web service for real-time voice protection and cloning evaluation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Ensure Conda FFmpeg bin is automatically on PATH on Windows (works on any machine without `conda activate`)
_CONDA_LIB_BIN = str(Path(sys.executable).resolve().parent / "Library" / "bin")
if os.path.isdir(_CONDA_LIB_BIN) and _CONDA_LIB_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pystoi
import soundfile as sf
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
CODE_DIR = PROJECT_ROOT / "code"
EXP_DIR = PROJECT_ROOT / "experiments"

for p in (str(CODE_DIR), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from constraints import AdaINSpectralTransform
from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask
from robust_vsmask import protect_waveform_robust
from vsmask_v2_core import MultiplicativeSpectralFilter, load_v2_checkpoint, protect_waveform_v2
from vsmask_v2_mech_d import UniversalFiLMVSMaskNet, protect_waveform_universal

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Noto Sans CJK SC"],
    "axes.unicode_minus": False,
})

SUB8_SPEAKERS = ["p241", "p252", "p254", "p275", "p225", "p228", "p264", "p266"]
SPEAKER_META = {
    "p241": "男声 (Male)", "p252": "男声 (Male)", "p254": "男声 (Male)", "p275": "男声 (Male)",
    "p225": "女声 (Female)", "p228": "女声 (Female)", "p264": "女声 (Female)", "p266": "女声 (Female)",
}

SESSION_ROOT = FRONTEND_DIR / "sessions"
SESSION_ROOT.mkdir(parents=True, exist_ok=True)
STATIC_DIR = FRONTEND_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
DEMO_AUDIO_DIR = PROJECT_ROOT / "outputs" / "v2_listening_demo" / "audio"


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def ffmpeg_opus_roundtrip(wav_24k: np.ndarray, bitrate: str = "16k") -> np.ndarray:
    """Real FFmpeg libopus encode + decode roundtrip (simulates WeChat/VoIP compression)."""
    if not has_ffmpeg():
        raise RuntimeError("FFmpeg 未安装，无法模拟 Opus 压缩信道")
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        enc_p = Path(td) / "enc.ogg"
        out_p = Path(td) / "out.wav"
        sf.write(str(in_p), wav_24k.astype(np.float32), 24000)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(in_p), "-c:a", "libopus", "-b:a", bitrate, "-ar", "24000", "-ac", "1", str(enc_p)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(enc_p), "-ar", "24000", "-ac", "1", str(out_p)],
            check=True,
        )
        y, _ = sf.read(str(out_p))
        return y.astype(np.float32)


def decode_uploaded_audio_to_24k(raw_bytes: bytes, filename: str = "audio.wav", max_sec: float = 15.0) -> np.ndarray:
    """Robustly decode .wav/.mp3/.flac/.ogg/.webm/.m4a into 24 kHz mono float32 waveform."""
    suffix = Path(filename).suffix.lower() or ".wav"
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / f"upload{suffix}"
        src_p.write_bytes(raw_bytes)
        y = None
        sr = None
        # First try direct soundfile/librosa for standard audio formats
        if suffix in {".wav", ".flac", ".ogg"}:
            try:
                y, sr = sf.read(str(src_p))
                if y.ndim > 1:
                    y = y.mean(axis=1)
                y = y.astype(np.float32)
            except Exception:
                y = None
        # Fallback to FFmpeg conversion (handles browser MediaRecorder webm/opus/mp3/m4a cleanly)
        if y is None:
            if has_ffmpeg():
                wav_p = Path(td) / "converted.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_p), "-ar", "24000", "-ac", "1", "-f", "wav", str(wav_p)],
                    check=True,
                )
                y, sr = sf.read(str(wav_p))
                if y.ndim > 1:
                    y = y.mean(axis=1)
                y = y.astype(np.float32)
            else:
                y, sr = librosa.load(str(src_p), sr=24000, mono=True)
                y = y.astype(np.float32)

        if sr != 24000:
            y = librosa.resample(y, orig_sr=sr, target_sr=24000).astype(np.float32)

        # Peak normalize if silent/clipping and cap length for responsive demo
        peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
        if peak < 1e-5:
            raise ValueError("音频能量过低或为空静音，请重新录音或上传有效语音")
        if peak > 0.99:
            y = y / peak * 0.95
        max_samples = int(max_sec * 24000)
        if len(y) > max_samples:
            y = y[:max_samples]
        if len(y) < int(0.6 * 24000):
            raise ValueError("音频过短（需至少 0.6 秒），请上传或录制更长语音")
        return y


def compute_quiet_active_mel_l1(raw_24k: np.ndarray, prot_24k: np.ndarray, spec_tfm: AdaINSpectralTransform) -> Dict[str, float]:
    n = min(len(raw_24k), len(prot_24k))
    r, p = raw_24k[:n], prot_24k[:n]
    dev = spec_tfm.window.device
    with torch.no_grad():
        mr, _, _ = spec_tfm.wav_to_raw_mel(torch.from_numpy(r.astype(np.float32)).unsqueeze(0).to(dev))
        mp, _, _ = spec_tfm.wav_to_raw_mel(torch.from_numpy(p.astype(np.float32)).unsqueeze(0).to(dev))
    mr_np = mr.squeeze(0).cpu().numpy()
    mp_np = mp.squeeze(0).cpu().numpy()
    frame_e = mr_np.mean(axis=0)
    thr = np.percentile(frame_e, 35)
    quiet_mask = frame_e <= thr
    diff = np.abs(mp_np - mr_np)
    q_l1 = float(diff[:, quiet_mask].mean()) if quiet_mask.any() else float(diff.mean())
    a_l1 = float(diff[:, ~quiet_mask].mean()) if (~quiet_mask).any() else float(diff.mean())
    noise = p - r
    snr = float(10.0 * np.log10((np.mean(r ** 2) + 1e-10) / (np.mean(noise ** 2) + 1e-10)))
    return {
        "quiet_mel_l1": round(q_l1, 4),
        "active_mel_l1": round(a_l1, 4),
        "snr_db": round(snr, 2),
    }


def save_spectrogram_comparison_png(raw_24k: np.ndarray, prot_24k: np.ndarray, out_png: Path, title_prot: str):
    n = min(len(raw_24k), len(prot_24k))
    r, p = raw_24k[:n], prot_24k[:n]
    Sr = librosa.power_to_db(librosa.feature.melspectrogram(y=r, sr=24000, n_fft=1024, hop_length=256, n_mels=80) + 1e-10, ref=np.max)
    Sp = librosa.power_to_db(librosa.feature.melspectrogram(y=p, sr=24000, n_fft=1024, hop_length=256, n_mels=80) + 1e-10, ref=np.max)
    Diff = np.abs(Sp - Sr)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.3), constrained_layout=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#0b1220")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    librosa.display.specshow(Sr, sr=24000, hop_length=256, x_axis="time", y_axis="mel", ax=axes[0], cmap="magma", vmin=-80, vmax=0)
    axes[0].set_title("Original Mel Spectrogram (Raw)", color="#f1f5f9", fontsize=10, fontweight="bold")

    librosa.display.specshow(Sp, sr=24000, hop_length=256, x_axis="time", y_axis="mel", ax=axes[1], cmap="magma", vmin=-80, vmax=0)
    axes[1].set_title(f"Protected Audio ({title_prot})", color="#34d399", fontsize=10, fontweight="bold")

    im = librosa.display.specshow(Diff, sr=24000, hop_length=256, x_axis="time", y_axis="mel", ax=axes[2], cmap="inferno", vmin=0, vmax=30)
    axes[2].set_title("Modulation Residual |Protected - Raw| (dB)", color="#38bdf8", fontsize=10, fontweight="bold")
    cb = fig.colorbar(im, ax=axes[2], shrink=0.9, format="%.0f dB")
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#cbd5e1")

    fig.savefig(str(out_png), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


class EngineManager:
    """Thread-safe model registry supporting GPU and pure-CPU cloud deployment."""

    def __init__(self, device_pref: str = "auto"):
        if device_pref == "cpu":
            self.device = torch.device("cpu")
        elif device_pref == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.lock = threading.Lock()
        self.spec_tfm = AdaINSpectralTransform(use_iso226_weight=True).to(self.device).eval()
        self.mult_filter = MultiplicativeSpectralFilter(smooth_freq_k=7, smooth_time_k=5).to(self.device).eval()

        # Always preload 0-second Universal FiLM VSMask (D-2)
        self.uni_net: Optional[UniversalFiLMVSMaskNet] = None
        uni_ckpt = CODE_DIR / "checkpoints" / "v2_step5_mech_d" / "universal_film_vsmask.pt"
        if uni_ckpt.exists():
            ck = torch.load(str(uni_ckpt), map_location=self.device, weights_only=False)
            self.uni_net = UniversalFiLMVSMaskNet(512).to(self.device)
            self.uni_net.load_state_dict(ck["state_dict"])
            self.uni_net.float().eval()

        # Lazy caches
        self._v2_ac_cache: Dict[str, tuple] = {}
        self._orig_cache: Dict[str, tuple] = {}
        self._robust_cache: Dict[str, tuple] = {}
        self._ecapa = None
        self._squim = None
        self._squim_failed = False
        self._ov2 = None

    def get_ecapa(self):
        if self._ecapa is None:
            from speechbrain.inference.speaker import SpeakerRecognition
            local_in_vsmask = CODE_DIR / "target_models" / "weights" / "ecapa_voxceleb"
            sibling_dpvox = WORKSPACE_ROOT / "01_DP-VOXLET" / "data" / "pretrained_asv" / "ecapa_voxceleb"
            if local_in_vsmask.exists():
                src = str(local_in_vsmask)
            elif sibling_dpvox.exists():
                src = str(sibling_dpvox)
            else:
                src = "speechbrain/spkrec-ecapa-voxceleb"
            dev_str = "cuda:0" if self.device.type == "cuda" else "cpu"
            model = SpeakerRecognition.from_hparams(source=src, savedir=str(local_in_vsmask if local_in_vsmask.exists() else src), run_opts={"device": dev_str})
            model.eval()
            self._ecapa = model
        return self._ecapa

    @torch.no_grad()
    def ecapa_similarity(self, wav_a: np.ndarray, sr_a: int, wav_b: np.ndarray, sr_b: int) -> float:
        model = self.get_ecapa()
        a16 = librosa.resample(wav_a.astype(np.float32), orig_sr=sr_a, target_sr=16000) if sr_a != 16000 else wav_a.astype(np.float32)
        b16 = librosa.resample(wav_b.astype(np.float32), orig_sr=sr_b, target_sr=16000) if sr_b != 16000 else wav_b.astype(np.float32)
        ea = F.normalize(model.encode_batch(torch.from_numpy(a16).unsqueeze(0).to(self.device)).squeeze(), dim=-1)
        eb = F.normalize(model.encode_batch(torch.from_numpy(b16).unsqueeze(0).to(self.device)).squeeze(), dim=-1)
        return float(F.cosine_similarity(ea.view(1, -1), eb.view(1, -1)).item())

    @torch.no_grad()
    def compute_pesq(self, wav_24k: np.ndarray) -> Optional[float]:
        if self._squim_failed:
            return None
        try:
            if self._squim is None:
                import torchaudio
                self._squim = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(self.device).eval()
            w16 = librosa.resample(wav_24k.astype(np.float32), orig_sr=24000, target_sr=16000)
            _, pq, _ = self._squim(torch.from_numpy(w16).unsqueeze(0).to(self.device))
            return round(float(pq.item()), 2)
        except Exception:
            self._squim_failed = True
            return None

    def get_ov2(self):
        if self._ov2 is None:
            from openvoice.api import OpenVoiceBaseClass
            from openvoice.mel_processing import spectrogram_torch

            local_ov2 = CODE_DIR / "target_models" / "weights" / "openvoice_v2"
            if (local_ov2 / "config.json").exists() and (local_ov2 / "checkpoint.pth").exists():
                cfg_p = str(local_ov2 / "config.json")
                ckpt_p = str(local_ov2 / "checkpoint.pth")
            else:
                from huggingface_hub import hf_hub_download
                offline = os.environ.get("HF_HUB_OFFLINE", "1") == "1"
                cfg_p = hf_hub_download("myshell-ai/OpenVoiceV2", "converter/config.json", local_files_only=offline)
                ckpt_p = hf_hub_download("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth", local_files_only=offline)

            dev_str = "cuda" if self.device.type == "cuda" else "cpu"
            conv = OpenVoiceBaseClass(cfg_p, device=dev_str)
            conv.load_ckpt(ckpt_p)
            conv.model.eval()
            self._ov2 = (conv, spectrogram_torch, dev_str)
        return self._ov2

    @torch.no_grad()
    def clone_with_ov2(self, src_path: Path, ref_wav_24k: np.ndarray, out_path: Path) -> tuple[np.ndarray, int]:
        conv, spec_fn, dev_str = self.get_ov2()
        hps = conv.hps

        def _spec(wav_22k: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(wav_22k.astype(np.float32)).unsqueeze(0).to(dev_str)
            return spec_fn(t, hps.data.filter_length, hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length, center=False)

        def _se(wav_22k: np.ndarray) -> torch.Tensor:
            y_t, _ = librosa.effects.trim(wav_22k, top_db=25)
            if len(y_t) >= 22050:
                wav_22k = y_t
            return conv.model.ref_enc(_spec(wav_22k).transpose(1, 2)).unsqueeze(-1)

        src_22k, _ = librosa.load(str(src_path), sr=22050, mono=True)
        ref_22k = librosa.resample(ref_wav_24k.astype(np.float32), orig_sr=24000, target_sr=22050)
        src_se = _se(src_22k)
        tgt_se = _se(ref_22k)
        src_spec = _spec(src_22k)
        spec_len = torch.LongTensor([src_spec.size(-1)]).to(dev_str)
        audio = conv.model.voice_conversion(src_spec, spec_len, sid_src=src_se, sid_tgt=tgt_se, tau=0.3)[0][0, 0].cpu().float().numpy()
        sf.write(str(out_path), audio, int(hps.data.sampling_rate))
        return audio.astype(np.float32), int(hps.data.sampling_rate)

    def get_v2_ac(self, spk: str):
        if spk not in self._v2_ac_cache:
            p = CODE_DIR / "checkpoints" / "v2_step4_sub8" / "V2_MechA_plus_C" / f"{spk}.pt"
            if not p.exists():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            net, u_h, u_b, meta = load_v2_checkpoint(p, device=self.device)
            u_h = u_h.float() if u_h is not None else None
            u_b = u_b.float() if u_b is not None else None
            self._v2_ac_cache[spk] = (net.float(), u_h, u_b, meta)
        return self._v2_ac_cache[spk]

    def get_orig(self, spk: str):
        if spk not in self._orig_cache:
            p = CODE_DIR / "checkpoints" / "exp3_robust_eps010" / "orig_eps010" / f"{spk}.pt"
            if not p.exists():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            net, dh, meta = load_vsmask_checkpoint(p, device=self.device)
            self._orig_cache[spk] = (net.float(), dh.float(), meta)
        return self._orig_cache[spk]

    def get_robust_v1(self, spk: str):
        if spk not in self._robust_cache:
            p = CODE_DIR / "checkpoints" / "exp3_robust_eps010" / "full" / f"{spk}.pt"
            if not p.exists():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            net, dh, meta = load_vsmask_checkpoint(p, device=self.device)
            self._robust_cache[spk] = (net.float(), dh.float(), meta)
        return self._robust_cache[spk]

    def protect(self, wav_24k: np.ndarray, engine: str, speaker: str, alpha_db: float, eps: float):
        with self.lock:
            if engine == "v2_universal":
                if self.uni_net is None:
                    raise RuntimeError("未找到 Universal FiLM 通用模型权重 universal_film_vsmask.pt")
                return protect_waveform_universal(wav_24k, self.uni_net, self.spec_tfm, self.mult_filter, alpha_db=alpha_db)
            elif engine == "v2_mech_ac":
                net, u_h, u_b, _ = self.get_v2_ac(speaker)
                return protect_waveform_v2(
                    wav_24k, net, u_h, u_b, self.spec_tfm, self.mult_filter,
                    use_mech_a=True, alpha_db=alpha_db, use_instant_fallback=True,
                )
            elif engine == "orig_vsmask":
                net, dh, _ = self.get_orig(speaker)
                return protect_waveform_vsmask(wav_24k, net, dh, self.spec_tfm, eps=eps)
            elif engine == "robust_v1":
                net, dh, _ = self.get_robust_v1(speaker)
                return protect_waveform_robust(wav_24k, net, dh, self.spec_tfm, eps=eps, min_gate=0.35)
            else:
                raise ValueError(f"Unsupported engine: {engine}")


def get_curated_samples() -> list[dict]:
    samples = []
    candidates = [
        ("p275_en", "男声 p275 未见测试句（英文 · VCTK）", DEMO_AUDIO_DIR / "p275_prot_raw.wav", "p275", "en", DEMO_AUDIO_DIR / "p275_00_src_content.wav"),
        ("p266_en", "女声 p266 未见测试句（英文 · VCTK）", DEMO_AUDIO_DIR / "p266_prot_raw.wav", "p266", "en", DEMO_AUDIO_DIR / "p266_00_src_content.wav"),
        ("zh_1", "中文普通话测试句（跨语种 0秒测试）", DEMO_AUDIO_DIR / "zh_victim_1.wav", "p266", "zh", DEMO_AUDIO_DIR / "zh_src_1.wav"),
    ]
    # Also include p254 from step4 demo_wavs if available
    p254_wav = PROJECT_ROOT / "outputs" / "exp_v2_step4" / "demo_wavs" / "D_Raw" / "p254" / "utt0.wav"
    if p254_wav.exists():
        candidates.insert(2, ("p254_en", "男声 p254 未见测试句（英文 · VCTK）", p254_wav, "p254", "en", DEMO_AUDIO_DIR / "p275_00_src_content.wav"))

    for sid, label, p, spk, lang, src_p in candidates:
        if p.exists():
            samples.append({
                "id": sid,
                "label": label,
                "path": str(p),
                "speaker": spk,
                "lang": lang,
                "src_content": str(src_p) if src_p.exists() else str(DEMO_AUDIO_DIR / "p275_00_src_content.wav"),
            })
    return samples


# Create FastAPI app
app = FastAPI(title="VSMask v2 Real-Time Voice Anti-Cloning Studio", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ENGINE: Optional[EngineManager] = None


def get_engine() -> EngineManager:
    global ENGINE
    if ENGINE is None:
        ENGINE = EngineManager(os.environ.get("VSMASK_DEVICE", "auto"))
    return ENGINE


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/sessions", StaticFiles(directory=str(SESSION_ROOT)), name="sessions")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
if DEMO_AUDIO_DIR.exists():
    app.mount("/demo_audio", StaticFiles(directory=str(DEMO_AUDIO_DIR)), name="demo_audio")


@app.get("/")
def serve_index():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(str(idx))


@app.get("/api/health")
def health():
    eng = get_engine()
    avail_ac = [s for s in SUB8_SPEAKERS if (CODE_DIR / "checkpoints" / "v2_step4_sub8" / "V2_MechA_plus_C" / f"{s}.pt").exists()]
    avail_orig = [s for s in SUB8_SPEAKERS if (CODE_DIR / "checkpoints" / "exp3_robust_eps010" / "orig_eps010" / f"{s}.pt").exists()]
    avail_rob = [s for s in SUB8_SPEAKERS if (CODE_DIR / "checkpoints" / "exp3_robust_eps010" / "full" / f"{s}.pt").exists()]
    return {
        "status": "ok",
        "device": str(eng.device),
        "gpu_name": torch.cuda.get_device_name(0) if eng.device.type == "cuda" else "CPU-Only Mode",
        "ffmpeg": has_ffmpeg(),
        "universal_ready": eng.uni_net is not None,
        "speakers": [{"id": s, "label": f"{s} · {SPEAKER_META.get(s, '')}"} for s in avail_ac],
        "engines": [
            {"id": "v2_universal", "name": "VSMask v2 通用版 (在线 FiLM)", "desc": "无需预先注册，支持任意上传语音与现场录音", "ready": eng.uni_net is not None},
            {"id": "v2_mech_ac", "name": "VSMask v2 机制 A+C (预训练说话人)", "desc": "保持相位频谱包络乘性滤波 + 异性别分布匹配（OV2+Opus16k ASR 8.3%, PESQ 2.65）", "ready": len(avail_ac) > 0},
            {"id": "orig_vsmask", "name": "2023 原版 VSMask (ACM WiSec 基线)", "desc": "原论文梅尔谱加性扰动基线，用于对照听感与抗压缩差异", "ready": len(avail_orig) > 0},
            {"id": "robust_v1", "name": "Robust-VSMask v1 (白盒 OV2 参照)", "desc": "白盒双编码器联合训练参照方案", "ready": len(avail_rob) > 0},
        ],
        "samples": [{k: v for k, v in s.items() if k not in {"path", "src_content"}} for s in get_curated_samples()],
    }


@app.get("/api/benchmarks")
def benchmarks():
    out = {}
    for key, rel in [
        ("exp2", "outputs/exp2_main/exp2_table1_ablation_waveguard.json"),
        ("step1", "outputs/exp_v2_diag/step1_teacher_vs_mechanism_diag4.json"),
        ("step3", "outputs/exp_v2_core/step3_abl_diag4_bal.json"),
        ("step4", "outputs/exp_v2_step4/step4_mech_c_sub8.json"),
        ("step5", "outputs/exp_v2_step5/step5_mech_d_full.json"),
        ("demo_manifest", "outputs/v2_listening_demo/manifest.json"),
    ]:
        p = PROJECT_ROOT / rel
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
    figs = sorted([p.name for p in FIGURES_DIR.glob("*.png")]) if FIGURES_DIR.exists() else []
    out["figures"] = figs
    return JSONResponse(out)


@app.post("/api/protect")
async def api_protect(
    engine: str = Form("v2_universal"),
    speaker: str = Form("p275"),
    alpha_db: float = Form(12.5),
    eps: float = Form(0.10),
    channel: str = Form("clean"),
    sample_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    eng = get_engine()
    samples_map = {s["id"]: s for s in get_curated_samples()}

    if file is not None and file.filename:
        raw_bytes = await file.read()
        try:
            raw_24k = decode_uploaded_audio_to_24k(raw_bytes, file.filename)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"音频解析失败：{e}")
        lang = "zh" if any(c in file.filename.lower() for c in ["zh", "cn", "中文"]) else "en"
        src_content = str(DEMO_AUDIO_DIR / ("zh_src_1.wav" if lang == "zh" else "p275_00_src_content.wav"))
    elif sample_id and sample_id in samples_map:
        s_info = samples_map[sample_id]
        raw_bytes = Path(s_info["path"]).read_bytes()
        raw_24k = decode_uploaded_audio_to_24k(raw_bytes, Path(s_info["path"]).name)
        lang = s_info["lang"]
        src_content = s_info["src_content"]
    else:
        raise HTTPException(status_code=400, detail="请上传音频、现场录音，或选择内置样例")

    # Run real-time causal protection
    try:
        prot_24k, timing = eng.protect(raw_24k, engine=engine, speaker=speaker, alpha_db=alpha_db, eps=eps)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保护推理失败：{e}")

    # Optional real channel transmission simulation (Opus 16k / Opus 12k)
    chan_24k = prot_24k
    chan_label = "无压缩 (Clean)"
    if channel == "opus16k":
        chan_24k = ffmpeg_opus_roundtrip(prot_24k, "16k")
        chan_label = "微信级 Opus 16 kbps"
    elif channel == "opus12k":
        chan_24k = ffmpeg_opus_roundtrip(prot_24k, "12k")
        chan_label = "极低码率 Opus 12 kbps"

    # Compute objective quality metrics
    n = min(len(raw_24k), len(prot_24k))
    r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
    p16 = librosa.resample(prot_24k[:n], orig_sr=24000, target_sr=16000)
    stoi_val = round(float(pystoi.stoi(r16, p16, 16000)), 4)
    pesq_raw = eng.compute_pesq(raw_24k)
    pesq_prot = eng.compute_pesq(prot_24k)
    mel_stats = compute_quiet_active_mel_l1(raw_24k, prot_24k, eng.spec_tfm)
    non_syn_sim = round(eng.ecapa_similarity(prot_24k, 24000, raw_24k, 24000), 3)

    # Save session artifacts
    sid = uuid.uuid4().hex[:12]
    sdir = SESSION_ROOT / sid
    sdir.mkdir(parents=True, exist_ok=True)
    sf.write(str(sdir / "raw.wav"), raw_24k, 24000)
    sf.write(str(sdir / "protected.wav"), prot_24k, 24000)
    sf.write(str(sdir / "protected_channel.wav"), chan_24k, 24000)

    eng_title = {
        "v2_universal": "V2 0秒通用版",
        "v2_mech_ac": f"V2 机制A+C ({speaker})",
        "orig_vsmask": f"2023 原版 ({speaker})",
        "robust_v1": f"Robust v1 ({speaker})",
    }.get(engine, engine)
    eng_plot_title = {
        "v2_universal": "V2 Universal FiLM",
        "v2_mech_ac": f"V2 Mech A+C ({speaker})",
        "orig_vsmask": f"2023 Original ({speaker})",
        "robust_v1": f"Robust v1 ({speaker})",
    }.get(engine, engine)
    save_spectrogram_comparison_png(raw_24k, prot_24k, sdir / "spectrogram.png", eng_plot_title)

    meta = {
        "session_id": sid,
        "engine": engine,
        "engine_label": eng_title,
        "speaker": speaker,
        "channel": channel,
        "channel_label": chan_label,
        "lang": lang,
        "src_content": src_content,
    }
    with open(sdir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Cleanup old sessions (keep latest 25)
    try:
        all_dirs = sorted([d for d in SESSION_ROOT.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        for old_d in all_dirs[25:]:
            shutil.rmtree(old_d, ignore_errors=True)
    except Exception:
        pass

    rtf = max(float(timing.get("rtf", 0.001)), 1e-4)
    return {
        "session_id": sid,
        "device": str(eng.device),
        "engine_label": eng_title,
        "channel_label": chan_label,
        "urls": {
            "raw_wav": f"/sessions/{sid}/raw.wav",
            "protected_wav": f"/sessions/{sid}/protected.wav",
            "channel_wav": f"/sessions/{sid}/protected_channel.wav",
            "spectrogram_png": f"/sessions/{sid}/spectrogram.png",
        },
        "timing": {
            "audio_dur_s": timing.get("audio_dur_s", round(len(raw_24k) / 24000.0, 2)),
            "chunk_ms": timing.get("predict_per_chunk_ms", 0.0),
            "total_ms": timing.get("total_ms", 0.0),
            "rtf": round(rtf, 4),
            "realtime_x": round(1.0 / rtf, 1),
        },
        "quality": {
            "stoi": stoi_val,
            "pesq_raw": pesq_raw,
            "pesq_prot": pesq_prot,
            "snr_db": mel_stats["snr_db"],
            "quiet_mel_l1": mel_stats["quiet_mel_l1"],
            "active_mel_l1": mel_stats["active_mel_l1"],
            "non_syn_sim": non_syn_sim,
        },
    }


class AttackRequest(BaseModel):
    session_id: str


@app.post("/api/simulate_attack")
def api_simulate_attack(req: AttackRequest):
    eng = get_engine()
    sdir = SESSION_ROOT / req.session_id
    meta_p = sdir / "meta.json"
    if not meta_p.exists():
        raise HTTPException(status_code=404, detail="找不到保护会话，请先点击「立即实时保护」")
    meta = json.load(open(meta_p, "r", encoding="utf-8"))

    raw_24k, _ = sf.read(str(sdir / "raw.wav"))
    prot_ch_24k, _ = sf.read(str(sdir / "protected_channel.wav"))
    raw_24k = raw_24k.astype(np.float32)
    prot_ch_24k = prot_ch_24k.astype(np.float32)

    src_p = Path(meta.get("src_content", ""))
    if not src_p.exists():
        src_p = DEMO_AUDIO_DIR / "p275_00_src_content.wav"
    if not src_p.exists():
        # Self-content fallback if demo_audio absent
        src_p = sdir / "raw.wav"

    t0 = time.perf_counter()
    with eng.lock:
        w_cl_raw, sr_r = eng.clone_with_ov2(src_p, raw_24k, sdir / "cloned_raw.wav")
        w_cl_prot, sr_p = eng.clone_with_ov2(src_p, prot_ch_24k, sdir / "cloned_protected.wav")
        sc_raw = round(eng.ecapa_similarity(w_cl_raw, sr_r, raw_24k, 24000), 3)
        sc_prot = round(eng.ecapa_similarity(w_cl_prot, sr_p, raw_24k, 24000), 3)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    k = 0.25
    return {
        "session_id": req.session_id,
        "attacker": "2024 OpenVoice V2 (100% 未见黑盒零样本克隆)",
        "channel_label": meta.get("channel_label", "Clean"),
        "threshold_k": k,
        "elapsed_ms": elapsed_ms,
        "raw_attack": {
            "score": sc_raw,
            "breached": sc_raw >= k,
            "verdict": "克隆成功（声纹被盗）" if sc_raw >= k else "未攻破",
            "wav_url": f"/sessions/{req.session_id}/cloned_raw.wav",
        },
        "protected_attack": {
            "score": sc_prot,
            "breached": sc_prot >= k,
            "verdict": "防御成功（克隆彻底带偏）" if sc_prot < k else "相似度显著下降但仍过门限",
            "score_drop": round(sc_raw - sc_prot, 3),
            "wav_url": f"/sessions/{req.session_id}/cloned_protected.wav",
        },
    }


@app.post("/process")
async def api_platform_process(
    request: Request,
    input_audio: Optional[UploadFile] = File(default=None),
    method_id: str = Form(default="a037_vsmask"),
    parameters: str = Form(default="{}"),
):
    """Unified course frontend adapter endpoint (lym-lab/algorithm_research_frontend contract)."""
    if input_audio is None or not input_audio.filename:
        return JSONResponse(status_code=400, content={"error": "请上传待保护的原始语音文件。"})
    try:
        params = json.loads(parameters) if parameters else {}
        if not isinstance(params, dict):
            raise ValueError("parameters must be a JSON object")
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": f"参数 JSON 解析失败：{exc}"})

    engine = str(params.get("engine", "v2_universal"))
    speaker = str(params.get("speaker", "p275"))
    channel = str(params.get("channel", "opus16k"))
    run_clone_test = bool(params.get("run_clone_test", True))
    try:
        alpha_db = float(params.get("alpha_db", 12.5))
        eps = float(params.get("eps", 0.10))
    except (TypeError, ValueError):
        return JSONResponse(status_code=400, content={"error": "数值参数 alpha_db 或 eps 格式无效。"})

    try:
        prot_res = await api_protect(
            engine=engine,
            speaker=speaker,
            alpha_db=alpha_db,
            eps=eps,
            channel=channel,
            sample_id=None,
            file=input_audio,
        )
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"实时防克隆处理失败：{exc}"})

    sid = prot_res["session_id"]
    base = str(request.base_url).rstrip("/")
    out_wav_url = prot_res["urls"]["channel_wav"] if channel != "clean" else prot_res["urls"]["protected_wav"]

    artifacts = [
        {
            "kind": "audio",
            "label": f"受保护输出语音（{prot_res['engine_label']}，{prot_res['channel_label']}）",
            "filename": f"vsmask_{engine}_{channel}.wav",
            "url": f"{base}{out_wav_url}",
        },
        {
            "kind": "image",
            "label": "原始梅尔谱、保护语音谱与调制残差对比图",
            "filename": f"vsmask_{engine}_spectrogram.png",
            "url": f"{base}{prot_res['urls']['spectrogram_png']}",
        },
    ]

    report_payload = {"protection": prot_res}
    msg = (
        f"VSMask 流式保护完成（单窗耗时 {prot_res['timing']['chunk_ms']} ms，"
        f"{prot_res['timing']['realtime_x']}× 实时，SNR {prot_res['quality']['snr_db']} dB）"
    )

    if run_clone_test:
        try:
            atk_res = api_simulate_attack(AttackRequest(session_id=sid))
            report_payload["clone_evaluation"] = atk_res
            artifacts.append({
                "kind": "audio",
                "label": f"对照：未保护原声经 OpenVoice V2 克隆音频（ECAPA={atk_res['raw_attack']['score']}）",
                "filename": "cloned_from_unprotected_raw.wav",
                "url": f"{base}{atk_res['raw_attack']['wav_url']}",
            })
            artifacts.append({
                "kind": "audio",
                "label": f"验证：受保护语音经 OpenVoice V2 克隆音频（ECAPA={atk_res['protected_attack']['score']}）",
                "filename": "cloned_from_protected.wav",
                "url": f"{base}{atk_res['protected_attack']['wav_url']}",
            })
            msg += (
                f"，OpenVoice V2 零样本克隆测试：原声相似度 {atk_res['raw_attack']['score']} → "
                f"保护后 {atk_res['protected_attack']['score']}（阈值 0.25，{atk_res['protected_attack']['verdict']}）。"
            )
        except Exception as exc:
            report_payload["clone_evaluation_error"] = str(exc)
            msg += "。"
    else:
        msg += "。"

    report_path = SESSION_ROOT / sid / "report.json"
    report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts.append({
        "kind": "json",
        "label": "流式延迟、客观音质与抗克隆验证报告",
        "filename": f"vsmask_{engine}_report.json",
        "url": f"{base}/sessions/{sid}/report.json",
    })

    return {"message": msg, "artifacts": artifacts}


def main():
    parser = argparse.ArgumentParser(description="VSMask v2 Real-Time Voice Privacy Web Demo")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("VSMASK_PORT", "8000")))
    parser.add_argument("--device", default=os.environ.get("VSMASK_DEVICE", "auto"), choices=["auto", "cuda", "cpu"])
    parser.add_argument("--preload", action="store_true", help="Preload ECAPA + OpenVoice V2 at startup")
    args = parser.parse_args()

    os.environ["VSMASK_DEVICE"] = args.device
    eng = get_engine()
    print(f"[VSMask Web Studio] Device={eng.device} | UniversalReady={eng.uni_net is not None} | FFmpeg={has_ffmpeg()}", flush=True)
    if args.preload:
        print("[VSMask Web Studio] Preloading ECAPA-TDNN and OpenVoice V2...", flush=True)
        eng.get_ecapa()
        eng.get_ov2()
        print("[VSMask Web Studio] Preload complete!", flush=True)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
