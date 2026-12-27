"""
Unified Wild-Audio Real-Time Anti-Cloning CLI for VSMask & VSMask v2.

Supports arbitrary wild audio formats (.wav / .mp3 / .flac / .m4a / .ogg / .webm)
and all four protection engines:
  - v2_universal : [Default] VSMask v2 Online-FiLM (Mechanism D) — 0-second zero-enrollment for ANY wild speaker
  - v2_mech_ac   : VSMask v2 Mechanism A + C (personalized SUB8 speaker, strongest black-box anti-cloning)
  - orig_vsmask  : 2023 Original VSMask baseline (ACM WiSec 2023, additive Mel perturbation + 1.65s header)
  - robust_v1    : Historical white-box Robust-VSMask v1 reference

Examples:
  # 1. Zero-enrollment protection on any wild audio (works out-of-the-box for unseen speakers)
  python code/run_protect.py --input outputs/v2_listening_demo/audio/zh_victim_1.wav --output outputs/demo_zh_protected.wav

  # 2. Personalized Mechanism A+C protection with WeChat Opus 16 kbps transmission simulation
  python code/run_protect.py --input outputs/v2_listening_demo/audio/p275_prot_raw.wav --output outputs/demo_p275_ac.wav --engine v2_mech_ac --speaker p275 --opus 16k
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
_CONDA_LIB_BIN = str(Path(sys.executable).resolve().parent / "Library" / "bin")
if os.path.isdir(_CONDA_LIB_BIN) and _CONDA_LIB_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from constraints import AdaINSpectralTransform
from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask
from robust_vsmask import protect_waveform_robust
from vsmask_v2_core import MultiplicativeSpectralFilter, load_v2_checkpoint, protect_waveform_v2
from vsmask_v2_mech_d import UniversalFiLMVSMaskNet, protect_waveform_universal


def load_wild_audio_24k(input_path: Path) -> tuple[np.ndarray, int]:
    """Load arbitrary audio format (.wav/.mp3/.flac/.m4a/.ogg/.webm) into mono float32 waveform."""
    if not input_path.exists():
        raise FileNotFoundError(f"输入音频不存在: {input_path}")
    try:
        y, orig_sr = librosa.load(str(input_path), sr=None, mono=True)
    except Exception:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(f"无法直接解码 {input_path.suffix}，请安装 FFmpeg（conda install -c conda-forge ffmpeg）")
        with tempfile.TemporaryDirectory() as td:
            wav_tmp = Path(td) / "decoded.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(input_path), "-ac", "1", str(wav_tmp)],
                check=True,
            )
            y, orig_sr = sf.read(str(wav_tmp))
            if y.ndim > 1:
                y = y.mean(axis=1)
    y = y.astype(np.float32)
    peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if peak < 1e-6:
        raise ValueError("输入音频为静音或能量过低")
    if peak > 0.99:
        y = y / peak * 0.95
    y_24k = librosa.resample(y, orig_sr=orig_sr, target_sr=24000).astype(np.float32) if orig_sr != 24000 else y
    return y_24k, int(orig_sr)


def apply_opus_roundtrip(wav_24k: np.ndarray, bitrate: str) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("模拟 Opus 压缩需要安装 FFmpeg")
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        ogg_p = Path(td) / "opus.ogg"
        out_p = Path(td) / "out.wav"
        sf.write(str(in_p), wav_24k.astype(np.float32), 24000)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(in_p), "-c:a", "libopus", "-b:a", bitrate, "-ar", "24000", "-ac", "1", str(ogg_p)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(ogg_p), "-ar", "24000", "-ac", "1", str(out_p)],
            check=True,
        )
        out_y, _ = sf.read(str(out_p))
        return out_y.astype(np.float32)


def require_ckpt(p: Path) -> Path:
    if not p.exists():
        raise FileNotFoundError(
            f"未找到模型权重文件: {p}\n"
            f"请先在项目根目录运行一键权重下载脚本：\n"
            f"  python deploy/download_weights.py"
        )
    return p


def main() -> None:
    parser = argparse.ArgumentParser(description="VSMask & VSMask v2 野生音频实时防克隆命令行工具")
    parser.add_argument("--input", "-i", required=True, help="输入音频路径（支持 .wav/.mp3/.flac/.m4a/.ogg/.webm）")
    parser.add_argument("--output", "-o", required=True, help="输出受保护音频路径（.wav）")
    parser.add_argument(
        "--engine",
        default="v2_universal",
        choices=["v2_universal", "v2_mech_ac", "orig_vsmask", "robust_v1"],
        help="保护引擎：v2_universal（默认，0秒免注册通用版）| v2_mech_ac（机制A+C主力版）| orig_vsmask（2023原版）| robust_v1",
    )
    parser.add_argument("--speaker", default="p275", help="定制说话人编号（v2_mech_ac / orig_vsmask 模式使用，默认 p275）")
    parser.add_argument("--alpha-db", type=float, default=12.5, help="乘性声道滤波最大调制深度 dB（默认 12.5）")
    parser.add_argument("--eps", type=float, default=0.10, help="加性扰动无穷范数预算 epsilon（默认 0.10）")
    parser.add_argument("--opus", default="none", choices=["none", "16k", "12k"], help="可选模拟即时通信 Opus 压缩信道")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推理设备（auto 自动检测 GPU/CPU）")
    parser.add_argument("--preserve-sr", action="store_true", help="将输出重采样回输入音频原始采样率（默认输出 24 kHz）")
    args = parser.parse_args()

    if args.device == "cpu":
        dev = torch.device("cpu")
    elif args.device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_path = Path(args.input)
    out_path = Path(args.output)
    wav_24k, orig_sr = load_wild_audio_24k(in_path)

    spec_tfm = AdaINSpectralTransform(use_iso226_weight=True).to(dev).eval()
    mult_filter = MultiplicativeSpectralFilter(smooth_freq_k=7, smooth_time_k=5).to(dev).eval()

    if args.engine == "v2_universal":
        ckpt_p = require_ckpt(CODE_DIR / "checkpoints" / "v2_step5_mech_d" / "universal_film_vsmask.pt")
        ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
        uni_net = UniversalFiLMVSMaskNet(512).to(dev)
        uni_net.load_state_dict(ck["state_dict"])
        uni_net.float().eval()
        prot_24k, timing = protect_waveform_universal(wav_24k, uni_net, spec_tfm, mult_filter, alpha_db=args.alpha_db)
    elif args.engine == "v2_mech_ac":
        ckpt_p = require_ckpt(CODE_DIR / "checkpoints" / "v2_step4_sub8" / "V2_MechA_plus_C" / f"{args.speaker}.pt")
        net, u_h, u_b, _ = load_v2_checkpoint(ckpt_p, device=dev)
        u_h = u_h.float() if u_h is not None else None
        u_b = u_b.float() if u_b is not None else None
        prot_24k, timing = protect_waveform_v2(
            wav_24k, net.float(), u_h, u_b, spec_tfm, mult_filter,
            use_mech_a=True, alpha_db=args.alpha_db, use_instant_fallback=True,
        )
    elif args.engine == "orig_vsmask":
        ckpt_p = require_ckpt(CODE_DIR / "checkpoints" / "exp3_robust_eps010" / "orig_eps010" / f"{args.speaker}.pt")
        net, dh, _ = load_vsmask_checkpoint(ckpt_p, device=dev)
        prot_24k, timing = protect_waveform_vsmask(wav_24k, net.float(), dh.float(), spec_tfm, eps=args.eps)
    else:
        ckpt_p = require_ckpt(CODE_DIR / "checkpoints" / "exp3_robust_eps010" / "full" / f"{args.speaker}.pt")
        net, dh, _ = load_vsmask_checkpoint(ckpt_p, device=dev)
        prot_24k, timing = protect_waveform_robust(wav_24k, net.float(), dh.float(), spec_tfm, eps=args.eps, min_gate=0.35)

    n = min(len(wav_24k), len(prot_24k))
    snr_db = float(10.0 * np.log10((np.mean(wav_24k[:n] ** 2) + 1e-10) / (np.mean((prot_24k[:n] - wav_24k[:n]) ** 2) + 1e-10)))

    if args.opus != "none":
        prot_24k = apply_opus_roundtrip(prot_24k, args.opus)

    out_sr = orig_sr if args.preserve_sr else 24000
    out_wav = librosa.resample(prot_24k, orig_sr=24000, target_sr=out_sr).astype(np.float32) if out_sr != 24000 else prot_24k
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), out_wav, out_sr)

    dur_s = round(len(wav_24k) / 24000.0, 2)
    chunk_ms = timing.get("predict_per_chunk_ms", timing.get("chunk_ms", 0.0))
    total_ms = timing.get("total_ms", 0.0)
    rt_x = round(400.0 / max(float(chunk_ms), 0.01), 1) if chunk_ms else round((dur_s * 1000.0) / max(float(total_ms), 0.1), 1)

    print("=" * 68)
    print(f"[VSMask Protection Complete] Engine = {args.engine} | Device = {dev}")
    print(f"  Input  : {in_path} ({dur_s:.2f}s, {orig_sr} Hz)")
    print(f"  Output : {out_path} ({out_sr} Hz, Opus={args.opus})")
    print(f"  Metrics: SNR = {snr_db:+.2f} dB | Chunk = {chunk_ms} ms ({rt_x}x Real-Time) | Total = {total_ms} ms")
    print("=" * 68)


if __name__ == "__main__":
    main()
