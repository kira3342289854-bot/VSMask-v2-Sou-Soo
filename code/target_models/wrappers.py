"""
Unified, module-isolated wrappers for the 4 target voice synthesis models
and the SpeechBrain ECAPA-TDNN ASV evaluator used in VSMask reproduction
and modern cross-generation evaluation.

Target models:
  1. AdaIN-VC   (sr=24000, n_mels=512, hop=300 / 12.5 ms -> 80 fps, matches Paper Table 4)
  2. AutoVC     (sr=16000 VC + HiFi-GAN, sr=22050 80-mel GRU Speaker Embedder)
  3. SV2TTS     (sr=16000, 40-mel GE2E Speaker Encoder + Tacotron + WaveRNN)
  4. OpenVoiceV2 (sr=22050, ToneColorConverter modern zero-shot voice cloning)
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import pickle
import sys
import types
from pathlib import Path
from typing import Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy import signal

THIS_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = THIS_DIR / "weights"
PROJECT_ROOT = THIS_DIR.parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_ECAPA_DIR = WORKSPACE_ROOT / "01_DP-VOXLET" / "data" / "pretrained_asv" / "ecapa_voxceleb"


@contextlib.contextmanager
def _scoped_import_env(extra_paths: list[Path], shadow_names: list[str]):
    """Temporarily prepend paths to sys.path and isolate colliding top-level module names."""
    old_path = list(sys.path)
    saved_modules = {}
    for name in shadow_names:
        for k in list(sys.modules.keys()):
            if k == name or k.startswith(name + "."):
                saved_modules[k] = sys.modules.pop(k)
    for p in reversed(extra_paths):
        sys.path.insert(0, str(p))
    try:
        yield
    finally:
        sys.path[:] = old_path
        # Remove newly imported shadow modules so subsequent wrappers never collide
        for name in shadow_names:
            for k in list(sys.modules.keys()):
                if k == name or k.startswith(name + "."):
                    sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def _load_audio_1d(wav_or_path: Union[str, Path, np.ndarray], target_sr: int, src_sr: Optional[int] = None) -> np.ndarray:
    if isinstance(wav_or_path, (str, Path)):
        y, _ = librosa.load(str(wav_or_path), sr=target_sr, mono=True)
        return y.astype(np.float32)
    y = np.asarray(wav_or_path, dtype=np.float32).squeeze()
    if y.ndim > 1:
        y = y.mean(axis=0)
    if src_sr is not None and src_sr != target_sr:
        y = librosa.resample(y, orig_sr=src_sr, target_sr=target_sr)
    return y.astype(np.float32)


# =============================================================================
# 1. AdaIN-VC Wrapper (Primary White-Box Model: Paper Table 1, 3, Appendix A Table 4)
# =============================================================================
class AdaINVCWrapper:
    """
    Exact preprocessing matches jjery2243542/adaptive_voice_conversion:
      sr = 24000, n_fft = 2048, hop_length = 300 (12.5 ms), win_length = 1200 (50 ms),
      n_mels = 512, preemphasis = 0.97, max_db = 100, ref_db = 20.
    Frame math vs VSMask Table 4:
      t = 1.25s -> 100 frames (1x512x100)
      gamma = 0.40s -> 32 frames (1x512x32)
      header t + delta_t = 1.65s -> 132 frames (1x512x132)
    """

    sr = 24000
    n_fft = 2048
    hop_length = 300
    win_length = 1200
    n_mels = 512
    preemphasis = 0.97
    max_db = 100.0
    ref_db = 20.0
    top_db = 15

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        repo_dir = THIS_DIR / "adain_vc"
        ckpt_path = WEIGHTS_DIR / "adain_vc" / "vctk_model.ckpt"
        attr_path = WEIGHTS_DIR / "adain_vc" / "attr.pkl"
        cfg_path = repo_dir / "config.yaml"

        with open(cfg_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        with open(attr_path, "rb") as f:
            attr = pickle.load(f)
        self.mean_np = np.asarray(attr["mean"], dtype=np.float32)  # (512,)
        self.std_np = np.asarray(attr["std"], dtype=np.float32)    # (512,)
        self.mean_t = torch.from_numpy(self.mean_np).to(self.device).view(1, 512, 1)
        self.std_t = torch.from_numpy(self.std_np).to(self.device).view(1, 512, 1)

        # Load AE from adain_vc/model.py without importing tensorboardX/editdistance from adain_vc/utils.py
        with _scoped_import_env([repo_dir], ["utils", "model"]):
            dummy_utils = types.ModuleType("utils")
            dummy_utils.cc = lambda net: net.to(self.device)
            sys.modules["utils"] = dummy_utils
            spec = importlib.util.spec_from_file_location("adain_model", repo_dir / "model.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.model = mod.AE(self.config).to(self.device)

        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Precompute librosa mel basis & pseudo-inverse for fast reconstruction
        self.mel_basis = librosa.filters.mel(sr=self.sr, n_fft=self.n_fft, n_mels=self.n_mels).astype(np.float32)
        m_t = self.mel_basis.T
        p_mat = self.mel_basis @ m_t
        d = np.array([1.0 / x if abs(x) > 1e-8 else x for x in np.sum(p_mat, axis=0)], dtype=np.float32)
        self.inv_mel_basis = (m_t @ np.diag(d)).astype(np.float32)

    def wav_to_mel_raw(self, wav_or_path: Union[str, Path, np.ndarray], src_sr: Optional[int] = None, trim: bool = True) -> np.ndarray:
        """Returns raw [0, 1] log-mel spectrogram of shape (T, 512)."""
        y = _load_audio_1d(wav_or_path, target_sr=self.sr, src_sr=src_sr)
        if trim and len(y) > 0:
            y_trim, _ = librosa.effects.trim(y, top_db=self.top_db)
            if len(y_trim) >= self.n_fft:
                y = y_trim
        y_pre = np.append(y[0], y[1:] - self.preemphasis * y[:-1]).astype(np.float32)
        linear = librosa.stft(y=y_pre, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)
        mag = np.abs(linear)
        mel = self.mel_basis @ mag
        mel = 20.0 * np.log10(np.maximum(1e-5, mel))
        mel = np.clip((mel - self.ref_db + self.max_db) / self.max_db, 1e-8, 1.0)
        return mel.T.astype(np.float32)  # (T, 512)

    def mel_raw_to_wav(self, mel_t_512: np.ndarray, n_iter: int = 100) -> np.ndarray:
        """Official AdaIN-VC Griffin-Lim reconstruction from raw [0, 1] mel (T, 512)."""
        mel = mel_t_512.T
        mel = (np.clip(mel, 0.0, 1.0) * self.max_db) - self.max_db + self.ref_db
        mel = np.power(10.0, mel * 0.05)
        mag = np.maximum(0.0, self.inv_mel_basis @ mel)
        # Griffin-Lim
        X_best = mag.copy().astype(np.complex64)
        for _ in range(n_iter):
            X_t = librosa.istft(X_best, hop_length=self.hop_length, win_length=self.win_length, window="hann")
            est = librosa.stft(y=X_t, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)
            phase = est / np.maximum(1e-8, np.abs(est))
            X_best = mag * phase
        wav = np.real(librosa.istft(X_best, hop_length=self.hop_length, win_length=self.win_length, window="hann"))
        wav = signal.lfilter([1.0], [1.0, -self.preemphasis], wav)
        wav_trim, _ = librosa.effects.trim(wav)
        if len(wav_trim) > self.sr // 4:
            wav = wav_trim
        return wav.astype(np.float32)

    def normalize_mel_np(self, mel_t_512: np.ndarray) -> np.ndarray:
        return (mel_t_512 - self.mean_np) / self.std_np

    def denormalize_mel_np(self, mel_norm_t_512: np.ndarray) -> np.ndarray:
        return mel_norm_t_512 * self.std_np + self.mean_np

    def normalize_mel_tensor(self, mel_b_512_t: torch.Tensor) -> torch.Tensor:
        """Differentiable normalization: (B, 512, T) raw [0,1] -> z-score normalized."""
        return (mel_b_512_t - self.mean_t) / self.std_t

    def extract_speaker_embedding_from_raw_mel(self, mel_b_512_t: torch.Tensor) -> torch.Tensor:
        """Differentiable speaker embedding from raw [0,1] mel tensor (B, 512, T) -> (B, 128)."""
        mel_norm = self.normalize_mel_tensor(mel_b_512_t)
        return self.model.speaker_encoder(mel_norm)

    def extract_speaker_embedding_from_norm_mel(self, mel_norm_b_512_t: torch.Tensor) -> torch.Tensor:
        """Differentiable speaker embedding from already z-normalized mel (B, 512, T) -> (B, 128)."""
        return self.model.speaker_encoder(mel_norm_b_512_t)

    @torch.no_grad()
    def convert(
        self,
        src_wav_or_path: Union[str, Path, np.ndarray],
        ref_wav_or_path: Union[str, Path, np.ndarray],
        out_path: Optional[Union[str, Path]] = None,
        src_sr: Optional[int] = None,
        ref_sr: Optional[int] = None,
        n_iter: int = 100,
    ) -> Tuple[np.ndarray, int]:
        """Convert content of src_wav into speaker voice of ref_wav."""
        src_mel = self.wav_to_mel_raw(src_wav_or_path, src_sr=src_sr, trim=True)
        ref_mel = self.wav_to_mel_raw(ref_wav_or_path, src_sr=ref_sr, trim=True)
        src_t = torch.from_numpy(self.normalize_mel_np(src_mel)).to(self.device).T.unsqueeze(0)  # (1, 512, T_s)
        ref_t = torch.from_numpy(self.normalize_mel_np(ref_mel)).to(self.device).T.unsqueeze(0)  # (1, 512, T_r)
        dec = self.model.inference(src_t, ref_t)  # (1, 512, T_out)
        dec_np = dec.squeeze(0).T.cpu().numpy()   # (T_out, 512)
        dec_raw = self.denormalize_mel_np(dec_np)
        wav = self.mel_raw_to_wav(dec_raw, n_iter=n_iter)
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), wav, self.sr)
        return wav, self.sr


# =============================================================================
# 2. AutoVC + HiFi-GAN + GRU Speaker Embedder Wrapper (Paper Table 2)
# =============================================================================
class AutoVCWrapper:
    sr = 16000
    sse_sr = 22050

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        autovc_dir = THIS_DIR / "simple_autovc"
        sse_dir = THIS_DIR / "simple_speaker_embedding"
        w_dir = WEIGHTS_DIR / "autovc"

        # Load AutoVC + HiFi-GAN
        with _scoped_import_env([autovc_dir], ["hp", "model_vc", "spec_utils", "package"]):
            import package as avc_pkg
            self.autovc = avc_pkg.AutoVC(normalize=True).to(self.device)
            state = torch.load(w_dir / "checkpoint_noopt.pth", map_location=self.device, weights_only=False)
            self.autovc.load_state_dict(state["model_state_dict"])
            self.autovc.eval()
            for p in self.autovc.parameters():
                p.requires_grad_(False)
            self._get_mspec_from_array = avc_pkg.get_mspec_from_array
            self._pad_seq = avc_pkg.pad_seq

            import io
            hifi_bytes = io.BytesIO((w_dir / "packaged_hifigan.pt").read_bytes())
            importer = torch.package.PackageImporter(hifi_bytes)
            self.hifigan = importer.load_pickle("models", "hifigan.pkl", map_location=self.device).to(self.device)
            self.hifigan.eval()
            for p in self.hifigan.parameters():
                p.requires_grad_(False)

        # Load GRU Speaker Embedder (22050 Hz, 80-mel -> 256-dim embedding)
        with _scoped_import_env([sse_dir], ["hparams", "melspec", "stft", "networks", "ge2e_embedding"]):
            import ge2e_embedding as sse_mod
            self.sse = sse_mod.GRUEmbedder(normalize=True).to(self.device)
            sse_state = torch.load(w_dir / "gru-wrapped-f1f850.pth", map_location=self.device, weights_only=False)
            self.sse.load_state_dict(sse_state)
            self.sse.eval()
            for p in self.sse.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def extract_speaker_embedding(self, wav_or_path: Union[str, Path, np.ndarray], src_sr: Optional[int] = None) -> torch.Tensor:
        y_22k = _load_audio_1d(wav_or_path, target_sr=self.sse_sr, src_sr=src_sr)
        y_22k = np.clip(y_22k, -1.0, 1.0)
        mel = self.sse.melspec_from_array(torch.from_numpy(y_22k), self.sse_sr)  # (T, 80)
        emb = self.sse(mel.unsqueeze(0).to(self.device))  # (1, 256)
        return emb

    @torch.no_grad()
    def convert(
        self,
        src_wav_or_path: Union[str, Path, np.ndarray],
        ref_wav_or_path: Union[str, Path, np.ndarray],
        out_path: Optional[Union[str, Path]] = None,
        src_sr: Optional[int] = None,
        ref_sr: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        y_src = _load_audio_1d(src_wav_or_path, target_sr=self.sr, src_sr=src_sr)
        mel_src = self._get_mspec_from_array(y_src, self.sr, is_hifigan=True)
        mel_src = self.autovc.normalize_mel(mel_src)
        spec_padded, len_pad = self._pad_seq(mel_src)
        x_src = spec_padded.unsqueeze(0).to(self.device)

        s_src = self.extract_speaker_embedding(src_wav_or_path, src_sr=src_sr)
        s_trg = self.extract_speaker_embedding(ref_wav_or_path, src_sr=ref_sr)

        _, x_identic_psnt, _ = self.autovc(x_src, s_src, s_trg)
        if len_pad == 0:
            x_trg = x_identic_psnt[0, 0, :, :]
        else:
            x_trg = x_identic_psnt[0, 0, :-len_pad, :]

        spec_denorm = self.autovc.denormalize_mel(x_trg)
        wav = self.hifigan(spec_denorm.T.unsqueeze(0).to(self.device))[0].squeeze().cpu().numpy().astype(np.float32)
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), wav, self.sr)
        return wav, self.sr


# =============================================================================
# 3. SV2TTS Wrapper (Real-Time-Voice-Cloning: Paper Section 5.3 & Table 2)
# =============================================================================
class SV2TTSWrapper:
    sr = 16000

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        rtvc_dir = THIS_DIR / "rtvc"
        w_dir = WEIGHTS_DIR / "sv2tts"

        # rtvc uses global module state in encoder/vocoder; keep its namespace resident cleanly
        if str(rtvc_dir) not in sys.path:
            sys.path.append(str(rtvc_dir))
        # Ensure rtvc's internal imports (encoder, synthesizer, vocoder, utils) resolve to rtvc_dir
        with _scoped_import_env([rtvc_dir], ["utils"]):
            from encoder import inference as rtvc_encoder
            from synthesizer.inference import Synthesizer as RTVCSynthesizer
            from vocoder import inference as rtvc_vocoder

            self._encoder = rtvc_encoder
            self._vocoder = rtvc_vocoder
            self._encoder.load_model(w_dir / "encoder.pt", device=str(self.device))
            self._synthesizer = RTVCSynthesizer(w_dir / "synthesizer.pt")
            self._vocoder.load_model(w_dir / "vocoder.pt")

        self.speaker_encoder = self._encoder._model
        self.speaker_encoder.eval()
        for p in self.speaker_encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_speaker_embedding(self, wav_or_path: Union[str, Path, np.ndarray], src_sr: Optional[int] = None) -> np.ndarray:
        y = _load_audio_1d(wav_or_path, target_sr=self.sr, src_sr=src_sr)
        # Gentle energy-based silence trimming fallback when webrtcvad is unavailable
        y_trim, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trim) >= self.sr:
            y = y_trim
        wav_proc = self._encoder.preprocess_wav(y, source_sr=self.sr)
        return self._encoder.embed_utterance(wav_proc)

    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        ref_wav_or_path: Union[str, Path, np.ndarray],
        out_path: Optional[Union[str, Path]] = None,
        ref_sr: Optional[int] = None,
        seed: Optional[int] = 42,
    ) -> Tuple[np.ndarray, int]:
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        embed = self.extract_speaker_embedding(ref_wav_or_path, src_sr=ref_sr)
        specs = self._synthesizer.synthesize_spectrograms([text], [embed])
        wav = self._vocoder.infer_waveform(specs[0], progress_callback=lambda *a, **kw: None)
        wav = np.asarray(wav, dtype=np.float32)
        if np.max(np.abs(wav)) > 1e-6:
            wav = wav / max(1.0, float(np.max(np.abs(wav))))
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), wav, self.sr)
        return wav, self.sr


# =============================================================================
# 4. OpenVoice V2 Wrapper (Modern 2024 Zero-Shot Cloning for Phase 4 Bonus)
# =============================================================================
class OpenVoiceV2Wrapper:
    sr = 22050

    def __init__(self, device: str = "cuda"):
        from huggingface_hub import hf_hub_download
        from openvoice.api import ToneColorConverter
        from openvoice.mel_processing import spectrogram_torch

        self.device = str(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        cfg_path = hf_hub_download("myshell-ai/OpenVoiceV2", "converter/config.json", local_files_only=True)
        ckpt_path = hf_hub_download("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth", local_files_only=True)

        self.converter = ToneColorConverter(cfg_path, device=self.device)
        self.converter.load_ckpt(ckpt_path)
        self.converter.model.eval()
        for p in self.converter.model.parameters():
            p.requires_grad_(False)
        self._spectrogram_torch = spectrogram_torch
        self.hps = self.converter.hps

    def extract_se_differentiable(self, wav_22k_1d_or_2d: torch.Tensor) -> torch.Tensor:
        """
        Differentiable OpenVoice V2 tone-color embedding extraction directly from 22050 Hz waveform tensor!
        Input: (B, T) or (T,) float tensor on self.device.
        Output: (B, 256, 1) tone color embedding.
        """
        if wav_22k_1d_or_2d.ndim == 1:
            wav = wav_22k_1d_or_2d.unsqueeze(0)
        else:
            wav = wav_22k_1d_or_2d
        spec = self._spectrogram_torch(
            wav,
            self.hps.data.filter_length,
            self.hps.data.sampling_rate,
            self.hps.data.hop_length,
            self.hps.data.win_length,
            center=False,
        )
        return self.converter.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)

    @torch.no_grad()
    def extract_se(self, wav_or_path: Union[str, Path, np.ndarray], src_sr: Optional[int] = None) -> torch.Tensor:
        y = _load_audio_1d(wav_or_path, target_sr=self.sr, src_sr=src_sr)
        y_trim, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trim) >= self.sr:
            y = y_trim
        t = torch.from_numpy(y).to(self.device)
        return self.extract_se_differentiable(t)

    @torch.no_grad()
    def convert(
        self,
        src_wav_path: Union[str, Path],
        ref_wav_or_path: Union[str, Path, np.ndarray],
        out_path: Union[str, Path],
        ref_sr: Optional[int] = None,
        tau: float = 0.3,
    ) -> Tuple[np.ndarray, int]:
        src_se = self.extract_se(src_wav_path)
        trg_se = self.extract_se(ref_wav_or_path, src_sr=ref_sr)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        self.converter.convert(
            audio_src_path=str(src_wav_path),
            src_se=src_se,
            tgt_se=trg_se,
            output_path=str(out_path),
            tau=tau,
        )
        wav, sr = sf.read(str(out_path))
        return wav.astype(np.float32), int(sr)


# =============================================================================
# 5. SpeechBrain ECAPA-TDNN Evaluator (Paper Section 5.2, threshold k = 0.25)
# =============================================================================
class ECAPAEvaluator:
    sr = 16000
    default_threshold = 0.25

    def __init__(self, asv_dir: Union[str, Path] = DEFAULT_ECAPA_DIR, device: str = "cuda"):
        from speechbrain.inference.speaker import SpeakerRecognition

        dev = "cuda:0" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
        self.device = torch.device(dev)
        self.model = SpeakerRecognition.from_hparams(
            source=str(asv_dir),
            savedir=str(asv_dir),
            run_opts={"device": dev},
        )
        self.model.eval()

    @torch.no_grad()
    def embed(self, wav_or_path: Union[str, Path, np.ndarray], src_sr: Optional[int] = None) -> torch.Tensor:
        y = _load_audio_1d(wav_or_path, target_sr=self.sr, src_sr=src_sr)
        t = torch.from_numpy(y).unsqueeze(0).to(self.device)
        emb = self.model.encode_batch(t).squeeze()  # (192,)
        return F.normalize(emb, dim=-1)

    @torch.no_grad()
    def similarity(
        self,
        wav_a: Union[str, Path, np.ndarray, torch.Tensor],
        wav_b: Union[str, Path, np.ndarray, torch.Tensor],
        sr_a: Optional[int] = None,
        sr_b: Optional[int] = None,
    ) -> float:
        ea = wav_a if isinstance(wav_a, torch.Tensor) else self.embed(wav_a, src_sr=sr_a)
        eb = wav_b if isinstance(wav_b, torch.Tensor) else self.embed(wav_b, src_sr=sr_b)
        return float(F.cosine_similarity(ea.view(1, -1), eb.view(1, -1)).item())
