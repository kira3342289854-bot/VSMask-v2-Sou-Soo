"""
Standalone Pure-PyTorch WavLM-Base+ Universal Self-Supervised Speech Foundation Guide.

Loads the locally cached HuggingFace `microsoft/wavlm-base-plus-sv` checkpoint directly
into native `torchaudio.models.wavlm_base()` + TDNN x-vector head with ZERO `transformers`
dependency and ZERO voice-cloning examiner leakage.

In a single differentiable 16 kHz forward pass, returns BOTH:
  1. `timbre_emb` (B, 512): L2-normalized universal SSL speaker/timbre representation
     (weighted combination of all 13 WavLM layers -> TDNN -> stats pooling -> 512-d).
  2. `content_feat` (B, T', 768): Late Transformer layer (Layer 11) phonetic/lexical
     representation (Chen et al., IEEE JSTSP 2022) used as a content-preservation guard
     so STOI and Whisper WER stay high while timbre shifts!
"""

from __future__ import annotations

import glob
import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class _TDNNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.kernel = nn.Linear(in_ch * kernel_size, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> unfold along T with dilation
        if self.kernel_size == 1:
            return F.relu(self.kernel(x))
        # (B, C, T) -> unfold via F.unfold on (B, C, 1, T)
        B, T, C = x.shape
        x_t = x.transpose(1, 2).unsqueeze(2)  # (B, C, 1, T)
        unf = F.unfold(x_t, kernel_size=(1, self.kernel_size), dilation=(1, self.dilation))  # (B, C*K, T_out)
        # Note: HF TDNNLayer uses (t0_c0..t0_cN, t1_c0..t1_cN) order whereas F.unfold uses (c0_t0..c0_tK, c1_t0..c1_tK)
        # Reorder (B, C, K, T_out) -> (B, K, C, T_out) -> (B, T_out, K*C)
        T_out = unf.shape[-1]
        unf = unf.view(B, C, self.kernel_size, T_out).permute(0, 3, 2, 1).reshape(B, T_out, self.kernel_size * C)
        return F.relu(self.kernel(unf))


class WavLMFoundationGuide(nn.Module):
    """
    Frozen Universal Self-Supervised Speech Foundation Model (WavLM-Base+ 16 kHz)
    providing disentangled Timbre (for disruption) and Late-Layer Content (for WER/STOI guard).
    """

    def __init__(self, device: torch.device | str = "cuda", ckpt_path: str | None = None):
        super().__init__()
        self.device = torch.device(device)
        if ckpt_path is None:
            hits = glob.glob(
                os.path.expanduser(
                    "~/.cache/huggingface/hub/models--microsoft--wavlm-base-plus-sv/snapshots/*/pytorch_model.bin"
                )
            )
            if not hits:
                raise FileNotFoundError("Cached microsoft/wavlm-base-plus-sv pytorch_model.bin not found!")
            ckpt_path = hits[0]

        hf_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        # 1. Native torchaudio WavLM-Base backbone (exact 1-to-1 match with HF WavLM-Base+)
        self.backbone = torchaudio.models.wavlm_base()
        ta_sd = {}
        for k, v in hf_sd.items():
            if not k.startswith("wavlm."):
                continue
            rk = k[len("wavlm.") :]
            if rk.startswith("feature_extractor."):
                ta_sd[rk] = v
            elif rk.startswith("feature_projection."):
                ta_sd["encoder." + rk] = v
            elif rk == "encoder.pos_conv_embed.conv.bias":
                ta_sd["encoder.transformer.pos_conv_embed.conv.bias"] = v
            elif rk == "encoder.pos_conv_embed.conv.weight_g":
                ta_sd["encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original0"] = v
            elif rk == "encoder.pos_conv_embed.conv.weight_v":
                ta_sd["encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original1"] = v
            elif rk.startswith("encoder.layer_norm."):
                ta_sd["encoder.transformer.layer_norm." + rk[len("encoder.layer_norm.") :]] = v
            elif rk.startswith("encoder.layers."):
                if any(p in rk for p in (".q_proj.", ".k_proj.", ".v_proj.")):
                    continue
                sub = rk[len("encoder.") :]
                if ".attention.out_proj." in sub:
                    ta_sd["encoder.transformer." + sub.replace(".attention.out_proj.", ".attention.attention.out_proj.")] = v
                else:
                    ta_sd["encoder.transformer." + sub] = v

        for i in range(12):
            pre = f"wavlm.encoder.layers.{i}.attention"
            dst = f"encoder.transformer.layers.{i}.attention.attention"
            ta_sd[f"{dst}.in_proj_weight"] = torch.cat(
                [hf_sd[f"{pre}.q_proj.weight"], hf_sd[f"{pre}.k_proj.weight"], hf_sd[f"{pre}.v_proj.weight"]], dim=0
            )
            ta_sd[f"{dst}.in_proj_bias"] = torch.cat(
                [hf_sd[f"{pre}.q_proj.bias"], hf_sd[f"{pre}.k_proj.bias"], hf_sd[f"{pre}.v_proj.bias"]], dim=0
            )

        missing, unexpected = self.backbone.load_state_dict(ta_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"WavLM weight mapping mismatch! missing={missing[:5]}, unexpected={unexpected[:5]}")

        # 2. Layer-weighted projection + 5-layer TDNN x-vector speaker head
        self.register_buffer("layer_weights", hf_sd["layer_weights"].clone())
        self.projector = nn.Linear(768, 512)
        self.projector.weight.data.copy_(hf_sd["projector.weight"])
        self.projector.bias.data.copy_(hf_sd["projector.bias"])

        tdnn_specs = [(512, 512, 5, 1), (512, 512, 3, 2), (512, 512, 3, 3), (512, 512, 1, 1), (512, 1500, 1, 1)]
        self.tdnn = nn.ModuleList([_TDNNBlock(*sp) for sp in tdnn_specs])
        for idx, blk in enumerate(self.tdnn):
            blk.kernel.weight.data.copy_(hf_sd[f"tdnn.{idx}.kernel.weight"])
            blk.kernel.bias.data.copy_(hf_sd[f"tdnn.{idx}.kernel.bias"])

        self.feature_extractor_head = nn.Linear(3000, 512)
        self.feature_extractor_head.weight.data.copy_(hf_sd["feature_extractor.weight"])
        self.feature_extractor_head.bias.data.copy_(hf_sd["feature_extractor.bias"])

        self.resampler_24_to_16 = torchaudio.transforms.Resample(24000, 16000)

        self.to(self.device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward_24k(self, wav_24k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        wav_24k: (B, N) at 24 kHz (fully differentiable!).
        Returns:
          timbre_emb   : (B, 512) L2-normalized universal SSL speaker/timbre embedding
          content_feat : (B, T', 768) Layer-11 phonetic/semantic sequence representation
        """
        w16 = self.resampler_24_to_16(wav_24k)
        # Standard WavLM zero-mean unit-variance waveform normalization
        w16 = (w16 - w16.mean(dim=-1, keepdim=True)) / torch.sqrt(w16.var(dim=-1, keepdim=True, unbiased=False) + 1e-7)

        # Extract feature projection output (hidden_state 0) + all 12 transformer layer outputs (hidden_states 1..12)
        x_cnn, _ = self.backbone.feature_extractor(w16, None)
        h0 = self.backbone.encoder.feature_projection(x_cnn)  # (B, T', 768)
        # Run transformer layers manually to collect all 12 layer outputs cleanly
        tr = self.backbone.encoder.transformer
        h = h0 + tr.pos_conv_embed(h0)
        h = tr.layer_norm(h)
        h = tr.dropout(h)

        all_hidden = [h0]  # HF hidden_states[0] is feature_projection output before pos_conv!
        pos_bias = None
        for layer in tr.layers:
            h, pos_bias = layer(h, attention_mask=None, position_bias=pos_bias)
            all_hidden.append(h)

        # Weighted sum over all 13 states (exact match with HF WavLMForXVector)
        norm_w = F.softmax(self.layer_weights, dim=-1).view(-1, 1, 1, 1)
        stacked = torch.stack(all_hidden, dim=0)  # (13, B, T', 768)
        weighted = (stacked * norm_w).sum(dim=0)  # (B, T', 768)

        z = self.projector(weighted)  # (B, T', 512)
        for blk in self.tdnn:
            z = blk(z)
        mean_f = z.mean(dim=1)
        std_f = torch.sqrt(z.var(dim=1, unbiased=True).clamp(min=1e-7))
        stats = torch.cat([mean_f, std_f], dim=-1)  # (B, 3000)
        emb = F.normalize(self.feature_extractor_head(stats), dim=-1)  # (B, 512)

        content_feat = F.normalize(all_hidden[11], dim=-1)  # Layer 11 semantic content representation
        return emb, content_feat
