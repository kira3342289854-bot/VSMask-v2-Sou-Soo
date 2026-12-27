"""8.39M-parameter causal sliding-window predictive network (VSMask Section 4.2 & Table 4)."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int]):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.PReLU(num_parameters=out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, is_last: bool = False):
        super().__init__()
        deconv = nn.ConvTranspose2d(
            in_ch, out_ch, kernel_size=3, stride=(2, 2), padding=1, output_padding=1
        )
        if is_last:
            self.block = nn.Sequential(deconv, nn.Tanh())
        else:
            self.block = nn.Sequential(deconv, nn.LeakyReLU(0.2, inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class VSMaskPredictiveNet(nn.Module):
    """
    Exact Table 4 predictive network for AdaIN-VC (default: 1x512x100 -> 1x512x32),
    also supporting other target models (e.g. AutoVC 80-mel / SV2TTS 40-mel) via
    optional target_shape interpolation when n_mels != 512.
    """

    def __init__(self, n_mels: int = 512, in_frames: int = 100, out_frames: int = 32):
        super().__init__()
        self.n_mels = n_mels
        self.in_frames = in_frames
        self.out_frames = out_frames

        if n_mels == 512 and in_frames == 100 and out_frames == 32:
            # Strict Paper Appendix A Table 4 configuration
            down_specs: List[Tuple[int, int, Tuple[int, int]]] = [
                (1, 32, (1, 2)),     # 1x512x100  -> 32x512x50
                (32, 128, (1, 2)),   # 32x512x50  -> 128x512x25
                (128, 256, (2, 2)),  # 128x512x25 -> 256x256x13
                (256, 256, (2, 2)),  # 256x256x13 -> 256x128x7
                (256, 512, (2, 2)),  # 256x128x7  -> 512x64x4
                (512, 512, (2, 2)),  # 512x64x4   -> 512x32x2
                (512, 512, (2, 2)),  # 512x32x2   -> 512x16x1
            ]
            up_specs: List[Tuple[int, int]] = [
                (512, 256),  # 512x16x1  -> 256x32x2
                (256, 128),  # 256x32x2  -> 128x64x4
                (128, 64),   # 128x64x4  -> 64x128x8
                (64, 32),    # 64x128x8  -> 32x256x16
                (32, 1),     # 32x256x16 -> 1x512x32
            ]
            self.exact_table4 = True
        else:
            # Adapted strides for smaller Mel dimensions (e.g., 80-mel AutoVC / 40-mel SV2TTS)
            down_specs = [
                (1, 32, (1, 2)),
                (32, 128, (1, 2)),
                (128, 256, (2, 2)),
                (256, 256, (2, 2)),
                (256, 512, (2, 2)),
                (512, 512, (1, 2)),
                (512, 512, (1, 2)),
            ]
            up_specs = [
                (512, 256),
                (256, 128),
                (128, 64),
                (64, 32),
                (32, 1),
            ]
            self.exact_table4 = False

        self.downs = nn.ModuleList([DownBlock(ci, co, st) for ci, co, st in down_specs])
        self.ups = nn.ModuleList(
            [UpBlock(ci, co, is_last=(i == len(up_specs) - 1)) for i, (ci, co) in enumerate(up_specs)]
        )

    def forward(self, x: torch.Tensor, return_trace: bool = False):
        """
        x: (B, 1, F, T_in) or (B, F, T_in)
        Returns: (B, 1, F, T_out) in (-1, 1) (matching input ndim if 3D).
        """
        squeeze_ch = False
        if x.ndim == 3:
            x = x.unsqueeze(1)
            squeeze_ch = True

        h = x
        trace = [tuple(h.shape)] if return_trace else None
        for d in self.downs:
            h = d(h)
            if return_trace:
                trace.append(tuple(h.shape))
        for u in self.ups:
            h = u(h)
            if return_trace:
                trace.append(tuple(h.shape))

        if not self.exact_table4 and (h.shape[-2] != self.n_mels or h.shape[-1] != self.out_frames):
            h = F.interpolate(h, size=(self.n_mels, self.out_frames), mode="bilinear", align_corners=False)

        out = h.squeeze(1) if squeeze_ch else h
        if return_trace:
            return out, trace
        return out
