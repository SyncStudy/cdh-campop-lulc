"""Compact U-Net for multi-channel raster semantic segmentation.

Depth 3 encoder/decoder, configurable base channel count. Keeps the output
spatial size equal to the input by using `padding=1` in all convolutions
and a symmetric upsample path.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = _DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class _Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = _DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad in case of off-by-one from odd input dims
        dy = skip.size(-2) - x.size(-2)
        dx = skip.size(-1) - x.size(-1)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """U-Net (depth 3) for pixel-wise C-class classification.

    Parameters
    ----------
    in_channels : int    number of input raster channels
    num_classes : int    number of output classes
    base        : int    channel width of the first conv block (2× per level)
    """
    def __init__(self, in_channels: int, num_classes: int, base: int = 24):
        super().__init__()
        self.inc   = _DoubleConv(in_channels, base)
        self.down1 = _Down(base,      base * 2)
        self.down2 = _Down(base * 2,  base * 4)
        self.down3 = _Down(base * 4,  base * 8)
        self.up1   = _Up(base * 8, base * 4)
        self.up2   = _Up(base * 4, base * 2)
        self.up3   = _Up(base * 2, base)
        self.outc  = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return self.outc(x)
