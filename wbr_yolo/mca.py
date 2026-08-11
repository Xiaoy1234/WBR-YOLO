"""EMA-coordinate-attention fusion used by the archived V08 run."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import EMA


class _CoordinateAttention(nn.Module):
    """Channel-preserving coordinate attention."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channels, hidden, 1, 1, 0)
        self.bn = nn.BatchNorm2d(hidden)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(hidden, channels, 1, 1, 0)
        self.conv_w = nn.Conv2d(hidden, channels, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        pooled_h = self.pool_h(x)
        pooled_w = self.pool_w(x).permute(0, 1, 3, 2)
        fused = self.act(
            self.bn(self.conv1(torch.cat([pooled_h, pooled_w], dim=2)))
        )
        fused_h, fused_w = torch.split(fused, [height, width], dim=2)
        fused_w = fused_w.permute(0, 1, 3, 2)
        return x * self.conv_h(fused_h).sigmoid() * self.conv_w(fused_w).sigmoid()


class MCA(nn.Module):
    """Multi-branch Cross Attention from the source V08 implementation."""

    def __init__(self, c1: int, c2: int, factor: int = 4) -> None:
        super().__init__()
        self.ema = EMA(c1, c2, factor=factor)
        self.ca = _CoordinateAttention(c2)
        self.gate = nn.Conv2d(c2 * 2, c2, 1, 1, 0)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.fuse = nn.Conv2d(c2, c2, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ema = self.ema(x)
        coordinate = self.ca(x)
        gate = self.gate(torch.cat([ema, coordinate], dim=1)).sigmoid()
        fused = gate * (self.alpha * ema + self.beta * coordinate)
        return self.fuse(fused)
