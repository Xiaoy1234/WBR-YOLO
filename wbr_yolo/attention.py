"""Attention module used by the archived V08 EMA-CA comparison."""

from __future__ import annotations

import torch
import torch.nn as nn


class EMA(nn.Module):
    """Efficient Multi-scale Attention used in the source V08 implementation."""

    def __init__(self, c1: int, c2: int, factor: int = 8) -> None:
        super().__init__()
        del c1
        self.groups = factor
        if c2 % factor != 0:
            self.groups = max(group for group in (8, 4, 2, 1) if c2 % group == 0)
        group_channels = c2 // self.groups
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(group_channels, group_channels)
        self.conv1x1 = nn.Conv2d(group_channels, group_channels, 1, 1, 0)
        self.conv3x3 = nn.Conv2d(group_channels, group_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        grouped = x.reshape(batch * self.groups, -1, height, width)
        pooled_h = self.pool_h(grouped)
        pooled_w = self.pool_w(grouped).permute(0, 1, 3, 2)
        pooled = self.conv1x1(torch.cat([pooled_h, pooled_w], dim=2))
        pooled_h, pooled_w = torch.split(pooled, [height, width], dim=2)
        branch1 = self.gn(
            grouped * pooled_h.sigmoid() * pooled_w.permute(0, 1, 3, 2).sigmoid()
        )
        branch2 = self.conv3x3(grouped)
        weight11 = self.softmax(
            self.agp(branch1)
            .reshape(batch * self.groups, -1, 1)
            .permute(0, 2, 1)
        )
        weight12 = branch2.reshape(
            batch * self.groups, channels // self.groups, -1
        )
        weight21 = self.softmax(
            self.agp(branch2)
            .reshape(batch * self.groups, -1, 1)
            .permute(0, 2, 1)
        )
        weight22 = branch1.reshape(
            batch * self.groups, channels // self.groups, -1
        )
        weights = (
            torch.matmul(weight11, weight12) + torch.matmul(weight21, weight22)
        ).reshape(batch * self.groups, 1, height, width)
        return (grouped * weights.sigmoid()).reshape(batch, channels, height, width)
