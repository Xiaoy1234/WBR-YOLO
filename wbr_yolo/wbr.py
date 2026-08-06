"""Wavelet band reconstruction module used by WBR-YOLO."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _haar_filters(channels: int) -> torch.Tensor:
    """Return the orthonormal 2-D Haar analysis/synthesis filters."""
    filters = torch.tensor(
        [
            [[0.5, 0.5], [0.5, 0.5]],
            [[0.5, 0.5], [-0.5, -0.5]],
            [[0.5, -0.5], [0.5, -0.5]],
            [[0.5, -0.5], [-0.5, 0.5]],
        ]
    )
    return filters.unsqueeze(1).repeat(channels, 1, 1, 1)


class _CoordinateAttention(nn.Module):
    """Channel-preserving coordinate attention branch."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.bn = nn.BatchNorm2d(hidden)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(hidden, channels, 1)
        self.conv_w = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [height, width], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        return x * self.conv_h(y_h).sigmoid() * self.conv_w(y_w).sigmoid()


class _AxialCrossAttention(nn.Module):
    """Axial cross-attention used by the contextual branch."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.q = nn.Conv2d(channels, hidden, 1, bias=False)
        self.k = nn.Conv2d(channels, hidden, 1, bias=False)
        self.v = nn.Conv2d(channels, hidden, 1, bias=False)
        self.proj = nn.Conv2d(hidden, channels, 1)
        self.scale = hidden**-0.5

    def forward(self, query_source: torch.Tensor, kv_source: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q(query_source), self.k(kv_source), self.v(kv_source)
        q_h, k_h, v_h = q.mean(3), k.mean(3), v.mean(3)
        attn_h = torch.softmax(torch.einsum("bdi,bdj->bij", q_h, k_h) * self.scale, -1)
        context_h = torch.einsum("bij,bdj->bdi", attn_h, v_h).unsqueeze(-1)
        q_w, k_w, v_w = q.mean(2), k.mean(2), v.mean(2)
        attn_w = torch.softmax(torch.einsum("bdi,bdj->bij", q_w, k_w) * self.scale, -1)
        context_w = torch.einsum("bij,bdj->bdi", attn_w, v_w).unsqueeze(-2)
        return self.proj(context_h + context_w)


class _AxialGate(_AxialCrossAttention):
    """Parameter-matched sigmoid-gate ablation."""

    def forward(self, query_source: torch.Tensor, kv_source: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q(query_source), self.k(kv_source), self.v(kv_source)
        return self.proj(torch.sigmoid(q + k) * v)


class WBR(nn.Module):
    """Wavelet band reconstruction with a lightweight contextual residual branch.

    Ultralytics YAML form: ``[-1, 1, WBR, [channels, reduction, mode]]``.
    Supported modes are ``full``, ``no_freq``, ``gate``, ``hi_only``,
    ``lo_only``, and ``no_band``.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        reduction: int = 8,
        mode: str = "full",
    ) -> None:
        super().__init__()
        del c1
        self.channels = c2
        self.mode = mode
        self.register_buffer("haar", _haar_filters(c2))
        self.spatial = _CoordinateAttention(c2)
        self.fuse = nn.Conv2d(c2, c2, 1)
        learn_scalars = mode != "no_band"
        self.g_lo = nn.Parameter(torch.tensor(1.0)) if learn_scalars else None
        self.g_hi = nn.Parameter(torch.tensor(1.0)) if learn_scalars else None
        self.attn = (
            _AxialGate(c2, reduction)
            if mode == "gate"
            else _AxialCrossAttention(c2, reduction)
        )

    def _dwt(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        bands = F.conv2d(x, self.haar, stride=2, groups=self.channels)
        bands = bands.view(x.shape[0], self.channels, 4, bands.shape[-2], bands.shape[-1])
        return bands[:, :, 0], bands[:, :, 1], bands[:, :, 2], bands[:, :, 3]

    def _iwt(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
    ) -> torch.Tensor:
        bands = torch.stack([ll, lh, hl, hh], dim=2)
        bands = bands.reshape(
            bands.shape[0], self.channels * 4, bands.shape[-2], bands.shape[-1]
        )
        return F.conv_transpose2d(bands, self.haar, stride=2, groups=self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma_lo = self.g_lo if self.g_lo is not None else 1.0
        gamma_hi = self.g_hi if self.g_hi is not None else 1.0
        spatial = F.avg_pool2d(self.spatial(x), 2)

        if self.mode == "no_freq":
            context = self.attn(spatial, F.avg_pool2d(x, 2))
            reconstructed = x + F.interpolate(context, size=x.shape[-2:], mode="nearest")
            return x + self.fuse(reconstructed)

        ll, lh, hl, hh = self._dwt(x)
        high = lh + hl + hh
        if self.mode == "hi_only":
            key_value = gamma_hi * high
        elif self.mode == "lo_only":
            key_value = gamma_lo * ll
        else:
            key_value = gamma_lo * ll + gamma_hi * high

        context = self.attn(spatial, key_value)
        reconstructed = self._iwt(
            gamma_lo * ll,
            gamma_hi * lh,
            gamma_hi * hl,
            gamma_hi * hh,
        )
        context = F.interpolate(context, size=reconstructed.shape[-2:], mode="nearest")
        reconstructed = reconstructed + context
        if reconstructed.shape[-2:] != x.shape[-2:]:
            reconstructed = F.interpolate(reconstructed, size=x.shape[-2:], mode="nearest")
        return x + self.fuse(reconstructed)
