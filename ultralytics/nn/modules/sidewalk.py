# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Sidewalk inspection modules: AELA, AMFA, ASF, DHAF-AS.

Ports of the building blocks from
    Zhang H, et al. "Lightweight multi-scale network with segmentation collaboration
    for tactile-paving illegal-parking detection", Applied Soft Computing, 2026.
All modules preserve the channel count so they can drop into an existing stage.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import Bottleneck, C3k2

__all__ = ("AELA", "AMFA", "ASF", "DHAF_AS", "C3k2DHAF")


def _odd_kernel(c: int, b: int = 1, gamma: int = 2, lo: int = 3, hi: int = 15) -> int:
    """Dynamic odd kernel size: odd(floor((log2(C) + b) / gamma)), clamped to [lo, hi]."""
    k = int(abs((math.log2(max(c, 2)) + b) / gamma))
    k = max(k, lo)
    return min(k + 1 if k % 2 == 0 else k, hi)


def _valid_groups(c: int, cap: int = 32) -> int:
    """Largest group count <= cap that divides the channel count (for GroupNorm)."""
    for g in range(min(cap, c), 0, -1):
        if c % g == 0:
            return g
    return 1


class AELA(nn.Module):
    """Adaptive Enhanced Local Attention.

    Channel branch: GAP -> 1D depthwise conv (dynamic kernel) -> Sigmoid.
    Spatial branch: strip pooling along W/H -> shared 1D dilated depthwise conv -> GroupNorm -> Sigmoid.
    Fusion: out = gamma * x + x * (alpha * att_ch + beta * att_sp).
    """

    def __init__(self, c1: int, dilation: int = 2):
        """Initialize AELA with channel count c1."""
        super().__init__()
        c = c1
        k = _odd_kernel(c)
        pad = (k - 1) * dilation // 2
        self.cv_ch = nn.Conv1d(c, c, k, padding=k // 2, groups=c, bias=True)
        self.cv_sp = nn.Conv1d(c, c, k, padding=pad, dilation=dilation, groups=c, bias=True)
        self.gn = nn.GroupNorm(_valid_groups(c), c)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply channel + strip-spatial attention."""
        b, c, h, w = x.shape
        ch = F.adaptive_avg_pool2d(x, 1).view(b, c, 1)
        ch = torch.sigmoid(self.cv_ch(ch)).view(b, c, 1, 1)

        ah = torch.sigmoid(self.gn(self.cv_sp(x.mean(dim=2)))).view(b, c, 1, w)
        aw = torch.sigmoid(self.gn(self.cv_sp(x.mean(dim=3)))).view(b, c, h, 1)
        return self.gamma * x + x * (self.alpha * ch + self.beta * (ah * aw))


class AMFA(nn.Module):
    """Adaptive Multi-scale Feature Aggregation.

    x -> 5x5 depthwise -> four strip-conv branches (5/7/11/21, the first three followed by a
    shared 3x3 dilated depthwise) -> per-branch GAP -> shared 1x1 gate -> sigmoid -> softmax over
    branches -> weighted sum -> 1x1 -> multiply by x.
    """

    def __init__(self, c1: int):
        """Initialize AMFA with channel count c1."""
        super().__init__()
        c = c1
        self.dw = nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False)
        self.dw_bn = nn.BatchNorm2d(c)
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(c, c, (k, 1), 1, (k // 2, 0), groups=c, bias=False),
                nn.Conv2d(c, c, (1, k), 1, (0, k // 2), groups=c, bias=False),
            )
            for k in (5, 7, 11, 21)
        )
        self.shared_dil = nn.Conv2d(c, c, 3, 1, 2, dilation=2, groups=c, bias=False)
        self.gate = nn.Conv2d(c, c, 1, 1, 0, bias=True)
        self.out = nn.Conv2d(c, c, 1, 1, 0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate multi-scale strip responses with self-gated fusion."""
        a = F.silu(self.dw_bn(self.dw(x)))
        feats = [br(a) for br in self.branches]
        for i in range(3):
            feats[i] = self.shared_dil(feats[i])
        w = torch.stack([self.gate(F.adaptive_avg_pool2d(f, 1)).flatten(1) for f in feats], dim=1)
        w = F.softmax(torch.sigmoid(w), dim=1)
        fused = sum(w[:, i].view(-1, x.shape[1], 1, 1) * feats[i] for i in range(4))
        return self.out(fused) * x


class ASF(nn.Module):
    """Adaptive Shift Feature: four channel groups with learned shift amount/direction."""

    def __init__(self, c: int, max_shift: int = 3):
        """Initialize ASF; c must be divisible by 4."""
        super().__init__()
        if c % 4:
            raise ValueError(f"ASF requires channels divisible by 4, got {c}")
        self.max_shift = max_shift
        self.pre = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.sp_att = nn.Conv2d(c, 4, 1, bias=True)
        self.ch_att = nn.Sequential(
            nn.Conv2d(c, max(c // 4, 4), 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 4), c, 1, bias=True),
        )
        self.amp = nn.Parameter(torch.full((4,), -1.0))
        self.dir = nn.Parameter(torch.zeros(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Shift each channel group then weight it by spatial/channel attention."""
        b, c, h, w = x.shape
        y = F.gelu(self.bn(self.pre(x)))
        sp = torch.sigmoid(self.sp_att(x))
        ch = torch.sigmoid(self.ch_att(F.adaptive_avg_pool2d(x, 1)))

        g = c // 4
        outs = []
        for i in range(4):
            xi = y[:, i * g : (i + 1) * g]
            mag = torch.sigmoid(self.amp[i]) * self.max_shift
            mag = (mag - mag.detach()) + mag.detach().round()  # straight-through rounding
            d = torch.tanh(self.dir[i])
            amount = int(mag.item()) * (1 if d >= 0 else -1)
            if amount:
                xi = torch.roll(xi, shifts=amount, dims=2 if d >= 0 else 3)
            outs.append(xi * sp[:, i : i + 1] * ch[:, i * g : (i + 1) * g])
        return F.gelu(self.bn(self.pre(torch.cat(outs, dim=1)))) + x


class DHAF_AS(nn.Module):
    """Dynamic Hierarchical Adaptive Fusion with Adaptive Shift (Bottleneck replacement)."""

    def __init__(self, c1: int):
        """Initialize DHAF-AS; c1 must be divisible by 4."""
        super().__init__()
        c = c1
        if c % 4:
            raise ValueError(f"DHAF_AS requires channels divisible by 4, got {c}")
        self.cv0 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(c)
        c2, c4 = c // 2, c // 4
        self.asf1, self.asf2, self.asf3 = ASF(c2), ASF(c4), ASF(c)
        self.dw5 = nn.Sequential(
            nn.Conv2d(c2, c2, 5, 1, 2, groups=c2, bias=False), nn.BatchNorm2d(c2), nn.SiLU(inplace=True)
        )
        self.dw7 = nn.Sequential(
            nn.Conv2d(c4, c4, 7, 1, 3, groups=c4, bias=False), nn.BatchNorm2d(c4), nn.SiLU(inplace=True)
        )
        self.se1 = self._se(c2)
        self.se2 = self._se(c4)
        self.se3 = self._se(c)
        self.out = nn.Conv2d(c, c, 1, bias=False)

    @staticmethod
    def _se(c: int) -> nn.Sequential:
        r = max(c // 4, 4)
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, r, 1), nn.ReLU(inplace=True), nn.Conv2d(r, c, 1), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Hierarchical split -> ASF -> depthwise -> SE, then recombine with a residual."""
        y = F.silu(self.bn0(self.cv0(x)))
        hi, lo = y[:, : y.shape[1] // 2], y[:, y.shape[1] // 2 :]
        h = self.asf1(hi)
        h = self.dw5(h) * self.se1(h)
        mid, rest = h[:, : h.shape[1] // 2], h[:, h.shape[1] // 2 :]
        mid = self.asf2(mid)
        mid = self.dw7(mid) * self.se2(mid)
        z = self.asf3(torch.cat([mid, rest, lo], dim=1))
        return self.out(self.se3(z) * z) + x


class C3k2DHAF(C3k2):
    """C3k2 whose inner Bottleneck blocks are replaced by DHAF-AS."""

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5,
                 attn: bool = False, g: int = 1, shortcut: bool = True):
        """Build a standard C3k2 then swap compatible Bottleneck blocks for DHAF-AS."""
        super().__init__(c1, c2, n, c3k, e, attn, g, shortcut)
        self._swapped = self._swap(self.m)

    @classmethod
    def _swap(cls, module_list: nn.ModuleList) -> int:
        """Recursively replace Bottleneck blocks; returns how many were swapped."""
        n = 0
        for i, blk in enumerate(module_list):
            if isinstance(blk, Bottleneck):
                c = blk.cv2.conv.out_channels
                if c % 4 == 0 and blk.cv1.conv.in_channels == c:
                    module_list[i] = DHAF_AS(c)
                    n += 1
            elif hasattr(blk, "m") and isinstance(blk.m, nn.ModuleList):
                n += cls._swap(blk.m)
        return n
