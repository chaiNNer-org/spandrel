"""Folded AniRes v2 (p=2 WSR-Exp) inference network."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from spandrel.util import store_hyperparameters


class ExpandBlock(nn.Module):
    def __init__(self, width: int, expand: int, gate: str = "tanh") -> None:
        super().__init__()
        self.gate_kind = gate
        self.body = nn.Sequential(
            nn.Conv2d(width, expand, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(expand, width, 3, padding=1),
        )
        self.gate = nn.Conv2d(width, width, 1) if gate != "none" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.body(x)
        output = x + residual
        if self.gate is None:
            return output
        projection = self.gate(residual)
        if self.gate_kind == "tanh":
            projection = 0.5 * projection.tanh()
        return output * (1 + projection)


class PhaseHead(nn.Module):
    def __init__(self, width: int, scale: int, p: int = 2, in_nc: int = 3) -> None:
        super().__init__()
        out_ch = in_nc * (p * scale) ** 2
        self.proj = nn.Conv2d(width, out_ch, 3, padding=1)
        self.shuffle = nn.PixelShuffle(p * scale)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.proj(features))


@store_hyperparameters()
class AniResV2(nn.Module):
    hyperparameters = {}  # noqa: RUF012

    def __init__(
        self,
        *,
        width: int = 64,
        expand: int = 128,
        blocks: int = 4,
        gate: str = "none",
        scale: int = 2,
        p: int = 2,
        in_nc: int = 3,
    ) -> None:
        super().__init__()
        if gate not in {"tanh", "linear", "none"}:
            raise ValueError(f"Unknown gate: {gate}")
        if scale not in {2, 3, 4}:
            raise ValueError("Expected scale from 2, 3, or 4")
        if p != 2:
            raise ValueError(f"Expected p=2, got {p}")
        self.scale = scale
        self.p = p
        self.stem = nn.Sequential(nn.Conv2d(in_nc * p * p, width, 3, padding=1), nn.ReLU())
        self.body = nn.Sequential(*(ExpandBlock(width, expand, gate) for _ in range(blocks)))
        self.heads = nn.ModuleDict({str(scale): PhaseHead(width, scale, p=p, in_nc=in_nc)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_h = (self.p - (h % self.p)) % self.p
        pad_w = (self.p - (w % self.p)) % self.p
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x
        feat = self.body(self.stem(F.pixel_unshuffle(xp, self.p)))
        base = F.interpolate(xp, scale_factor=self.scale, mode="bicubic", align_corners=False)
        out = base + self.heads[str(self.scale)](feat)
        if out.shape[-2] != h * self.scale or out.shape[-1] != w * self.scale:
            out = out[:, :, : h * self.scale, : w * self.scale]
        return out
