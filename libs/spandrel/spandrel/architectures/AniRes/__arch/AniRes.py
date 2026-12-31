"""Folded AniRes inference network."""

from __future__ import annotations

import torch
from torch import nn

from spandrel.util import store_hyperparameters


class Block(nn.Module):
    def __init__(self, width: int, gate: str = "tanh") -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )
        self.gate_kind = gate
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


class Head(nn.Module):
    def __init__(self, width: int, scale: int, in_nc: int = 3, out_nc: int = 3) -> None:
        super().__init__()
        self.residual = nn.Conv2d(width, out_nc * scale**2, 3, padding=1)
        self.near = nn.Conv2d(in_nc, out_nc * scale**2, 3, padding=1, groups=in_nc)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, features: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.residual(features) + self.near(rgb))


@store_hyperparameters()
class AniRes(nn.Module):
    hyperparameters = {}  # noqa: RUF012

    def __init__(
        self,
        *,
        width: int = 32,
        blocks: int = 5,
        gate: str = "tanh",
        scale: int = 2,
        in_nc: int = 3,
    ) -> None:
        super().__init__()
        if gate not in {"tanh", "linear", "none"}:
            raise ValueError(f"Unknown gate: {gate}")
        if scale not in {2, 3, 4}:
            raise ValueError("Expected scale from 2, 3, or 4")
        self.scale = scale
        self.stem = nn.Sequential(nn.Conv2d(in_nc, width, 3, padding=1), nn.ReLU())
        self.body = nn.Sequential(*(Block(width, gate) for _ in range(blocks)))
        self.heads = nn.ModuleDict(
            {str(scale): Head(width, scale, in_nc=in_nc, out_nc=in_nc)}
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.heads[str(self.scale)](self.body(self.stem(rgb)), rgb)
