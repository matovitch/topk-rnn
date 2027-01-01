# Ported from lpap_v3 src/lpap/resmlp.py
"""Direct Pre-Norm ResMLPs."""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import nn


class PreNormResMLPBlock(nn.Module):
    """``h + Linear_0(GELU(Linear(LayerNorm(h))))`` with zero-init output projection."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, hidden: Float[torch.Tensor, "batch d"]) -> Float[torch.Tensor, "batch d"]:
        return hidden.float() + self.fc2(self.act(self.fc1(self.norm(hidden)))).float()


class ResMLP(nn.Module):
    """Layout-agnostic Pre-Norm ResMLP over ``d_model``-dim vectors.

    - projected=False: same-space residual starting as exact identity.
    - projected=True: adds orthogonal input and output projections.
    """

    def __init__(self, d_model: int, block_count: int, d_ff: int, *, projected: bool = False) -> None:
        super().__init__()
        if block_count < 0:
            raise ValueError(f"block_count must be non-negative, got {block_count}")
        self.d_model = d_model
        self.projected = projected
        if projected:
            self.in_proj: nn.Linear | None = nn.Linear(d_model, d_model)
            self.out_proj: nn.Linear | None = nn.Linear(d_model, d_model)
            nn.init.orthogonal_(self.in_proj.weight)
            nn.init.zeros_(self.in_proj.bias)
            nn.init.orthogonal_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        else:
            self.in_proj = None
            self.out_proj = None
        self.blocks = nn.ModuleList(PreNormResMLPBlock(d_model, d_ff) for _ in range(block_count))

    def forward(self, x: Float[torch.Tensor, "batch d"]) -> Float[torch.Tensor, "batch d"]:
        hidden = self.in_proj(x).float() if self.in_proj is not None else x.float()
        for block in self.blocks:
            hidden = block(hidden)
        return self.out_proj(hidden).float() if self.out_proj is not None else hidden
