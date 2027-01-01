# Ported from lpap_v3 src/lpap/model.py (per-tier restorers in build_modules)
"""Per-branch restorers between top-k truncation and the shared decoder."""

from __future__ import annotations

import torch
from torch import nn

from topk_rnn.resmlp import ResMLP


class Restorers(nn.Module):
    """One Pre-Norm ResMLP per top-k branch, each starting as the exact identity."""

    def __init__(self, d_state: int, d_ff: int, ks: tuple[int, ...], blocks: tuple[int, ...]) -> None:
        super().__init__()
        self.branches = nn.ModuleDict(
            {f"k{k}": ResMLP(d_state, count, d_ff, projected=False) for k, count in zip(ks, blocks, strict=True)}
        )

    def forward(self, k: int, truncated: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.branches[f"k{k}"](truncated)
        return out
