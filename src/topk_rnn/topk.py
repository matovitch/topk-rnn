# Ported from lpap_v3 src/lpap/bottleneck.py
"""Exact hard top-k by magnitude."""

from __future__ import annotations

import torch
from jaxtyping import Float, Int


def topk_cutoff(
    energy: Float[torch.Tensor, "batch n"],
    k: int,
) -> tuple[Float[torch.Tensor, "batch n"], Int[torch.Tensor, "batch k"]]:
    """Exact fp32 hard Top-K by ``|energy|``: keep the largest ``k`` entries, zero the rest.

    Gradients flow directly through the selected ``k`` coordinates and are identically zero elsewhere.
    """
    with torch.amp.autocast(device_type=energy.device.type, enabled=False):
        e = energy.float()
        n = e.shape[-1]
        if not 1 <= k <= n:
            raise ValueError(f"topk k must lie in [1, {n}], got {k}")
        if k == n:
            indices = torch.arange(n, device=e.device).expand_as(e)
            return e, indices
        indices = torch.topk(e.abs(), k, dim=-1, largest=True, sorted=False).indices
        kept = e.gather(-1, indices)
        out = e.new_zeros(e.shape).scatter(-1, indices, kept)
        return out, indices
