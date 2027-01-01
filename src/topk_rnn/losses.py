# MSE and PSNR adapted from lpap_v3 src/lpap/losses.py
"""Next-tile losses over prefixes, and dead-latent monitoring."""

from __future__ import annotations

import math

import torch

from topk_rnn.topk import topk_cutoff


def sample_prefix_lengths(batch: int, num_tiles: int, generator: torch.Generator) -> torch.Tensor:
    """One uniform prefix length in [1, num_tiles − 1] per example.

    TODO: replace with a curriculum that shifts toward longer prefixes if uniform sampling struggles.
    """
    return torch.randint(1, num_tiles, (batch,), generator=generator)


def next_tile_targets(tiles: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
    """Prefix of length t predicts tile t+1 (0-based index t)."""
    if lengths is None:
        return tiles[:, 1:]
    return tiles[torch.arange(tiles.shape[0], device=tiles.device), lengths]


def next_tile_loss(
    predictions: dict[str, torch.Tensor], target: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sum of per-branch mean squared errors. No reconstruction term."""
    per_branch = {name: (pred.float() - target.float()).square().mean() for name, pred in predictions.items()}
    total = torch.stack(list(per_branch.values())).sum()
    return total, per_branch


def psnr(mse: float, data_range: float = 1.0) -> float:
    """PSNR in dB for images scaled to [0, data_range]."""
    return math.inf if mse == 0 else 10.0 * math.log10(data_range**2 / mse)


@torch.no_grad()
def dead_latent_share(states: torch.Tensor, ks: tuple[int, ...]) -> dict[str, float]:
    """Share of coordinates never selected by top-k across the given states."""
    flat = states.detach().float().flatten(0, -2)
    out = {}
    for k in ks:
        _, indices = topk_cutoff(flat, k)
        used = torch.zeros(flat.shape[-1], dtype=torch.bool, device=flat.device)
        used[indices.flatten()] = True
        out[f"dead/k{k}"] = 1.0 - used.float().mean().item()
    return out
