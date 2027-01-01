"""Signal-agnostic gated RNN with parallel top-k decoding branches."""

from __future__ import annotations

import math

import torch
from torch import nn

from topk_rnn.config import ModelConfig
from topk_rnn.resmlp import ResMLP
from topk_rnn.restorers import Restorers
from topk_rnn.topk import topk_cutoff

LOSSLESS = "lossless"


def branch_name(k: int) -> str:
    return f"k{k}"


def rms_normalize(state: torch.Tensor, eps: float) -> torch.Tensor:
    """Divide each state by one scalar: its RMS over coordinates (fp32)."""
    with torch.amp.autocast(device_type=state.device.type, enabled=False):
        x = state.float()
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class UpdateCell(nn.Module):
    """s_t = (1 − e_t) ⊙ s_{t−1} + v_t."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.tile_dim + cfg.d_state
        self.position: nn.Embedding | None = None
        if cfg.use_position:
            # Index 0 is unused: t runs from 1 to num_tiles − 1.
            self.position = nn.Embedding(cfg.num_tiles, cfg.position_dim)
            in_dim += cfg.position_dim
        self.input = nn.Linear(in_dim, cfg.d_state)
        self.blocks = ResMLP(cfg.d_state, cfg.update_blocks, cfg.d_ff)
        self.norm = nn.LayerNorm(cfg.d_state)
        self.eraser = nn.Linear(cfg.d_state, cfg.d_state)
        self.writer = nn.Linear(cfg.d_state, cfg.d_state)
        nn.init.constant_(self.eraser.bias, math.log(cfg.eraser_init / (1.0 - cfg.eraser_init)))

    def forward(self, x: torch.Tensor, state: torch.Tensor, t: int) -> torch.Tensor:
        parts = [x, state.float()]
        if self.position is not None:
            index = torch.full((x.shape[0],), t, dtype=torch.long, device=x.device)
            parts.append(self.position(index))
        h = self.norm(self.blocks(self.input(torch.cat(parts, dim=-1))))
        e = torch.sigmoid(self.eraser(h).float())
        v = self.writer(h).float()
        return (1.0 - e) * state + v


class Decoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input = nn.Linear(cfg.d_state, cfg.d_state)
        self.blocks = ResMLP(cfg.d_state, cfg.decoder_blocks, cfg.d_ff)
        self.norm = nn.LayerNorm(cfg.d_state)
        self.output = nn.Linear(cfg.d_state, cfg.tile_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.output(self.norm(self.blocks(self.input(z)))).float()


class TopKRNN(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.cell = UpdateCell(cfg)
        self.restorers = Restorers(cfg.d_state, cfg.d_ff, cfg.topk_ks, cfg.restorer_blocks)
        self.decoder = Decoder(cfg)

    def initial_state(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], self.cfg.d_state, dtype=torch.float32, device=x.device)

    def unroll(self, tiles: torch.Tensor, steps: int) -> torch.Tensor:
        """Read the first `steps` tiles of (B, T, 256); return states (B, steps, d). No state detachment."""
        if tiles.ndim != 3 or tiles.shape[-1] != self.cfg.tile_dim:
            raise ValueError(f"expected (batch, tiles, {self.cfg.tile_dim}), got {tuple(tiles.shape)}")
        if not 1 <= steps <= min(tiles.shape[1], self.cfg.num_tiles - 1):
            raise ValueError(f"invalid number of steps: {steps}")
        state = self.initial_state(tiles)
        states = []
        for t in range(1, steps + 1):
            state = self.cell(tiles[:, t - 1], state, t)
            states.append(state)
        return torch.stack(states, dim=1)

    def select(self, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Pick the state of each example at its 1-based prefix length."""
        return states[torch.arange(states.shape[0], device=states.device), lengths - 1]

    def decode_branches(self, states: torch.Tensor) -> dict[str, torch.Tensor]:
        """Restore and decode top-k truncations; decode the full state directly with the same decoder."""
        z = rms_normalize(states, self.cfg.rms_eps)
        out = {branch_name(k): self.decoder(self.restorers(k, topk_cutoff(z, k)[0])) for k in self.cfg.topk_ks}
        out[LOSSLESS] = self.decoder(z)
        return out

    def forward(
        self, tiles: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Predict next tiles.

        - `lengths=None`: predict every next tile. Returns predictions (B, T−1, 256) and states (B, T−1, d).
        - `lengths` (B,): predict only the tile after each example's prefix. Returns (B, 256) and (B, d).
        """
        max_steps = tiles.shape[1] - 1
        if lengths is None:
            states = self.unroll(tiles, max_steps)
        else:
            if lengths.shape != tiles.shape[:1] or int(lengths.min()) < 1 or int(lengths.max()) > max_steps:
                raise ValueError("lengths must hold one prefix length in [1, T−1] per example")
            states = self.select(self.unroll(tiles, int(lengths.max())), lengths)
        return self.decode_branches(states), states

    def predict_next(self, prefix: torch.Tensor) -> torch.Tensor:
        """Inference: read 1…15 tiles and predict the following tile from the full state."""
        states = self.unroll(prefix, prefix.shape[1])
        return self.decoder(rms_normalize(states[:, -1], self.cfg.rms_eps))
