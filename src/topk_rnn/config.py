"""Experiment configuration, loaded from configs/default.toml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topk_rnn.checkpoint_schedule import CheckpointConfig
from topk_rnn.runtime.config import ConfigError, load
from topk_rnn.runtime.optim import VALID_SCHEDULES

DEFAULT_CONFIG = Path("configs/default.toml")


@dataclass(frozen=True)
class ModelConfig:
    tile_dim: int
    num_tiles: int
    d_state: int
    d_ff: int
    update_blocks: int
    decoder_blocks: int
    eraser_init: float
    rms_eps: float
    topk_ks: tuple[int, ...]
    restorer_blocks: tuple[int, ...]

    def __post_init__(self) -> None:
        positive = (self.tile_dim, self.d_state, self.d_ff)
        if min(positive) <= 0 or self.num_tiles < 2 or min(self.update_blocks, self.decoder_blocks) < 0:
            raise ConfigError("invalid model dimensions")
        if not 0.0 < self.eraser_init < 1.0:
            raise ConfigError("eraser_init must lie in (0, 1)")
        if self.rms_eps <= 0:
            raise ConfigError("rms_eps must be positive")
        ks = self.topk_ks
        if any(not 1 <= k < self.d_state for k in ks) or any(a >= b for a, b in zip(ks, ks[1:], strict=False)):
            raise ConfigError(f"topk_ks must be strictly increasing and in [1, {self.d_state - 1}], got {ks}")
        if len(self.restorer_blocks) != len(ks) or any(n < 0 for n in self.restorer_blocks):
            raise ConfigError("restorer_blocks must hold one non-negative count per entry of topk_ks")


@dataclass(frozen=True)
class RunConfig:
    name: str
    steps: int
    log_every: int
    checkpoint_every: int
    output_dir: str


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    device: str
    batch_size: int
    learning_rate: float
    weight_decay: float
    beta1: float
    beta2: float
    warmup_steps: int
    min_lr_ratio: float
    schedule: str
    grad_clip: float
    prefix_mode: str
    monitor_ks: tuple[int, ...]
    loss_tail: int = 0  # 0: every prefix; otherwise only the last `loss_tail` predictions


@dataclass(frozen=True)
class DataConfig:
    source: str
    path: str
    repo_id: str
    revision: str
    source_repo_id: str
    source_revision: str
    images_per_shard: int
    decode_batch_size: int
    workers: int

    def __post_init__(self) -> None:
        if min(self.images_per_shard, self.decode_batch_size) <= 0 or self.workers < 0:
            raise ConfigError("invalid data preparation sizes or worker count")


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    train: TrainConfig
    run: RunConfig
    data: DataConfig
    checkpoint: CheckpointConfig

    def __post_init__(self) -> None:
        t, r = self.train, self.run
        if min(t.batch_size, r.steps, r.log_every, r.checkpoint_every, t.grad_clip) <= 0 or t.warmup_steps < 0:
            raise ConfigError("invalid training sizes, intervals or gradient clip")
        if t.schedule not in VALID_SCHEDULES:
            raise ConfigError(f"unknown schedule {t.schedule!r}")
        if t.prefix_mode not in ("sampled", "all"):
            raise ConfigError(f"unknown prefix_mode {t.prefix_mode!r}; expected 'sampled' or 'all'")
        if not 0 <= t.loss_tail < self.model.num_tiles:
            raise ConfigError(f"loss_tail must lie in [0, {self.model.num_tiles - 1}], got {t.loss_tail}")
        if any(not 1 <= k <= self.model.d_state for k in t.monitor_ks):
            raise ConfigError("monitor_ks must lie in [1, d_state]")
        if self.data.source not in ("synthetic", "imagenet"):
            raise ConfigError(f"unknown data source {self.data.source!r}")


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: dict[str, Any] | None = None) -> Config:
    return load(Config, path, overrides)
