# Ported from lpap_v3 src/lpap/runtime/optim.py
"""AdamW optimizer and learning-rate schedules."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import nn

VALID_SCHEDULES: tuple[str, ...] = ("cosine", "constant", "linear")


def split_decay_params(modules: Iterable[nn.Module]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Weight decay applies only to multi-dimensional weight matrices and embeddings."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for module in modules:
        for name, param in module.named_parameters():
            pid = id(param)
            if pid in seen or not param.requires_grad:
                continue
            seen.add(pid)
            leaf = name.rsplit(".", 1)[-1]
            if param.ndim < 2 or leaf == "bias":
                no_decay.append(param)
            else:
                decay.append(param)
    return decay, no_decay


def make_grouped_optimizer(
    modules: Sequence[nn.Module],
    *,
    lr: float,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """Build AdamW with separate decay and no-decay parameter groups."""
    decay, no_decay = split_decay_params(modules)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "decay": True})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "decay": False})
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def learning_rate(config: Any, step: int, total_steps: int) -> float:
    """Linear warmup over ``warmup_steps``, then ``cosine``, ``constant``, or ``linear`` schedule.

    - ``cosine`` (fallback when ``config.schedule`` is omitted): cosine decay from ``learning_rate`` to ``learning_rate * min_lr_ratio``.
    - ``constant``: WSD stable phase — holds ``learning_rate`` constant after warmup across resumes.
    - ``linear``: WSD cooldown phase — linear decay from ``learning_rate`` to ``learning_rate * min_lr_ratio``.
    """
    schedule = getattr(config, "schedule", None) or "cosine"
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"unknown LR schedule {schedule!r}; expected one of {VALID_SCHEDULES}")
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if schedule == "constant":
        return config.learning_rate
    span = max(total_steps - config.warmup_steps, 1)
    progress = min(max((step - config.warmup_steps) / span, 0.0), 1.0)
    if schedule == "linear":
        ratio = 1.0 - (1.0 - config.min_lr_ratio) * progress
    else:
        ratio = config.min_lr_ratio + (1.0 - config.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.learning_rate * ratio
