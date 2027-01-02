# Training step and checkpoint contents adapted from lpap_v3 src/lpap/train.py
"""Single-stage joint training loop."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import torch

from topk_rnn.config import DEFAULT_CONFIG, Config, load_config
from topk_rnn.data import Sampler
from topk_rnn.losses import (
    dead_latent_share,
    next_tile_loss,
    next_tile_targets,
    restrict_to_loss_tail,
    sample_prefix_lengths,
)
from topk_rnn.model import LOSSLESS, TopKRNN
from topk_rnn.runtime import checkpoint
from topk_rnn.runtime.config import apply_overrides, from_dict, to_dict
from topk_rnn.runtime.log import MetricLog
from topk_rnn.runtime.optim import learning_rate, make_grouped_optimizer


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train_step(
    model: TopKRNN,
    optimizer: torch.optim.Optimizer,
    tiles: torch.Tensor,
    config: Config,
    generator: torch.Generator,
) -> dict[str, float]:
    """One full-BPTT optimization step on a batch of (B, 16, 256) tiles."""
    model.train()
    lengths = None
    if config.train.prefix_mode == "sampled":
        lengths = sample_prefix_lengths(tiles.shape[0], tiles.shape[1], generator, config.train.loss_tail).to(
            tiles.device
        )
    optimizer.zero_grad(set_to_none=True)
    predictions, states = model(tiles, lengths)
    predictions, targets = restrict_to_loss_tail(predictions, next_tile_targets(tiles, lengths), config.train.loss_tail)
    loss, per_branch = next_tile_loss(predictions, targets)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss: {loss.item()}")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
    optimizer.step()
    metrics = {"loss": loss.item(), "grad_norm": float(grad_norm)}
    for name, value in per_branch.items():
        metrics[f"loss/{name}"] = value.item()
        if name != LOSSLESS:
            metrics[f"gap/{name}"] = (value - per_branch[LOSSLESS]).item()
    metrics.update(dead_latent_share(states, config.train.monitor_ks))
    return metrics


def build_optimizer(model: TopKRNN, config: Config) -> torch.optim.AdamW:
    t = config.train
    return make_grouped_optimizer([model], lr=t.learning_rate, weight_decay=t.weight_decay, betas=(t.beta1, t.beta2))


def save_checkpoint(
    path: Path, model: TopKRNN, optimizer: torch.optim.Optimizer, config: Config, step: int, generator: torch.Generator
) -> Path:
    return checkpoint.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": to_dict(config),
            "step": step,
            "rng": checkpoint.rng_state(),
            "prefix_rng": generator.get_state(),
        },
        path,
    )


def train(config: Config) -> list[dict[str, float]]:
    sampler = Sampler(config)
    torch.manual_seed(config.train.seed)
    device = resolve_device(config.train.device)
    model = TopKRNN(config.model).to(device)
    optimizer = build_optimizer(model, config)
    generator = torch.Generator(device="cpu").manual_seed(config.train.seed + 1)
    run_dir = Path(config.run.output_dir) / config.run.name
    log = MetricLog(run_dir / "log.sqlite", start_step=0, config=to_dict(config))
    history: list[dict[str, float]] = []
    try:
        for step in range(config.run.steps):
            lr = learning_rate(config.train, step, config.run.steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            metrics = train_step(model, optimizer, sampler.next().to(device), config, generator)
            metrics["lr"] = float(lr)
            done = step + 1
            if done % config.run.log_every == 0 or done == config.run.steps:
                log.write(done, "train", metrics)
                history.append(metrics)
                print(json.dumps({"step": done, **metrics}), flush=True)
            if done % config.run.checkpoint_every == 0 or done == config.run.steps:
                save_checkpoint(run_dir / "last.pt", model, optimizer, config, done, generator)
    finally:
        log.close()
    return history


def smoke_config(config: Config) -> Config:
    """Tiny run on random data; shrinks the model so it finishes quickly on CPU."""
    d = 32
    model = replace(config.model, d_state=d, d_ff=64, topk_ks=(4, 8, 16))
    train_cfg = replace(config.train, device="cpu", batch_size=2, warmup_steps=0, monitor_ks=(4, 16))
    run = replace(config.run, name="smoke", steps=2, log_every=1, checkpoint_every=2)
    return replace(config, model=model, train=train_cfg, run=run, data=replace(config.data, source="synthetic"))


def parse_overrides(items: list[str]) -> Mapping[str, object]:
    out: dict[str, object] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected key=value, got {item!r}")
        try:
            out[key] = tomllib.loads(f"value = {value}")["value"]
        except tomllib.TOMLDecodeError:
            out[key] = value
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--smoke", action="store_true", help="tiny CPU run on synthetic random data")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    args = parser.parse_args(argv)
    overrides = dict(parse_overrides(args.set))
    if args.smoke:
        data = apply_overrides(to_dict(smoke_config(load_config(args.config))), overrides)
        config = from_dict(Config, data)
    else:
        config = load_config(args.config, overrides)
    try:
        train(config)
    except NotImplementedError as err:
        sys.exit(str(err))


if __name__ == "__main__":
    main()
