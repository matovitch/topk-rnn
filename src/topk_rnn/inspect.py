"""CPU inspection of a topk-rnn checkpoint: reconstructions, state statistics and PSNR.

Used by notebooks/inspect_topk_rnn.py and scripts/inspect_topk_rnn.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from topk_rnn.config import ModelConfig
from topk_rnn.hilbert import tiles_to_image
from topk_rnn.losses import psnr
from topk_rnn.model import LOSSLESS, TopKRNN, branch_name, rms_normalize
from topk_rnn.topk import topk_cutoff

CHECKPOINT_REPO = "matovitch/topk-rnn"
TOKEN_ENV = ("HF_TOKEN", "HF_TOPK_RNN_TOKEN")


def hf_token() -> str | None:
    """First token found in HF_TOKEN or HF_TOPK_RNN_TOKEN; never logged."""
    for name in TOKEN_ENV:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


def list_checkpoints(repo_id: str = CHECKPOINT_REPO, revision: str = "main") -> list[str]:
    """Checkpoint files (.pt) in the HF model repo, sorted by name."""
    from huggingface_hub import HfApi

    files = HfApi(token=hf_token()).list_repo_files(repo_id, repo_type="model", revision=revision)
    return sorted(f for f in files if f.endswith(".pt"))


def list_run_checkpoints(repo_id: str = CHECKPOINT_REPO, revision: str = "main") -> dict[str, list[tuple[int, str]]]:
    """Checkpoints stored as runs/<run_id>/step_<step>.pt, grouped by run id and sorted by step."""
    import re

    from huggingface_hub import HfApi

    runs: dict[str, list[tuple[int, str]]] = {}
    for name in HfApi(token=hf_token()).list_repo_files(repo_id, repo_type="model", revision=revision):
        match = re.fullmatch(r"runs/(.+)/step_(\d+)\.pt", name)
        if match:
            runs.setdefault(match.group(1), []).append((int(match.group(2)), name))
    return {run: sorted(items) for run, items in sorted(runs.items())}


def download_checkpoint(filename: str, repo_id: str = CHECKPOINT_REPO, revision: str = "main") -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename, repo_type="model", revision=revision, token=hf_token()))


def resolve_checkpoint(
    local_path: str | Path | None = None,
    repo_id: str = CHECKPOINT_REPO,
    revision: str = "main",
    filename: str | None = None,
) -> Path:
    """Return a local checkpoint path, downloading from HF when no local path is given.

    An empty filename picks the last .pt file in name order (names carry step and UTC stamp).
    """
    if local_path:
        return Path(local_path).expanduser()
    from huggingface_hub import hf_hub_download

    if not filename:
        files = list_checkpoints(repo_id, revision)
        if not files:
            raise FileNotFoundError(f"no .pt checkpoint in {repo_id}@{revision}")
        filename = files[-1]
    return Path(hf_hub_download(repo_id, filename, repo_type="model", revision=revision, token=hf_token()))


def load_model(path: str | Path) -> tuple[TopKRNN, dict[str, Any]]:
    """Load a checkpoint written by topk_rnn.train.save_checkpoint; return the eval model on CPU and its metadata."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    raw = dict(payload["config"]["model"])
    raw["topk_ks"] = tuple(raw["topk_ks"])
    raw["restorer_blocks"] = tuple(raw["restorer_blocks"])
    model = TopKRNN(ModelConfig(**raw))
    model.load_state_dict(payload["model"])
    model.eval()
    meta = {"step": payload.get("step"), "run": payload["config"].get("run", {}).get("name"), "path": str(path)}
    return model, meta


@dataclass
class Trace:
    """Everything the inspector needs, computed once over a set of validation images.

    Shapes: tiles (N, 16, 256); states, normed, eraser, writer (N, 15, d) for t = 1..15;
    predictions[branch] (N, 15, 256), where index t-1 is the prediction of tile t+1 from prefix t.
    """

    tiles: torch.Tensor
    states: torch.Tensor
    normed: torch.Tensor
    eraser: torch.Tensor
    writer: torch.Tensor
    predictions: dict[str, torch.Tensor]

    @property
    def branches(self) -> list[str]:
        return list(self.predictions)


@torch.no_grad()
def trace_model(model: TopKRNN, tiles: torch.Tensor, batch_size: int = 64) -> Trace:
    cell = model.cell
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("states", "eraser", "writer")}
    preds: dict[str, list[torch.Tensor]] = {}
    for offset in range(0, len(tiles), batch_size):
        x = tiles[offset : offset + batch_size].float()
        state = model.initial_state(x)
        states, erasers, writers = [], [], []
        for t in range(model.cfg.num_tiles - 1):
            h = cell.norm(cell.blocks(cell.input(torch.cat([x[:, t], state], dim=-1))))
            e = torch.sigmoid(cell.eraser(h).float())
            v = cell.writer(h).float()
            state = (1.0 - e) * state + v
            states.append(state)
            erasers.append(e)
            writers.append(v)
        s = torch.stack(states, dim=1)
        parts["states"].append(s)
        parts["eraser"].append(torch.stack(erasers, dim=1))
        parts["writer"].append(torch.stack(writers, dim=1))
        decoded = [model.decode_branches(s[:, t]) for t in range(s.shape[1])]
        for name in decoded[0]:
            preds.setdefault(name, []).append(torch.stack([d[name] for d in decoded], dim=1))
    states = torch.cat(parts["states"])
    b, n, d = states.shape
    normed = rms_normalize(states.reshape(b * n, d), model.cfg.rms_eps).reshape(b, n, d)
    return Trace(
        tiles=tiles.float(),
        states=states,
        normed=normed,
        eraser=torch.cat(parts["eraser"]),
        writer=torch.cat(parts["writer"]),
        predictions={name: torch.cat(chunks, dim=0) for name, chunks in preds.items()},
    )


def moments(values: torch.Tensor | np.ndarray) -> dict[str, float]:
    """Mean, std, skewness and excess kurtosis of all values pooled."""
    x = np.asarray(values, dtype=np.float64).ravel()
    mean = x.mean()
    std = x.std()
    z = (x - mean) / std if std > 0 else np.zeros_like(x)
    return {
        "mean": float(mean),
        "std": float(std),
        "skewness": float((z**3).mean()),
        "excess_kurtosis": float((z**4).mean() - 3.0),
        "positive_share": float((x > 0).mean()),
    }


def state_statistics(trace: Trace, ks: tuple[int, ...], steps: tuple[int, ...]) -> dict[str, Any]:
    """Distribution statistics of the raw and RMS-normed state, per time step and pooled."""
    out: dict[str, Any] = {"per_step": {}, "pooled": {}}
    for label, tensor in (("raw", trace.states), ("normed", trace.normed)):
        out["pooled"][label] = moments(tensor)
        for t in steps:
            out["per_step"].setdefault(t, {})[label] = moments(tensor[:, t - 1])
    # Per-coordinate statistics across images, at the last step.
    last = trace.normed[:, -1]
    out["coord_normed_last"] = {
        "mean": last.mean(0).numpy(),
        "std": last.std(0).numpy(),
    }
    raw_last = trace.states[:, -1]
    out["coord_raw_last"] = {"mean": raw_last.mean(0).numpy(), "std": raw_last.std(0).numpy()}
    # Top-k usage on the normalized state (selection depends only on |coordinate|).
    flat = trace.normed.flatten(0, 1)
    d = flat.shape[-1]
    usage = {}
    for k in ks:
        _, idx = topk_cutoff(flat, k)
        counts = torch.bincount(idx.flatten(), minlength=d).float()
        freq = counts / flat.shape[0]
        usage[branch_name(k)] = {
            "frequency": freq.numpy(),
            "dead_share": float((counts == 0).float().mean()),
            "mean_selected_share": float(k / d),
        }
    out["usage"] = usage
    out["eraser"] = moments(trace.eraser)
    out["writer"] = moments(trace.writer)
    return out


def tile_psnr(trace: Trace) -> dict[str, list[float]]:
    """PSNR (predictions clamped to [0, 1]) of each branch for every predicted tile 2..16, plus baselines."""
    target = trace.tiles[:, 1:]
    out: dict[str, list[float]] = {}
    for name, pred in trace.predictions.items():
        mse = (pred.clamp(0, 1) - target).square().mean(dim=(0, 2))
        out[name] = [psnr(float(m)) for m in mse]
    copy_prev = (trace.tiles[:, :-1] - target).square().mean(dim=(0, 2))
    gray = (0.5 - target).square().mean(dim=(0, 2))
    out["copy previous tile"] = [psnr(float(m)) for m in copy_prev]
    out["mean gray (0.5)"] = [psnr(float(m)) for m in gray]
    return out


def last_tiles_psnr(trace: Trace, last_n: int) -> dict[str, float]:
    """PSNR of the MSE pooled over the last `last_n` predicted tiles, plus the copy and gray baselines.

    Predictions are clamped to [0, 1], as in `tile_psnr`. With 16 tiles and last_n = 4 this scores tiles 13–16
    (0-based indices 12–15, prediction indices 11–14).
    """
    n_pred = trace.tiles.shape[1] - 1
    if not 1 <= last_n <= n_pred:
        raise ValueError(f"last_n must lie in [1, {n_pred}], got {last_n}")
    target = trace.tiles[:, -last_n:]
    out: dict[str, float] = {}
    for name, pred in trace.predictions.items():
        mse = (pred[:, -last_n:].clamp(0, 1) - target).square().mean()
        out[name] = psnr(float(mse))
    copy_prev = (trace.tiles[:, -last_n - 1 : -1] - target).square().mean()
    gray = (0.5 - target).square().mean()
    out["copy previous tile"] = psnr(float(copy_prev))
    out["mean gray (0.5)"] = psnr(float(gray))
    return out


def image_last_tiles_psnr(trace: Trace, index: int, branch: str, last_n: int) -> float:
    """Last-`last_n` PSNR of one image and one branch (predictions clamped to [0, 1])."""
    target = trace.tiles[index, -last_n:]
    pred = trace.predictions[branch][index, -last_n:].clamp(0, 1)
    return psnr(float((pred - target).square().mean()))


def branch_order(model: TopKRNN) -> list[str]:
    return [branch_name(k) for k in model.cfg.topk_ks] + [LOSSLESS]


@dataclass
class BranchEnergy:
    """Top-k truncation of the RMS-normed state and the restorer output fed to the decoder."""

    truncated: torch.Tensor  # (N, d)
    restored: torch.Tensor  # (N, d)


@dataclass
class StateEnergy:
    """RMS-normed state and per-branch truncated/restored maps at one prefix length.

    ``step`` is the 1-based prefix length t (states after reading t tiles). ``normed`` is z = RMS(s_t).
    """

    step: int
    normed: torch.Tensor  # (N, d)
    branches: dict[str, BranchEnergy]


@torch.no_grad()
def state_energy(model: TopKRNN, trace: Trace, step: int) -> StateEnergy:
    """Normed state, top-k truncations and restorer outputs at prefix length ``step``.

    Uses the same path as ``TopKRNN.decode_branches``: ``z = rms_normalize(states)``,
    ``topk_cutoff(z, k)``, then ``model.restorers(k, truncated)``.
    """
    n_steps = trace.states.shape[1]
    if not 1 <= step <= n_steps:
        raise ValueError(f"step must lie in [1, {n_steps}], got {step}")
    z = rms_normalize(trace.states[:, step - 1], model.cfg.rms_eps)
    branches: dict[str, BranchEnergy] = {}
    for k in model.cfg.topk_ks:
        truncated = topk_cutoff(z, k)[0]
        restored = model.restorers(k, truncated)
        branches[branch_name(k)] = BranchEnergy(truncated=truncated, restored=restored)
    return StateEnergy(step=step, normed=z, branches=branches)


def assemble(tiles: torch.Tensor) -> np.ndarray:
    return tiles_to_image(tiles).numpy()
