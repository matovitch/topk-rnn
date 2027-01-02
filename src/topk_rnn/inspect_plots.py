"""Figures for the topk-rnn checkpoint inspector (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from topk_rnn.hilbert import last_tile_outlines
from topk_rnn.inspect import StateEnergy, Trace, assemble, image_last_tiles_psnr

BRANCH_COLORS = {"k128": "tab:red", "k256": "tab:orange", "k512": "tab:green", "lossless": "tab:blue"}
BASELINES = ("copy previous tile", "mean gray (0.5)")


def _show(ax, tiles: torch.Tensor) -> None:
    ax.imshow(assemble(tiles), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def reconstruction(trace: Trace, i: int, branch: str) -> torch.Tensor:
    """Teacher-forced reconstruction: tile 1 is the original (never predicted), tiles 2..16 are predictions."""
    return torch.cat([trace.tiles[i, :1], trace.predictions[branch][i].clamp(0, 1)])


def gallery_branches(trace: Trace, count: int = 8) -> Figure:
    """Originals and per-branch reconstructions for the first `count` images."""
    n = min(count, len(trace.tiles))
    rows = ["original", *trace.branches]
    fig, axes = plt.subplots(len(rows), n, figsize=(1.7 * n, 1.8 * len(rows)), squeeze=False)
    for c in range(n):
        for r, name in enumerate(rows):
            _show(axes[r, c], trace.tiles[c] if name == "original" else reconstruction(trace, c, name))
            if c == 0:
                axes[r, c].set_ylabel(name)
    fig.suptitle("Original vs reconstruction (tile 1 original, tiles 2-16 predicted from their true prefix)")
    fig.tight_layout()
    return fig


def reconstruction_last_tiles(trace: Trace, i: int, branch: str, last_n: int) -> torch.Tensor:
    """Original tiles except the last `last_n`, which are teacher-forced predictions clamped to [0, 1]."""
    tiles = trace.tiles[i].clone()
    tiles[-last_n:] = trace.predictions[branch][i, -last_n:].clamp(0, 1)
    return tiles


def _outline_last_tiles(ax, last_n: int, num_tiles: int, color: str) -> None:
    for x, y, width, height in last_tile_outlines(last_n, num_tiles=num_tiles):
        ax.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor=color, linewidth=0.7))


def gallery_last_tiles(trace: Trace, count: int = 8, last_n: int = 4) -> Figure:
    """Originals and last-`last_n` reconstructions: earlier tiles stay original, last tiles are predicted and outlined."""
    n = min(count, len(trace.tiles))
    rows = ["original", *trace.branches]
    fig, axes = plt.subplots(len(rows), n, figsize=(1.7 * n, 1.9 * len(rows)), squeeze=False)
    num_tiles = trace.tiles.shape[1]
    first_tile = num_tiles - last_n + 1  # 1-based index of the first judged tile
    for c in range(n):
        for r, name in enumerate(rows):
            ax = axes[r, c]
            if name == "original":
                _show(ax, trace.tiles[c])
                _outline_last_tiles(ax, last_n, num_tiles, "0.85")
                if r == 0:
                    ax.set_title(f"#{c}", fontsize=8)
            else:
                _show(ax, reconstruction_last_tiles(trace, c, name, last_n))
                _outline_last_tiles(ax, last_n, num_tiles, BRANCH_COLORS.get(name, "tab:cyan"))
                ax.set_title(f"{image_last_tiles_psnr(trace, c, name, last_n):.1f} dB", fontsize=8)
            if c == 0:
                ax.set_ylabel(name)
    fig.suptitle(
        f"Last {last_n} tiles predicted (tiles {first_tile}–{trace.tiles.shape[1]}); "
        "earlier tiles original; outlined tiles judged"
    )
    fig.tight_layout()
    return fig


def progressive(trace: Trace, prefixes: tuple[int, ...] = (1, 2, 4, 8, 15), count: int = 4) -> Figure:
    """Image as known after a prefix of p tiles: tiles 1..p original, tile p+1 predicted, later tiles gray.

    Columns are grouped per image. p = 15 predicts tile 16; after 16 tiles the whole image has been read.
    """
    n = min(count, len(trace.tiles))
    branches = trace.branches
    cols = n * len(prefixes)
    fig, axes = plt.subplots(len(branches), cols, figsize=(1.45 * cols, 1.7 * len(branches)), squeeze=False)
    for b, branch in enumerate(branches):
        for i in range(n):
            for j, p in enumerate(prefixes):
                img = torch.full((16, 256), 0.5)
                img[:p] = trace.tiles[i, :p]
                if p < 16:
                    img[p] = trace.predictions[branch][i, p - 1].clamp(0, 1)
                ax = axes[b, i * len(prefixes) + j]
                _show(ax, img)
                if b == 0:
                    ax.set_title(f"#{i} after {p}", fontsize=8)
                if i == 0 and j == 0:
                    ax.set_ylabel(branch)
    fig.suptitle("Progressive view: seen tiles original, next tile predicted, later tiles gray")
    fig.tight_layout()
    return fig


def state_histograms(trace: Trace, steps: tuple[int, ...]) -> Figure:
    """Histograms of raw and RMS-normed state at several steps, with a Gaussian of the same mean and std."""
    fig, axes = plt.subplots(2, len(steps), figsize=(3.2 * len(steps), 6), squeeze=False)
    labels = ("raw state $s_t$", r"RMS-normed state $\hat s_t$")
    for r, tensor in enumerate((trace.states, trace.normed)):
        for c, t in enumerate(steps):
            x = tensor[:, t - 1].flatten().numpy()
            ax = axes[r, c]
            ax.hist(x, bins=120, density=True, color="tab:blue", alpha=0.75)
            sd = x.std()
            if sd > 0:
                grid = np.linspace(x.min(), x.max(), 300)
                ax.plot(
                    grid,
                    np.exp(-0.5 * ((grid - x.mean()) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
                    "k--",
                    lw=1,
                    label="Gaussian",
                )
            ax.axvline(0, color="gray", lw=0.8)
            ax.axvline(x.mean(), color="tab:red", lw=0.8, ls=":")
            ax.set_title(f"{labels[r]}, t={t}\nmean {x.mean():.3f}, std {sd:.3f}", fontsize=9)
    fig.tight_layout()
    return fig


def coordinate_stats(stats: dict) -> Figure:
    """Per-coordinate mean and std across images at t = 15, raw and normed."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for r, key in enumerate(("coord_raw_last", "coord_normed_last")):
        label = "raw" if "raw" in key else "normed"
        for c, stat in enumerate(("mean", "std")):
            vals = stats[key][stat]
            ax = axes[r, c]
            ax.hist(vals, bins=60, color="tab:purple", alpha=0.8)
            ax.set_title(f"{label} state, per-coordinate {stat} across images (t=15)")
            ax.set_xlabel(f"coordinate {stat}")
    fig.tight_layout()
    return fig


def usage_figure(stats: dict) -> Figure:
    """Selection frequency per coordinate for each top-k, sorted and as a histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, u in stats["usage"].items():
        freq = np.sort(u["frequency"])[::-1]
        axes[0].plot(freq, label=f"{name} (dead {u['dead_share']:.1%})", color=BRANCH_COLORS.get(name))
        axes[1].hist(u["frequency"], bins=50, histtype="step", label=name, color=BRANCH_COLORS.get(name))
        axes[0].axhline(u["mean_selected_share"], color=BRANCH_COLORS.get(name), ls=":", lw=0.8)
    axes[0].set_title("Coordinate selection frequency, sorted (dotted: k/d)")
    axes[0].set_xlabel("coordinate rank")
    axes[1].set_title("Selection frequency distribution")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def gates_figure(trace: Trace) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    e = trace.eraser.flatten().numpy()
    v = trace.writer.flatten().numpy()
    axes[0].hist(e, bins=100, color="tab:green", alpha=0.8)
    axes[0].set_title(f"eraser $e_t$: mean {e.mean():.3f}, std {e.std():.3f}")
    axes[0].set_xlim(0, 1)
    axes[1].hist(v, bins=120, color="tab:orange", alpha=0.8)
    axes[1].set_title(f"writing vector $v_t$: mean {v.mean():.3f}, std {v.std():.3f}")
    fig.tight_layout()
    return fig


def psnr_figure(curves: dict[str, list[float]]) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tiles = np.arange(2, 2 + len(next(iter(curves.values()))))
    for name, values in curves.items():
        style = "--" if name in BASELINES else "-"
        ax.plot(tiles, values, style, marker="o", ms=3, label=name, color=BRANCH_COLORS.get(name))
    ax.set_xlabel("predicted tile index (prefix length + 1)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Next-tile PSNR per tile index (validation)")
    ax.set_xticks(tiles)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# Signed maps follow lpap_v3 src/lpap/inspector/plots.py plot_renderer_atoms:
# RdBu_r, limits symmetric around 0. Shared ±max|value| per row, as in the original
# lpap energy galleries (one scale per sample so panels in a row are comparable).
ENERGY_CMAP = "RdBu_r"


def _energy_side(d: int) -> int:
    side = int(round(d**0.5))
    if side * side != d:
        raise ValueError(f"state dimension {d} is not a square, got {d}")
    return side


def _energy_panels(energy: StateEnergy, index: int) -> list[tuple[str, torch.Tensor]]:
    panels = [("normed z", energy.normed[index])]
    for name, branch in energy.branches.items():
        panels.append((f"{name} truncated", branch.truncated[index]))
        panels.append((f"{name} restored", branch.restored[index]))
    return panels


def state_energy_figure(energies: list[StateEnergy], count: int = 4) -> Figure:
    """Red/blue maps of the RMS-normed state, each top-k truncation, and each restorer output.

    One row per image and prefix length. Columns: normed z, then truncated and restored for each k.
    Each row shares one symmetric colour scale; a colorbar on the right shows that scale.
    """
    if not energies:
        raise ValueError("energies must contain at least one StateEnergy")
    n = min(count, energies[0].normed.shape[0])
    rows = n * len(energies)
    cols = 1 + 2 * len(energies[0].branches)
    fig, axes = plt.subplots(rows, cols, figsize=(1.7 * cols + 1.2, 1.85 * rows), squeeze=False, layout="constrained")
    titles = [label for label, _ in _energy_panels(energies[0], 0)]
    row = 0
    for i in range(n):
        for energy in energies:
            panels = _energy_panels(energy, i)
            vmax = max(float(values.detach().abs().max()) for _, values in panels)
            vmax = max(vmax, 1e-12)
            image = None
            side = _energy_side(panels[0][1].numel())
            for c, (_, values) in enumerate(panels):
                ax = axes[row, c]
                image = ax.imshow(
                    values.detach().cpu().numpy().reshape(side, side),
                    cmap=ENERGY_CMAP,
                    vmin=-vmax,
                    vmax=vmax,
                    interpolation="nearest",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(titles[c], fontsize=8)
            axes[row, 0].set_ylabel(f"#{i} t={energy.step}", fontsize=8)
            fig.colorbar(image, ax=axes[row, :].tolist(), fraction=0.025, pad=0.02, shrink=0.9)
            row += 1
    steps = ", ".join(f"t={energy.step}" for energy in energies)
    fig.suptitle(f"Internal state energy ({steps}): red +, blue −, white 0; shared ±max per row")
    return fig


def save_all(figures: dict[str, Figure], output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fig in figures.items():
        path = out / f"{name}.png"
        fig.savefig(path, dpi=110)
        paths.append(path)
    return paths
