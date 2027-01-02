"""Watch HF checkpoints under runs/<run_id>/ and write inspector PNGs for each new one.

    python scripts/watch_topk_rnn.py [--run-id ID] [--interval 60] [--once] [--output DIR]

Output goes to <output>/<run_id>/step_<step>/ (default output: /workspace/topk-rnn-inspect), plus
<output>/<run_id>/history.json and history.png with key stats over steps.
Without --run-id, every run found in the repo is watched. Settings come from configs/inspect.toml.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_topk_rnn import ROOT, load_validation, run, validation_tiles  # noqa: E402

from topk_rnn.inspect import download_checkpoint, list_run_checkpoints  # noqa: E402


def history_row(step: int, summary: dict) -> dict:
    row = {"step": step}
    for label, m in summary["state"]["pooled"].items():
        for key in ("mean", "std", "skewness", "excess_kurtosis"):
            row[f"{label}/{key}"] = m[key]
    for name, values in summary["psnr_db"].items():
        row[f"psnr/{name}"] = values[-1]
    last_key = next(k for k in summary if k.startswith("psnr_last"))
    for name, value in summary[last_key].items():
        row[f"{last_key}/{name}"] = value
    for name, u in summary["topk_usage"].items():
        row[f"dead/{name}"] = u["dead_share"]
    return row


def plot_history(rows: list[dict], path: Path) -> None:
    rows = sorted(rows, key=lambda r: r["step"])
    steps = [max(r["step"], 1) for r in rows]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9))
    for label in ("raw", "normed"):
        axes[0, 0].plot(steps, [r[f"{label}/mean"] for r in rows], marker="o", label=label)
        axes[0, 1].plot(steps, [r[f"{label}/skewness"] for r in rows], marker="o", label=f"{label} skewness")
        axes[0, 1].plot(
            steps, [r[f"{label}/excess_kurtosis"] for r in rows], marker="s", ls="--", label=f"{label} excess kurtosis"
        )
    last_prefix = next(k.split("/", 1)[0] for k in rows[0] if k.startswith("psnr_last"))
    last_n = last_prefix.removeprefix("psnr_last")
    for key in rows[0]:
        if key.startswith("psnr_last"):
            axes[1, 0].plot(steps, [r[key] for r in rows], marker="o", label=key.split("/", 1)[1])
        elif key.startswith("psnr/"):
            axes[1, 1].plot(steps, [r[key] for r in rows], marker="o", label=key.split("/", 1)[1])
        elif key.startswith("dead/"):
            axes[2, 0].plot(steps, [r[key] for r in rows], marker="o", label=key.split("/", 1)[1])
    axes[2, 1].axis("off")
    for ax, title in zip(
        axes.flat,
        (
            "state mean",
            "state skewness and excess kurtosis",
            f"last-{last_n} PSNR (dB)",
            "tile-16 PSNR (dB)",
            "dead-latent share",
            "",
        ),
        strict=True,
    ):
        if not title:
            continue
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "inspect.toml"))
    parser.add_argument("--run-id", action="append", help="run id to watch (repeatable); default: all runs")
    parser.add_argument("--interval", type=float, default=60.0, help="seconds between polls")
    parser.add_argument("--once", action="store_true", help="poll once and exit")
    parser.add_argument("--data", help="dataset directory")
    parser.add_argument("--output", help="root output directory")
    args = parser.parse_args()
    settings = tomllib.loads(Path(args.config).read_text())
    if args.data:
        settings["data"]["path"] = args.data
    root_out = Path(args.output or settings["inspect"]["output_dir"])
    ck = settings["checkpoint"]
    tiles = None
    seen: set[str] = set()
    while True:
        try:
            runs = list_run_checkpoints(ck["repo_id"], ck["revision"])
        except Exception as exc:
            print(f"Could not list checkpoints ({type(exc).__name__}); retrying.", flush=True)
            runs = {}
        for run_id, items in runs.items():
            if args.run_id and run_id not in args.run_id:
                continue
            run_dir = root_out / run_id
            history_path = run_dir / "history.json"
            rows = json.loads(history_path.read_text()) if history_path.is_file() else []
            for step, filename in items:
                out = run_dir / f"step_{step:06d}"
                if filename in seen or (out / "summary.json").is_file():
                    seen.add(filename)
                    continue
                if tiles is None:
                    tiles = validation_tiles(load_validation(settings), settings["inspect"])
                print(f"Inspecting {filename}", flush=True)
                summary = run(settings, download_checkpoint(filename, ck["repo_id"], ck["revision"]), out, tiles)
                rows = [r for r in rows if r["step"] != step] + [history_row(step, summary)]
                history_path.write_text(json.dumps(sorted(rows, key=lambda r: r["step"]), indent=2))
                plot_history(rows, run_dir / "history.png")
                seen.add(filename)
                print(f"Wrote {out}", flush=True)
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
