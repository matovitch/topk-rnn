"""Inspect a topk-rnn checkpoint on CPU and write figures and statistics to a directory.

    python scripts/inspect_topk_rnn.py [--checkpoint PATH | --filename NAME] [--output DIR]

Settings come from configs/inspect.toml. The HF token is read from HF_TOKEN or HF_TOPK_RNN_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from topk_rnn import inspect_plots as plots
from topk_rnn.config import load_config
from topk_rnn.imagenet import load_imagenet
from topk_rnn.inspect import (
    hf_token,
    last_tiles_psnr,
    load_model,
    resolve_checkpoint,
    state_energy,
    state_statistics,
    tile_psnr,
    trace_model,
)

ROOT = Path(__file__).resolve().parents[1]


def validation_tiles(val, ins: dict):
    import numpy as np

    count = max(ins["stats_images"], ins["gallery_images"])
    return val[np.arange(min(count, len(val)))]


def load_validation(settings: dict):
    data_cfg = replace(
        load_config(ROOT / "configs" / "default.toml").data,
        path=settings["data"]["path"],
        repo_id=settings["data"]["repo_id"],
        revision=settings["data"]["revision"],
    )
    if not Path(data_cfg.path).is_absolute():
        data_cfg = replace(data_cfg, path=str(ROOT / data_cfg.path))
    return load_imagenet(data_cfg, split="validation", token=hf_token())


def run(settings: dict, checkpoint: Path, output: Path, tiles=None) -> dict:
    ins = settings["inspect"]
    model, meta = load_model(checkpoint)
    if tiles is None:
        tiles = validation_tiles(load_validation(settings), ins)
    trace = trace_model(model, tiles, ins["batch_size"])
    steps = tuple(t for t in ins["state_steps"] if t <= trace.states.shape[1])
    stats = state_statistics(trace, model.cfg.topk_ks, steps)
    curves = tile_psnr(trace)
    last_n = ins["eval_last_tiles"]
    last_psnr = last_tiles_psnr(trace, last_n)
    energy_steps = tuple(t for t in ins["energy_steps"] if t <= trace.states.shape[1])
    figures = {
        "gallery_branches": plots.gallery_branches(trace, ins["gallery_images"]),
        f"gallery_last{last_n}": plots.gallery_last_tiles(trace, ins["gallery_images"], last_n),
        "progressive": plots.progressive(trace, tuple(ins["prefixes"]), ins["progressive_images"]),
        "state_energy": plots.state_energy_figure(
            [state_energy(model, trace, t) for t in energy_steps], ins["energy_images"]
        ),
        "state_histograms": plots.state_histograms(trace, steps),
        "coordinate_stats": plots.coordinate_stats(stats),
        "topk_usage": plots.usage_figure(stats),
        "eraser_writer": plots.gates_figure(trace),
        "psnr_per_tile": plots.psnr_figure(curves),
    }
    paths = plots.save_all(figures, output)
    summary = {
        "checkpoint": meta,
        "validation_images": len(tiles),
        "state": {
            "pooled": stats["pooled"],
            "per_step": {str(t): v for t, v in stats["per_step"].items()},
        },
        "eraser": stats["eraser"],
        "writer": stats["writer"],
        "topk_usage": {
            name: {k: v for k, v in u.items() if k != "frequency"}
            | {
                "selection_frequency_min": float(u["frequency"].min()),
                "selection_frequency_max": float(u["frequency"].max()),
            }
            for name, u in stats["usage"].items()
        },
        "psnr_db": curves,
        f"psnr_last{last_n}": last_psnr,
        "figures": [str(p) for p in paths],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "inspect.toml"))
    parser.add_argument("--checkpoint", help="local checkpoint file (skips the HF download)")
    parser.add_argument("--filename", help="checkpoint file in the HF model repo")
    parser.add_argument("--revision")
    parser.add_argument("--data", help="dataset directory")
    parser.add_argument("--output", help="directory for PNGs and summary.json")
    parser.add_argument("--stats-images", type=int)
    args = parser.parse_args()
    settings = tomllib.loads(Path(args.config).read_text())
    ck = settings["checkpoint"]
    checkpoint = resolve_checkpoint(
        args.checkpoint or ck["local_path"] or None,
        ck["repo_id"],
        args.revision or ck["revision"],
        args.filename or ck["filename"] or None,
    )
    if args.data:
        settings["data"]["path"] = args.data
    if args.stats_images:
        settings["inspect"]["stats_images"] = args.stats_images
    output = Path(args.output or Path(settings["inspect"]["output_dir"]) / checkpoint.stem)
    summary = run(settings, checkpoint, output)
    print(json.dumps({k: summary[k] for k in ("checkpoint", "validation_images", "figures")}, indent=2))
    print(json.dumps(summary["state"]["pooled"], indent=2))


if __name__ == "__main__":
    main()
