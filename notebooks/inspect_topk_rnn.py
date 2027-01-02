import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Top-k RNN inspector

    CPU inspection of a checkpoint from the `matovitch/topk-rnn` model repo (or a local file), on the validation split of
    the private `matovitch/imagenet64-gray` dataset. Settings come from `configs/inspect.toml`.

    The Hugging Face token is read from `HF_TOKEN` or `HF_TOPK_RNN_TOKEN` in the environment; never paste it into a cell.
    """)
    return


@app.cell
def _():
    import sys
    import tomllib
    from dataclasses import replace
    from pathlib import Path

    import numpy as np

    root = Path(__file__).resolve().parents[1]
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))

    from topk_rnn import inspect_plots as plots
    from topk_rnn.config import load_config
    from topk_rnn.imagenet import load_imagenet
    from topk_rnn.inspect import (
        hf_token,
        list_checkpoints,
        load_model,
        resolve_checkpoint,
        state_statistics,
        tile_psnr,
        trace_model,
    )

    settings = tomllib.loads((root / "configs" / "inspect.toml").read_text())
    return (
        Path,
        hf_token,
        list_checkpoints,
        load_config,
        load_imagenet,
        load_model,
        np,
        plots,
        replace,
        resolve_checkpoint,
        root,
        settings,
        state_statistics,
        tile_psnr,
        trace_model,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. Checkpoint and data
    """)
    return


@app.cell
def _(list_checkpoints, mo, settings):
    _ck = settings["checkpoint"]
    cli = mo.cli_args()
    try:
        available = list_checkpoints(_ck["repo_id"], _ck["revision"])
        list_error = None
    except Exception as exc:  # offline, or no access
        available, list_error = [], f"{type(exc).__name__}: {exc}"
    revision_box = mo.ui.text(value=_ck["revision"], label="revision")
    filename_choice = mo.ui.dropdown(
        options=["(latest)", *available], value=_ck["filename"] or "(latest)", label="checkpoint in repo"
    )
    local_box = mo.ui.text(
        value=cli.get("checkpoint") or _ck["local_path"], label="local checkpoint (overrides the repo)", full_width=True
    )
    data_box = mo.ui.text(value=cli.get("data") or settings["data"]["path"], label="dataset directory", full_width=True)
    stats_box = mo.ui.number(
        start=8, stop=50000, step=8, value=settings["inspect"]["stats_images"], label="validation images"
    )
    mo.vstack(
        [
            mo.md(
                f"Repo `{_ck['repo_id']}`: {len(available)} checkpoint(s)."
                + (f" Could not list: {list_error}" if list_error else "")
            ),
            mo.hstack([revision_box, filename_choice], justify="start"),
            local_box,
            data_box,
            stats_box,
        ]
    )
    return data_box, filename_choice, local_box, revision_box, stats_box


@app.cell
def _(
    Path,
    data_box,
    filename_choice,
    hf_token,
    load_config,
    load_imagenet,
    load_model,
    local_box,
    np,
    replace,
    resolve_checkpoint,
    revision_box,
    root,
    settings,
    stats_box,
    trace_model,
):
    _ck = settings["checkpoint"]
    filename = None if filename_choice.value in (None, "(latest)") else filename_choice.value
    checkpoint_path = resolve_checkpoint(local_box.value or None, _ck["repo_id"], revision_box.value, filename)
    model, meta = load_model(checkpoint_path)

    data_path = Path(data_box.value).expanduser()
    if not data_path.is_absolute():
        data_path = root / data_path
    data_cfg = replace(
        load_config(root / "configs" / "default.toml").data,
        path=str(data_path),
        repo_id=settings["data"]["repo_id"],
        revision=settings["data"]["revision"],
    )
    val_data = load_imagenet(data_cfg, split="validation", token=hf_token())
    ins = settings["inspect"]
    count = min(max(int(stats_box.value), ins["gallery_images"]), len(val_data))
    trace = trace_model(model, val_data[np.arange(count)], ins["batch_size"])
    print(f"Loaded {checkpoint_path} (step {meta['step']}, run {meta['run']}); traced {count} validation images on CPU")
    return ins, meta, model, trace


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Galleries

    Reconstructions are teacher-forced next-tile predictions: tile 1 is the original (it is never predicted), and each
    later tile is predicted from the true tiles before it. Predictions are clamped to [0, 1], as in the training notebook.
    """)
    return


@app.cell
def _(ins, plots, trace):
    fig_gallery = plots.gallery_branches(trace, ins["gallery_images"])
    fig_gallery  # noqa: B018
    return (fig_gallery,)


@app.cell
def _(ins, plots, trace):
    fig_progressive = plots.progressive(trace, tuple(ins["prefixes"]), ins["progressive_images"])
    fig_progressive  # noqa: B018
    return (fig_progressive,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. State latent shape

    Raw state $s_t$ and RMS-normed state $\\hat s_t$, pooled over the validation images. Skewness 0 and excess kurtosis 0
    correspond to a Gaussian; a symmetric distribution has skewness near 0.
    """)
    return


@app.cell
def _(ins, model, state_statistics, trace):
    state_steps = tuple(t for t in ins["state_steps"] if t <= trace.states.shape[1])
    stats = state_statistics(trace, model.cfg.topk_ks, state_steps)
    return state_steps, stats


@app.cell
def _(mo, stats):
    def _row(scope, label, m):
        return (
            f"| {scope} | {label} | {m['mean']:.4f} | {m['std']:.4f} | {m['skewness']:.3f} | "
            f"{m['excess_kurtosis']:.3f} | {m['positive_share']:.3f} |"
        )

    _lines = [_row("pooled", label, m) for label, m in stats["pooled"].items()]
    for _t, _both in stats["per_step"].items():
        _lines += [_row(f"t={_t}", label, m) for label, m in _both.items()]
    mo.md(
        "| scope | state | mean | std | skewness | excess kurtosis | share > 0 |\n|---|---|---:|---:|---:|---:|---:|\n"
        + "\n".join(_lines)
    )
    return


@app.cell
def _(plots, state_steps, trace):
    fig_states = plots.state_histograms(trace, state_steps)
    fig_states  # noqa: B018
    return (fig_states,)


@app.cell
def _(plots, stats):
    fig_coords = plots.coordinate_stats(stats)
    fig_coords  # noqa: B018
    return (fig_coords,)


@app.cell
def _(mo, plots, stats):
    fig_usage = plots.usage_figure(stats)
    _rows = [
        f"| {name} | {u['dead_share']:.1%} | {u['mean_selected_share']:.1%} | "
        f"{u['frequency'].min():.3f} | {u['frequency'].max():.3f} |"
        for name, u in stats["usage"].items()
    ]
    mo.vstack(
        [
            mo.md(
                "| branch | dead coordinates | k/d | min selection frequency | max selection frequency |\n"
                "|---|---:|---:|---:|---:|\n" + "\n".join(_rows)
            ),
            fig_usage,
        ]
    )
    return (fig_usage,)


@app.cell
def _(mo, plots, stats, trace):
    fig_gates = plots.gates_figure(trace)
    _rows = [
        f"| {name} | {m['mean']:.4f} | {m['std']:.4f} | {m['skewness']:.3f} | {m['excess_kurtosis']:.3f} |"
        for name, m in (("eraser e_t", stats["eraser"]), ("writer v_t", stats["writer"]))
    ]
    mo.vstack(
        [
            mo.md("| | mean | std | skewness | excess kurtosis |\n|---|---:|---:|---:|---:|\n" + "\n".join(_rows)),
            fig_gates,
        ]
    )
    return (fig_gates,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. Next-tile PSNR per tile index
    """)
    return


@app.cell
def _(mo, plots, tile_psnr, trace):
    curves = tile_psnr(trace)
    fig_psnr = plots.psnr_figure(curves)
    _tiles = list(range(2, 2 + len(next(iter(curves.values())))))
    _header = "| branch | " + " | ".join(str(t) for t in _tiles) + " |\n|---|" + "---:|" * len(_tiles)
    _rows = [f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |" for name, vals in curves.items()]
    mo.vstack([fig_psnr, mo.md(_header + "\n" + "\n".join(_rows))])
    return curves, fig_psnr


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Save figures

    Writes every figure above and `summary.json` to the output directory. The same output is produced by
    `python scripts/inspect_topk_rnn.py`.
    """)
    return


@app.cell
def _(Path, ins, mo, meta):
    default_out = Path(ins["output_dir"]) / Path(meta["path"]).stem
    output_box = mo.ui.text(value=str(default_out), label="output directory", full_width=True)
    save_button = mo.ui.run_button(label="Save PNGs")
    mo.vstack([output_box, save_button])
    return output_box, save_button


@app.cell
def _(
    Path,
    curves,
    fig_coords,
    fig_gallery,
    fig_gates,
    fig_progressive,
    fig_psnr,
    fig_states,
    fig_usage,
    meta,
    mo,
    output_box,
    plots,
    save_button,
    stats,
    trace,
):
    import json

    mo.stop(not save_button.value, mo.md("_Press **Save PNGs** to write the figures._"))
    _out = Path(output_box.value).expanduser()
    _paths = plots.save_all(
        {
            "gallery_branches": fig_gallery,
            "progressive": fig_progressive,
            "state_histograms": fig_states,
            "coordinate_stats": fig_coords,
            "topk_usage": fig_usage,
            "eraser_writer": fig_gates,
            "psnr_per_tile": fig_psnr,
        },
        _out,
    )
    _summary = {
        "checkpoint": meta,
        "validation_images": len(trace.tiles),
        "state": {"pooled": stats["pooled"], "per_step": {str(t): v for t, v in stats["per_step"].items()}},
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
        "figures": [str(p) for p in _paths],
    }
    (_out / "summary.json").write_text(json.dumps(_summary, indent=2))
    mo.md("Saved:\n\n" + "\n".join(f"- `{p}`" for p in [*_paths, _out / "summary.json"]))
    return


if __name__ == "__main__":
    app.run()
