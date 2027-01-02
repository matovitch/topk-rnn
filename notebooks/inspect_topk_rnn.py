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
        download_checkpoint,
        hf_token,
        last_tiles_psnr,
        list_checkpoints,
        list_run_checkpoints,
        load_model,
        resolve_checkpoint,
        state_energy,
        state_statistics,
        tile_psnr,
        trace_model,
    )

    settings = tomllib.loads((root / "configs" / "inspect.toml").read_text())
    return (
        Path,
        download_checkpoint,
        hf_token,
        list_checkpoints,
        list_run_checkpoints,
        load_config,
        load_imagenet,
        last_tiles_psnr,
        load_model,
        np,
        plots,
        replace,
        resolve_checkpoint,
        root,
        settings,
        state_energy,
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

    Early tiles have little context (some neighbours come later in the Hilbert order). The last-tile gallery keeps the
    first tiles original and replaces only the last `eval_last_tiles` tiles with teacher-forced predictions; those tiles
    are outlined. Titles show each image's last-tile PSNR.
    """)
    return


@app.cell
def _(ins, plots, trace):
    fig_gallery = plots.gallery_branches(trace, ins["gallery_images"])
    fig_gallery  # noqa: B018
    return (fig_gallery,)


@app.cell
def _(ins, plots, trace):
    fig_gallery_last = plots.gallery_last_tiles(trace, ins["gallery_images"], ins["eval_last_tiles"])
    fig_gallery_last  # noqa: B018
    return (fig_gallery_last,)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3b. State energy

    RMS-normed state $z$, each top-k truncation, and the restorer output that the decoder actually reads.
    Values are reshaped to a square map. Colour follows the signed maps in lpap: red positive, blue negative,
    white zero (`RdBu_r`, limits symmetric around 0). Each row shares one scale so truncated and restored
    panels can be compared.
    """)
    return


@app.cell
def _(ins, model, plots, state_energy, trace):
    energy_steps = tuple(t for t in ins["energy_steps"] if t <= trace.states.shape[1])
    fig_energy = plots.state_energy_figure(
        [state_energy(model, trace, t) for t in energy_steps], ins["energy_images"]
    )
    fig_energy  # noqa: B018
    return energy_steps, fig_energy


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

    Headline score: PSNR of the MSE pooled over the last `eval_last_tiles` predicted tiles (tiles 13–16 when that
    setting is 4). Predictions are clamped to [0, 1].
    """)
    return


@app.cell
def _(ins, last_tiles_psnr, mo, plots, tile_psnr, trace):
    curves = tile_psnr(trace)
    last_n = ins["eval_last_tiles"]
    last_psnr = last_tiles_psnr(trace, last_n)
    fig_psnr = plots.psnr_figure(curves)
    _tiles = list(range(2, 2 + len(next(iter(curves.values())))))
    _header = "| branch | " + " | ".join(str(t) for t in _tiles) + " |\n|---|" + "---:|" * len(_tiles)
    _rows = [f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |" for name, vals in curves.items()]
    _last_header = f"| branch | last-{last_n} PSNR (dB) |\n|---|---:|"
    _last_rows = [f"| {name} | {value:.2f} |" for name, value in last_psnr.items()]
    mo.vstack(
        [
            mo.md(f"**Last {last_n} tiles** (pooled MSE)\n\n" + _last_header + "\n" + "\n".join(_last_rows)),
            fig_psnr,
            mo.md(_header + "\n" + "\n".join(_rows)),
        ]
    )
    return curves, fig_psnr, last_n, last_psnr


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
    fig_energy,
    fig_gallery,
    fig_gallery_last,
    fig_gates,
    fig_progressive,
    fig_psnr,
    fig_states,
    fig_usage,
    last_n,
    last_psnr,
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
            f"gallery_last{last_n}": fig_gallery_last,
            "progressive": fig_progressive,
            "state_energy": fig_energy,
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
        f"psnr_last{last_n}": last_psnr,
        "figures": [str(p) for p in _paths],
    }
    (_out / "summary.json").write_text(json.dumps(_summary, indent=2))
    mo.md("Saved:\n\n" + "\n".join(f"- `{p}`" for p in [*_paths, _out / "summary.json"]))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6. Watch a run (asynchronous inspection)

    Polls the HF model repo for checkpoints stored as `runs/<run_id>/step_<step>.pt`, inspects every new one on the same
    validation images, and tracks key stats over steps. Turn on the refresh switch to poll automatically.
    """)
    return


@app.cell
def _(mo):
    refresh = mo.ui.refresh(options=["15s", "30s", "1m", "5m"], default_interval="1m", label="poll HF")
    refresh  # noqa: B018
    return (refresh,)


@app.cell
def _(list_run_checkpoints, mo, refresh, settings):
    refresh  # noqa: B018
    try:
        runs = list_run_checkpoints(settings["checkpoint"]["repo_id"], settings["checkpoint"]["revision"])
        runs_error = None
    except Exception as exc:
        runs, runs_error = {}, f"{type(exc).__name__}: {exc}"
    run_choice = mo.ui.dropdown(options=list(runs), value=next(iter(runs), None), label="run")
    mo.vstack(
        [
            mo.md(
                f"{len(runs)} run(s) with scheduled checkpoints."
                + (f" Could not list: {runs_error}" if runs_error else "")
            ),
            run_choice,
        ]
    )
    return run_choice, runs


@app.cell
def _(mo):
    watch_cache = {}  # filename -> summary row; survives refreshes because this cell does not depend on them
    return (watch_cache,)


@app.cell
def _(
    download_checkpoint,
    ins,
    last_tiles_psnr,
    load_model,
    mo,
    plots,
    run_choice,
    runs,
    settings,
    state_energy,
    state_statistics,
    tile_psnr,
    trace,
    trace_model,
    watch_cache,
):
    import matplotlib.pyplot as plt

    mo.stop(run_choice.value is None, mo.md("_No scheduled checkpoints found yet._"))
    _last_n = ins["eval_last_tiles"]
    _last_key = f"psnr_last{_last_n}"
    _rows = []
    _latest = None
    for _step, _filename in runs[run_choice.value]:
        if _filename not in watch_cache:
            _m, _meta = load_model(
                download_checkpoint(_filename, settings["checkpoint"]["repo_id"], settings["checkpoint"]["revision"])
            )
            _tr = trace_model(_m, trace.tiles, ins["batch_size"])
            _steps = tuple(t for t in ins["state_steps"] if t <= _tr.states.shape[1])
            _stats = state_statistics(_tr, _m.cfg.topk_ks, _steps)
            _energy_steps = tuple(t for t in ins["energy_steps"] if t <= _tr.states.shape[1])
            watch_cache[_filename] = {
                "step": _step,
                "stats": _stats,
                "curves": tile_psnr(_tr),
                "last_psnr": last_tiles_psnr(_tr, _last_n),
                "trace": _tr,
                "steps": _steps,
                "energy": [state_energy(_m, _tr, t) for t in _energy_steps],
            }
        _entry = watch_cache[_filename]
        _latest = _entry
        _row = {"step": _step}
        for _label, _mm in _entry["stats"]["pooled"].items():
            for _key in ("mean", "std", "skewness", "excess_kurtosis"):
                _row[f"{_label}/{_key}"] = _mm[_key]
        for _name, _vals in _entry["curves"].items():
            _row[f"psnr/{_name}"] = _vals[-1]
        for _name, _value in _entry["last_psnr"].items():
            _row[f"{_last_key}/{_name}"] = _value
        for _name, _u in _entry["stats"]["usage"].items():
            _row[f"dead/{_name}"] = _u["dead_share"]
        _rows.append(_row)
    _rows.sort(key=lambda r: r["step"])
    _xs = [max(r["step"], 1) for r in _rows]
    _fig, _axes = plt.subplots(3, 2, figsize=(11, 9))
    for _label in ("raw", "normed"):
        _axes[0, 0].plot(_xs, [r[f"{_label}/mean"] for r in _rows], marker="o", label=_label)
        _axes[0, 1].plot(_xs, [r[f"{_label}/skewness"] for r in _rows], marker="o", label=f"{_label} skewness")
        _axes[0, 1].plot(
            _xs, [r[f"{_label}/excess_kurtosis"] for r in _rows], marker="s", ls="--", label=f"{_label} excess kurtosis"
        )
    for _key in _rows[0]:
        if _key.startswith("psnr_last"):
            _axes[1, 0].plot(_xs, [r[_key] for r in _rows], marker="o", label=_key.split("/", 1)[1])
        elif _key.startswith("psnr/"):
            _axes[1, 1].plot(_xs, [r[_key] for r in _rows], marker="o", label=_key.split("/", 1)[1])
        elif _key.startswith("dead/"):
            _axes[2, 0].plot(_xs, [r[_key] for r in _rows], marker="o", label=_key.split("/", 1)[1])
    _axes[2, 1].axis("off")
    for _ax, _title in zip(
        _axes.flat,
        (
            "state mean",
            "state skewness and excess kurtosis",
            f"last-{_last_n} PSNR (dB)",
            "tile-16 PSNR (dB)",
            "dead-latent share",
            "",
        ),
        strict=True,
    ):
        if not _title:
            continue
        _ax.set_xscale("log")
        _ax.set_xlabel("step")
        _ax.set_title(_title)
        _ax.grid(alpha=0.3)
        _ax.legend(fontsize=8)
    _fig.tight_layout()
    _table = (
        "| step | raw mean | raw skew | normed mean | normed skew | normed kurtosis | "
        f"last-{_last_n} PSNR lossless | PSNR lossless | dead k128 |\n"
    )
    _table += "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    _table += "\n".join(
        f"| {r['step']} | {r['raw/mean']:.4f} | {r['raw/skewness']:.3f} | {r['normed/mean']:.4f} | "
        f"{r['normed/skewness']:.3f} | {r['normed/excess_kurtosis']:.3f} | {r[f'{_last_key}/lossless']:.2f} | "
        f"{r['psnr/lossless']:.2f} | {r.get('dead/k128', float('nan')):.1%}"
        for r in _rows
    )
    mo.vstack(
        [
            mo.md(f"**{len(_rows)} checkpoint(s)** of `{run_choice.value}`; newest at step {_latest['step']}."),
            mo.md(_table),
            _fig,
            mo.md(f"### Newest checkpoint (step {_latest['step']})"),
            plots.gallery_branches(_latest["trace"], ins["gallery_images"]),
            plots.gallery_last_tiles(_latest["trace"], ins["gallery_images"], _last_n),
            plots.state_energy_figure(_latest["energy"], ins["energy_images"]),
            plots.state_histograms(_latest["trace"], _latest["steps"]),
            plots.psnr_figure(_latest["curves"]),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
