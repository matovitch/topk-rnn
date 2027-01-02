import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Top-k RNN

    Initial notebook: next-tile prediction on grayscale ImageNet 64×64. Training runs only inside the training cell, and checkpoints are saved or uploaded only when you call the checkpoint function.

    ## 1. Setup
    """)

    return


@app.cell
def _():
    import importlib
    import importlib.metadata
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    TOPK_GIT_REF = "data-prep-imagenet64-gray"  # Switch to "main" after PR #1 is merged.
    FORCE_REINSTALL = False
    TOPK_GIT_URL = "https://github.com/matovitch/topk-rnn.git"

    root = Path("/tmp/topk-rnn")
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(root / "hf-cache"))
    source_dir = root / "source"
    if not (source_dir / ".git").is_dir():
        source_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(source_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(source_dir), "fetch", "-q", "--depth", "1", TOPK_GIT_URL, TOPK_GIT_REF], check=True
    )
    subprocess.run(["git", "-C", str(source_dir), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    source_commit = subprocess.check_output(["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True).strip()

    try:
        _installed = importlib.metadata.distribution("topk-rnn")
        _direct = _installed.read_text("direct_url.json") or ""
    except importlib.metadata.PackageNotFoundError:
        _direct = ""
    _install = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    if FORCE_REINSTALL or source_dir.resolve().as_uri() not in _direct:
        subprocess.run([*_install, "-e", str(source_dir)], check=True)
    if importlib.util.find_spec("matplotlib") is None:
        subprocess.run([*_install, "matplotlib"], check=True)
    for _name in [n for n in sys.modules if n == "topk_rnn" or n.startswith("topk_rnn.")]:
        del sys.modules[_name]
    importlib.invalidate_caches()
    # A newly installed editable package's .pth file is only read at kernel startup.
    _src = str(source_dir / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)
    print(f"topk-rnn @ {TOPK_GIT_REF} ({source_commit[:8]})")

    return (
        Path,
        importlib,
        os,
        root,
        source_commit,
        source_dir,
        subprocess,
        sys,
    )


@app.cell
def _(importlib, source_commit, sys):
    import json
    import time
    import tomllib
    from dataclasses import replace
    from datetime import UTC, datetime

    import huggingface_hub
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from topk_rnn.checkpoint_schedule import CheckpointUploader
    from topk_rnn.config import load_config
    from topk_rnn.hilbert import image_to_tiles, tile_indices, tiles_to_image
    from topk_rnn.imagenet import MANIFEST, ImageNetGray
    from topk_rnn.losses import next_tile_loss, next_tile_targets, psnr
    from topk_rnn.model import TopKRNN
    from topk_rnn.runtime.config import to_dict
    from topk_rnn.runtime.optim import learning_rate
    from topk_rnn.train import build_optimizer, save_checkpoint, train_step

    # Reference the install cell so a reinstall reloads this cell's imports.
    assert source_commit
    environment = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "marimo": importlib.metadata.version("marimo"),
        "topk-rnn": f"{importlib.metadata.version('topk-rnn')} ({source_commit[:8]})",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none — CPU only",
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        if torch.cuda.is_available()
        else None,
        "cuda": torch.version.cuda if torch.cuda.is_available() else "not used",
    }
    environment  # noqa: B018

    return (
        ImageNetGray,
        MANIFEST,
        TopKRNN,
        UTC,
        build_optimizer,
        tile_indices,
        datetime,
        huggingface_hub,
        image_to_tiles,
        json,
        learning_rate,
        load_config,
        next_tile_loss,
        next_tile_targets,
        np,
        plt,
        psnr,
        replace,
        CheckpointUploader,
        save_checkpoint,
        tiles_to_image,
        time,
        to_dict,
        tomllib,
        torch,
        train_step,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Config

    Change the notebook variables below; `configs/default.toml` stays unchanged. For a smaller, faster CPU test, set `d_state`, for example to 128. If it is 512 or less, `d_ff` and the top-k values are scaled down proportionally so the branches remain valid.
    """)

    return


@app.cell
def _(load_config, replace, root, source_dir, to_dict, torch):
    base_config = load_config(source_dir / "configs" / "default.toml")

    # Overrides
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # or torch.device("cpu")
    batch_size = base_config.train.batch_size if device.type == "cuda" else 4
    steps = 200
    prefix_mode = base_config.train.prefix_mode  # "sampled" or "all"
    d_state = None  # None keeps the model from configs/default.toml.
    log_every = 10
    max_minutes = 30  # Stop the interactive training cell after this many minutes.

    config = load_config(
        source_dir / "configs" / "default.toml",
        {
            "train.batch_size": batch_size,
            "train.prefix_mode": prefix_mode,
            "train.device": str(device),
            "train.warmup_steps": min(base_config.train.warmup_steps, max(1, steps // 10)),
            "run.steps": steps,
            "run.log_every": log_every,
            "run.output_dir": str(root / "runs"),
            "data.path": str(root / "imagenet64-gray"),
        },
    )

    if d_state is not None:
        _m = config.model
        if d_state <= max(_m.topk_ks):
            _ratio = d_state / _m.d_state
            _ks = tuple(max(1, round(k * _ratio)) for k in _m.topk_ks)
            _model = replace(config.model, d_state=d_state, d_ff=max(1, round(_m.d_ff * _ratio)), topk_ks=_ks)
            _monitor = tuple(
                _ks[_m.topk_ks.index(k)] if k in _m.topk_ks else min(k, d_state) for k in config.train.monitor_ks
            )
            config = replace(config, train=replace(config.train, monitor_ks=_monitor))
        else:
            _model = replace(_m, d_state=d_state)
        config = replace(config, model=_model)

    to_dict(config)

    return config, device, max_minutes


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Data

    The dataset is private. Provide `HF_TOKEN` in the notebook kernel's environment, or set `[huggingface].token` in a local gitignored `secrets.toml`. Never paste a token into a notebook cell.
    """)

    return


@app.cell
def _(MANIFEST, Path, config, json, os, source_dir, tomllib):
    # Token lookup adapted from lpap_v3 src/lpap/runtime/hub.py
    def load_hf_token() -> str | None:
        """Return HF_TOKEN from the environment or [huggingface].token in secrets.toml."""
        _env = os.environ.get("HF_TOKEN")
        if _env:
            return _env
        for _path in dict.fromkeys([Path.cwd() / "secrets.toml", source_dir / "secrets.toml"]):
            if _path.is_file():
                try:
                    _data = tomllib.loads(_path.read_text())
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                _token = _data.get("huggingface", {}).get("token")
                if isinstance(_token, str) and _token.strip():
                    return _token.strip()
        return None

    def dataset_problem() -> str | None:
        _root = Path(config.data.path)
        _manifest = _root / MANIFEST
        if not _manifest.is_file():
            return "manifest.json is missing"
        _data = json.loads(_manifest.read_text())
        _missing = []
        for _split in ("train", "validation"):
            for _shard in _data.get("splits", {}).get(_split, {}).get("shards", []):
                _info = _shard["images"]
                _path = _root / _info["path"]
                if not _path.is_file() or _path.stat().st_size != _info["bytes"]:
                    _missing.append(_info["path"])
            if not _data.get("splits", {}).get(_split, {}).get("shards"):
                _missing.append(f"{_split} split")
        return f"missing or incomplete files: {', '.join(_missing)}" if _missing else None

    return dataset_problem, load_hf_token


@app.cell
def _(
    ImageNetGray,
    MANIFEST,
    Path,
    config,
    dataset_problem,
    huggingface_hub,
    load_hf_token,
    mo,
):
    _data_dir = Path(config.data.path)
    data_error = dataset_problem()
    if data_error:
        _token = load_hf_token()
        if not _token:
            data_error = "No Hugging Face token found. Set HF_TOKEN in the environment, then rerun this cell."
        else:
            try:
                _data_dir.mkdir(parents=True, exist_ok=True)
                huggingface_hub.snapshot_download(
                    repo_id=config.data.repo_id,
                    repo_type="dataset",
                    revision=config.data.revision,
                    local_dir=_data_dir,
                    allow_patterns=[MANIFEST, "train/images-*.npy", "validation/images-*.npy"],
                    token=_token,
                )
                data_error = dataset_problem()
            except (OSError, huggingface_hub.errors.HfHubHTTPError) as _exc:
                data_error = f"Dataset download failed ({type(_exc).__name__}): {_exc}"
        del _token

    train_data = ImageNetGray(_data_dir, "train") if not data_error else None
    val_data = ImageNetGray(_data_dir, "validation") if not data_error else None
    if data_error:
        data_view = mo.callout(mo.md(f"**Dataset unavailable:** {data_error}"), kind="warn")
    else:
        assert train_data is not None and val_data is not None
        _rows = [
            f"| {_name} | {len(_ds):,} | ({len(_ds)}, 64, 64) | {_ds.shards[0].dtype} | {len(_ds.shards)} |"
            for _name, _ds in (("train", train_data), ("validation", val_data))
        ]
        data_view = mo.md(
            "Memory-mapped arrays:\n\n| split | images | shape | dtype | shards |\n|---|---:|---|---|---:|\n"
            + "\n".join(_rows)
        )
    data_view  # noqa: B018

    return train_data, val_data


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Hilbert tiling check

    Each image is split into 16 tiles of 16×16 pixels. The middle row shows those tiles in the order the model reads them, left to right and top to bottom; the bottom row puts them back into images.
    """)

    return


@app.cell
def _(image_to_tiles, mo, np, plt, tile_indices, tiles_to_image, torch, train_data):
    mo.stop(train_data is None, mo.md("_The tiling check will run once the dataset is available._"))
    assert train_data is not None
    sample_images = np.array(train_data.shards[0][:4], copy=True)
    sample_tiles = image_to_tiles(torch.from_numpy(sample_images).float().div(255.0))
    sample_restored = tiles_to_image(sample_tiles)
    assert np.array_equal(sample_restored.mul(255).round().to(torch.uint8).numpy(), sample_images), (
        "Hilbert round trip changed the images"
    )
    assert torch.equal(train_data[: len(sample_images)], sample_tiles)

    # Lay out 16 patches in sequence order, each shown as it sits in the image (chunks keep their orientation).
    _indices = tile_indices()
    _ordered = torch.empty(sample_images.shape, dtype=torch.float32)
    for _tile in range(16):
        _ys, _xs = _indices[_tile] // 64, _indices[_tile] % 64
        _row, _col = divmod(_tile, 4)
        _ordered[:, _row * 16 + _ys - _ys.min(), _col * 16 + _xs - _xs.min()] = sample_tiles[:, _tile]

    _n = len(sample_images)
    _fig, _axes = plt.subplots(3, _n, figsize=(2.4 * _n, 7.2), squeeze=False)
    for _i in range(_n):
        for _r, _image in enumerate([sample_images[_i] / 255.0, _ordered[_i].numpy(), sample_restored[_i].numpy()]):
            _axes[_r, _i].imshow(_image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            _axes[_r, _i].set_xticks([])
            _axes[_r, _i].set_yticks([])
    for _r, _label in enumerate(["Original", "Hilbert tiles", "Reassembled"]):
        _axes[_r, 0].set_ylabel(_label)
    _fig.tight_layout()
    mo.vstack([mo.md("**Exact round trip confirmed** for all displayed samples."), _fig])

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. Model
    """)

    return


@app.cell
def _(CheckpointUploader, TopKRNN, build_optimizer, config, device, load_hf_token, torch):
    torch.manual_seed(config.train.seed)
    model = TopKRNN(config.model).to(device)
    optimizer = build_optimizer(model, config)
    checkpoint_uploader = CheckpointUploader(config.checkpoint, config.run.name, config.run.output_dir, load_hf_token())
    training_state = {
        "step": 0,
        "history": [],
        "data_rng": torch.Generator(device="cpu").manual_seed(config.train.seed),
        "prefix_rng": torch.Generator(device="cpu").manual_seed(config.train.seed + 1),
    }
    parameter_count = sum(p.numel() for p in model.parameters())
    print(
        f"TopKRNN on {device}: {parameter_count:,} parameters ({sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable)"
    )

    return checkpoint_uploader, model, optimizer, training_state


@app.cell
def _(
    config,
    device,
    mo,
    model,
    next_tile_loss,
    next_tile_targets,
    np,
    torch,
    train_data,
):
    mo.stop(train_data is None, mo.md("_The forward/backward check will run once the dataset is available._"))
    assert train_data is not None
    model.train()
    model.zero_grad(set_to_none=True)
    _x = train_data[np.arange(min(2, config.train.batch_size, len(train_data)))].to(device)
    _lengths = torch.full((_x.shape[0],), config.model.num_tiles - 1, dtype=torch.long, device=device)
    _pred, _states = model(_x, _lengths)
    _loss, _branches = next_tile_loss(_pred, next_tile_targets(_x, _lengths))
    _loss.backward()
    assert torch.isfinite(_loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    print(f"Forward/backward OK on {device}; input {tuple(_x.shape)}, state {tuple(_states.shape)}")
    print({_name: round(_value.item(), 6) for _name, _value in _branches.items()})
    model.zero_grad(set_to_none=True)

    return


@app.cell
def _(
    Path,
    config,
    device,
    evaluate,
    importlib,
    json,
    np,
    psnr,
    root,
    subprocess,
    sys,
    training_state,
    val_data,
):
    # Optional notifications adapted from lpap_v3 src/lpap/runtime/notify.py.
    # tocsin is published as a conda package on prefix.dev/matovitch/tocsin.
    import hashlib as _hashlib
    import io as _io
    import math as _math
    import tarfile as _tarfile
    import urllib.request as _urllib
    import zipfile as _zipfile

    def install_tocsin():
        if importlib.util.find_spec("tocsin") is not None:
            return importlib.import_module("tocsin")
        _channel = "https://prefix.dev/matovitch/tocsin/noarch/"

        def fetch(name):
            with _urllib.urlopen(
                _urllib.Request(_channel + name, headers={"User-Agent": "topk-rnn"}), timeout=30
            ) as _response:
                return _response.read()

        _index = json.loads(fetch("repodata.json"))
        _packages = []
        for _name, _info in _index.get("packages.conda", {}).items():
            if _info.get("name") == "tocsin":
                _version = tuple(int(p) for p in _info["version"].split("."))
                if _version >= (0, 2, 0):
                    _packages.append((_version, _info.get("build_number", 0), _name, _info))
        _, _, _name, _info = max(_packages, key=lambda p: p[:2])
        _data = fetch(_name)
        if _hashlib.sha256(_data).hexdigest() != _info["sha256"]:
            raise RuntimeError("tocsin package checksum mismatch")
        if importlib.util.find_spec("zstandard") is None:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "zstandard"],
                check=True,
            )
            importlib.invalidate_caches()
        _zstd = importlib.import_module("zstandard")
        with _zipfile.ZipFile(_io.BytesIO(_data)) as _archive:
            _member = next(n for n in _archive.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst"))
            with _zstd.ZstdDecompressor().stream_reader(_io.BytesIO(_archive.read(_member))) as _reader:
                _tar_data = _reader.read()
        _target = root / "tocsin"
        _target.mkdir(parents=True, exist_ok=True)
        with _tarfile.open(fileobj=_io.BytesIO(_tar_data)) as _tar:
            for _entry in _tar.getmembers():
                _parts = Path(_entry.name).parts
                if _entry.isfile() and "site-packages" in _parts:
                    _relative = _parts[_parts.index("site-packages") + 1 :]
                    if _relative and _relative[0] == "tocsin" and ".." not in _relative:
                        _dest = _target.joinpath(*_relative)
                        _dest.parent.mkdir(parents=True, exist_ok=True)
                        with _tar.extractfile(_entry) as _file:
                            _dest.write_bytes(_file.read())
        if str(_target) not in sys.path:
            sys.path.insert(0, str(_target))
        importlib.invalidate_caches()
        return importlib.import_module("tocsin")

    try:
        tocsin_module = install_tocsin()
    except Exception as _exc:
        tocsin_module = None
        print(f"tocsin unavailable; notifications disabled ({type(_exc).__name__}).")

    def tile_baselines(split, count):
        _count = min(count, len(split))
        _sums = {"copy previous tile": 0.0, "mean gray (0.5)": 0.0}
        for _offset in range(0, _count, 128):
            _x = split[np.arange(_offset, min(_offset + 128, _count))]
            _sums["copy previous tile"] += (_x[:, -2] - _x[:, -1]).square().sum().item()
            _sums["mean gray (0.5)"] += (0.5 - _x[:, -1]).square().sum().item()
        _result = {}
        for _name, _sum in _sums.items():
            _mse = _sum / (_count * config.model.tile_dim)
            _result[_name] = {"mse": _mse, "psnr_db": psnr(_mse)}
        return _result

    validation_images = 4 if device.type == "cpu" else 256

    def notify_training(status, error_type=None):
        """Send one notification using TOML/environment config. Never raises."""
        try:
            if tocsin_module is None:
                return
            # TOCSIN_CONFIG, ./secrets.toml or ~/.config/tocsin.toml; environment variables take precedence.
            _client = tocsin_module.Tocsin.load(source="topk-rnn")
            if not _client.backends:
                return

            def clean(value):
                if isinstance(value, dict):
                    return {k: clean(v) for k, v in value.items()}
                if isinstance(value, float) and not _math.isfinite(value):
                    return None
                return value

            _history = training_state["history"]
            _last = _history[-1] if _history else {}
            _payload = {
                "project": "topk-rnn",
                "analyze": True,
                "run_name": config.run.name,
                "status": status,
                "steps": training_state["step"],
                "losses": {k.split("/", 1)[1]: v for k, v in _last.items() if k.startswith("loss/")},
                "dead_latent_shares": {k.split("/", 1)[1]: v for k, v in _last.items() if k.startswith("dead/")},
            }
            if error_type:
                _payload["error"] = error_type
            if status != "failed" and val_data is not None:
                try:
                    _validation = evaluate(val_data, validation_images)
                    _validation_baselines = tile_baselines(val_data, validation_images)
                    training_state["validation"] = {
                        "step": training_state["step"],
                        "results": _validation,
                        "baselines": _validation_baselines,
                    }
                    _payload["tile16_psnr"] = {k: v["psnr_db"] for k, v in _validation.items()}
                    _payload["baselines"] = {k: v["psnr_db"] for k, v in _validation_baselines.items()}
                    _payload["validation_images"] = min(validation_images, len(val_data))
                except Exception as _exc:
                    print(f"Notification evaluation failed ({type(_exc).__name__}).")
            _payload = clean(_payload)
            _client.send(
                f"topk-rnn {config.run.name}: {status}",
                json.dumps(_payload, allow_nan=False),
                priority=1 if status == "failed" else 0,
                data=_payload,
            )
        except Exception as _exc:
            print(f"tocsin notification failed ({type(_exc).__name__}).")

    return notify_training, tile_baselines, validation_images


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Training

    Press the button to run `steps` training steps in this notebook. Pressing it again continues from the current weights; rerun the model cell to start over.

    One tocsin notification is sent at the end of training, or on an error, when credentials are configured.
    Set TOCSIN_WEBHOOK_URL and TOCSIN_WEBHOOK_SECRET in the kernel environment, or use [webhook] in a local secrets.toml
    (or the file named by TOCSIN_CONFIG). Without credentials, no notification is sent.
    """)

    return


@app.cell
def _(mo):
    train_button = mo.ui.run_button(label="Run training")
    train_button  # noqa: B018

    return (train_button,)


@app.cell
def _(
    config,
    device,
    learning_rate,
    max_minutes,
    mo,
    model,
    notify_training,
    optimizer,
    plt,
    time,
    torch,
    train_button,
    train_data,
    checkpoint_uploader,
    train_step,
    training_state,
):
    mo.stop(not train_button.value, mo.md(f"_Press **Run training** to run {config.run.steps} steps._"))
    mo.stop(train_data is None, mo.md("**Cannot train:** the dataset is unavailable."))
    assert train_data is not None

    def plot_history(history):
        _steps = [h["step"] for h in history]
        _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for _key in history[0]:
            if _key.startswith("loss/"):
                _axes[0].plot(_steps, [h[_key] for h in history], label=_key.split("/", 1)[1])
            elif _key.startswith("dead/"):
                _axes[1].plot(_steps, [h[_key] for h in history], label=_key.split("/", 1)[1])
        _axes[0].set_title("Next-tile MSE")
        _axes[1].set_title("Dead-latent share per batch")
        _axes[1].set_ylim(0, 1.02)
        for _ax in _axes:
            _ax.set_xlabel("Step")
            _ax.grid(alpha=0.3)
            _ax.legend()
        _fig.tight_layout()
        return _fig

    _status, _error_type = "completed", None
    training_state.pop("validation", None)
    try:
        _history = training_state["history"]
        _start = time.monotonic()
        for _i in range(config.run.steps):
            _step = training_state["step"]
            _lr = learning_rate(config.train, _step, config.run.steps)
            for _group in optimizer.param_groups:
                _group["lr"] = _lr
            _idx = torch.randint(len(train_data), (config.train.batch_size,), generator=training_state["data_rng"])
            _metrics = train_step(model, optimizer, train_data[_idx].to(device), config, training_state["prefix_rng"])
            training_state["step"] = _step + 1
            _history.append({"step": _step + 1, "lr": _lr, **_metrics})
            checkpoint_uploader.maybe_save(_step + 1, model, optimizer, config)
            _timed_out = (time.monotonic() - _start) / 60 >= max_minutes
            if (_i + 1) % config.run.log_every == 0 or _i == 0 or _i + 1 == config.run.steps or _timed_out:
                print(
                    f"step {_step + 1:4d} | total {_metrics['loss']:.5f} | "
                    + " | ".join(
                        f"{_key} {_value:.4f}"
                        for _key, _value in _metrics.items()
                        if _key.startswith(("loss/", "dead/"))
                    ),
                    flush=True,
                )
            if _timed_out:
                print(f"Stopped after {max_minutes} minutes.")
                break
        print(f"{training_state['step']} total steps; this cell took {time.monotonic() - _start:.1f} s")
    except KeyboardInterrupt:
        _status = "interrupted"
        print("Training interrupted; current weights are kept in memory.")
    except Exception as _exc:
        _status, _error_type = "failed", type(_exc).__name__
        raise
    finally:
        notify_training(_status, _error_type)

    checkpoint_uploader.finish(training_state["step"], model, optimizer, config)
    training_summary = {"step": training_state["step"]}
    mo.vstack([plot_history(_history)]) if _history else mo.md("Training interrupted before the first step.")

    return (training_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Evaluation: tile 16 PSNR

    The model reads the first 15 tiles and predicts tile 16. PSNR is computed from the mean squared error over the same fixed validation slice, with predictions clamped to [0, 1].
    """)

    return


@app.cell
def _(config, device, mo, model, np, psnr, torch, val_data):
    mo.stop(val_data is None, mo.md("_Evaluation will run once the dataset is available._"))
    assert val_data is not None
    eval_batch_size = 4 if device.type == "cpu" else 32

    @torch.no_grad()
    def evaluate(split, count):
        _was_training = model.training
        model.eval()
        _sums = {}
        _count = min(count, len(split))
        try:
            for _offset in range(0, _count, eval_batch_size):
                _idx = np.arange(_offset, min(_offset + eval_batch_size, _count))
                _x = split[_idx].to(device)
                _lengths = torch.full((len(_idx),), config.model.num_tiles - 1, dtype=torch.long, device=device)
                _pred, _ = model(_x, _lengths)
                for _name, _value in _pred.items():
                    _error = (_value.float().clamp(0, 1) - _x[:, -1]).square()
                    _sums[_name] = _sums.get(_name, 0.0) + _error.sum().item()
        finally:
            model.train(_was_training)
        _elements = _count * config.model.tile_dim
        return {_name: {"mse": _sum / _elements, "psnr_db": psnr(_sum / _elements)} for _name, _sum in _sums.items()}

    return (evaluate,)


@app.cell
def _(
    evaluate,
    mo,
    tile_baselines,
    training_state,
    training_summary,
    val_data,
    validation_images,
):
    mo.stop(training_summary is None)
    _cached = training_state.get("validation")
    if _cached is not None and _cached["step"] == training_summary["step"]:
        _results = {**_cached["results"]}
        _baselines = _cached["baselines"]
    else:
        _results = evaluate(val_data, validation_images)
        _baselines = tile_baselines(val_data, validation_images)
    mo.md(
        f"Tile-16 PSNR on {min(validation_images, len(val_data))} validation images, after **{training_state['step']}** training steps.\n\n"
        + "| branch | MSE | PSNR (dB) |\n|---|---:|---:|\n"
        + "\n".join(
            f"| {_name} | {_v['mse']:.6f} | {_v['psnr_db']:.2f} |" for _name, _v in {**_results, **_baselines}.items()
        )
    )

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Checkpoints

    Nothing is saved or uploaded automatically. Call `save_and_upload_checkpoint()` in a new cell to save locally and upload to the **public** `matovitch/topk-rnn` model repo, or `save_and_upload_checkpoint(upload=False)` to save locally only.
    """)

    return


@app.cell
def _(
    Path,
    UTC,
    config,
    datetime,
    huggingface_hub,
    load_hf_token,
    model,
    optimizer,
    save_checkpoint,
    training_state,
):
    checkpoints_repo = "matovitch/topk-rnn"

    def save_and_upload_checkpoint(upload: bool = True) -> Path:
        """Save the current model and optimizer under /tmp/topk-rnn and optionally upload to Hugging Face."""
        _token = load_hf_token() if upload else None
        if upload and not _token:
            raise RuntimeError("No Hugging Face token found. Set HF_TOKEN, or call with upload=False.")
        _stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        _name = f"step-{training_state['step']:06d}-{_stamp}.pt"
        _path = save_checkpoint(
            Path(config.run.output_dir) / config.run.name / _name,
            model,
            optimizer,
            config,
            training_state["step"],
            training_state["prefix_rng"],
        )
        if upload:
            huggingface_hub.HfApi(token=_token).upload_file(
                path_or_fileobj=_path,
                path_in_repo=f"{config.run.name}/{_name}",
                repo_id=checkpoints_repo,
                repo_type="model",
                commit_message=f"Save {config.run.name} checkpoint at step {training_state['step']}",
            )
        print(f"Saved {_path}" + (f" and uploaded to https://huggingface.co/{checkpoints_repo}" if upload else ""))
        return _path

    return


if __name__ == "__main__":
    app.run()
