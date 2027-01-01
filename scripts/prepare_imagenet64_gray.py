"""Download downsampled ImageNet 64×64 and prepare grayscale arrays, a manifest and a dataset card."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from topk_rnn.config import DEFAULT_CONFIG, Config, load_config
from topk_rnn.imagenet import MANIFEST, SPLITS
from topk_rnn.imagenet_convert import convert_parquet

CARD_TEMPLATE = """---
license: other
license_name: imagenet-agreement
license_link: https://image-net.org/download.php
pretty_name: ImageNet 64x64 grayscale
---

# ImageNet 64×64 grayscale

Private research copy for [topk-rnn](https://github.com/matovitch/topk-rnn). Do not make this dataset public or redistribute it.

Source: [{dataset}](https://huggingface.co/datasets/{dataset}/tree/{revision}) at revision {revision},
a downsampled repack of [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k).
Each image was converted with Pillow convert("L"). The original splits and row order are preserved.

| Split | Images | Shards |
|---|---:|---:|
{rows}

- <split>/images-*.npy: uint8 arrays of shape (N, 64, 64), readable with numpy.load(path, mmap_mode="r").
- <split>/labels-*.npy: matching int16 class labels, when available in the source.
- manifest.json: image counts, shapes, dtypes, source revision and SHA-256 checksums.

Usage:

```python
import os
from dataclasses import replace

from topk_rnn.config import load_config
from topk_rnn.imagenet import load_imagenet

config = replace(load_config().data, path="/tmp/topk-rnn/imagenet64")
train = load_imagenet(config, split="train", token=os.environ.get("HF_TOKEN"))
batch = train[[0, 1, 2]]  # (3, 16, 256), float32 in [0, 1]
```

## License and terms

ImageNet Terms of Access: https://image-net.org/download.php and https://huggingface.co/datasets/ILSVRC/imagenet-1k.
The data may be used only for non-commercial research and educational purposes. It is provided without warranties.
Access may be given to research associates and colleagues only if they first agree to be bound by the same terms.
Individual images remain subject to their original copyright. This derived copy is kept private to comply with these restrictions.
"""


def dataset_card(manifest: dict[str, Any]) -> str:
    source = manifest["source"]
    rows = "\n".join(
        f"| {split} | {entry['count']:,} | {len(entry['shards'])} |" for split, entry in manifest["splits"].items()
    )
    return CARD_TEMPLATE.format(dataset=source["dataset"], revision=source["revision"], rows=rows)


def prepare(config: Config, output: Path) -> dict[str, Any]:
    cfg = config.data
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose a new output directory")
    api = HfApi(token=False)
    info = api.dataset_info(cfg.source_repo_id, revision=cfg.source_revision)
    revision = info.sha
    if not revision:
        raise RuntimeError(f"could not resolve revision of {cfg.source_repo_id}")
    files: dict[str, list[str]] = {split: [] for split in SPLITS}
    for sibling in info.siblings or []:
        name = PurePosixPath(sibling.rfilename)
        split = name.name.split("-", 1)[0]
        if name.suffix == ".parquet" and split in files:
            files[split].append(str(name))
    for names in files.values():
        names.sort()
    missing = [split for split, names in files.items() if not names]
    if missing:
        raise RuntimeError(f"no parquet files found for splits {missing}")

    output.mkdir(parents=True, exist_ok=True)
    workers = cfg.workers or os.cpu_count() or 1
    manifest: dict[str, Any] = {
        "source": {"dataset": cfg.source_repo_id, "revision": revision, "files": files},
        "conversion": "PIL.Image.convert('L')",
        "dtype": "uint8",
        "splits": {},
    }
    started = time.perf_counter()
    with (
        tempfile.TemporaryDirectory(prefix=".imagenet64-", dir=output.parent) as tmp,
        ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool,
    ):
        for split in SPLITS:
            shards: list[dict[str, Any]] = []
            for name in files[split]:
                t0 = time.perf_counter()
                path = Path(
                    hf_hub_download(
                        cfg.source_repo_id,
                        name,
                        repo_type="dataset",
                        revision=revision,
                        local_dir=tmp,
                        token=False,
                    )
                )
                t1 = time.perf_counter()
                converted = convert_parquet(
                    path,
                    output,
                    split,
                    len(shards),
                    pool,
                    images_per_shard=cfg.images_per_shard,
                    batch_size=cfg.decode_batch_size,
                    workers=workers,
                    source_name=name,
                )
                path.unlink()
                shards.extend(converted)
                count = sum(shard["images"]["shape"][0] for shard in converted)
                print(
                    f"{name}: {count} images, download {t1 - t0:.1f}s, conversion {time.perf_counter() - t1:.1f}s",
                    flush=True,
                )
            manifest["splits"][split] = {
                "count": sum(shard["images"]["shape"][0] for shard in shards),
                "shards": shards,
            }
    manifest["total_bytes"] = sum(
        item["bytes"] for entry in manifest["splits"].values() for shard in entry["shards"] for item in shard.values()
    )
    (output / "README.md").write_text(dataset_card(manifest))
    temporary = output / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output / MANIFEST)
    print(f"Prepared {output} in {time.perf_counter() - started:.1f}s", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", type=Path, help="output directory; defaults to data.path")
    args = parser.parse_args()
    config = load_config(args.config)
    prepare(config, (args.output or Path(config.data.path)).expanduser())


if __name__ == "__main__":
    main()
