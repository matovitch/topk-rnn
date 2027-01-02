import hashlib
import io
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from topk_rnn.data import Sampler
from topk_rnn.hilbert import image_to_tiles, tiles_to_image
from topk_rnn.imagenet import ImageNetGray, load_imagenet
from topk_rnn.imagenet_convert import convert_parquet, decode_images


def encode(image: Image.Image) -> dict:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"bytes": buffer.getvalue(), "path": None}


@pytest.fixture
def prepared(tmp_path: Path):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(7, 64, 64, 3), dtype=np.uint8)
    images = [Image.fromarray(array) for array in rgb]
    parquet = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([{"image": encode(im), "label": i} for i, im in enumerate(images)]), parquet)
    root = tmp_path / "prepared"
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        shards = convert_parquet(
            parquet,
            root,
            "train",
            0,
            pool,
            images_per_shard=3,
            batch_size=2,
            workers=2,
            source_name="train.parquet",
        )
    manifest = {"splits": {"train": {"count": len(images), "shards": shards}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    gray = np.stack([np.asarray(im.convert("L")) for im in images])
    return root, gray, shards


def test_conversion_and_memmap_loading(prepared) -> None:
    root, gray, shards = prepared
    assert [s["images"]["shape"] for s in shards] == [[3, 64, 64], [3, 64, 64], [1, 64, 64]]
    labels = []
    for shard in shards:
        for info in shard.values():
            assert hashlib.sha256((root / info["path"]).read_bytes()).hexdigest() == info["sha256"]
        labels.extend(np.load(root / shard["labels"]["path"]).tolist())
        assert shard["labels"]["dtype"] == "int16"
    assert labels == list(range(7))

    dataset = ImageNetGray(root, "train")
    assert len(dataset) == 7
    assert all(isinstance(shard, np.memmap) and not shard.flags.writeable for shard in dataset.shards)
    expected = image_to_tiles(torch.from_numpy(gray.astype(np.float32) / 255.0))
    indices = [6, 0, 3, 2, 3]
    batch = dataset[indices]
    assert batch.shape == (5, 16, 256) and batch.dtype == torch.float32
    torch.testing.assert_close(batch, expected[indices])
    torch.testing.assert_close(dataset[4], expected[4])
    np.testing.assert_allclose(tiles_to_image(dataset[:3]).numpy(), gray[:3] / 255.0, atol=1e-6)
    assert dataset[[]].shape == (0, 16, 256)
    with pytest.raises(IndexError):
        dataset[7]


def test_download_and_training_sampler(prepared, tiny_config, monkeypatch, tmp_path) -> None:
    import shutil

    import huggingface_hub

    root, _, _ = prepared
    destination = tmp_path / "downloaded"
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        shutil.copytree(root, kwargs["local_dir"], dirs_exist_ok=True)
        return str(kwargs["local_dir"])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    config = replace(tiny_config, data=replace(tiny_config.data, source="imagenet", path=str(destination)))
    load_imagenet(config.data, token="test-token")
    assert len(calls) == 1
    assert calls[0]["repo_id"] == config.data.repo_id
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["token"] == "test-token"

    sampler = Sampler(config)
    batch = sampler.next()
    assert batch.shape == (config.train.batch_size, 16, 256)
    assert len(calls) == 1  # Existing local data is reused.


@pytest.mark.parametrize("bad", [encode(Image.new("RGB", (32, 64)))["bytes"], None, b"not an image"])
def test_anomalies_raise(bad) -> None:
    with pytest.raises(ValueError):
        decode_images([bad])
