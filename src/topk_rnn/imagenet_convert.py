"""Convert ImageNet 64×64 parquet files to sharded grayscale uint8 arrays."""

from __future__ import annotations

import hashlib
import io
from collections import deque
from concurrent.futures import Executor, Future
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SIDE = 64


def decode_images(images: list[bytes | None]) -> np.ndarray:
    out = np.empty((len(images), SIDE, SIDE), dtype=np.uint8)
    for i, data in enumerate(images):
        try:
            if data is None:
                raise ValueError("missing image bytes")
            with Image.open(io.BytesIO(data)) as image:
                if image.size != (SIDE, SIDE):
                    raise ValueError(f"expected {SIDE}×{SIDE} image, got {image.size[0]}×{image.size[1]}")
                out[i] = np.asarray(image.convert("L"), dtype=np.uint8)
        except Exception as err:
            raise ValueError(f"batch item {i}: {err}") from err
    return out


def file_info(root: Path, path: Path, array: np.ndarray) -> dict[str, Any]:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "path": path.relative_to(root).as_posix(),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "bytes": path.stat().st_size,
        "sha256": digest,
    }


def convert_parquet(
    path: Path,
    root: Path,
    split: str,
    first_shard: int,
    pool: Executor,
    *,
    images_per_shard: int,
    batch_size: int,
    workers: int,
    source_name: str,
) -> list[dict[str, Any]]:
    """Write one parquet file, preserving row order, and return its manifest entries."""
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    has_labels = "label" in parquet.schema_arrow.names
    (root / split).mkdir(parents=True, exist_ok=True)
    columns = ["image", "label"] if has_labels else ["image"]
    batches = parquet.iter_batches(batch_size=batch_size, columns=columns)

    shards: list[dict[str, Any]] = []
    image_array: Any = None
    label_array: Any = None
    image_path = label_path = root
    position = 0
    submitted = 0
    pending: deque[tuple[int, np.ndarray | None, Future[np.ndarray]]] = deque()

    def fill() -> None:
        nonlocal submitted
        while len(pending) < 2 * workers:
            batch = next(batches, None)
            if batch is None:
                return
            images = batch.column(0).field("bytes").to_pylist()
            labels = None
            if has_labels:
                column = batch.column(1)
                if column.null_count:
                    raise ValueError(f"{source_name}: missing labels starting at row {submitted}")
                labels = np.asarray(column.to_numpy(zero_copy_only=False))
                limits = np.iinfo(np.int16)
                if labels.size and (labels.min() < limits.min or labels.max() > limits.max):
                    raise ValueError(f"{source_name}: labels outside int16 range starting at row {submitted}")
                labels = labels.astype(np.int16)
            pending.append((submitted, labels, pool.submit(decode_images, images)))
            submitted += len(images)

    def finish() -> None:
        nonlocal image_array, label_array
        image_array.flush()
        entry = {"images": file_info(root, image_path, image_array)}
        if label_array is not None:
            label_array.flush()
            entry["labels"] = file_info(root, label_path, label_array)
        shards.append(entry)
        image_array = label_array = None

    fill()
    while pending:
        offset, labels, future = pending.popleft()
        try:
            decoded = future.result()
        except ValueError as err:
            for _, _, other in pending:
                other.cancel()
            raise ValueError(f"{source_name}, rows starting at {offset}: {err}") from err
        fill()
        start = 0
        while start < len(decoded):
            if image_array is None:
                number = first_shard + len(shards)
                size = min(images_per_shard, total - position)
                image_path = root / split / f"images-{number:05d}.npy"
                image_array = np.lib.format.open_memmap(image_path, mode="w+", dtype=np.uint8, shape=(size, SIDE, SIDE))
                if has_labels:
                    label_path = root / split / f"labels-{number:05d}.npy"
                    label_array = np.lib.format.open_memmap(label_path, mode="w+", dtype=np.int16, shape=(size,))
            local = position % images_per_shard
            count = min(len(decoded) - start, len(image_array) - local)
            image_array[local : local + count] = decoded[start : start + count]
            if label_array is not None:
                label_array[local : local + count] = labels[start : start + count]
            start += count
            position += count
            if local + count == len(image_array):
                finish()
    if position != total:
        raise ValueError(f"{source_name}: read {position} images, expected {total}")
    return shards
