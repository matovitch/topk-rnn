"""Storage and memory-mapped loading of prepared grayscale ImageNet 64×64."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from topk_rnn.config import DataConfig
from topk_rnn.hilbert import SIDE, image_to_tiles

MANIFEST = "manifest.json"
SPLITS = ("train", "validation", "test")


class ImageNetGray:
    """Read shards written by scripts/prepare_imagenet64_gray.py without loading them into memory."""

    def __init__(self, root: str | Path, split: str = "train") -> None:
        root = Path(root)
        manifest = json.loads((root / MANIFEST).read_text())
        if split not in manifest["splits"]:
            raise ValueError(f"unknown split {split!r}; expected one of {list(manifest['splits'])}")
        entry = manifest["splits"][split]
        self.shards: list[np.ndarray] = []
        for shard in entry["shards"]:
            info = shard["images"]
            array = np.load(root / info["path"], mmap_mode="r", allow_pickle=False)
            if (
                list(array.shape) != info["shape"]
                or array.dtype != np.uint8
                or array.ndim != 3
                or array.shape[1:] != (SIDE, SIDE)
            ):
                raise ValueError(f"unexpected array in {root / info['path']}")
            self.shards.append(array)
        self.offsets = np.cumsum([0] + [len(array) for array in self.shards])
        if int(self.offsets[-1]) != entry["count"]:
            raise ValueError(f"image count does not match the manifest for split {split!r}")

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, indices: int | slice | list[int] | np.ndarray | torch.Tensor) -> torch.Tensor:
        """Return float32 Hilbert-tiled images in [0, 1], shaped (B, 16, 256), or (16, 256) for one index."""
        if isinstance(indices, slice):
            indices = np.arange(len(self))[indices]
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().numpy()
        idx = np.asarray(indices)
        if idx.size == 0:
            idx = idx.astype(np.int64)
        if idx.dtype.kind not in "iu":
            raise TypeError("indices must be integers")
        scalar = idx.ndim == 0
        idx = np.atleast_1d(idx)
        if idx.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        if np.any(idx < 0) or np.any(idx >= len(self)):
            raise IndexError("image index out of range")
        images = np.empty((len(idx), SIDE, SIDE), dtype=np.uint8)
        which = np.searchsorted(self.offsets, idx, side="right") - 1
        for s in np.unique(which):
            mask = which == s
            images[mask] = self.shards[int(s)][idx[mask] - self.offsets[int(s)]]
        tiles = image_to_tiles(torch.from_numpy(images).float().div_(255.0))
        return tiles[0] if scalar else tiles


def load_imagenet(config: DataConfig, split: str = "train", token: str | None = None) -> ImageNetGray:
    """Open a local split, downloading it into config.path if it is missing. Token defaults to HF_TOKEN."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    root = Path(config.path).expanduser()
    manifest_path = root / MANIFEST
    missing = not manifest_path.exists()
    if not missing:
        manifest = json.loads(manifest_path.read_text())
        missing = any(not (root / shard["images"]["path"]).exists() for shard in manifest["splits"][split]["shards"])
    if missing:
        from huggingface_hub import snapshot_download

        root.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=config.repo_id,
            repo_type="dataset",
            revision=config.revision,
            local_dir=root,
            allow_patterns=[MANIFEST, f"{split}/images-*.npy"],
            token=token,
        )
    return ImageNetGray(root, split)
