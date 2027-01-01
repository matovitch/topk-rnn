"""Synthetic data for smoke tests; real ImageNet loading is still to be written."""

from __future__ import annotations

import torch

from topk_rnn.config import Config
from topk_rnn.hilbert import SIDE, image_to_tiles


def random_batch(config: Config, generator: torch.Generator) -> torch.Tensor:
    """Random images in [0, 1], converted to (B, 16, 256) tiles."""
    images = torch.rand(config.train.batch_size, SIDE, SIDE, generator=generator)
    return image_to_tiles(images)


class Sampler:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.generator = torch.Generator(device="cpu").manual_seed(config.train.seed)
        if config.data.source != "synthetic":
            # TODO (data preparation): load the full downsampled ImageNet 64×64, converted to grayscale.
            # Storage format, splits and loader are still open; see docs/DESIGN.md.
            raise NotImplementedError(
                "ImageNet data loading is not implemented yet; use --smoke to run on synthetic random data"
            )

    def next(self) -> torch.Tensor:
        return random_batch(self.config, self.generator)
