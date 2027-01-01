"""Training batches: prepared ImageNet images, or synthetic data for smoke tests."""

from __future__ import annotations

import torch

from topk_rnn.config import Config
from topk_rnn.hilbert import SIDE, image_to_tiles
from topk_rnn.imagenet import load_imagenet


def random_batch(config: Config, generator: torch.Generator) -> torch.Tensor:
    """Random images in [0, 1], converted to (B, 16, 256) tiles."""
    images = torch.rand(config.train.batch_size, SIDE, SIDE, generator=generator)
    return image_to_tiles(images)


class Sampler:
    """Uniform sampling with replacement from the training split."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.generator = torch.Generator(device="cpu").manual_seed(config.train.seed)
        self.dataset = None if config.data.source == "synthetic" else load_imagenet(config.data, split="train")
        if self.dataset is not None and len(self.dataset) == 0:
            raise ValueError("the training dataset is empty")

    def next(self) -> torch.Tensor:
        if self.dataset is None:
            return random_batch(self.config, self.generator)
        indices = torch.randint(len(self.dataset), (self.config.train.batch_size,), generator=self.generator)
        return self.dataset[indices]
