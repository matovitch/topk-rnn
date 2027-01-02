# topk-rnn

A recurrent model that predicts the next chunk of a signal, with a top-k-shaped latent state used as working memory. The first experiment reads 64×64 grayscale images from downsampled ImageNet as sequences of 16 Hilbert-ordered tiles and predicts the next tile.

**Status: early scaffold, not trained.** Grayscale ImageNet preparation and loading are implemented.

See [docs/DESIGN.md](docs/DESIGN.md) for the planned experiment.

## Usage

```bash
pixi install                 # GPU environment, as in lpap_v3
pixi run train               # reads configs/default.toml
pixi run smoke               # tiny run on synthetic random data

pixi install -e cpu          # or a CPU-only environment
pixi run -e cpu smoke
pixi run -e cpu test
pixi run -e cpu lint
```

Override config values with, for example:

```bash
pixi run train --set train.batch_size=64
```

Much of the generic code is ported from lpap_v3; each ported file names its origin.

## Data

Prepare the full grayscale dataset (train, validation and test; about 5.9 GB):

```bash
pixi run prepare-data --output data/imagenet64
```

This writes uint8 (N, 64, 64) arrays, separate int16 labels, a SHA-256 manifest and a dataset card.
Settings are in the [data] section of configs/default.toml. ImageNet data must remain private.

In a molab notebook, install the package with "pip install -e ." and set HF_TOKEN to a token that can read
the private dataset:

```python
import os
from dataclasses import replace

from topk_rnn.config import load_config
from topk_rnn.imagenet import load_imagenet

config = replace(load_config().data, path="/tmp/topk-rnn/imagenet64")
train = load_imagenet(config, split="train", token=os.environ.get("HF_TOKEN"))
batch = train[[0, 1, 2]]  # (3, 16, 256), float32 pixels in [0, 1]
```

Only the requested split is downloaded. To train on molab, pass
--set data.path=/tmp/topk-rnn/imagenet64 to the training command.
