# topk-rnn

A recurrent model that predicts the next chunk of a signal, with a top-k-shaped latent state used as working memory. The first experiment reads 64×64 grayscale images from downsampled ImageNet as sequences of 16 Hilbert-ordered tiles and predicts the next tile.

**Status: early scaffold, not trained.** Only synthetic random data works so far; ImageNet preparation comes next.

See [docs/DESIGN.md](docs/DESIGN.md) for the planned experiment.

## Usage

```bash
pixi install                 # GPU environment, as in lpap_v3
pixi run train               # reads configs/default.toml (ImageNet loader not implemented yet)
pixi run smoke               # tiny run on synthetic random data

pixi install -e cpu          # or a CPU-only environment
pixi run -e cpu smoke
pixi run -e cpu test
pixi run -e cpu lint
```

Override config values with, for example:

```bash
pixi run train --set train.batch_size=64 --set model.use_position=false
```

Much of the generic code is ported from lpap_v3; each ported file names its origin.
