from pathlib import Path

import pytest
import torch
from torch import nn

from topk_rnn.config import Config, load_config
from topk_rnn.data import random_batch
from topk_rnn.losses import next_tile_loss, next_tile_targets, sample_prefix_lengths
from topk_rnn.model import LOSSLESS, TopKRNN
from topk_rnn.runtime import checkpoint
from topk_rnn.runtime.config import ConfigError
from topk_rnn.train import build_optimizer, train, train_step

ROOT = Path(__file__).resolve().parents[1]


def test_default_config() -> None:
    cfg = load_config(ROOT / "configs/default.toml")
    assert cfg.model.d_state == 1024
    assert cfg.model.topk_ks == (128, 256, 512)
    with pytest.raises(ConfigError):
        load_config(ROOT / "configs/default.toml", {"model.unknown": 1})
    with pytest.raises(NotImplementedError):
        train(cfg)


@pytest.mark.parametrize("use_position", [True, False])
def test_forward_shapes(tiny_config: Config, use_position: bool) -> None:
    from dataclasses import replace

    cfg = replace(tiny_config, model=replace(tiny_config.model, use_position=use_position))
    model = TopKRNN(cfg.model)
    tiles = random_batch(cfg, torch.Generator().manual_seed(0))
    predictions, states = model(tiles)
    assert states.shape == (2, 15, 32)
    assert set(predictions) == {"k4", "k8", "k16", LOSSLESS}
    assert all(p.shape == (2, 15, 256) for p in predictions.values())

    lengths = torch.tensor([1, 15])
    selected, selected_states = model(tiles, lengths)
    assert selected_states.shape == (2, 32)
    assert torch.allclose(selected_states[0], states[0, 0], atol=1e-5)
    assert all(p.shape == (2, 256) for p in selected.values())
    assert torch.allclose(model.predict_next(tiles[:, :15]), predictions[LOSSLESS][:, -1], atol=1e-5)
    assert not any(isinstance(m, nn.modules.conv._ConvNd) for m in model.modules())


def test_update_and_causality(tiny_config: Config) -> None:
    model = TopKRNN(tiny_config.model)
    tiles = random_batch(tiny_config, torch.Generator().manual_seed(0))
    zero = model.initial_state(tiles)
    assert torch.count_nonzero(zero) == 0
    bias = torch.sigmoid(model.cell.eraser.bias)
    assert torch.allclose(bias, torch.full_like(bias, tiny_config.model.eraser_init))

    captured: dict[str, torch.Tensor] = {}
    h1 = model.cell.eraser.register_forward_hook(lambda _m, _i, out: captured.update(e=torch.sigmoid(out)))
    h2 = model.cell.writer.register_forward_hook(lambda _m, _i, out: captured.update(v=out))
    previous = torch.randn(2, 32)
    state = model.cell(tiles[:, 0], previous, 1)
    h1.remove()
    h2.remove()
    assert torch.allclose(state, (1 - captured["e"]) * previous + captured["v"])

    # Changing the target tile must not change its prediction.
    changed = tiles.clone()
    changed[:, 5:] = 0
    a, _ = model(tiles, torch.tensor([5, 5]))
    b, _ = model(changed, torch.tensor([5, 5]))
    assert torch.allclose(a[LOSSLESS], b[LOSSLESS])


@pytest.mark.parametrize("mode", ["sampled", "all"])
def test_backward_step(tiny_config: Config, mode: str) -> None:
    from dataclasses import replace

    cfg = replace(tiny_config, train=replace(tiny_config.train, prefix_mode=mode))
    model = TopKRNN(cfg.model)
    tiles = random_batch(cfg, torch.Generator().manual_seed(0)).requires_grad_(True)
    predictions, _ = model(tiles, torch.tensor([15, 15]))
    loss, per_branch = next_tile_loss(predictions, next_tile_targets(tiles.detach(), torch.tensor([15, 15])))
    assert torch.allclose(loss, sum(per_branch.values()))
    loss.backward()
    # Full BPTT: the last prediction reaches the first input tile.
    assert tiles.grad is not None and tiles.grad[:, 0].abs().sum() > 0
    assert torch.count_nonzero(tiles.grad[:, 15]) == 0

    optimizer = build_optimizer(model, cfg)
    before = model.cell.writer.weight.detach().clone()
    metrics = train_step(model, optimizer, tiles.detach(), cfg, torch.Generator().manual_seed(0))
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, model.cell.writer.weight)


def test_prefix_sampling_and_targets() -> None:
    lengths = sample_prefix_lengths(1000, 16, torch.Generator().manual_seed(0))
    assert set(lengths.tolist()) == set(range(1, 16))
    tiles = torch.arange(16.0).reshape(1, 16, 1).expand(2, 16, 256)
    assert next_tile_targets(tiles, torch.tensor([1, 15]))[:, 0].tolist() == [1.0, 15.0]
    assert torch.equal(next_tile_targets(tiles), tiles[:, 1:])


def test_synthetic_training_run(tiny_config: Config) -> None:
    history = train(tiny_config)
    assert len(history) == 2
    run_dir = Path(tiny_config.run.output_dir) / tiny_config.run.name
    saved = checkpoint.load(run_dir / "last.pt")
    assert saved["step"] == 2
    assert (run_dir / "log.sqlite").is_file()
