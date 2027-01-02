from pathlib import Path

import numpy as np
import torch

from topk_rnn.config import Config
from topk_rnn.data import random_batch
from topk_rnn.hilbert import last_tile_outlines, tile_box, tile_indices
from topk_rnn.inspect import (
    Trace,
    last_tiles_psnr,
    load_model,
    moments,
    state_energy,
    state_statistics,
    tile_psnr,
    trace_model,
)
from topk_rnn.losses import psnr
from topk_rnn.model import TopKRNN, branch_name
from topk_rnn.topk import topk_cutoff
from topk_rnn.train import build_optimizer, save_checkpoint


def test_moments_of_symmetric_sample() -> None:
    x = torch.linspace(-3, 3, 2001)
    x = torch.cat([x, -x])
    m = moments(x)
    assert abs(m["mean"]) < 1e-6
    assert abs(m["skewness"]) < 1e-6
    assert abs(m["positive_share"] - 0.5) < 1e-3


def test_trace_matches_model_forward(tiny_config: Config, tmp_path: Path) -> None:
    cfg = tiny_config
    from topk_rnn.model import TopKRNN

    torch.manual_seed(0)
    model = TopKRNN(cfg.model)
    path = save_checkpoint(
        tmp_path / "ckpt.pt", model, build_optimizer(model, cfg), cfg, 0, torch.Generator().manual_seed(0)
    )
    loaded, meta = load_model(path)
    assert meta["step"] == 0
    tiles = random_batch(cfg, torch.Generator().manual_seed(1))
    trace = trace_model(loaded, tiles, batch_size=3)
    with torch.no_grad():
        predictions, states = model(tiles)
    assert torch.allclose(trace.states, states, atol=1e-5)
    for name, pred in predictions.items():
        assert torch.allclose(trace.predictions[name], pred, atol=1e-5)
    stats = state_statistics(trace, cfg.model.topk_ks, (1, cfg.model.num_tiles - 1))
    assert set(stats["pooled"]) == {"raw", "normed"}
    assert abs(stats["pooled"]["normed"]["std"] - 1.0) < 0.05
    curves = tile_psnr(trace)
    assert all(len(v) == cfg.model.num_tiles - 1 for v in curves.values())
    assert np.isfinite(curves["lossless"]).all()
    last = last_tiles_psnr(trace, 4)
    assert set(last) == set(curves)
    assert np.isfinite(last["lossless"])


def _dummy_trace(tiles: torch.Tensor, predictions: dict[str, torch.Tensor]) -> Trace:
    n, n_pred, d = tiles.shape[0], tiles.shape[1] - 1, 4
    zeros = torch.zeros(n, n_pred, d)
    return Trace(tiles=tiles, states=zeros, normed=zeros, eraser=zeros, writer=zeros, predictions=predictions)


def test_last_tiles_psnr_pools_known_mse() -> None:
    tiles = torch.zeros(2, 16, 256)
    tiles[:, 11] = 0.1  # previous tile of the first judged tile, for the copy baseline
    pred = torch.zeros(2, 15, 256)
    pred[:, :-4] = 0.9  # earlier tiles must not enter the last-4 pool
    pred[:, -4:] = 0.2
    pred[:, -4:, 0] = 1.5  # clamped to 1 before the MSE
    trace = _dummy_trace(tiles, {"lossless": pred})

    last_n = 4
    target = tiles[:, -last_n:]
    clamped = pred[:, -last_n:].clamp(0, 1)
    expected_mse = float((clamped - target).square().mean())
    copy_mse = float((tiles[:, -last_n - 1 : -1] - target).square().mean())
    gray_mse = float((0.5 - target).square().mean())
    scores = last_tiles_psnr(trace, last_n)
    assert scores["lossless"] == psnr(expected_mse)
    assert scores["copy previous tile"] == psnr(copy_mse)
    assert scores["mean gray (0.5)"] == psnr(gray_mse)
    # Unclamped last-4 MSE would differ, and pooling all 15 tiles would too.
    assert expected_mse != float((pred[:, -last_n:] - target).square().mean())
    assert expected_mse != float((pred.clamp(0, 1) - tiles[:, 1:]).square().mean())


def test_state_energy_shapes_and_restorer(tiny_config: Config) -> None:
    torch.manual_seed(0)
    model = TopKRNN(tiny_config.model)
    # Restorers start as the identity; a random model must actually change the truncated vector.
    for parameter in model.restorers.parameters():
        parameter.data.normal_()
    tiles = random_batch(tiny_config, torch.Generator().manual_seed(1))
    trace = trace_model(model, tiles, batch_size=2)
    step = tiny_config.model.num_tiles - 1
    energy = state_energy(model, trace, step)
    n, d = tiles.shape[0], tiny_config.model.d_state
    assert energy.step == step
    assert energy.normed.shape == (n, d)
    assert list(energy.branches) == [branch_name(k) for k in tiny_config.model.topk_ks]
    z = energy.normed
    for k in tiny_config.model.topk_ks:
        branch = energy.branches[branch_name(k)]
        truncated = topk_cutoff(z, k)[0]
        assert branch.truncated.shape == branch.restored.shape == (n, d)
        assert torch.equal(branch.truncated, truncated)
        assert torch.equal(branch.restored, model.restorers(k, truncated))
        assert not torch.equal(branch.restored, branch.truncated)
        assert int((branch.truncated != 0).sum(dim=-1).max()) <= k


def test_last_tile_outlines_match_mapping() -> None:
    last_n = 4
    outlines = last_tile_outlines(last_n)
    indices = tile_indices()
    assert len(outlines) == last_n
    for tile, (x, y, width, height) in zip(range(16 - last_n, 16), outlines, strict=True):
        x0, y0, box_w, box_h = tile_box(tile)
        ys, xs = indices[tile] // 64, indices[tile] % 64
        assert (x0, y0, box_w, box_h) == (int(xs.min()), int(ys.min()), 16, 16)
        assert (x, y, width, height) == (x0 - 0.5, y0 - 0.5, 16.0, 16.0)
