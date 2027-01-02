from pathlib import Path

import numpy as np
import torch

from topk_rnn.config import Config
from topk_rnn.data import random_batch
from topk_rnn.inspect import load_model, moments, state_statistics, tile_psnr, trace_model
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
