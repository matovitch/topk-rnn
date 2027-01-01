from dataclasses import replace
from pathlib import Path

import pytest
import torch

from topk_rnn.config import Config, load_config
from topk_rnn.data import random_batch
from topk_rnn.model import LOSSLESS, TopKRNN, rms_normalize
from topk_rnn.topk import topk_cutoff

ROOT = Path(__file__).resolve().parents[1]


def test_default_restorer_blocks() -> None:
    cfg = load_config(ROOT / "configs/default.toml")
    assert cfg.model.restorer_blocks == (3, 2, 1)


@pytest.mark.parametrize("blocks", [[3, 2], [3, 2, -1]])
def test_invalid_restorer_blocks(blocks: list[int]) -> None:
    with pytest.raises(ValueError, match="restorer_blocks"):
        load_config(ROOT / "configs/default.toml", {"model.restorer_blocks": blocks})


def test_restorer_count_shapes_and_identity(tiny_config: Config) -> None:
    model = TopKRNN(tiny_config.model)
    restorers = model.restorers.branches
    assert list(restorers.keys()) == ["k4", "k8", "k16"]
    assert [len(r.blocks) for r in restorers.values()] == [3, 2, 1]
    assert len({id(r) for r in restorers.values()}) == 3

    tiles = random_batch(tiny_config, torch.Generator().manual_seed(0))
    predictions, states = model(tiles)
    z = rms_normalize(states, tiny_config.model.rms_eps)
    for k in tiny_config.model.topk_ks:
        truncated = topk_cutoff(z, k)[0]
        restored = model.restorers(k, truncated)
        assert restored.shape == truncated.shape == (2, 15, 32)
        assert torch.equal(restored, truncated)
        assert predictions[f"k{k}"].shape == (2, 15, 256)
        assert torch.allclose(predictions[f"k{k}"], model.decoder(truncated))


def test_lossless_and_inference_bypass_restorers(tiny_config: Config) -> None:
    model = TopKRNN(tiny_config.model)
    calls: dict[str, int] = {}
    for name in model.restorers.branches.keys():
        calls[name] = 0

        def count(_m: torch.nn.Module, _i: object, out: torch.Tensor, name: str = name) -> torch.Tensor:
            calls[name] += 1
            return out + 1.0

        model.restorers.branches[name].register_forward_hook(count)

    tiles = random_batch(tiny_config, torch.Generator().manual_seed(0))
    inference = model.predict_next(tiles[:, :15])
    assert sum(calls.values()) == 0

    predictions, states = model(tiles, torch.tensor([15, 15]))
    assert calls == {"k4": 1, "k8": 1, "k16": 1}
    z = rms_normalize(states, tiny_config.model.rms_eps)
    assert torch.allclose(predictions[LOSSLESS], model.decoder(z))
    assert torch.allclose(inference, predictions[LOSSLESS], atol=1e-5)
    for k in tiny_config.model.topk_ks:
        expected = model.decoder(topk_cutoff(z, k)[0] + 1.0)
        assert torch.allclose(predictions[f"k{k}"], expected)


def test_custom_restorer_depths_and_gradients(tiny_config: Config) -> None:
    cfg = replace(tiny_config.model, restorer_blocks=(2, 1, 0))
    model = TopKRNN(cfg)
    restorers = list(model.restorers.branches.values())
    assert [len(r.blocks) for r in restorers] == [2, 1, 0]
    tiles = random_batch(tiny_config, torch.Generator().manual_seed(0))
    predictions, _ = model(tiles, torch.tensor([3, 4]))
    sum(p.square().mean() for p in predictions.values()).backward()
    for restorer in restorers[:2]:
        grad = restorer.blocks[-1].fc2.weight.grad
        assert grad is not None and grad.abs().sum() > 0
