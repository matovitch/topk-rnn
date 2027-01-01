import pytest
import torch

from topk_rnn.model import rms_normalize
from topk_rnn.topk import topk_cutoff


@pytest.mark.parametrize("k", [128, 256, 512])
def test_topk_keeps_largest_magnitudes(k: int) -> None:
    x = torch.randn(3, 1024, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    x.requires_grad_(True)
    out, indices = topk_cutoff(x, k)
    assert out.dtype == torch.float32
    assert out.shape == x.shape
    assert indices.shape == (3, k)
    assert ((out != 0).sum(dim=-1) == k).all()
    expected = x.detach().float().abs().topk(k, dim=-1).values.sort(dim=-1).values
    assert torch.equal(out.detach().abs().topk(k, dim=-1).values.sort(dim=-1).values, expected)
    mask = torch.zeros_like(out, dtype=torch.bool).scatter(-1, indices, True)
    assert torch.equal(out.detach()[mask], x.detach().float()[mask])
    out.sum().backward()
    assert torch.equal(x.grad, mask.to(x.dtype))


def test_rms_normalization_preserves_selection() -> None:
    x = torch.randn(2, 64)
    z = rms_normalize(x, 1e-6)
    assert torch.allclose(z.square().mean(dim=-1), torch.ones(2), atol=1e-4)
    a = topk_cutoff(x, 8)[1].sort(dim=-1).values
    b = topk_cutoff(z, 8)[1].sort(dim=-1).values
    assert torch.equal(a, b)
    assert torch.equal(rms_normalize(torch.zeros(1, 4), 1e-6), torch.zeros(1, 4))
