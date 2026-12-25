"""Phase 0 environment and MPS smoke tests."""

import pytest
import torch
import torch.nn.functional as F

import bmo_llm


def test_package_imports() -> None:
    assert bmo_llm.__version__ == "0.1.0"


def test_mps_available() -> None:
    assert torch.backends.mps.is_built(), "PyTorch was not built with MPS support."
    assert torch.backends.mps.is_available(), "MPS device is not available on this machine."


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_mps_matmul_and_sdpa_forward_backward(dtype: torch.dtype) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    device = torch.device("mps")

    # Basic matmul
    a = torch.randn(64, 64, device=device, dtype=dtype, requires_grad=True)
    b = torch.randn(64, 64, device=device, dtype=dtype, requires_grad=True)
    out = a @ b
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert a.grad is not None and torch.isfinite(a.grad).all()

    # Causal scaled dot-product attention (core Transformer op)
    q = torch.randn(2, 4, 32, 64, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(2, 4, 32, 64, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(2, 4, 32, 64, device=device, dtype=dtype, requires_grad=True)
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn.sum().backward()
    assert attn.shape == q.shape
    assert torch.isfinite(attn).all()
    assert q.grad is not None and torch.isfinite(q.grad).all()
