"""Unit tests for Chunk 2.2 RMSNorm."""

import warnings

import pytest
import torch

from bmo_llm.norm import RMSNorm


def _manual_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Explicit textbook RMSNorm formula in FP32 used as a numerical reference."""
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms * weight.float()).to(x.dtype)


@pytest.mark.parametrize("shape", [(2, 16, 384), (2, 6, 16, 64)])
def test_rmsnorm_shapes_and_unit_rms(shape: tuple[int, ...]) -> None:
    dim = shape[-1]
    norm = RMSNorm(dim=dim, eps=1e-6)
    x = torch.randn(*shape) * 5.0 + 3.0  # non-zero mean & large scale

    y = norm(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype

    # With weight == 1, the RMS of every output vector should be ~1.0.
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_rmsnorm_matches_manual_formula_and_gradients() -> None:
    torch.manual_seed(0)
    dim = 128
    norm = RMSNorm(dim=dim, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(dim))

    x1 = torch.randn(4, 32, dim, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = norm.weight.detach().clone().requires_grad_(True)

    y1 = norm(x1)
    y2 = _manual_rmsnorm(x2, w2, eps=1e-6)
    assert torch.allclose(y1, y2, atol=1e-6, rtol=1e-5)

    # Verify gradients match the explicit manual formula.
    grad_out = torch.randn_like(y1)
    y1.backward(grad_out)
    y2.backward(grad_out)
    assert x1.grad is not None and x2.grad is not None
    assert norm.weight.grad is not None and w2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(norm.weight.grad, w2.grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_mps_and_autocast_no_fallback_warning(dtype: torch.dtype) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    device = torch.device("mps")
    dim = 256
    norm = RMSNorm(dim=dim, eps=1e-6).to(device)
    x = torch.randn(4, 64, dim, device=device, dtype=dtype, requires_grad=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.autocast(
            device_type="mps", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)
        ):
            y = norm(x)
            y.sum().backward()

    # Matching weight dtype prevents the unfused fallback UserWarning.
    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()


def test_rmsnorm_positive_scale_invariance() -> None:
    norm = RMSNorm(dim=64, eps=1e-8)
    x = torch.randn(2, 8, 64)
    assert torch.allclose(norm(x), norm(10.0 * x), atol=1e-5)
