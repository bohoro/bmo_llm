"""Unit tests for Chunk 2.3 Rotary Positional Embeddings (RoPE)."""

import pytest
import torch

from bmo_llm.rope import apply_rope, build_rope_cache


def test_rope_cache_shapes_and_position_zero_is_identity() -> None:
    cos, sin = build_rope_cache(max_seq_len=64, head_dim=32)
    assert cos.shape == (64, 16)
    assert sin.shape == (64, 16)
    assert cos.dtype == torch.float32
    assert sin.dtype == torch.float32

    # Position 0 has angle 0 -> cos=1, sin=0 -> RoPE(x, pos=0) == x.
    x = torch.randn(2, 4, 1, 32)
    y = apply_rope(x, cos, sin, pos_offset=0)
    assert torch.allclose(y, x, atol=1e-6)


def test_rope_preserves_vector_l2_norm() -> None:
    torch.manual_seed(0)
    cos, sin = build_rope_cache(max_seq_len=128, head_dim=64)
    x = torch.randn(2, 6, 32, 64)
    y = apply_rope(x, cos, sin)

    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_dot_product_depends_only_on_relative_distance() -> None:
    """Core RoPE property: dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m+d), RoPE(k, n+d))."""
    torch.manual_seed(42)
    cos, sin = build_rope_cache(max_seq_len=256, head_dim=64)

    # Single query and key vector placed at different absolute positions.
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)

    m, n = 5, 19
    delta = 73

    dot_base = (apply_rope(q, cos, sin, pos_offset=m) * apply_rope(k, cos, sin, pos_offset=n)).sum()
    dot_shifted = (
        apply_rope(q, cos, sin, pos_offset=m + delta)
        * apply_rope(k, cos, sin, pos_offset=n + delta)
    ).sum()
    assert torch.allclose(dot_base, dot_shifted, atol=1e-5)

    # Sanity check: a *different* relative distance should give a different dot product.
    dot_diff_rel = (
        apply_rope(q, cos, sin, pos_offset=m) * apply_rope(k, cos, sin, pos_offset=n + 1)
    ).sum()
    assert not torch.allclose(dot_base, dot_diff_rel, atol=1e-3)


def test_rope_pos_offset_matches_full_sequence_for_kv_cache() -> None:
    torch.manual_seed(7)
    cos, sin = build_rope_cache(max_seq_len=64, head_dim=64)
    x = torch.randn(2, 6, 16, 64)

    full = apply_rope(x, cos, sin, pos_offset=0)
    # Applying RoPE one token at a time with pos_offset=t must match full[:, :, t:t+1, :].
    for t in [0, 5, 15]:
        step = apply_rope(x[:, :, t : t + 1, :], cos, sin, pos_offset=t)
        assert torch.allclose(step, full[:, :, t : t + 1, :], atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_mps_and_backward_gradients(dtype: torch.dtype) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    device = torch.device("mps")
    cos, sin = build_rope_cache(max_seq_len=64, head_dim=64, device=device)
    x = torch.randn(2, 6, 32, 64, device=device, dtype=dtype, requires_grad=True)

    y = apply_rope(x, cos, sin)
    y.sum().backward()

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_rope_invalid_args_raise() -> None:
    with pytest.raises(ValueError, match="even"):
        build_rope_cache(max_seq_len=16, head_dim=15)

    cos, sin = build_rope_cache(max_seq_len=16, head_dim=8)
    x = torch.randn(1, 2, 10, 8)
    with pytest.raises(ValueError, match="exceeds cache size"):
        apply_rope(x, cos, sin, pos_offset=8)  # 8 + 10 = 18 > 16
