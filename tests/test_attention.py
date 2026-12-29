"""Unit tests for Chunk 2.4 Grouped-Query Attention (GQA)."""

import pytest
import torch

from bmo_llm.attention import GroupedQueryAttention
from bmo_llm.config import ModelConfig
from bmo_llm.rope import build_rope_cache


def _tiny_config(qk_norm: bool = False) -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        qk_norm=qk_norm,
    )


@pytest.mark.parametrize("qk_norm", [False, True])
def test_manual_attention_matches_sdpa_forward_and_backward(qk_norm: bool) -> None:
    torch.manual_seed(0)
    cfg = _tiny_config(qk_norm=qk_norm)
    attn = GroupedQueryAttention(cfg)
    cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim)

    x1 = torch.randn(2, 12, cfg.d_model, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_sdpa, cache_sdpa = attn(x1, cos, sin, use_sdpa=True)
    assert cache_sdpa is None
    grad_out = torch.randn_like(y_sdpa)
    y_sdpa.backward(grad_out)
    grads_sdpa = [p.grad.detach().clone() for p in attn.parameters()]
    attn.zero_grad()

    y_manual, cache_manual = attn(x2, cos, sin, use_sdpa=False)
    assert cache_manual is None
    y_manual.backward(grad_out)
    grads_manual = [p.grad.detach().clone() for p in attn.parameters()]

    assert torch.allclose(y_sdpa, y_manual, atol=1e-5, rtol=1e-4)
    assert x1.grad is not None and x2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4)
    for g1, g2 in zip(grads_sdpa, grads_manual):
        assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("use_sdpa", [True, False])
def test_strict_causality_no_future_leakage(use_sdpa: bool) -> None:
    torch.manual_seed(1)
    cfg = _tiny_config()
    attn = GroupedQueryAttention(cfg)
    cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim)

    x = torch.randn(2, 10, cfg.d_model)
    x_perturbed = x.clone()
    # Perturb tokens at positions 5..9; positions 0..4 must be completely unaffected.
    x_perturbed[:, 5:, :] += 10.0

    with torch.no_grad():
        y1, _ = attn(x, cos, sin, use_sdpa=use_sdpa)
        y2, _ = attn(x_perturbed, cos, sin, use_sdpa=use_sdpa)

    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-6)
    assert not torch.allclose(y1[:, 5:, :], y2[:, 5:, :], atol=1e-3)


@pytest.mark.parametrize("use_sdpa", [True, False])
def test_kv_cache_matches_full_forward_pass(use_sdpa: bool) -> None:
    torch.manual_seed(2)
    cfg = _tiny_config(qk_norm=True)
    attn = GroupedQueryAttention(cfg)
    cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim)

    x = torch.randn(2, 12, cfg.d_model)

    with torch.no_grad():
        y_full, _ = attn(x, cos, sin, use_sdpa=use_sdpa)

        # Prefill first 5 tokens, then decode 1 token at a time, then a 3-token chunk.
        y_prefill, cache = attn(x[:, :5, :], cos, sin, use_cache=True, use_sdpa=use_sdpa)
        assert cache is not None
        assert cache[0].shape == (2, cfg.n_kv_heads, 5, cfg.head_dim)

        step_outputs = [y_prefill]
        for t in range(5, 9):
            y_t, cache = attn(
                x[:, t : t + 1, :], cos, sin, kv_cache=cache, use_cache=True, use_sdpa=use_sdpa
            )
            step_outputs.append(y_t)

        # Multi-token chunked continuation (tokens 9..11)
        y_chunk, cache = attn(
            x[:, 9:, :], cos, sin, kv_cache=cache, use_cache=True, use_sdpa=use_sdpa
        )
        step_outputs.append(y_chunk)

        y_cached = torch.cat(step_outputs, dim=1)

    assert cache is not None
    assert cache[0].shape == (2, cfg.n_kv_heads, 12, cfg.head_dim)
    assert torch.allclose(y_full, y_cached, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gqa_mps_forward_backward_and_param_count(dtype: torch.dtype) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    device = torch.device("mps")
    cfg = _tiny_config(qk_norm=True)
    attn = GroupedQueryAttention(cfg).to(device)
    cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, device=device)

    expected_params = (
        2 * cfg.d_model * cfg.d_model
        + 2 * cfg.d_model * cfg.kv_dim
        + 2 * cfg.head_dim
    )
    assert sum(p.numel() for p in attn.parameters()) == expected_params

    x = torch.randn(2, 16, cfg.d_model, device=device, dtype=dtype, requires_grad=True)
    with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)):
        y, _ = attn(x, cos, sin, use_sdpa=True)
        y.sum().backward()

    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in attn.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
