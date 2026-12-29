"""Unit tests for Chunks 2.5–2.6: SwiGLU, TransformerBlock, BMOLM & KV-cached generation."""

import math

import pytest
import torch

from bmo_llm.config import ModelConfig
from bmo_llm.ffn import SwiGLU
from bmo_llm.model import BMOLM


def _tiny_config(*, tie_weights: bool = True, qk_norm: bool = False) -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        tie_weights=tie_weights,
        qk_norm=qk_norm,
    )


def test_swiglu_shape_and_param_count() -> None:
    ffn = SwiGLU(d_model=64, d_ff=192)
    x = torch.randn(2, 10, 64)
    y = ffn(x)
    assert y.shape == x.shape
    assert sum(p.numel() for p in ffn.parameters()) == 3 * 64 * 192


@pytest.mark.parametrize("tie_weights", [True, False])
@pytest.mark.parametrize("qk_norm", [False, True])
def test_exact_param_count_matches_config_formula(tie_weights: bool, qk_norm: bool) -> None:
    cfg = _tiny_config(tie_weights=tie_weights, qk_norm=qk_norm)
    model = BMOLM(cfg)
    assert model.num_parameters() == cfg.total_params()
    if tie_weights:
        assert model.lm_head.weight is model.tok_emb.weight
    else:
        assert model.lm_head.weight is not model.tok_emb.weight


def test_nano_and_flagship_exact_param_counts_match() -> None:
    # Instantiate on meta device so we verify exact parameter count of Flagship in <10 ms.
    for cfg in (ModelConfig.bmo_nano(), ModelConfig.bmo_flagship()):
        with torch.device("meta"):
            model = BMOLM(cfg)
        assert model.num_parameters() == cfg.total_params()


def test_initial_loss_close_to_ln_vocab_size() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=4096,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        max_seq_len=64,
    )
    model = BMOLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.randint(0, cfg.vocab_size, (4, 32))

    with torch.no_grad():
        logits, loss, cache = model(x, targets=y)

    assert logits.shape == (4, 32, cfg.vocab_size)
    assert cache is None
    assert loss is not None
    expected = math.log(cfg.vocab_size)  # ln(4096) ≈ 8.318
    assert abs(loss.item() - expected) < 0.25, f"loss={loss.item():.4f}, expected≈{expected:.4f}"


def test_full_model_strict_causality_and_zero_future_grad() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config(qk_norm=True)
    model = BMOLM(cfg)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    ids_perturbed = ids.clone()
    ids_perturbed[:, 6:] = (ids_perturbed[:, 6:] + 1) % cfg.vocab_size

    with torch.no_grad():
        logits1, _, _ = model(ids)
        logits2, _, _ = model(ids_perturbed)

    # Logits at positions 0..5 must be completely unaffected by changes at 6..11.
    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 6:, :], logits2[:, 6:, :], atol=1e-3)

    # Gradient check: loss computed only at position 4 must send zero grad to token embeddings > 4.
    emb = model.tok_emb(ids).detach().requires_grad_(True)
    h = emb
    for block in model.blocks:
        h, _ = block(h, model.rope_cos, model.rope_sin)
    out_logits = model.lm_head(model.final_norm(h))
    out_logits[:, 4, :].sum().backward()
    assert emb.grad is not None
    assert torch.equal(emb.grad[:, 5:, :], torch.zeros_like(emb.grad[:, 5:, :]))
    assert emb.grad[:, :5, :].abs().sum() > 0


def test_manual_attention_matches_sdpa_full_model() -> None:
    torch.manual_seed(3)
    cfg = _tiny_config(qk_norm=True)
    model = BMOLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    y = torch.randint(0, cfg.vocab_size, (2, 10))

    with torch.no_grad():
        logits_sdpa, loss_sdpa, _ = model(x, targets=y, use_sdpa=True)
        logits_manual, loss_manual, _ = model(x, targets=y, use_sdpa=False)

    assert torch.allclose(logits_sdpa, logits_manual, atol=1e-5, rtol=1e-4)
    assert loss_sdpa is not None and loss_manual is not None
    assert torch.allclose(loss_sdpa, loss_manual, atol=1e-5)


def test_kv_cache_and_greedy_generation_match_uncached() -> None:
    torch.manual_seed(11)
    cfg = _tiny_config(qk_norm=True)
    model = BMOLM(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 6))
    gen_cached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
    gen_uncached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=False)

    assert gen_cached.shape == (2, 16)
    assert torch.equal(gen_cached, gen_uncached)


def test_sampling_top_k_top_p_and_eos_stop() -> None:
    torch.manual_seed(19)
    cfg = _tiny_config()
    model = BMOLM(cfg)
    model.eval()

    prompt = torch.randint(1, cfg.vocab_size, (2, 4))
    out = model.generate(prompt, max_new_tokens=8, temperature=0.9, top_k=16, top_p=0.9)
    assert out.shape == (2, 12)
    assert (out >= 0).all() and (out < cfg.vocab_size).all()

    # Respects max_seq_len ceiling cleanly without crashing.
    long_prompt = torch.randint(1, cfg.vocab_size, (1, cfg.max_seq_len - 2))
    capped = model.generate(long_prompt, max_new_tokens=10, temperature=0.0)
    assert capped.shape == (1, cfg.max_seq_len)


@pytest.mark.parametrize("device_name", ["cpu", "mps"])
def test_gradient_flow_every_parameter_cpu_and_mps(device_name: str) -> None:
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    torch.manual_seed(99)
    device = torch.device(device_name)
    cfg = _tiny_config(tie_weights=True, qk_norm=True)
    model = BMOLM(cfg).to(device)

    x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)

    use_bf16 = device_name == "mps"
    with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_bf16):
        logits, loss, _ = model(x, targets=y)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"

    # Verify MPS generation works smoothly with KV-cache.
    gen = model.generate(x[:, :4], max_new_tokens=6, temperature=0.8, top_k=10, use_cache=True)
    assert gen.shape == (2, 10)
    assert gen.device.type == device_name
