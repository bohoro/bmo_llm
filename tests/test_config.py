"""Unit tests for Chunk 2.1 ModelConfig, parameter accounting, and FLOPs."""

import pytest

from bmo_llm.config import ModelConfig


def test_presets_param_counts_and_properties() -> None:
    micro = ModelConfig.bmo_micro()
    assert micro.head_dim == 64
    assert micro.kv_dim == 128
    assert micro.kv_group_size == 2
    assert 11_000_000 < micro.total_params() < 13_000_000

    nano = ModelConfig.bmo_nano()
    assert nano.head_dim == 64
    assert nano.kv_dim == 128
    assert nano.kv_group_size == 3
    nano_parts = nano.param_breakdown()
    assert nano_parts["embeddings"] == 32_768 * 384
    assert nano_parts["lm_head"] == 0
    assert 24_000_000 < nano_parts["total"] < 26_000_000

    flagship = ModelConfig.bmo_flagship()
    assert flagship.head_dim == 64
    assert flagship.kv_dim == 128
    assert flagship.kv_group_size == 4
    flag_parts = flagship.param_breakdown()
    assert 72_000_000 < flag_parts["total"] < 75_000_000
    # At least 75% of Flagship parameters live in Transformer blocks, not embeddings.
    assert flag_parts["transformer_blocks"] / flag_parts["total"] > 0.75


def test_weight_tying_affects_params_but_not_flops() -> None:
    tied = ModelConfig(tie_weights=True)
    untied = ModelConfig(tie_weights=False)

    assert untied.total_params() - tied.total_params() == tied.vocab_size * tied.d_model
    # LM head matmul executes identically whether its weights are tied or separate.
    assert tied.flops_per_token() == untied.flops_per_token()


def test_qk_norm_adds_two_head_dim_params_per_layer() -> None:
    base = ModelConfig(qk_norm=False)
    with_qk = ModelConfig(qk_norm=True)
    assert with_qk.total_params() - base.total_params() == base.n_layers * 2 * base.head_dim


def test_flops_increases_with_seq_len_and_state_memory_reasonable() -> None:
    cfg = ModelConfig.bmo_flagship()
    assert cfg.flops_per_token(seq_len=1024) > cfg.flops_per_token(seq_len=512)
    # 73.2M params * 16 B/param ≈ 1.09 GiB static state (well inside 37.44 GiB MPS ceiling).
    mem_gib = cfg.estimate_state_memory_gib()
    assert 1.0 < mem_gib < 1.2


def test_invalid_configs_raise() -> None:
    # d_model not divisible by n_heads
    with pytest.raises(ValueError, match="divisible by n_heads"):
        ModelConfig(d_model=384, n_heads=5, n_kv_heads=1)

    # odd head_dim breaks RoPE feature pairing
    with pytest.raises(ValueError, match="head_dim.*even"):
        ModelConfig(d_model=30, n_heads=2, n_kv_heads=2)

    # n_heads not divisible by n_kv_heads
    with pytest.raises(ValueError, match="divisible by n_kv_heads"):
        ModelConfig(d_model=384, n_heads=6, n_kv_heads=4)

    # Positional construction is rejected (kw_only=True prevents silent int swaps)
    with pytest.raises(TypeError):
        ModelConfig(32_768, 384)  # type: ignore[misc]
