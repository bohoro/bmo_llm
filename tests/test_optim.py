"""Unit tests for Chunk 3.1 optimizer, LR schedules, and 1-batch overfit check."""

import math

import pytest
import torch

from bmo_llm.config import ModelConfig
from bmo_llm.model import BMOLM
from bmo_llm.optim import (
    build_adamw,
    build_muon_adamw,
    get_lr,
    set_optimizer_lr,
    zeropower_via_newtonschulz5,
)


def test_build_adamw_splits_2d_decay_and_1d_no_decay() -> None:
    cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        tie_weights=True,
        qk_norm=True,
    )
    model = BMOLM(cfg)
    opt = build_adamw(model, lr=3e-4, weight_decay=0.1)

    assert len(opt.param_groups) == 2
    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    # Every parameter in decay_group must be >=2D; every parameter in no_decay_group must be 1D.
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in no_decay_group["params"])

    # Exact parameter accounting (no missing or double-counted tied weights).
    total_opt_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert total_opt_params == model.num_parameters()
    # Expected 1D params: 2 layers * (2 block norms * 64 + 2 qk_norms * 16) + final_norm * 64
    expected_1d = 2 * (2 * 64 + 2 * 16) + 64
    assert sum(p.numel() for p in no_decay_group["params"]) == expected_1d

    # With decay_embeddings=False, tok_emb.weight moves to the no-decay group.
    opt_no_emb = build_adamw(model, lr=3e-4, weight_decay=0.1, decay_embeddings=False)
    no_decay_with_emb = sum(p.numel() for p in opt_no_emb.param_groups[1]["params"])
    assert no_decay_with_emb == expected_1d + cfg.vocab_size * cfg.d_model
    assert sum(p.numel() for g in opt_no_emb.param_groups for p in g["params"]) == model.num_parameters()


def test_cosine_schedule_warmup_and_monotonic_decay() -> None:
    max_lr, min_lr = 1e-3, 1e-4
    lrs = [
        get_lr(s, max_steps=100, max_lr=max_lr, min_lr=min_lr, warmup_steps=10, schedule="cosine")
        for s in range(101)
    ]

    assert math.isclose(lrs[0], 1e-4)  # step 0 = 1/10 of max_lr
    assert math.isclose(lrs[9], max_lr)  # last warmup step hits peak
    assert math.isclose(lrs[10], max_lr)  # cosine starts at peak
    assert math.isclose(lrs[55], 0.5 * (max_lr + min_lr), rel_tol=1e-6)  # midpoint
    assert math.isclose(lrs[100], min_lr)  # end clamps to min_lr
    # Strictly decreasing across cosine phase
    assert all(lrs[i] > lrs[i + 1] for i in range(10, 100))


def test_wsd_schedule_warmup_stable_plateau_and_cooldown() -> None:
    max_lr, min_lr = 1e-3, 0.0
    # max_steps=100, warmup=10, decay_frac=0.20 -> cooldown starts at step 80
    lrs = [
        get_lr(
            s,
            max_steps=100,
            max_lr=max_lr,
            min_lr=min_lr,
            warmup_steps=10,
            schedule="wsd",
            decay_frac=0.20,
        )
        for s in range(101)
    ]

    assert math.isclose(lrs[0], 1e-4)
    assert math.isclose(lrs[9], max_lr)
    # Flat constant plateau across steps 10..79
    assert all(math.isclose(lrs[s], max_lr) for s in range(10, 80))
    # Linear cooldown across steps 80..100
    assert math.isclose(lrs[80], max_lr)
    assert math.isclose(lrs[90], 0.5 * max_lr)
    assert math.isclose(lrs[100], 0.0)


def test_overfit_single_batch_sanity_check() -> None:
    """Phase 3 Sanity Check #1: drive loss on a single fixed batch from ~ln(V) to < 0.1."""
    torch.manual_seed(42)
    use_mps = torch.backends.mps.is_available()
    device = torch.device("mps" if use_mps else "cpu")

    cfg = ModelConfig(
        vocab_size=512,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        max_seq_len=32,
        tie_weights=True,
        qk_norm=True,
    )
    model = BMOLM(cfg).to(device)
    opt = build_adamw(model, lr=3e-3, weight_decay=0.0)

    # One fixed (x, y) sequence batch (next-token shifted by 1).
    raw = torch.randint(0, cfg.vocab_size, (4, 33), device=device)
    x, y = raw[:, :-1], raw[:, 1:]

    max_steps = 150
    initial_loss: float | None = None
    final_loss = float("inf")

    for step in range(max_steps):
        lr = get_lr(
            step,
            max_steps=max_steps,
            max_lr=3e-3,
            min_lr=1e-4,
            warmup_steps=10,
            schedule="wsd",
            decay_frac=0.20,
        )
        set_optimizer_lr(opt, lr)
        opt.zero_grad(set_to_none=True)

        with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_mps):
            _, loss, _ = model(x, targets=y)
        assert loss is not None

        if initial_loss is None:
            initial_loss = loss.item()
        final_loss = loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

    assert initial_loss is not None
    expected_init = math.log(cfg.vocab_size)  # ln(512) ≈ 6.238
    assert abs(initial_loss - expected_init) < 0.3
    assert final_loss < 0.1, f"Failed to overfit 1 batch: final_loss={final_loss:.4f}"


def test_invalid_schedule_args_raise() -> None:
    with pytest.raises(ValueError):
        get_lr(0, max_steps=0, max_lr=1e-3)
    with pytest.raises(ValueError):
        get_lr(0, max_steps=10, max_lr=1e-3, warmup_steps=10)
    with pytest.raises(ValueError):
        get_lr(0, max_steps=10, max_lr=1e-3, schedule="linear")  # type: ignore[arg-type]


def test_newton_schulz_produces_near_orthogonal_matrix() -> None:
    torch.manual_seed(0)
    # Test both tall (64x32) and wide (32x64) rectangular matrices.
    for shape in [(32, 64), (64, 32)]:
        g = torch.randn(*shape)
        orth = zeropower_via_newtonschulz5(g, steps=5)
        assert orth.shape == shape
        gram = orth @ orth.T if shape[0] <= shape[1] else orth.T @ orth
        # Jordan's quintic 5-step Newton-Schulz trades exact 1.0 fixed-point (~0.86)
        # for steep slope near 0: off-diagonals collapse near 0 and singular values
        # compress tightly around ~0.85 (far tighter than raw Gaussian matrices).
        off_diag = gram - torch.diag(torch.diag(gram))
        assert off_diag.abs().max() < 0.15
        svs = torch.linalg.svdvals(orth)
        assert svs.min().item() > 0.6 and svs.max().item() < 1.25
        assert (svs.max() / svs.min()).item() < 1.8


def test_build_muon_adamw_partitioning_and_state_dict_roundtrip() -> None:
    cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        tie_weights=False,
        qk_norm=True,
    )
    model = BMOLM(cfg)
    opt = build_muon_adamw(model, lr=1e-3, weight_decay=0.1)

    muon_g, adamw_decay_g, adamw_no_decay_g = opt.param_groups
    assert muon_g["kind"] == "muon"
    assert adamw_decay_g["kind"] == "adamw"
    assert adamw_no_decay_g["kind"] == "adamw"

    # Embeddings and untied lm_head must NOT be in Muon.
    muon_ids = {id(p) for p in muon_g["params"]}
    assert id(model.tok_emb.weight) not in muon_ids
    assert id(model.lm_head.weight) not in muon_ids
    assert all(p.ndim == 2 for p in muon_g["params"])

    # Exact total parameter accounting.
    total_opt_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert total_opt_params == model.num_parameters()

    # Overfit 1 batch on MPS (or CPU) with MuonAdamW + verify state_dict roundtrip.
    use_mps = torch.backends.mps.is_available()
    device = torch.device("mps" if use_mps else "cpu")
    torch.manual_seed(42)
    m = BMOLM(cfg).to(device)
    opt_m = build_muon_adamw(m, lr=2e-3, weight_decay=0.0)
    raw = torch.randint(0, cfg.vocab_size, (4, 17), device=device)
    x, y = raw[:, :-1], raw[:, 1:]

    init_loss = None
    final_loss = float("inf")
    for _ in range(80):
        opt_m.zero_grad(set_to_none=True)
        with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_mps):
            _, loss, _ = m(x, targets=y)
        assert loss is not None
        if init_loss is None:
            init_loss = loss.item()
        final_loss = loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt_m.step()

    assert init_loss is not None and final_loss < 0.2, f"Muon failed to overfit: {final_loss:.4f}"

    # Verify state_dict roundtrip works cleanly into a fresh MuonAdamW instance.
    sd = opt_m.state_dict()
    opt_reloaded = build_muon_adamw(m, lr=2e-3, weight_decay=0.0)
    opt_reloaded.load_state_dict(sd)
    assert len(opt_reloaded.state) == len(opt_m.state)
