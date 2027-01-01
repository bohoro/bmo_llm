"""Unit tests for Chunk 3.2 training loop, grad accum, BPB, retention, and exact resume."""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from bmo_llm.config import ModelConfig
from bmo_llm.data import TokenShardDataset
from bmo_llm.model import BMOLM
from bmo_llm.optim import build_adamw
from bmo_llm.tokenizer import train_bpe_tokenizer
from bmo_llm.train import (
    DeterministicBatchStream,
    TrainConfig,
    load_checkpoint,
    loss_to_bpb,
    run_training,
    train_step,
)


def _make_synthetic_dataset(
    root: Path,
    *,
    vocab_size: int = 256,
    train_tokens: int = 2048,
    val_tokens: int = 512,
    train_bpt: float = 4.0,
    val_bpt: float = 4.5,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rng.integers(0, vocab_size, size=train_tokens, dtype=np.uint16).tofile(root / "train_000.bin")
    rng.integers(0, vocab_size, size=val_tokens, dtype=np.uint16).tofile(root / "val_000.bin")
    meta = {
        "dataset": "synthetic",
        "vocab_size": vocab_size,
        "eot_id": 0,
        "dtype": "uint16",
        "train": {"tokens": train_tokens, "bytes_per_token": train_bpt},
        "val": {"tokens": val_tokens, "bytes_per_token": val_bpt},
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=48,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        max_seq_len=16,
        tie_weights=True,
        qk_norm=True,
    )


def test_loss_to_bpb_exact_formula() -> None:
    assert math.isclose(loss_to_bpb(math.log(2.0) * 4.0, 4.0), 1.0, rel_tol=1e-9)
    with pytest.raises(ValueError):
        loss_to_bpb(2.0, 0.0)


def test_grad_accumulation_matches_single_large_batch(tmp_path: Path) -> None:
    """1 step of (micro=8, accum=1) matches (micro=2, accum=4); returns 0-D device tensors."""
    _make_synthetic_dataset(tmp_path / "data")
    cfg = _tiny_model_config()
    ds = TokenShardDataset.from_dir(tmp_path / "data", "train", seq_len=16)
    device = torch.device("cpu")

    torch.manual_seed(123)
    m_full = BMOLM(cfg).to(device)
    m_acc = BMOLM(cfg).to(device)
    m_acc.load_state_dict(m_full.state_dict())

    opt_full = build_adamw(m_full, lr=1e-3, weight_decay=0.1)
    opt_acc = build_adamw(m_acc, lr=1e-3, weight_decay=0.1)

    stream_full = DeterministicBatchStream(ds, batch_size=8, seed=7)
    stream_acc = DeterministicBatchStream(ds, batch_size=2, seed=7)

    tc_full = TrainConfig(
        data_dir=str(tmp_path / "data"),
        run_dir=str(tmp_path / "r1"),
        seq_len=16,
        micro_batch_size=8,
        grad_accum_steps=1,
        max_steps=1,
        dtype="float32",
        grad_clip=10.0,
    )
    tc_acc = TrainConfig(
        data_dir=str(tmp_path / "data"),
        run_dir=str(tmp_path / "r2"),
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=4,
        max_steps=1,
        dtype="float32",
        grad_clip=10.0,
    )

    out_full = train_step(m_full, opt_full, stream_full, train_config=tc_full, lr=1e-3, device=device)
    out_acc = train_step(m_acc, opt_acc, stream_acc, train_config=tc_acc, lr=1e-3, device=device)

    # train_step must return 0-D tensors (no eager .item() host-device sync inside the loop).
    assert isinstance(out_full["ce_loss"], torch.Tensor) and out_full["ce_loss"].ndim == 0
    assert isinstance(out_full["grad_norm"], torch.Tensor) and out_full["grad_norm"].ndim == 0

    assert math.isclose(
        out_full["ce_loss"].item(), out_acc["ce_loss"].item(), rel_tol=1e-5, abs_tol=1e-5
    )
    assert math.isclose(
        out_full["grad_norm"].item(), out_acc["grad_norm"].item(), rel_tol=1e-4, abs_tol=1e-4
    )
    for p1, p2 in zip(m_full.parameters(), m_acc.parameters()):
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-4)


def test_deterministic_resume_and_sampling_isolation(tmp_path: Path) -> None:
    """Continuous steps 0..6 must match 0..3 -> save -> reload -> 3..6, even with text sampling."""
    data_dir = tmp_path / "data"
    _make_synthetic_dataset(data_dir, train_bpt=4.0, val_bpt=4.5)
    cfg = _tiny_model_config()
    device = torch.device("cpu")
    tok = train_bpe_tokenizer(
        ["Once upon a time BMO played a game."] * 20, vocab_size=256, show_progress=False
    )

    tc_full = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "run_full"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=6,
        warmup_steps=2,
        max_lr=1e-3,
        min_lr=1e-4,
        z_loss_weight=1e-4,
        decay_embeddings=False,
        dtype="float32",
        log_interval=1,
        eval_interval=3,
        eval_batches=2,
        sample_interval=2,
        sample_prompt="Once",
        sample_max_new_tokens=8,
        sample_temperature=0.8,
        checkpoint_interval=3,
        seed=99,
    )
    res_full = run_training(cfg, tc_full, device=device, tokenizer=tok, quiet=True)

    tc_resume = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "run_resumed"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=6,
        warmup_steps=2,
        max_lr=1e-3,
        min_lr=1e-4,
        z_loss_weight=1e-4,
        decay_embeddings=False,
        dtype="float32",
        log_interval=1,
        eval_interval=3,
        eval_batches=2,
        sample_interval=0,
        checkpoint_interval=6,
        seed=99,
    )
    ckpt_step3 = tmp_path / "run_full" / "checkpoints" / "ckpt_step_000003.pt"
    res_resumed = run_training(cfg, tc_resume, device=device, resume_from=ckpt_step3, quiet=True)

    assert res_full["tokens_seen"] == res_resumed["tokens_seen"] == 6 * 4 * 2 * 16
    assert math.isclose(
        res_full["last_metrics"]["train/loss"],
        res_resumed["last_metrics"]["train/loss"],
        rel_tol=1e-6,
        abs_tol=1e-6,
    )
    assert math.isclose(
        res_full["last_metrics"]["val/loss"],
        res_resumed["last_metrics"]["val/loss"],
        rel_tol=1e-6,
        abs_tol=1e-6,
    )
    assert math.isclose(
        res_full["last_metrics"]["train/bpb"],
        loss_to_bpb(res_full["last_metrics"]["train/loss"], 4.0),
        rel_tol=1e-9,
    )
    assert math.isclose(
        res_full["last_metrics"]["val/bpb"],
        loss_to_bpb(res_full["last_metrics"]["val/loss"], 4.5),
        rel_tol=1e-9,
    )
    for p1, p2 in zip(res_full["model"].parameters(), res_resumed["model"].parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)

    tb_files = list((tmp_path / "run_full" / "tb").glob("events.out.tfevents.*"))
    assert len(tb_files) >= 1
    lines = (tmp_path / "run_full" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    parsed = json.loads(lines[-1])
    assert "perf/mfu_pct" in parsed and "train/z_loss" in parsed


def test_checkpoint_retention_wsd_pin_and_best_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify keep_last_k pruning, hard-linked latest.pt, WSD pre-cooldown pin, and best_val_loss resume."""
    data_dir = tmp_path / "data"
    _make_synthetic_dataset(data_dir)
    cfg = _tiny_model_config()
    device = torch.device("cpu")

    # Control validation losses cleanly: step 2 -> 5.0 (best), step 4 -> 4.0 (best),
    # step 6 -> 4.5 (worse), step 8 -> 4.2 (worse), step 10 -> 4.1 (worse).
    val_losses = iter([5.0, 4.0, 4.5, 4.2, 4.1, 4.8, 3.5])
    monkeypatch.setattr("bmo_llm.train.evaluate", lambda *a, **kw: next(val_losses))

    run_dir = tmp_path / "run_wsd"
    tc = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(run_dir),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=1,
        max_steps=10,
        warmup_steps=1,
        schedule="wsd",
        decay_frac=0.20,  # decay_start = 8 -> pins ckpt_pre_cooldown_step_000008.pt
        dtype="float32",
        log_interval=5,   # tests windowed logging across multiple back-to-back steps
        eval_interval=2,
        eval_batches=2,
        sample_interval=0,
        checkpoint_interval=2,
        keep_last_k=2,
        save_best=True,
        seed=11,
    )
    res = run_training(cfg, tc, device=device, quiet=True)
    assert math.isclose(res["best_val_loss"], 4.0)

    ckpt_dir = run_dir / "checkpoints"
    # Periodic checkpoints at 2, 4, 6 must be pruned; only 8 and 10 remain.
    remaining_steps = sorted(p.name for p in ckpt_dir.glob("ckpt_step_*.pt"))
    assert remaining_steps == ["ckpt_step_000008.pt", "ckpt_step_000010.pt"]

    # Special checkpoints must NEVER be pruned.
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"
    pin_path = ckpt_dir / "ckpt_pre_cooldown_step_000008.pt"
    assert latest_path.exists()
    assert best_path.exists()
    assert pin_path.exists()

    # Single serialization: latest.pt hard-links directly to ckpt_step_000010.pt (same inode).
    assert os.stat(latest_path).st_ino == os.stat(ckpt_dir / "ckpt_step_000010.pt").st_ino

    # Verify best.pt came from step 4 (val_loss=4.0), not step 10 (val_loss=4.1).
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    assert best_ckpt["step"] == 4
    assert math.isclose(best_ckpt["best_val_loss"], 4.0)

    # Resume from latest.pt (step 10 -> 14): step 12 gets val_loss=4.8 (must NOT overwrite best.pt),
    # step 14 gets val_loss=3.5 (MUST update best_val_loss and best.pt!).
    tc_ext = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(run_dir),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=1,
        max_steps=14,
        warmup_steps=1,
        schedule="wsd",
        decay_frac=0.20,
        dtype="float32",
        log_interval=2,
        eval_interval=2,
        eval_batches=2,
        sample_interval=0,
        checkpoint_interval=2,
        keep_last_k=2,
        save_best=True,
        seed=11,
    )
    res_ext = run_training(cfg, tc_ext, device=device, resume_from=latest_path, quiet=True)
    assert math.isclose(res_ext["best_val_loss"], 3.5)

    best_ckpt_after = torch.load(best_path, map_location="cpu", weights_only=False)
    assert best_ckpt_after["step"] == 14
    assert math.isclose(best_ckpt_after["best_val_loss"], 3.5)
    # Pre-cooldown pin from step 8 is still untouched after further pruning.
    assert pin_path.exists()
    assert sorted(p.name for p in ckpt_dir.glob("ckpt_step_*.pt")) == [
        "ckpt_step_000012.pt",
        "ckpt_step_000014.pt",
    ]


def test_training_smoke_on_mps_bf16(tmp_path: Path) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    data_dir = tmp_path / "data"
    _make_synthetic_dataset(data_dir)
    cfg = _tiny_model_config()
    tc = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "run_mps"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=6,
        warmup_steps=1,
        dtype="bfloat16",
        log_interval=3,  # exercises back-to-back unsynced MPS steps in a window
        eval_interval=6,
        eval_batches=2,
        checkpoint_interval=6,
        seed=7,
    )
    assert tc.resolved_peak_tflops == 7.53

    res = run_training(cfg, tc, device=torch.device("mps"), quiet=True)
    m = res["last_metrics"]
    assert math.isfinite(m["train/loss"]) and math.isfinite(m["val/loss"])
    assert m["perf/tokens_per_sec"] > 0 and m["perf/mfu_pct"] > 0
    assert m["memory/mps_allocated_gib"] > 0
    assert (tmp_path / "run_mps" / "checkpoints" / "latest.pt").exists()
    assert (tmp_path / "run_mps" / "checkpoints" / "best.pt").exists()


def test_keyboard_interrupt_mid_grad_accum_saves_exact_resumable_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C mid-accumulation rolls back stream pointer and resumes bit-for-bit."""
    data_dir = tmp_path / "data"
    _make_synthetic_dataset(data_dir)
    cfg = _tiny_model_config()
    device = torch.device("cpu")

    tc_base = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "base"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=4,
        warmup_steps=1,
        dtype="float32",
        log_interval=2,
        eval_interval=0,
        sample_interval=0,
        checkpoint_interval=0,
        seed=55,
    )
    res_base = run_training(cfg, tc_base, device=device, quiet=True)

    orig_next_batch = DeterministicBatchStream.next_batch
    call_count = 0

    def interrupting_next_batch(self: DeterministicBatchStream):
        nonlocal call_count
        call_count += 1
        if call_count == 5:
            _ = orig_next_batch(self)
            raise KeyboardInterrupt
        return orig_next_batch(self)

    tc_int = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "interrupted"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=4,
        warmup_steps=1,
        dtype="float32",
        log_interval=2,
        eval_interval=0,
        sample_interval=0,
        checkpoint_interval=100,
        seed=55,
    )
    monkeypatch.setattr(DeterministicBatchStream, "next_batch", interrupting_next_batch)
    res_int = run_training(cfg, tc_int, device=device, quiet=True)
    monkeypatch.setattr(DeterministicBatchStream, "next_batch", orig_next_batch)

    assert res_int["interrupted"] is True
    assert res_int["final_step"] == 2
    latest_ckpt = tmp_path / "interrupted" / "checkpoints" / "latest.pt"
    assert latest_ckpt.exists()

    res_resumed = run_training(cfg, tc_int, device=device, resume_from=latest_ckpt, quiet=True)
    assert res_resumed["interrupted"] is False
    assert res_resumed["final_step"] == 4
    assert res_resumed["tokens_seen"] == res_base["tokens_seen"]
    for p1, p2 in zip(res_base["model"].parameters(), res_resumed["model"].parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


def test_grad_clip_zero_disables_clipping_and_negative_raises(tmp_path: Path) -> None:
    """grad_clip < 0 raises; grad_clip == 0 leaves gradients unclipped instead of zeroing them."""
    with pytest.raises(ValueError, match="grad_clip must be >= 0"):
        TrainConfig(data_dir="d", run_dir="r", grad_clip=-0.1)

    _make_synthetic_dataset(tmp_path / "data")
    cfg = _tiny_model_config()
    ds = TokenShardDataset.from_dir(tmp_path / "data", "train", seq_len=16)
    device = torch.device("cpu")

    torch.manual_seed(7)
    m_unclipped = BMOLM(cfg).to(device)
    m_huge_clip = BMOLM(cfg).to(device)
    m_huge_clip.load_state_dict(m_unclipped.state_dict())
    init_weights = [p.detach().clone() for p in m_unclipped.parameters()]

    # Use weight_decay=0.0 so only true gradient updates can move parameters.
    opt_unclipped = build_adamw(m_unclipped, lr=1e-3, weight_decay=0.0)
    opt_huge_clip = build_adamw(m_huge_clip, lr=1e-3, weight_decay=0.0)

    s_unclipped = DeterministicBatchStream(ds, batch_size=4, seed=3)
    s_huge_clip = DeterministicBatchStream(ds, batch_size=4, seed=3)

    tc_zero = TrainConfig(
        data_dir=str(tmp_path / "data"),
        run_dir=str(tmp_path / "r0"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=1,
        grad_clip=0.0,
        dtype="float32",
    )
    tc_huge = TrainConfig(
        data_dir=str(tmp_path / "data"),
        run_dir=str(tmp_path / "rh"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=1,
        grad_clip=1e9,
        dtype="float32",
    )

    out_zero = train_step(
        m_unclipped, opt_unclipped, s_unclipped, train_config=tc_zero, lr=1e-3, device=device
    )
    out_huge = train_step(
        m_huge_clip, opt_huge_clip, s_huge_clip, train_config=tc_huge, lr=1e-3, device=device
    )

    assert out_zero["grad_norm"].ndim == 0 and out_zero["grad_norm"].item() > 0.0
    assert math.isclose(out_zero["grad_norm"].item(), out_huge["grad_norm"].item(), rel_tol=1e-6)
    for p_init, p_zero, p_huge in zip(
        init_weights, m_unclipped.parameters(), m_huge_clip.parameters()
    ):
        assert not torch.equal(p_zero, p_init), "Parameters froze when grad_clip=0.0!"
        assert torch.allclose(p_zero, p_huge, atol=1e-6)


def test_mps_bf16_checkpoint_resume_and_optimizer_step_device(tmp_path: Path) -> None:
    """Resuming on MPS restores CPU ByteTensor RNG states and keeps AdamW step counters on CPU."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    data_dir = tmp_path / "data"
    _make_synthetic_dataset(data_dir)
    cfg = _tiny_model_config()
    device = torch.device("mps")
    tok = train_bpe_tokenizer(
        ["Once upon a time BMO played a game."] * 20, vocab_size=256, show_progress=False
    )

    tc_full = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "mps_full"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=4,
        warmup_steps=1,
        z_loss_weight=1e-4,
        dtype="bfloat16",
        log_interval=1,
        eval_interval=2,
        eval_batches=2,
        sample_interval=2,
        sample_prompt="Once",
        sample_max_new_tokens=6,
        sample_temperature=0.8,
        checkpoint_interval=2,
        seed=42,
    )
    res_full = run_training(cfg, tc_full, device=device, tokenizer=tok, quiet=True)

    ckpt_step2 = tmp_path / "mps_full" / "checkpoints" / "ckpt_step_000002.pt"
    ds = TokenShardDataset.from_dir(data_dir, "train", seq_len=16)
    probe_model = BMOLM(cfg).to(device)
    probe_opt = build_adamw(probe_model, lr=tc_full.max_lr)
    probe_stream = DeterministicBatchStream(ds, batch_size=4, seed=42)
    load_checkpoint(
        ckpt_step2, model=probe_model, optimizer=probe_opt, stream=probe_stream, device=device
    )
    for st in probe_opt.state.values():
        assert st["exp_avg"].device.type == "mps"
        assert st["step"].device.type == "cpu"

    tc_resumed = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "mps_resumed"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=4,
        warmup_steps=1,
        z_loss_weight=1e-4,
        dtype="bfloat16",
        log_interval=1,
        eval_interval=2,
        eval_batches=2,
        sample_interval=2,
        sample_prompt="Once",
        sample_max_new_tokens=6,
        sample_temperature=0.8,
        checkpoint_interval=4,
        seed=42,
    )
    res_resumed = run_training(
        cfg, tc_resumed, device=device, tokenizer=tok, resume_from=ckpt_step2, quiet=True
    )

    assert math.isclose(
        res_full["last_metrics"]["train/loss"],
        res_resumed["last_metrics"]["train/loss"],
        rel_tol=1e-5,
        abs_tol=1e-5,
    )
    for p1, p2 in zip(res_full["model"].parameters(), res_resumed["model"].parameters()):
        assert torch.allclose(p1, p2, atol=1e-5)


def test_compile_model_saves_clean_unprefixed_checkpoint_on_mps(tmp_path: Path) -> None:
    """compile_model=True trains through torch.compile while saving unwrapped state_dict keys."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    data_dir = tmp_path / "data"
    _make_synthetic_dataset(data_dir)
    cfg = _tiny_model_config()
    tc = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "run_compiled"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=1,
        max_steps=3,
        warmup_steps=1,
        dtype="bfloat16",
        compile_model=True,
        log_interval=3,
        eval_interval=3,
        eval_batches=2,
        sample_interval=0,
        checkpoint_interval=3,
        seed=13,
    )
    res = run_training(cfg, tc, device=torch.device("mps"), quiet=True)
    assert math.isfinite(res["last_metrics"]["train/loss"])

    ckpt = torch.load(
        tmp_path / "run_compiled" / "checkpoints" / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert all(not k.startswith("_orig_mod.") for k in ckpt["model"].keys())
    assert "tok_emb.weight" in ckpt["model"]


def test_batch_stream_resume_across_batch_size_and_seed_changes(tmp_path: Path) -> None:
    """Resuming stream preserves seed and sample_idx without duplicating or dropping blocks."""
    # 161 tokens with seq_len=4 -> 40 distinct blocks whose first token IDs are 0, 4, ..., 156.
    np.arange(161, dtype=np.uint16).tofile(tmp_path / "train_000.bin")
    ds = TokenShardDataset.from_dir(tmp_path, "train", seq_len=4)
    assert len(ds) == 40

    stream = DeterministicBatchStream(ds, batch_size=8, seed=123)
    seen_before: list[int] = []
    for _ in range(2):
        bx, _ = stream.next_batch()
        seen_before.extend(bx[:, 0].tolist())
    assert len(seen_before) == 16
    saved_state = stream.state_dict()

    # 1. Decreasing batch_size (8 -> 4) + passing a different constructor seed (42 vs 123)
    # must restore seed=123 and sample_idx=16, yielding the remaining 24 blocks with 0 duplicates.
    resumed_small = DeterministicBatchStream(ds, batch_size=4, seed=42)
    resumed_small.load_state_dict(saved_state)
    assert resumed_small.seed == 123
    seen_after_small: list[int] = []
    for _ in range(6):
        bx, _ = resumed_small.next_batch()
        seen_after_small.extend(bx[:, 0].tolist())
    assert resumed_small.epoch == 0
    assert set(seen_before).isdisjoint(seen_after_small)
    assert len(set(seen_before) | set(seen_after_small)) == 40

    # 2. Increasing batch_size (8 -> 16) at sample_idx=16 still fits one full 16-sample batch
    # in epoch 0 (samples 16..31) rather than falsely jumping straight to epoch 1.
    resumed_large = DeterministicBatchStream(ds, batch_size=16, seed=123)
    resumed_large.load_state_dict(saved_state)
    bx_large, _ = resumed_large.next_batch()
    assert resumed_large.epoch == 0
    assert set(seen_before).isdisjoint(bx_large[:, 0].tolist())

    # 3. Mismatched dataset length (e.g., changed seq_len) raises ValueError immediately.
    ds_diff_seq = TokenShardDataset.from_dir(tmp_path, "train", seq_len=8)
    bad_stream = DeterministicBatchStream(ds_diff_seq, batch_size=4, seed=123)
    with pytest.raises(ValueError, match="dataset_len"):
        bad_stream.load_state_dict(saved_state)


def test_load_checkpoint_validates_model_config_and_cli_hydrates_resume(tmp_path: Path) -> None:
    """load_checkpoint rejects mismatched tie_weights; scripts/train.py inherits saved configs."""
    import importlib.util
    import sys

    data_dir = tmp_path / "data"
    _make_synthetic_dataset(data_dir)
    device = torch.device("cpu")

    untied_cfg = ModelConfig(
        vocab_size=ModelConfig.bmo_micro().vocab_size,
        d_model=ModelConfig.bmo_micro().d_model,
        n_layers=ModelConfig.bmo_micro().n_layers,
        n_heads=ModelConfig.bmo_micro().n_heads,
        n_kv_heads=ModelConfig.bmo_micro().n_kv_heads,
        d_ff=ModelConfig.bmo_micro().d_ff,
        max_seq_len=ModelConfig.bmo_micro().max_seq_len,
        qk_norm=True,
        tie_weights=False,
    )
    tc = TrainConfig(
        data_dir=str(data_dir),
        run_dir=str(tmp_path / "run_untied"),
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_steps=5000,
        max_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=250,
        schedule="cosine",
        decay_embeddings=False,
        z_loss_weight=1e-4,
        dtype="float32",
        seed=777,
    )
    ds = TokenShardDataset.from_dir(data_dir, "train", seq_len=16)
    stream = DeterministicBatchStream(ds, batch_size=4, seed=777)
    model_untied = BMOLM(untied_cfg)
    opt_untied = build_adamw(model_untied, lr=3e-4, decay_embeddings=False)
    ckpt_path = tmp_path / "untied.pt"
    from bmo_llm.train import save_checkpoint

    save_checkpoint(
        ckpt_path,
        model=model_untied,
        optimizer=opt_untied,
        stream=stream,
        step=1200,
        tokens_seen=1200 * tc.tokens_per_step,
        best_val_loss=3.2,
        train_config=tc,
        device=device,
    )

    # Loading an untied checkpoint into a tied BMOLM must raise ValueError instead of clobbering tok_emb.
    tied_cfg = ModelConfig(
        vocab_size=untied_cfg.vocab_size,
        d_model=untied_cfg.d_model,
        n_layers=untied_cfg.n_layers,
        n_heads=untied_cfg.n_heads,
        n_kv_heads=untied_cfg.n_kv_heads,
        d_ff=untied_cfg.d_ff,
        max_seq_len=untied_cfg.max_seq_len,
        qk_norm=True,
        tie_weights=True,
    )
    model_tied = BMOLM(tied_cfg)
    opt_tied = build_adamw(model_tied, lr=3e-4, decay_embeddings=False)
    with pytest.raises(ValueError, match="model_config"):
        load_checkpoint(ckpt_path, model=model_tied, optimizer=opt_tied, stream=stream, device=device)

    # scripts/train.py --resume hydrates saved ModelConfig & TrainConfig while applying explicit overrides.
    spec = importlib.util.spec_from_file_location("bmo_train_cli", Path("scripts/train.py"))
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cli_mod
    spec.loader.exec_module(cli_mod)

    parser = cli_mod.build_parser()
    args = parser.parse_args(["--resume", str(ckpt_path), "--max-steps", "8000"])
    resolved_mcfg, resolved_tcfg = cli_mod.resolve_configs(args)
    assert resolved_mcfg == untied_cfg
    assert resolved_tcfg.max_steps == 8000
    assert resolved_tcfg.max_lr == 3e-4
    assert resolved_tcfg.schedule == "cosine"
    assert resolved_tcfg.z_loss_weight == 1e-4
    assert resolved_tcfg.decay_embeddings is False
    assert resolved_tcfg.seed == 777
    assert resolved_tcfg.run_dir == str(tmp_path / "run_untied")

    bad_args = parser.parse_args(["--resume", str(ckpt_path), "--preset", "flagship"])
    with pytest.raises(ValueError, match="conflict"):
        cli_mod.resolve_configs(bad_args)
