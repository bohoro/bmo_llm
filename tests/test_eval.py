"""Offline unit tests for Phase 4A evaluation harness (no network required)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from bmo_llm.config import ModelConfig
from bmo_llm.eval import (
    MultipleChoiceExample,
    evaluate_lambada,
    evaluate_multiple_choice,
    evaluate_val_bpb,
    load_model_from_checkpoint,
    run_prompt_suite,
    score_continuations,
)
from bmo_llm.model import BMOLM
from bmo_llm.optim import build_adamw
from bmo_llm.tokenizer import train_bpe_tokenizer
from bmo_llm.train import DeterministicBatchStream, TrainConfig, loss_to_bpb, save_checkpoint
from bmo_llm.data import TokenShardDataset


class _FixedLogitsLM(nn.Module):
    """Deterministic mock LM returning fixed per-token logits for exact math verification."""

    def __init__(self, vocab_size: int, preferred_token_ids: list[int], high_logit: float = 10.0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        base = torch.zeros(vocab_size, dtype=torch.float32)
        for tid in preferred_token_ids:
            base[tid] = high_logit
        self.register_buffer("base_logits", base)

    def forward(self, input_ids: torch.Tensor):
        bsz, seq_len = input_ids.shape
        logits = self.base_logits.view(1, 1, -1).expand(bsz, seq_len, -1).clone()
        return logits, None, None


def _build_test_tokenizer():
    corpus = [
        "The cat sat on the mat. The dog ran fast in the park.\n"
        "Question: What is the color of the sky?\nAnswer: blue red green yellow\n"
    ] * 40
    return train_bpe_tokenizer(corpus, vocab_size=320, show_progress=False)


def test_score_continuations_ignores_context_and_normalizes_by_bytes() -> None:
    tok = _build_test_tokenizer()
    good_ids = tok.encode(" blue")
    mock = _FixedLogitsLM(tok.vocab_size, preferred_token_ids=good_ids, high_logit=8.0)

    # Identical continuations with completely different contexts must score identically,
    # proving context tokens never leak into continuation scores.
    s1 = score_continuations(
        mock, tok, "Short context", [" blue", " red"], max_seq_len=64, device=torch.device("cpu"), dtype="float32"
    )
    s2 = score_continuations(
        mock,
        tok,
        "A much longer and totally different context paragraph here",
        [" blue", " red"],
        max_seq_len=64,
        device=torch.device("cpu"),
        dtype="float32",
    )

    assert math.isclose(s1[0][0], s2[0][0], rel_tol=1e-6)
    assert math.isclose(s1[1][0], s2[1][0], rel_tol=1e-6)
    # Preferred choice ' blue' beats ' red' on both raw and byte-normalized log-likelihood.
    assert s1[0][0] > s1[1][0]
    assert s1[0][1] > s1[1][1]
    # Exact byte-length normalization check: norm_lp == sum_lp / len(" blue".encode("utf-8"))
    assert math.isclose(s1[0][1], s1[0][0] / len(b" blue"), rel_tol=1e-6)


def test_evaluate_multiple_choice_and_lambada_exact_metrics() -> None:
    tok = _build_test_tokenizer()
    target_word_ids = tok.encode(" mat")
    mock = _FixedLogitsLM(tok.vocab_size, preferred_token_ids=target_word_ids, high_logit=12.0)

    examples = [
        MultipleChoiceExample("The cat sat on the", (" mat", " dog"), label=0),
        MultipleChoiceExample("The cat sat on the", (" dog", " mat"), label=1),
    ]
    mc = evaluate_multiple_choice(
        mock, tok, examples, max_seq_len=64, device=torch.device("cpu"), dtype="float32"
    )
    assert mc["acc"] == 1.0
    assert mc["acc_norm"] == 1.0
    assert mc["n"] == 2.0

    passages = [
        "The cat sat on the mat",  # preferred -> exact match!
        "The cat sat on the dog",  # not preferred -> miss!
    ]
    lam = evaluate_lambada(
        mock, tok, passages, max_seq_len=64, device=torch.device("cpu"), dtype="float32"
    )
    assert lam["n"] == 2.0
    assert math.isclose(lam["acc"], 0.5)
    assert math.isfinite(lam["ppl"]) and lam["ppl"] > 1.0


@pytest.mark.parametrize("device_name", ["cpu", "mps"])
def test_checkpoint_load_val_bpb_and_prompt_suite(tmp_path: Path, device_name: str) -> None:
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    device = torch.device(device_name)
    tok = _build_test_tokenizer()

    # Create a tiny synthetic validation shard
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    rng.integers(0, tok.vocab_size, size=512, dtype=np.uint16).tofile(data_dir / "train_000.bin")
    rng.integers(0, tok.vocab_size, size=512, dtype=np.uint16).tofile(data_dir / "val_000.bin")
    (data_dir / "meta.json").write_text(
        json.dumps(
            {
                "vocab_size": tok.vocab_size,
                "train": {"bytes_per_token": 4.0},
                "val": {"bytes_per_token": 4.25},
            }
        ),
        encoding="utf-8",
    )

    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=48,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        max_seq_len=64,
        tie_weights=True,
    )
    model = BMOLM(cfg).to(device)
    opt = build_adamw(model, lr=1e-3)
    ds = TokenShardDataset.from_dir(data_dir, "train", seq_len=16)
    stream = DeterministicBatchStream(ds, batch_size=4, seed=1)
    tc = TrainConfig(data_dir=str(data_dir), run_dir=str(tmp_path / "run"), seq_len=16)

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        stream=stream,
        step=42,
        tokens_seen=12345,
        best_val_loss=3.21,
        train_config=tc,
        device=device,
    )

    loaded, meta = load_model_from_checkpoint(ckpt_path, device=device)
    assert meta["step"] == 42
    assert meta["tokens_seen"] == 12345
    assert math.isclose(meta["best_val_loss"], 3.21)
    assert loaded.num_parameters() == cfg.total_params()

    dtype = "bfloat16" if device_name == "mps" else "float32"
    val_stats = evaluate_val_bpb(
        loaded, data_dir, seq_len=16, batch_size=4, max_batches=4, device=device, dtype=dtype
    )
    assert math.isclose(
        val_stats["val_bpb"], loss_to_bpb(val_stats["val_loss"], 4.25), rel_tol=1e-9
    )

    samples = run_prompt_suite(
        loaded, tok, "tinystories", max_new_tokens=8, temperature=0.0, device=device, dtype=dtype
    )
    assert len(samples) == 5
    assert all(s["completion"].startswith(s["prompt"]) for s in samples)
