"""Pretraining evaluation harness: BPB, prompt suites, and zero-shot benchmarks (Phase 4A).

Supports:
  - Held-out validation loss, perplexity, and tokenizer-independent Bits-Per-Byte (BPB).
  - Curated qualitative prompt suites (`tinystories` and `general`) with isolated RNG.
  - Zero-shot log-likelihood evaluation for base LMs:
      * Multiple-choice (`hellaswag`, `piqa`, `arc_easy`): raw `acc` and byte-length-
        normalized `acc_norm` (lm-evaluation-harness convention).
      * Long-range word prediction (`lambada`): exact-match final-word accuracy & perplexity.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from bmo_llm.config import ModelConfig
from bmo_llm.data import TokenShardDataset, load_dataset_meta
from bmo_llm.model import BMOLM
from bmo_llm.tokenizer import Tokenizer
from bmo_llm.train import (
    autocast_context,
    capture_rng_state,
    evaluate as eval_shard_loss,
    loss_to_bpb,
    restore_rng_state,
    seed_everything,
)

PROMPT_SUITES: dict[str, tuple[str, ...]] = {
    "tinystories": (
        "Once upon a time, a little girl named Lily",
        "One sunny morning, Tom found a strange blue box",
        "There was a small robot who loved to help",
        "Max wanted to bake a cake for his mom, so",
        "In a quiet forest, a tiny rabbit heard a sound",
    ),
    "general": (
        "Photosynthesis is the process by which plants",
        "The water cycle begins when the sun heats",
        "In computer science, a binary search algorithm works by",
        "During the Industrial Revolution in the 18th century,",
        "Gravity is a fundamental force of nature that",
    ),
}

BENCHMARK_RANDOM_BASELINES: dict[str, float] = {
    "hellaswag": 0.25,
    "piqa": 0.50,
    "arc_easy": 0.25,
    "lambada": 0.0,
}


@dataclass(frozen=True)
class MultipleChoiceExample:
    context: str
    choices: tuple[str, ...]
    label: int


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[BMOLM, dict[str, Any]]:
    """Reconstruct `BMOLM` in eval mode from any Phase 3 checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = BMOLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    meta = {
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "model_config": ckpt["model_config"],
    }
    return model, meta


def _split_continuation_ids(
    tokenizer: Tokenizer,
    context: str,
    continuation: str,
    max_seq_len: int,
) -> tuple[list[int], int]:
    """Encode `context + continuation` and return `(token_ids, continuation_start_idx)`.

    Handles rare BPE boundary merges cleanly and left-truncates context if needed
    so the continuation always stays inside `max_seq_len`.
    """
    ctx_ids = tokenizer.encode(context)
    full_ids = tokenizer.encode(context + continuation)

    # Longest common prefix between ctx_ids and full_ids (usually exact len(ctx_ids)).
    prefix_len = 0
    limit = min(len(ctx_ids), len(full_ids) - 1)
    while prefix_len < limit and ctx_ids[prefix_len] == full_ids[prefix_len]:
        prefix_len += 1

    # Ensure at least 1 context token predicts the first continuation token.
    if prefix_len == 0:
        if len(full_ids) < 2:
            full_ids = [tokenizer.eot_id] + full_ids
        prefix_len = 1

    if len(full_ids) > max_seq_len:
        trim = len(full_ids) - max_seq_len
        full_ids = full_ids[trim:]
        prefix_len = max(1, prefix_len - trim)

    return full_ids, prefix_len


@torch.no_grad()
def score_continuations(
    model: nn.Module,
    tokenizer: Tokenizer,
    context: str,
    continuations: Sequence[str],
    *,
    max_seq_len: int,
    device: torch.device,
    dtype: str = "bfloat16",
) -> list[tuple[float, float]]:
    """Score each continuation in one batched forward pass.

    Returns a list of `(sum_logprob, byte_normalized_logprob)` tuples computed
    strictly over continuation token positions (context tokens contribute 0).
    """
    encoded: list[tuple[list[int], int, int]] = []
    max_len = 0
    for cont in continuations:
        ids, start_idx = _split_continuation_ids(tokenizer, context, cont, max_seq_len)
        n_bytes = max(1, len(cont.encode("utf-8")))
        encoded.append((ids, start_idx, n_bytes))
        max_len = max(max_len, len(ids))

    bsz = len(encoded)
    pad_id = tokenizer.pad_id
    batch = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    for row, (ids, _, _) in enumerate(encoded):
        batch[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    with autocast_context(device, dtype):
        logits, _, _ = model(batch)
    log_probs = F.log_softmax(logits.float(), dim=-1)

    results: list[tuple[float, float]] = []
    for row, (ids, start_idx, n_bytes) in enumerate(encoded):
        # Logit at position (j - 1) predicts token ids[j].
        target_ids = batch[row, start_idx : len(ids)]
        pred_log_probs = log_probs[row, start_idx - 1 : len(ids) - 1, :]
        token_lps = pred_log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        sum_lp = float(token_lps.sum().item())
        results.append((sum_lp, sum_lp / n_bytes))
    return results


@torch.no_grad()
def evaluate_multiple_choice(
    model: nn.Module,
    tokenizer: Tokenizer,
    examples: Sequence[MultipleChoiceExample],
    *,
    max_seq_len: int,
    device: torch.device,
    dtype: str = "bfloat16",
) -> dict[str, float]:
    """Evaluate zero-shot multiple-choice accuracy (`acc` and byte-normalized `acc_norm`)."""
    if not examples:
        raise ValueError("examples must be non-empty.")

    was_training = model.training
    model.eval()
    correct_raw = 0
    correct_norm = 0
    try:
        for ex in examples:
            scores = score_continuations(
                model,
                tokenizer,
                ex.context,
                ex.choices,
                max_seq_len=max_seq_len,
                device=device,
                dtype=dtype,
            )
            pred_raw = max(range(len(scores)), key=lambda i: scores[i][0])
            pred_norm = max(range(len(scores)), key=lambda i: scores[i][1])
            if pred_raw == ex.label:
                correct_raw += 1
            if pred_norm == ex.label:
                correct_norm += 1
    finally:
        if was_training:
            model.train()

    n = len(examples)
    return {"acc": correct_raw / n, "acc_norm": correct_norm / n, "n": float(n)}


@torch.no_grad()
def evaluate_lambada(
    model: nn.Module,
    tokenizer: Tokenizer,
    passages: Sequence[str],
    *,
    max_seq_len: int,
    device: torch.device,
    dtype: str = "bfloat16",
) -> dict[str, float]:
    """Evaluate LAMBADA final-word greedy exact-match accuracy and target-word perplexity."""
    if not passages:
        raise ValueError("passages must be non-empty.")

    was_training = model.training
    model.eval()
    correct = 0
    total_nll = 0.0
    evaluated = 0
    try:
        for text in passages:
            stripped = text.strip()
            if " " not in stripped:
                continue
            prefix, target_word = stripped.rsplit(" ", 1)
            cont = " " + target_word
            ids, start_idx = _split_continuation_ids(tokenizer, prefix, cont, max_seq_len)

            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with autocast_context(device, dtype):
                logits, _, _ = model(inp)
            pred_logits = logits[0, start_idx - 1 : len(ids) - 1, :].float()
            targets = inp[0, start_idx : len(ids)]

            # Exact-match: every subword token of the final word must be the greedy argmax.
            if torch.equal(pred_logits.argmax(dim=-1), targets):
                correct += 1

            log_probs = F.log_softmax(pred_logits, dim=-1)
            word_lp = float(log_probs.gather(-1, targets.unsqueeze(-1)).sum().item())
            total_nll += -word_lp
            evaluated += 1
    finally:
        if was_training:
            model.train()

    if evaluated == 0:
        raise ValueError("No valid multi-word passages found for LAMBADA evaluation.")

    mean_nll = total_nll / evaluated
    return {
        "acc": correct / evaluated,
        "ppl": math.exp(min(mean_nll, 50.0)),
        "n": float(evaluated),
    }


@torch.no_grad()
def evaluate_val_bpb(
    model: BMOLM,
    data_dir: str | Path,
    *,
    seq_len: int | None = None,
    batch_size: int = 8,
    max_batches: int | None = 50,
    device: torch.device,
    dtype: str = "bfloat16",
) -> dict[str, float]:
    """Evaluate validation loss, perplexity, and exact BPB over `data_dir/val_*.bin`."""
    meta = load_dataset_meta(data_dir)
    val_bpt = float(meta["val"]["bytes_per_token"])
    eff_seq_len = model.config.max_seq_len if seq_len is None else seq_len
    val_ds = TokenShardDataset.from_dir(data_dir, "val", eff_seq_len)
    n_avail = len(val_ds) // batch_size
    n_batches = n_avail if max_batches is None else min(max_batches, n_avail)

    val_loss = eval_shard_loss(
        model,
        val_ds,
        batch_size=batch_size,
        max_batches=n_batches,
        device=device,
        dtype=dtype,
    )
    return {
        "val_loss": val_loss,
        "val_bpb": loss_to_bpb(val_loss, val_bpt),
        "val_perplexity": math.exp(min(val_loss, 20.0)),
        "val_tokens": float(n_batches * batch_size * eff_seq_len),
    }


@torch.no_grad()
def run_prompt_suite(
    model: BMOLM,
    tokenizer: Tokenizer,
    suite_name: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int | None = 40,
    seed: int = 42,
    device: torch.device,
    dtype: str = "bfloat16",
) -> list[dict[str, str]]:
    """Generate completions for a fixed prompt suite with isolated RNG & KV-cache."""
    if suite_name not in PROMPT_SUITES:
        raise ValueError(f"Unknown prompt suite {suite_name!r}; expected {list(PROMPT_SUITES)}")

    was_training = model.training
    rng_backup = capture_rng_state(device)
    model.eval()
    outputs: list[dict[str, str]] = []
    try:
        seed_everything(seed, device)
        for prompt in PROMPT_SUITES[suite_name]:
            prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            with autocast_context(device, dtype):
                out_ids = model.generate(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k if temperature > 0.0 else None,
                    eos_token_id=tokenizer.eot_id,
                    use_cache=True,
                )
            full_text = tokenizer.decode(out_ids[0].tolist())
            outputs.append({"prompt": prompt, "completion": full_text})
    finally:
        restore_rng_state(rng_backup, device)
        if was_training:
            model.train()
    return outputs


def _clean_hellaswag_text(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def load_benchmark_examples(
    benchmark: str,
    *,
    max_examples: int | None = None,
    hf_token: str | bool | None = None,
) -> list[Any]:
    """Load public Hugging Face validation/test examples for a supported benchmark."""
    from datasets import load_dataset

    token: str | bool = (os.environ.get("HF_TOKEN") or False) if hf_token is None else hf_token

    if benchmark == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation", streaming=True, token=token)
        out: list[MultipleChoiceExample] = []
        for row in ds:
            ctx = _clean_hellaswag_text(
                f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}"
            )
            choices = tuple(" " + _clean_hellaswag_text(e) for e in row["endings"])
            out.append(MultipleChoiceExample(ctx, choices, int(row["label"])))
            if max_examples is not None and len(out) >= max_examples:
                break
        return out

    if benchmark == "piqa":
        ds = load_dataset("baber/piqa", split="validation", streaming=True, token=token)
        out = []
        for row in ds:
            ctx = f"Question: {row['goal'].strip()}\nAnswer:"
            choices = (" " + row["sol1"].strip(), " " + row["sol2"].strip())
            out.append(MultipleChoiceExample(ctx, choices, int(row["label"])))
            if max_examples is not None and len(out) >= max_examples:
                break
        return out

    if benchmark == "arc_easy":
        ds = load_dataset(
            "allenai/ai2_arc", "ARC-Easy", split="test", streaming=True, token=token
        )
        out = []
        for row in ds:
            labels: list[str] = row["choices"]["label"]
            texts: list[str] = row["choices"]["text"]
            key = str(row["answerKey"])
            if key not in labels:
                continue
            ctx = f"Question: {row['question'].strip()}\nAnswer:"
            choices = tuple(" " + t.strip() for t in texts)
            out.append(MultipleChoiceExample(ctx, choices, labels.index(key)))
            if max_examples is not None and len(out) >= max_examples:
                break
        return out

    if benchmark == "lambada":
        ds = load_dataset(
            "EleutherAI/lambada_openai", "en", split="test", streaming=True, token=token
        )
        texts_out: list[str] = []
        for row in ds:
            texts_out.append(str(row["text"]))
            if max_examples is not None and len(texts_out) >= max_examples:
                break
        return texts_out

    raise ValueError(
        f"Unknown benchmark {benchmark!r}; expected one of {list(BENCHMARK_RANDOM_BASELINES)}"
    )
