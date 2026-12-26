"""Train the foundational `bmo_32k` Byte-Level BPE tokenizer (Phase 1B).

Streams a multi-domain text mixture from Hugging Face Hub without downloading
full archives:
  - 75% HuggingFaceFW/fineweb-edu (sample-10BT)  — educational web prose
  - 15% codeparrot/codeparrot-clean              — deduplicated Python code
  - 10% roneneldan/TinyStories                   — simple stories & dialogue

Saves the trained tokenizer to `data/tokenizer/bmo_32k.json` and prints a
compression & tokenization inspection report across prose, stories, code, and math.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset

from bmo_llm.tokenizer import DEFAULT_VOCAB_SIZE, SPECIAL_TOKENS, Tokenizer, train_bpe_tokenizer

BYTES_PER_MB = 1024 * 1024
MAX_DOC_CHARS = 100_000  # Skip abnormally huge blobs (e.g., minified/generated files).


@dataclass(frozen=True)
class SourceSpec:
    name: str
    dataset_id: str
    config: str | None
    text_column: str
    weight: float


DEFAULT_MIX: tuple[SourceSpec, ...] = (
    SourceSpec("fineweb-edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 0.75),
    SourceSpec("codeparrot", "codeparrot/codeparrot-clean", None, "content", 0.15),
    SourceSpec("tinystories", "roneneldan/TinyStories", None, "text", 0.10),
)


def stream_source_batches(
    spec: SourceSpec,
    target_bytes: int,
    batch_size: int,
    hf_token: str | bool,
) -> Iterator[list[str]]:
    """Yield batches of texts from one HF streaming dataset up to `target_bytes`."""
    ds = load_dataset(
        spec.dataset_id,
        spec.config,
        split="train",
        streaming=True,
        token=hf_token,
    )

    seen_bytes = 0
    seen_docs = 0
    skipped_large = 0
    batch: list[str] = []
    t0 = time.perf_counter()

    print(
        f"[{spec.name}] Streaming up to {target_bytes / BYTES_PER_MB:.1f} MiB "
        f"from {spec.dataset_id}..."
    )

    for row in ds:
        text = row.get(spec.text_column)
        if not isinstance(text, str) or not text:
            continue
        if len(text) > MAX_DOC_CHARS:
            skipped_large += 1
            continue

        doc_bytes = len(text.encode("utf-8"))
        batch.append(text)
        seen_bytes += doc_bytes
        seen_docs += 1

        if len(batch) >= batch_size:
            yield batch
            batch = []

        if seen_bytes >= target_bytes:
            break

    if batch:
        yield batch

    elapsed = time.perf_counter() - t0
    print(
        f"[{spec.name}] Done: {seen_bytes / BYTES_PER_MB:.1f} MiB across "
        f"{seen_docs:,} docs (skipped {skipped_large:,} >100k chars) in {elapsed:.1f}s"
    )


def mixed_corpus_iterator(
    target_mb: float,
    batch_size: int,
    hf_token: str | bool,
) -> Iterator[list[str]]:
    """Stream each domain sequentially up to its target byte budget."""
    total_bytes = int(target_mb * BYTES_PER_MB)
    for spec in DEFAULT_MIX:
        source_bytes = int(total_bytes * spec.weight)
        yield from stream_source_batches(
            spec=spec,
            target_bytes=source_bytes,
            batch_size=batch_size,
            hf_token=hf_token,
        )


def inspect_tokenizer(tok: Tokenizer) -> None:
    """Print compression ratios and sample splits across four domains."""
    samples = {
        "Educational prose": (
            "Photosynthesis converts light energy into chemical energy stored in glucose. "
            "Inside plant chloroplasts, chlorophyll absorbs blue and red wavelengths."
        ),
        "TinyStories": (
            "Once upon a time, a little robot named BMO found a shiny blue pebble by the river. "
            '"Look, Finn!" BMO cheered. "It sparkles in the sun!"'
        ),
        "Python code": (
            "def scaled_dot_product(q: Tensor, k: Tensor, v: Tensor) -> Tensor:\n"
            "    scale = q.shape[-1] ** -0.5\n"
            "    scores = (q @ k.transpose(-2, -1)) * scale\n"
            "    return scores.softmax(dim=-1) @ v\n"
        ),
        "Math & numbers": (
            "In 2026, a Mac M4 Pro with 48 GB memory hit 7.53 TFLOPS. "
            "Chinchilla scaling estimates C = 6 * 75000000 * 1500000000 = 6.75e17 FLOPs."
        ),
    }

    print("\n=== Tokenizer Inspection ===")
    print(f"Vocab size: {tok.vocab_size:,} (fits in uint16: {tok.vocab_size <= 65_536})")
    print(
        f"Special IDs: eot={tok.eot_id}, pad={tok.pad_id}, "
        f"im_start={tok.im_start_id}, im_end={tok.im_end_id}"
    )

    for label, text in samples.items():
        ids = tok.encode(text)
        assert tok.decode(ids) == text, f"Round-trip failed for {label}!"
        n_bytes = len(text.encode("utf-8"))
        bpt = n_bytes / len(ids)
        preview = [tok.decode([i]) for i in ids[:16]]
        print(f"\n[{label}] {n_bytes} bytes -> {len(ids)} tokens ({bpt:.2f} bytes/tok)")
        print(f"  First 16 pieces: {preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the foundational bmo_32k BPE tokenizer.")
    parser.add_argument(
        "--target-mb",
        type=float,
        default=1500.0,
        help="Total UTF-8 text budget in MiB across all domains (default: 1500 MiB ≈ 1.5 GiB).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULT_VOCAB_SIZE,
        help=f"Vocabulary size (default: {DEFAULT_VOCAB_SIZE}).",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum pair frequency for BPE merges (default: 2).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Docs per batch sent to Rust trainer (default: 1000).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/tokenizer/bmo_32k.json"),
        help="Output path for trained tokenizer JSON.",
    )
    args = parser.parse_args()

    # Use HF_TOKEN env var if explicitly provided; otherwise anonymous access for public repos
    # (avoids failing on stale cached OAuth tokens in ~/.cache/huggingface/token).
    hf_token: str | bool = os.environ.get("HF_TOKEN") or False

    print(
        f"Training bmo_32k BPE: vocab_size={args.vocab_size:,}, "
        f"special_tokens={len(SPECIAL_TOKENS)}, target={args.target_mb:.0f} MiB"
    )
    t0 = time.perf_counter()

    iterator = mixed_corpus_iterator(
        target_mb=args.target_mb,
        batch_size=args.batch_size,
        hf_token=hf_token,
    )
    tok = train_bpe_tokenizer(
        text_iterator=iterator,
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=args.min_frequency,
        show_progress=True,
    )

    tok.save(args.output)
    total_s = time.perf_counter() - t0
    size_kb = args.output.stat().st_size / 1024
    print(f"\nSaved tokenizer to {args.output} ({size_kb:.1f} KiB) in {total_s:.1f}s")

    inspect_tokenizer(tok)


if __name__ == "__main__":
    main()
