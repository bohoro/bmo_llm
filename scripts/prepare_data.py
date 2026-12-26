"""Tokenize pretraining corpora into flat `uint16` binary shards (Phase 1C).

Supports:
  - `tinystories`: uses official disjoint `train` and `validation` splits.
  - `fineweb-edu`: streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`) and carves
    out a strict document-level validation split first so there is zero leakage.

Outputs into `<output-dir>/`:
  - `val_000.bin`, ...
  - `train_000.bin`, `train_001.bin`, ...
  - `meta.json` (exact token counts, UTF-8 byte counts for BPB, vocab/EOT info)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from datasets import load_dataset

from bmo_llm.tokenizer import Tokenizer


@dataclass
class SplitStats:
    docs: int = 0
    tokens: int = 0
    utf8_bytes: int = 0
    shards: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        bpt = self.utf8_bytes / self.tokens if self.tokens else 0.0
        return {
            "docs": self.docs,
            "tokens": self.tokens,
            "utf8_bytes": self.utf8_bytes,
            "bytes_per_token": round(bpt, 4),
            "shards": self.shards or [],
        }


class ShardWriter:
    """Incrementally writes token IDs to fixed-size `uint16` `.bin` shard files."""

    def __init__(self, out_dir: Path, split: str, shard_tokens: int) -> None:
        self.out_dir = out_dir
        self.split = split
        self.shard_tokens = shard_tokens
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self._shard_idx = 0
        self._tokens_in_shard = 0
        self._file = None
        self.shard_names: list[str] = []
        self.total_tokens = 0

    def _open_next(self) -> None:
        if self._file is not None:
            self._file.close()
        name = f"{self.split}_{self._shard_idx:03d}.bin"
        self.shard_names.append(name)
        self._file = (self.out_dir / name).open("wb")
        self._shard_idx += 1
        self._tokens_in_shard = 0

    def write(self, tokens: np.ndarray) -> None:
        if tokens.dtype != np.uint16:
            raise TypeError(f"Expected uint16 array, got {tokens.dtype}")
        offset = 0
        n = len(tokens)
        while offset < n:
            if self._file is None or self._tokens_in_shard >= self.shard_tokens:
                self._open_next()
            room = self.shard_tokens - self._tokens_in_shard
            take = min(room, n - offset)
            tokens[offset : offset + take].tofile(self._file)
            offset += take
            self._tokens_in_shard += take
            self.total_tokens += take

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def write_split_from_docs(
    docs_iter: Iterator[str],
    tok: Tokenizer,
    out_dir: Path,
    split: str,
    shard_tokens: int,
    batch_size: int,
    max_tokens: int | None = None,
) -> SplitStats:
    """Encode documents in batches and stream into `uint16` shards."""
    if tok.vocab_size > 65_536:
        raise ValueError(f"vocab_size={tok.vocab_size} does not fit in uint16.")

    writer = ShardWriter(out_dir=out_dir, split=split, shard_tokens=shard_tokens)
    stats = SplitStats()
    batch: list[str] = []
    t0 = time.perf_counter()
    last_log = t0

    def flush(texts: list[str]) -> None:
        encoded = tok.encode_batch(texts, add_eot=True)
        flat = [tid for seq in encoded for tid in seq]
        arr = np.asarray(flat, dtype=np.uint16)
        writer.write(arr)
        stats.docs += len(texts)
        stats.tokens += len(flat)
        stats.utf8_bytes += sum(len(t.encode("utf-8")) for t in texts)

    try:
        for text in docs_iter:
            if not isinstance(text, str) or not text:
                continue
            batch.append(text)
            if len(batch) >= batch_size:
                flush(batch)
                batch = []
                now = time.perf_counter()
                if now - last_log >= 5.0:
                    rate = stats.tokens / max(now - t0, 1e-6) / 1e6
                    print(
                        f"[{split}] {stats.docs:,} docs | {stats.tokens / 1e6:.2f}M tokens "
                        f"({rate:.2f}M tok/s)"
                    )
                    last_log = now
                if max_tokens is not None and stats.tokens >= max_tokens:
                    break
        if batch and (max_tokens is None or stats.tokens < max_tokens):
            flush(batch)
    finally:
        writer.close()

    stats.shards = writer.shard_names
    elapsed = time.perf_counter() - t0
    bpt = stats.utf8_bytes / max(stats.tokens, 1)
    print(
        f"[{split}] Done: {stats.docs:,} docs | {stats.tokens:,} tokens | "
        f"{bpt:.2f} bytes/tok | {len(stats.shards)} shard(s) in {elapsed:.1f}s"
    )
    return stats


def iter_hf_texts(
    dataset_id: str,
    config: str | None,
    split: str,
    text_col: str,
    hf_token: str | bool,
) -> Iterator[str]:
    ds = load_dataset(dataset_id, config, split=split, streaming=True, token=hf_token)
    for row in ds:
        text = row.get(text_col)
        if isinstance(text, str) and text:
            yield text


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare uint16 pretraining shards.")
    parser.add_argument(
        "--dataset",
        choices=["tinystories", "fineweb-edu"],
        required=True,
        help="Dataset to tokenize.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/tokenizer/bmo_32k.json"),
        help="Path to trained bmo_32k tokenizer JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to data/<dataset>).",
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=100_000_000,
        help="Max tokens per .bin shard (default: 100M ≈ 200 MB).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Documents per Rust encode_batch call (default: 2048).",
    )
    parser.add_argument(
        "--max-train-tokens",
        type=int,
        default=None,
        help="Optional cap on training tokens (useful for FineWeb-Edu budgets).",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=10_000_000,
        help="Validation token budget for single-split datasets like FineWeb-Edu (default: 10M).",
    )
    args = parser.parse_args()

    out_dir = args.output_dir or Path("data") / args.dataset
    hf_token: str | bool = os.environ.get("HF_TOKEN") or False
    tok = Tokenizer.from_file(args.tokenizer)
    print(f"Loaded tokenizer {args.tokenizer} (vocab_size={tok.vocab_size:,}, eot_id={tok.eot_id})")

    # Clear any old shards in out_dir for clean reproducibility.
    if out_dir.exists():
        for old in out_dir.glob("*.bin"):
            old.unlink()

    if args.dataset == "tinystories":
        val_iter = iter_hf_texts("roneneldan/TinyStories", None, "validation", "text", hf_token)
        val_stats = write_split_from_docs(
            val_iter, tok, out_dir, "val", args.shard_tokens, args.batch_size
        )
        train_iter = iter_hf_texts("roneneldan/TinyStories", None, "train", "text", hf_token)
        train_stats = write_split_from_docs(
            train_iter,
            tok,
            out_dir,
            "train",
            args.shard_tokens,
            args.batch_size,
            max_tokens=args.max_train_tokens,
        )
    else:
        # FineWeb-Edu has only a `train` split: take complete documents for `val` first,
        # then continue the exact same stream for `train` -> zero document overlap.
        stream = iter_hf_texts(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", hf_token
        )
        val_stats = write_split_from_docs(
            stream,
            tok,
            out_dir,
            "val",
            args.shard_tokens,
            args.batch_size,
            max_tokens=args.val_tokens,
        )
        train_stats = write_split_from_docs(
            stream,
            tok,
            out_dir,
            "train",
            args.shard_tokens,
            args.batch_size,
            max_tokens=args.max_train_tokens,
        )

    meta = {
        "dataset": args.dataset,
        "tokenizer": str(args.tokenizer),
        "vocab_size": tok.vocab_size,
        "eot_id": tok.eot_id,
        "dtype": "uint16",
        "shard_tokens": args.shard_tokens,
        "val": val_stats.to_dict(),
        "train": train_stats.to_dict(),
    }
    meta_path = out_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nWrote metadata to {meta_path}")


if __name__ == "__main__":
    main()
