"""Minimal educational Byte-Level BPE tokenizer (Phase 1A).

Built from scratch on raw UTF-8 bytes (IDs 0..255) plus explicit special tokens
so we understand every piece of BPE before scaling up with a fast helper in 1B.
"""

from __future__ import annotations

import re


def _count_pairs(
    ids: list[int],
    counts: dict[tuple[int, int], int] | None = None,
) -> dict[tuple[int, int], int]:
    """Count every adjacent (id_a, id_b) pair in `ids`."""
    out: dict[tuple[int, int], int] = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        out[pair] = out.get(pair, 0) + 1
    return out


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of `pair` in `ids` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BytePairTokenizer:
    """Minimal byte-level BPE tokenizer with special-token support."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def train(
        self,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | None = None,
        min_pair_freq: int = 2,
    ) -> None:
        """Learn BPE merges from `text` up to `vocab_size` total tokens.

        Stops early if no adjacent pair occurs at least `min_pair_freq` times.
        """
        specials = list(dict.fromkeys(special_tokens or []))
        if vocab_size < 256 + len(specials):
            raise ValueError(
                f"vocab_size ({vocab_size}) must be at least 256 + {len(specials)} special tokens."
            )

        num_merges = vocab_size - 256 - len(specials)
        if specials:
            specials_set = set(specials)
            escaped = [re.escape(k) for k in sorted(specials, key=len, reverse=True)]
            pattern = "(" + "|".join(escaped) + ")"
            chunks = [
                list(part.encode("utf-8"))
                for part in re.split(pattern, text)
                if part and part not in specials_set
            ]
        else:
            chunks = [list(text.encode("utf-8"))] if text else []

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {}
        self.inverse_special_tokens = {}

        next_id = 256
        for _ in range(num_merges):
            counts: dict[tuple[int, int], int] = {}
            for chunk in chunks:
                if len(chunk) >= 2:
                    _count_pairs(chunk, counts)
            if not counts:
                break
            best_pair, best_freq = max(counts.items(), key=lambda kv: kv[1])
            if best_freq < min_pair_freq:
                break

            self.merges[best_pair] = next_id
            self.vocab[next_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            chunks = [
                _merge_pair(chunk, best_pair, next_id) if len(chunk) >= 2 else chunk
                for chunk in chunks
            ]
            next_id += 1

        # Assign special tokens contiguously right after all learned merges.
        for tok in specials:
            self.special_tokens[tok] = next_id
            self.inverse_special_tokens[next_id] = tok
            next_id += 1

    def _encode_chunk(self, text: str) -> list[int]:
        """Encode plain text (no special tokens) by applying learned merges in rank order."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            # Pick the pair that was learned earliest (lowest merged token ID).
            best_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = _merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode `text` into token IDs, preserving registered special tokens."""
        if not allow_special or not self.special_tokens:
            return self._encode_chunk(text)

        # Match longest special token first in case one is a prefix of another.
        escaped = [re.escape(k) for k in sorted(self.special_tokens, key=len, reverse=True)]
        pattern = "(" + "|".join(escaped) + ")"

        ids: list[int] = []
        for part in re.split(pattern, text):
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_chunk(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a Python string."""
        parts: list[str] = []
        byte_buf = bytearray()

        for token_id in ids:
            if token_id in self.inverse_special_tokens:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                parts.append(self.inverse_special_tokens[token_id])
            elif token_id in self.vocab:
                byte_buf.extend(self.vocab[token_id])
            else:
                raise ValueError(f"Unknown token ID: {token_id}")

        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)
