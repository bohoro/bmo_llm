"""Production Rust-backed Byte-Level BPE tokenizer wrapper (Phase 1B).

Uses Hugging Face `tokenizers` under the hood with:
- Llama-3 / GPT-4 style regex pre-tokenization (1-3 digit chunking, clean
  indentation runs, no cross-word merges).
- Byte-level alphabet (all 256 UTF-8 bytes, zero <UNK> tokens, lossless round-trip).
- 16 reserved special-token slots (IDs 0..15) inside a power-of-2 vocab (32,768)
  so V2 chat/post-training needs zero embedding resizing.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Regex, Tokenizer as HFTokenizer, decoders, models, pre_tokenizers, trainers

DEFAULT_VOCAB_SIZE = 32_768

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    *(f"<|reserved_{i}|>" for i in range(12)),
)

# GPT-4 / Llama-3 style pre-tokenization pattern:
# - Keeps English contractions clean ('s, 't, 're, ...)
# - Keeps words with optional leading space together
# - Caps numbers at 1-3 digits (\p{N}{1,3}) for cleaner arithmetic/math
# - Keeps punctuation/code operators separate from words
# - Preserves multi-space indentation runs (\s+(?!\S)) for code
LLAMA3_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def train_bpe_tokenizer(
    text_iterator: Iterable[str],
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    special_tokens: Sequence[str] = SPECIAL_TOKENS,
    min_frequency: int = 2,
    show_progress: bool = True,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer over `text_iterator` and return a `Tokenizer`."""
    raw = HFTokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(LLAMA3_SPLIT_PATTERN),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    raw.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    raw.train_from_iterator(text_iterator, trainer=trainer)
    return Tokenizer(raw)


class Tokenizer:
    """Thin, decoupled wrapper around a trained `tokenizers.Tokenizer`."""

    def __init__(self, backend: HFTokenizer) -> None:
        self._tok = backend
        self._eot_id = self._require_special("<|endoftext|>")
        self._pad_id = self._require_special("<|pad|>")
        self._im_start_id = self._require_special("<|im_start|>")
        self._im_end_id = self._require_special("<|im_end|>")

    def _require_special(self, token: str) -> int:
        token_id = self._tok.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Required special token {token!r} not found in tokenizer vocab.")
        return token_id

    @classmethod
    def from_file(cls, path: str | Path) -> Tokenizer:
        return cls(HFTokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out))

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @property
    def eot_id(self) -> int:
        return self._eot_id

    @property
    def pad_id(self) -> int:
        return self._pad_id

    @property
    def im_start_id(self) -> int:
        return self._im_start_id

    @property
    def im_end_id(self) -> int:
        return self._im_end_id

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._tok.id_to_token(token_id)

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_eot:
            ids.append(self._eot_id)
        return ids

    def encode_batch(self, texts: list[str], add_eot: bool = False) -> list[list[int]]:
        """Encode a batch of texts in parallel using Rust threads."""
        encodings = self._tok.encode_batch(texts, add_special_tokens=False)
        if not add_eot:
            return [enc.ids for enc in encodings]
        eot = self._eot_id
        return [enc.ids + [eot] for enc in encodings]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)
