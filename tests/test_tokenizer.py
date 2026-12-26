"""Unit tests for Phase 1B Rust-backed Byte-Level BPE tokenizer."""

from pathlib import Path

from bmo_llm.tokenizer import SPECIAL_TOKENS, Tokenizer, train_bpe_tokenizer


MINI_CORPUS = [
    "Once upon a time, BMO wrote clean Python code in a treehouse.\n"
    "def add(a: int, b: int) -> int:\n"
    "    return a + b\n"
    "In 2026, the number 123456789 splits into 1-3 digit chunks!\n",
    "Transformers use RMSNorm, RoPE, SwiGLU, and Grouped-Query Attention.\n"
    "Don't forget contractions: we're, I've, it's, they'll, couldn't.\n",
] * 40


def test_train_save_load_and_special_token_ids(tmp_path: Path) -> None:
    tok = train_bpe_tokenizer(MINI_CORPUS, vocab_size=512, show_progress=False)

    assert len(SPECIAL_TOKENS) == 16
    assert tok.eot_id == 0
    assert tok.pad_id == 1
    assert tok.im_start_id == 2
    assert tok.im_end_id == 3
    for i in range(12):
        assert tok.token_to_id(f"<|reserved_{i}|>") == 4 + i
    assert tok.vocab_size <= 512

    out = tmp_path / "tok.json"
    tok.save(out)
    reloaded = Tokenizer.from_file(out)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode("BMO in 2026") == tok.encode("BMO in 2026")


def test_lossless_roundtrip_prose_code_unicode_and_specials() -> None:
    tok = train_bpe_tokenizer(MINI_CORPUS, vocab_size=512, show_progress=False)

    cases = [
        "",
        "Hello, world!",
        "def foo(x):\n    if x == 42:\n        return x * 2\n",
        "Numbers: 0, 7, 42, 2026, 1234567890",
        "Contractions: don't, we're, I've, she'll, it's",
        "Unicode & emojis: café, naïve, 日本語, 🤖🔥🚀",
        "Doc A<|endoftext|>Doc B<|im_start|>user\nhi<|im_end|>",
    ]
    for text in cases:
        ids = tok.encode(text)
        assert all(0 <= i < 65536 for i in ids), "IDs must fit in uint16"
        assert tok.decode(ids) == text


def test_digit_chunking_never_exceeds_three_digits() -> None:
    # Even if a 6-digit number repeats many times, the Llama-3 regex caps
    # numeric pre-tokens at 1-3 digits so '987654' cannot become a single token.
    repeated_nums = ["value=987654 count=987654 total=987654\n"] * 200
    tok = train_bpe_tokenizer(repeated_nums, vocab_size=400, show_progress=False)

    ids = tok.encode("987654")
    pieces = [tok.decode([i]) for i in ids]
    assert len(pieces) >= 2
    assert all(len(p) <= 3 for p in pieces)


def test_encode_batch_matches_single_encode_and_add_eot() -> None:
    tok = train_bpe_tokenizer(MINI_CORPUS, vocab_size=512, show_progress=False)
    texts = ["First doc.", "Second doc with code:\n    x = 1"]

    single = [tok.encode(t, add_eot=True) for t in texts]
    batched = tok.encode_batch(texts, add_eot=True)
    assert batched == single
    assert all(seq[-1] == tok.eot_id for seq in batched)
