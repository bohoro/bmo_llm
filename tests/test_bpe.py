"""Unit tests for Phase 1A educational Byte-Level BPE tokenizer."""

import pytest

from bmo_llm.bpe import BytePairTokenizer, _merge_pair


SAMPLE_CORPUS = (
    "Once upon a time, a little robot named BMO lived in a treehouse. "
    "BMO loved to play video games and tell stories to Finn and Jake. "
    "Every day, BMO practiced learning new words, little by little, "
    "until the stories became longer and brighter. "
) * 10


def test_merge_pair_handles_overlapping_runs() -> None:
    # (1, 1) in [1, 1, 1] should merge left-to-right into [256, 1], not [256, 256].
    assert _merge_pair([1, 1, 1], (1, 1), 256) == [256, 1]
    assert _merge_pair([1, 1, 1, 1], (1, 1), 256) == [256, 256]


def test_roundtrip_ascii_unicode_emoji_whitespace() -> None:
    tok = BytePairTokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=320, special_tokens=["<|endoftext|>"])

    cases = [
        "",
        "a",
        "BMO lived in a treehouse.",
        "   leading and    multiple   spaces\n\tand tabs!",
        "Café naïve résumé — unseen Unicode!",
        "Emojis work with zero UNK: 🤖🔥🚀✨",
        "Doc one.<|endoftext|>Doc two.<|endoftext|>",
    ]
    for text in cases:
        ids = tok.encode(text)
        assert tok.decode(ids) == text


def test_compression_improves_with_merges() -> None:
    tok = BytePairTokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=320)

    raw_bytes = len(SAMPLE_CORPUS.encode("utf-8"))
    encoded = tok.encode(SAMPLE_CORPUS)
    assert len(encoded) < raw_bytes
    compression_ratio = raw_bytes / len(encoded)
    assert compression_ratio > 2.0


def test_merge_order_respects_training_rank() -> None:
    # Distinct delimiters prevent cross-boundary merges:
    # 'ab' occurs 5x (-> 256), then (256, 'c') occurs 3x (-> 257), then 'bc' occurs 2x (-> 258).
    tok = BytePairTokenizer()
    tok.train("abc1abc2abc3ab4ab5bc6bc7", vocab_size=259)

    assert tok.merges[(ord("a"), ord("b"))] == 256
    assert tok.merges[(256, ord("c"))] == 257
    assert tok.merges[(ord("b"), ord("c"))] == 258
    # Even when 'bc' dominates the input string, 'abc' must follow training rank -> [257].
    assert tok.encode("abc") == [257]
    assert tok.encode("abc bc bc bc")[0] == 257


def test_early_stopping_on_tiny_corpus() -> None:
    # "abcd" has no pair occurring >= 2 times, so 0 merges should be learned.
    tok = BytePairTokenizer()
    tok.train("abcd", vocab_size=300, special_tokens=["<|endoftext|>"], min_pair_freq=2)

    assert len(tok.merges) == 0
    assert tok.special_tokens["<|endoftext|>"] == 256
    assert tok.vocab_size == 257


def test_special_token_never_splits_and_can_be_disallowed() -> None:
    tok = BytePairTokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=300, special_tokens=["<|endoftext|>"])

    eot_id = tok.special_tokens["<|endoftext|>"]
    ids_with = tok.encode("hello<|endoftext|>world", allow_special=True)
    assert eot_id in ids_with

    ids_without = tok.encode("hello<|endoftext|>world", allow_special=False)
    assert eot_id not in ids_without
    assert tok.decode(ids_without) == "hello<|endoftext|>world"


def test_decode_handles_incomplete_utf8_gracefully() -> None:
    tok = BytePairTokenizer()
    # First 2 bytes of the 4-byte UTF-8 emoji '🔥' (incomplete sequence)
    partial_emoji_bytes = list("🔥".encode("utf-8"))[:2]
    decoded = tok.decode(partial_emoji_bytes)
    assert "\ufffd" in decoded  # replacement char instead of crashing


def test_invalid_vocab_size_raises() -> None:
    tok = BytePairTokenizer()
    with pytest.raises(ValueError):
        tok.train("hello", vocab_size=256, special_tokens=["<|endoftext|>"])


def test_train_never_merges_inside_or_across_special_tokens() -> None:
    corpus = "Hi.<|endoftext|>Yo.<|endoftext|>" * 20
    tok = BytePairTokenizer()
    tok.train(corpus, vocab_size=280, special_tokens=["<|endoftext|>"])

    eot_id = tok.special_tokens["<|endoftext|>"]
    learned_pieces = [tok.vocab[idx] for idx in range(256, eot_id)]
    assert learned_pieces, "Expected merges inside 'Hi.' and 'Yo.'"
    for piece in learned_pieces:
        assert b"<" not in piece and b"|" not in piece

    encoded = tok.encode("Hi.<|endoftext|>Yo.<|endoftext|>")
    # Full merge of "Hi." (1 tok) + EOT + "Yo." (1 tok) + EOT -> 4 tokens total.
    assert len(encoded) == 4
    assert encoded[1] == eot_id and encoded[3] == eot_id
    assert tok.decode(encoded) == "Hi.<|endoftext|>Yo.<|endoftext|>"
