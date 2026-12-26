"""Unit tests for Phase 1C memory-mapped uint16 shard dataset & dataloader."""

from pathlib import Path

import numpy as np
import pytest
import torch

from bmo_llm.data import TokenShardDataset, create_dataloader, load_dataset_meta
from bmo_llm.tokenizer import train_bpe_tokenizer


def _write_uint16_shard(path: Path, values: list[int]) -> None:
    np.asarray(values, dtype=np.uint16).tofile(path)


def test_single_shard_shapes_dtype_and_shift(tmp_path: Path) -> None:
    # 21 tokens -> with seq_len=5, (21 - 1) // 5 = 4 complete (x, y) blocks.
    _write_uint16_shard(tmp_path / "train_000.bin", list(range(21)))

    ds = TokenShardDataset.from_dir(tmp_path, split="train", seq_len=5)
    assert len(ds) == 4
    assert ds.total_tokens == 21

    for i in range(len(ds)):
        x, y = ds[i]
        assert x.shape == (5,)
        assert y.shape == (5,)
        assert x.dtype == torch.long
        assert y.dtype == torch.long
        # Target y must be shifted by exactly +1 from x.
        assert torch.equal(y[:-1], x[1:])
        assert torch.equal(x, torch.arange(i * 5, (i + 1) * 5, dtype=torch.long))
        assert torch.equal(y, torch.arange(i * 5 + 1, (i + 1) * 5 + 1, dtype=torch.long))


def test_multi_shard_indexing_and_negative_indices(tmp_path: Path) -> None:
    # Shard 0: 11 tokens -> 2 blocks of seq_len=5 (values 0..10)
    # Shard 1: 16 tokens -> 3 blocks of seq_len=5 (values 100..115)
    _write_uint16_shard(tmp_path / "train_000.bin", list(range(11)))
    _write_uint16_shard(tmp_path / "train_001.bin", list(range(100, 116)))

    ds = TokenShardDataset.from_dir(tmp_path, split="train", seq_len=5)
    assert len(ds) == 5

    x0, y0 = ds[0]
    assert x0.tolist() == [0, 1, 2, 3, 4]
    assert y0.tolist() == [1, 2, 3, 4, 5]

    # Index 2 must cross cleanly into shard 1 block 0 (starting at 100).
    x2, y2 = ds[2]
    assert x2.tolist() == [100, 101, 102, 103, 104]
    assert y2.tolist() == [101, 102, 103, 104, 105]

    # Negative index -1 must match the final block (index 4).
    x_last, y_last = ds[-1]
    assert x_last.tolist() == [110, 111, 112, 113, 114]
    assert y_last.tolist() == [111, 112, 113, 114, 115]


def test_dataloader_batching_and_deterministic_shuffle(tmp_path: Path) -> None:
    _write_uint16_shard(tmp_path / "train_000.bin", list(range(205)))

    dl1 = create_dataloader(tmp_path, "train", seq_len=8, batch_size=4, shuffle=True, seed=123)
    dl2 = create_dataloader(tmp_path, "train", seq_len=8, batch_size=4, shuffle=True, seed=123)

    b1_x, b1_y = next(iter(dl1))
    b2_x, b2_y = next(iter(dl2))

    assert b1_x.shape == (4, 8)
    assert b1_y.shape == (4, 8)
    assert torch.equal(b1_x, b2_x)
    assert torch.equal(b1_y, b2_y)
    assert torch.equal(b1_y[:, :-1], b1_x[:, 1:])


def test_packed_documents_preserve_eot_boundaries(tmp_path: Path) -> None:
    docs = [
        "Once upon a time BMO found a hat.",
        "Finn and Jake went on an adventure.",
        "They shared a warm sandwich together.",
    ]
    tok = train_bpe_tokenizer(docs * 20, vocab_size=320, show_progress=False)

    stream = [tid for seq in tok.encode_batch(docs, add_eot=True) for tid in seq]
    _write_uint16_shard(tmp_path / "val_000.bin", stream)

    ds = TokenShardDataset.from_dir(tmp_path, split="val", seq_len=len(stream) - 1)
    x, y = ds[0]

    # Full reconstructed stream = x + last target token.
    full_ids = x.tolist() + [y[-1].item()]
    assert full_ids.count(tok.eot_id) == len(docs)
    assert tok.decode(full_ids) == "".join(d + "<|endoftext|>" for d in docs)


def test_meta_and_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TokenShardDataset.from_dir(tmp_path, split="train", seq_len=8)

    _write_uint16_shard(tmp_path / "train_000.bin", [1, 2, 3])
    with pytest.raises(ValueError):
        TokenShardDataset.from_dir(tmp_path, split="train", seq_len=8)

    (tmp_path / "meta.json").write_text('{"vocab_size": 32768, "dtype": "uint16"}', encoding="utf-8")
    assert load_dataset_meta(tmp_path)["vocab_size"] == 32768
