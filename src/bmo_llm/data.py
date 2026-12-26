"""Memory-mapped uint16 binary shard dataset and dataloader (Phase 1C).

Each `.bin` shard is a flat stream of `uint16` token IDs packed with
`<|endoftext|>` document boundaries. Reading via `np.memmap` keeps RAM tiny
even for multi-gigabyte pretraining corpora.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def load_dataset_meta(data_dir: str | Path) -> dict[str, Any]:
    """Load `meta.json` from a prepared dataset directory."""
    meta_path = Path(data_dir) / "meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def discover_shards(data_dir: str | Path, split: str) -> list[Path]:
    """Return sorted `.bin` shard paths for `split` (e.g. 'train' or 'val')."""
    root = Path(data_dir)
    shards = sorted(root.glob(f"{split}_*.bin"))
    if not shards:
        raise FileNotFoundError(f"No '{split}_*.bin' shards found in {root}")
    return shards


class TokenShardDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Non-overlapping `(x, y)` next-token sequence dataset over `uint16` shards.

    For sequence length `T`, block `k` inside a shard reads `T + 1` contiguous
    tokens `[k*T : (k+1)*T + 1]` and yields:
      - `x`: `tokens[:-1]` of shape `(T,)`, dtype `torch.long`
      - `y`: `tokens[1:]`  of shape `(T,)`, dtype `torch.long`
    """

    def __init__(self, shard_paths: list[Path], seq_len: int) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if not shard_paths:
            raise ValueError("shard_paths must be non-empty")

        self.shard_paths = [Path(p) for p in shard_paths]
        self.seq_len = seq_len

        self._mmaps: list[np.memmap] = []
        self._cum_blocks: list[int] = []
        total_blocks = 0
        total_tokens = 0

        for path in self.shard_paths:
            arr = np.memmap(path, dtype=np.uint16, mode="r")
            n_tokens = len(arr)
            # Need seq_len + 1 tokens for one (x, y) pair; block k starts at k * seq_len.
            n_blocks = max(0, (n_tokens - 1) // seq_len)
            if n_blocks == 0:
                continue
            self._mmaps.append(arr)
            total_blocks += n_blocks
            total_tokens += n_tokens
            self._cum_blocks.append(total_blocks)

        if total_blocks == 0:
            raise ValueError(
                f"No shard has at least seq_len + 1 ({seq_len + 1}) tokens."
            )

        self._total_blocks = total_blocks
        self._total_tokens = total_tokens

    @classmethod
    def from_dir(cls, data_dir: str | Path, split: str, seq_len: int) -> TokenShardDataset:
        return cls(discover_shards(data_dir, split), seq_len=seq_len)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def __len__(self) -> int:
        return self._total_blocks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self._total_blocks
        if idx < 0 or idx >= self._total_blocks:
            raise IndexError(f"Index {idx} out of range for dataset of size {self._total_blocks}")

        shard_idx = bisect.bisect_right(self._cum_blocks, idx)
        prev_blocks = self._cum_blocks[shard_idx - 1] if shard_idx > 0 else 0
        local_block = idx - prev_blocks

        start = local_block * self.seq_len
        window = self._mmaps[shard_idx][start : start + self.seq_len + 1]
        # Copy into writable int64 tensor required by nn.Embedding / F.cross_entropy.
        tokens = torch.from_numpy(np.asarray(window, dtype=np.int64))
        return tokens[:-1], tokens[1:]


def create_dataloader(
    data_dir: str | Path,
    split: str,
    seq_len: int,
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    drop_last: bool = True,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Build a deterministic PyTorch DataLoader over prepared `uint16` shards."""
    dataset = TokenShardDataset.from_dir(data_dir, split=split, seq_len=seq_len)
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        generator=generator,
    )
