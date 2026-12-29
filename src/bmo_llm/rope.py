"""Rotary Positional Embeddings — RoPE (Chunk 2.3).

Uses pure real-valued cos/sin half-split rotations (Llama/Qwen convention) rather
than complex tensors, avoiding complex64/BF16 fallback issues on Apple Silicon MPS.

Key property: rotating `Q` at position `m` and `K` at position `n` preserves L2
norms and makes their dot product depend only on their relative offset `(m - n)`.
"""

from __future__ import annotations

import torch


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute float32 `(cos, sin)` tables of shape `(max_seq_len, head_dim // 2)`."""
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be an even integer >= 2, got {head_dim}")

    # Pair frequencies: theta^(-2i / head_dim) for i = 0 .. head_dim/2 - 1
    pair_indices = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (pair_indices / head_dim))

    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    # Outer product -> angles[m, i] = m * inv_freq[i], shape (max_seq_len, head_dim // 2)
    angles = torch.outer(positions, inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int = 0,
) -> torch.Tensor:
    """Apply rotary embeddings to `x` of shape `(B, H, T, head_dim)`.

    `pos_offset` shifts the starting position so single-token KV-cache decoding
    at step `t` (`T=1, pos_offset=t`) matches the full-sequence forward pass.
    """
    seq_len = x.shape[-2]
    head_dim = x.shape[-1]
    half_dim = head_dim // 2

    if pos_offset < 0 or pos_offset + seq_len > cos.shape[0]:
        raise ValueError(
            f"RoPE range [{pos_offset}, {pos_offset + seq_len}) exceeds cache size {cos.shape[0]}."
        )

    # Slice to (T, head_dim // 2), cast only the tiny slice to x.dtype, and
    # reshape to (1, 1, T, head_dim // 2) to broadcast across (B, H, T, D/2).
    cos_t = cos[pos_offset : pos_offset + seq_len].to(x.dtype).unsqueeze(0).unsqueeze(0)
    sin_t = sin[pos_offset : pos_offset + seq_len].to(x.dtype).unsqueeze(0).unsqueeze(0)

    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]

    rot_x1 = x1 * cos_t - x2 * sin_t
    rot_x2 = x1 * sin_t + x2 * cos_t
    return torch.cat((rot_x1, rot_x2), dim=-1)
