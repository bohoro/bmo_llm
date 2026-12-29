"""Grouped-Query Attention (GQA) with RoPE, optional QK-Norm, and KV-cache (Chunk 2.4).

Supports:
  - Fast `F.scaled_dot_product_attention` (default, with native `enable_gqa`).
  - Explicit manual causal attention (`use_sdpa=False`) for educational inspection
    and numerical parity testing.
  - Optional KV-cache stored *after* RoPE and *before* expanding KV heads,
    cutting inference cache memory by `n_heads // n_kv_heads` (3x-4x).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from bmo_llm.config import ModelConfig
from bmo_llm.norm import RMSNorm
from bmo_llm.rope import apply_rope

KVCache = tuple[torch.Tensor, torch.Tensor]


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads `(B, H_kv, T, D_h)` -> `(B, H_kv * n_rep, T, D_h)`."""
    if n_rep == 1:
        return x
    b, h_kv, t, d_h = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d_h).reshape(b, h_kv * n_rep, t, d_h)


def _causal_mask(
    t_q: int,
    t_k: int,
    pos_offset: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask `(t_q, t_k)` where True means query `i` may attend to key `j`."""
    q_pos = torch.arange(pos_offset, pos_offset + t_q, device=device).unsqueeze(1)
    k_pos = torch.arange(t_k, device=device).unsqueeze(0)
    return k_pos <= q_pos


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with RoPE, optional QK-Norm, and KV-cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.kv_group_size = config.kv_group_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.w_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.w_k = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.w_v = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.w_o = nn.Linear(config.d_model, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None

    def _manual_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_offset: int,
    ) -> torch.Tensor:
        """Explicit scaled dot-product attention for math clarity and parity tests."""
        k_exp = _repeat_kv(k, self.kv_group_size)
        v_exp = _repeat_kv(v, self.kv_group_size)

        # (B, H, T_q, D_h) @ (B, H, D_h, T_k) -> (B, H, T_q, T_k)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        t_q, t_k = q.shape[-2], k_exp.shape[-2]
        if t_q > 1:
            mask = _causal_mask(t_q, t_k, pos_offset, device=q.device)
            scores = scores.masked_fill(~mask, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v_exp)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
        use_sdpa: bool = True,
    ) -> tuple[torch.Tensor, KVCache | None]:
        bsz, seq_len, d_model = x.shape

        # Project and split heads: (B, T, D) -> (B, H_*, T, D_h)
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Derive RoPE position offset directly from cached history length.
        pos_offset = kv_cache[0].shape[-2] if kv_cache is not None else 0
        q = apply_rope(q, cos, sin, pos_offset=pos_offset)
        k = apply_rope(k, cos, sin, pos_offset=pos_offset)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        next_cache: KVCache | None = (k, v) if use_cache else None

        if use_sdpa:
            t_k = k.shape[-2]
            if pos_offset == 0 and seq_len > 1:
                # Standard training / full prompt prefill fast path.
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=(self.kv_group_size > 1)
                )
            elif seq_len == 1:
                # Single-token decode attends to all cached past tokens (no mask needed).
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, is_causal=False, enable_gqa=(self.kv_group_size > 1)
                )
            else:
                # Chunked multi-token prefill with existing cache.
                mask = _causal_mask(seq_len, t_k, pos_offset, device=q.device)
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False, enable_gqa=(self.kv_group_size > 1)
                )
        else:
            attn_out = self._manual_attention(q, k, v, pos_offset=pos_offset)

        # Merge heads: (B, H, T, D_h) -> (B, T, D)
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.w_o(merged), next_cache
