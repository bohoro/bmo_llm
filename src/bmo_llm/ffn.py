"""SwiGLU Feed-Forward Network (Chunk 2.5).

Computes the gated MLP used in Llama / Qwen / Mistral:

    SwiGLU(x) = W_down( SiLU(W_gate(x)) * W_up(x) )

All three linear layers are bias-free, giving `3 * d_model * d_ff` parameters.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
