"""Root Mean Square Layer Normalization (Chunk 2.2).

Unlike LayerNorm, RMSNorm skips mean-centering and bias terms, normalizing only
by the root mean square of the last dimension:

    RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight

Dispatches to PyTorch's fused `F.rms_norm` Metal kernel on MPS (~14x faster
forward pass than unfused ops). Casting `self.weight` to `x.dtype` avoids the
dtype-mismatch fallback warning under BF16 autocast while keeping master weights
in FP32 for the optimizer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Fused RMSNorm over the last dimension of any `(..., dim)` tensor."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
