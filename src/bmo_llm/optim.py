"""Optimizer setup and stateless learning-rate schedules (Chunk 3.1).

Provides:
  - `build_adamw`: Decoupled AdamW with weight decay applied only to 2D+
    weight matrices (linears, embeddings) and excluded from 1D norm scales.
  - `get_lr`: Stateless scheduler supporting both `cosine` and `wsd`
    (Warmup-Stable-Decay) schedules for easy inspection and exact resume.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

ScheduleName = Literal["cosine", "wsd"]


def build_adamw(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    decay_embeddings: bool = True,
) -> torch.optim.AdamW:
    """Create AdamW with decoupled weight decay (2D+ decayed, 1D norms undecayed).

    If `decay_embeddings=False`, `nn.Embedding` weights (including a tied LM head)
    are placed in the no-decay group.
    """
    embedding_ids: set[int] = set()
    if not decay_embeddings:
        for module in model.modules():
            if isinstance(module, nn.Embedding):
                embedding_ids.add(id(module.weight))

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2 and id(param) not in embedding_ids:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps)


def wsd_decay_start(max_steps: int, warmup_steps: int, decay_frac: float) -> int:
    """Return the 0-indexed step where WSD cooldown begins (end of flat plateau)."""
    decay_steps = max(1, int(round(max_steps * decay_frac)))
    return max(warmup_steps, max_steps - decay_steps)


def get_lr(
    step: int,
    *,
    max_steps: int,
    max_lr: float,
    min_lr: float | None = None,
    warmup_steps: int = 0,
    schedule: ScheduleName = "wsd",
    decay_frac: float = 0.15,
) -> float:
    """Compute learning rate at 0-indexed `step` for `cosine` or `wsd` schedule.

    - `cosine`: linear warmup -> cosine decay down to `min_lr`.
    - `wsd`: linear warmup -> flat constant `max_lr` -> linear cooldown over the
      final `decay_frac` fraction of `max_steps` down to `min_lr`.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if warmup_steps < 0 or warmup_steps >= max_steps:
        raise ValueError(f"warmup_steps ({warmup_steps}) must be in [0, {max_steps}).")
    if not (0.0 < decay_frac <= 1.0):
        raise ValueError(f"decay_frac must be in (0, 1], got {decay_frac}")

    target_min_lr = (0.1 * max_lr) if min_lr is None else min_lr

    # 1. Linear warmup (step + 1 avoids wasting step 0 at lr = 0.0).
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    # 2. Past end of schedule -> clamp to min_lr.
    if step >= max_steps:
        return target_min_lr

    if schedule == "cosine":
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return target_min_lr + coeff * (max_lr - target_min_lr)

    if schedule == "wsd":
        decay_start = wsd_decay_start(max_steps, warmup_steps, decay_frac)
        if step < decay_start:
            return max_lr
        progress = (step - decay_start) / max(1, max_steps - decay_start)
        return max_lr - progress * (max_lr - target_min_lr)

    raise ValueError(f"Unknown schedule: {schedule!r} (expected 'cosine' or 'wsd')")


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set `lr` across all parameter groups."""
    for group in optimizer.param_groups:
        group["lr"] = lr
