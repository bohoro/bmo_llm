"""Optimizer setup (AdamW & hybrid Muon+AdamW) and stateless LR schedules (Phase 3 / 4B).

Provides:
  - `build_adamw`: Decoupled AdamW with weight decay applied only to 2D+
    weight matrices (linears, embeddings) and excluded from 1D norm scales.
  - `MuonAdamW` / `build_muon_adamw`: Hybrid optimizer applying 5-step quintic
    Newton-Schulz orthogonalized Nesterov momentum (Muon) with RMS-matched
    scaling (`0.2 * sqrt(max(m, n))`) to 2D hidden Transformer weights, while
    keeping decoupled AdamW for embeddings, LM head, and 1D norm scales.
  - `get_lr` / `wsd_decay_start`: Stateless scheduler supporting `cosine` and `wsd`.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

ScheduleName = Literal["cosine", "wsd"]
OptimizerName = Literal["adamw", "muon"]

# Quintic Newton-Schulz coefficients (Jordan et al., Muon)
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the nearest orthogonal matrix UV^T to 2D `grad` via 5 Newton-Schulz steps."""
    if grad.ndim != 2:
        raise ValueError(f"Newton-Schulz requires a 2D tensor, got shape {tuple(grad.shape)}")

    # Run in bfloat16 on accelerators (fast GEMM) and float32 on CPU.
    work_dtype = torch.bfloat16 if grad.device.type in ("mps", "cuda") else torch.float32
    x = grad.to(work_dtype)

    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    # Normalize so singular values start <= 1 (required for Newton-Schulz convergence).
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        b = _NS_B * a + _NS_C * (a @ a)
        x = _NS_A * x + b @ x

    if transposed:
        x = x.T
    return x.to(grad.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Single hybrid Optimizer combining Muon (2D hidden weights) and AdamW (emb/head/norms).

    Storing all groups in one `torch.optim.Optimizer` keeps `state_dict()`,
    `load_state_dict()`, `set_optimizer_lr()`, and checkpoint resume seamless.
    """

    def __init__(
        self,
        param_groups: list[dict],
        *,
        lr: float = 1e-3,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        defaults = {
            "lr": lr,
            "weight_decay": 0.0,
            "kind": "adamw",
            "muon_momentum": muon_momentum,
            "muon_nesterov": muon_nesterov,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
        }
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            wd: float = group["weight_decay"]
            kind: str = group["kind"]

            if kind == "muon":
                momentum: float = group["muon_momentum"]
                nesterov: bool = group["muon_nesterov"]
                ns_steps: int = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf: torch.Tensor = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum) if nesterov else buf

                    orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                    # Moonlight / Kimi-K2 RMS-matched scaling (~0.2 elementwise RMS)
                    # so Muon and AdamW share the same LR scale across matrix shapes.
                    rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)

            elif kind == "adamw":
                beta1, beta2 = group["betas"]
                eps: float = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = torch.tensor(0.0, dtype=torch.float32)  # CPU scalar
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1.0
                    step_num = float(state["step"].item())
                    exp_avg: torch.Tensor = state["exp_avg"]
                    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                    exp_avg.lerp_(g, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_num
                    bc2 = 1.0 - beta2**step_num
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
            else:
                raise ValueError(f"Unknown param group kind: {kind!r}")

        return loss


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


def build_muon_adamw(
    model: nn.Module,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    decay_embeddings: bool = True,
    muon_momentum: float = 0.95,
    ns_steps: int = 5,
) -> MuonAdamW:
    """Partition `model` into Muon (2D hidden weights) and AdamW (emb/head/1D norms)."""
    emb_or_head_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            emb_or_head_ids.add(id(module.weight))
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Linear):
        emb_or_head_ids.add(id(lm_head.weight))

    muon_params: list[nn.Parameter] = []
    adamw_decay_params: list[nn.Parameter] = []
    adamw_no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim == 2 and id(param) not in emb_or_head_ids:
            muon_params.append(param)
        elif param.ndim >= 2 and decay_embeddings:
            adamw_decay_params.append(param)
        else:
            adamw_no_decay_params.append(param)

    param_groups = [
        {"params": muon_params, "weight_decay": weight_decay, "kind": "muon"},
        {"params": adamw_decay_params, "weight_decay": weight_decay, "kind": "adamw"},
        {"params": adamw_no_decay_params, "weight_decay": 0.0, "kind": "adamw"},
    ]
    return MuonAdamW(
        param_groups,
        lr=lr,
        muon_momentum=muon_momentum,
        ns_steps=ns_steps,
        betas=betas,
        eps=eps,
    )


def build_optimizer(
    model: nn.Module,
    *,
    optimizer_name: OptimizerName = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    decay_embeddings: bool = True,
) -> torch.optim.Optimizer:
    """Factory selecting either `adamw` or hybrid `muon` (`MuonAdamW`)."""
    if optimizer_name == "adamw":
        return build_adamw(
            model,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            decay_embeddings=decay_embeddings,
        )
    if optimizer_name == "muon":
        return build_muon_adamw(
            model,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            decay_embeddings=decay_embeddings,
        )
    raise ValueError(f"Unknown optimizer {optimizer_name!r}; expected 'adamw' or 'muon'.")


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
