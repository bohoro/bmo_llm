"""Core pretraining loop, deterministic resume, checkpointing, and TensorBoard logging (Chunk 3.2)."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from bmo_llm.config import ModelConfig
from bmo_llm.data import TokenShardDataset, load_dataset_meta
from bmo_llm.model import BMOLM
from bmo_llm.optim import (
    OptimizerName,
    ScheduleName,
    build_optimizer,
    get_lr,
    set_optimizer_lr,
    wsd_decay_start,
)
from bmo_llm.tokenizer import Tokenizer

BYTES_PER_GIB = 1024**3
DEFAULT_PEAK_TFLOPS: dict[str, float] = {
    "bfloat16": 7.53,  # Measured Apple M4 Pro BF16 4096x4096 GEMM peak (Phase 0)
    "float32": 6.84,   # Measured Apple M4 Pro FP32 4096x4096 GEMM peak (Phase 0)
}


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    """Hyperparameters and logging/checkpoint schedule for pretraining."""

    data_dir: str
    run_dir: str
    seq_len: int = 512
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    max_steps: int = 1000
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100
    schedule: ScheduleName = "wsd"
    decay_frac: float = 0.15
    optimizer_name: OptimizerName = "adamw"
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    z_loss_weight: float = 0.0
    decay_embeddings: bool = True
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    compile_model: bool = False
    peak_tflops: float | None = None
    log_interval: int = 10
    eval_interval: int = 200
    eval_batches: int = 20
    sample_interval: int = 200
    sample_prompt: str = "Once upon a time,"
    sample_max_new_tokens: int = 64
    sample_temperature: float = 0.0
    checkpoint_interval: int = 500
    keep_last_k: int = 3
    save_best: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.micro_batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("micro_batch_size and grad_accum_steps must be >= 1.")
        if self.max_steps < 1 or self.seq_len < 1:
            raise ValueError("max_steps and seq_len must be >= 1.")
        if self.grad_clip < 0.0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if self.z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be >= 0, got {self.z_loss_weight}")
        if self.keep_last_k < 0:
            raise ValueError(f"keep_last_k must be >= 0, got {self.keep_last_k}")

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    @property
    def resolved_peak_tflops(self) -> float:
        if self.peak_tflops is not None:
            return self.peak_tflops
        return DEFAULT_PEAK_TFLOPS[self.dtype]


def loss_to_bpb(ce_loss_nats: float, bytes_per_token: float) -> float:
    """Convert cross-entropy loss (nats/token) to tokenizer-independent Bits-Per-Byte."""
    if bytes_per_token <= 0.0:
        raise ValueError(f"bytes_per_token must be > 0, got {bytes_per_token}")
    return ce_loss_nats / (math.log(2.0) * bytes_per_token)


def sync_device(device: torch.device) -> None:
    """Block until queued GPU/MPS ops finish so wall-clock timing is exact."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def get_memory_stats_gib(device: torch.device) -> tuple[float, float]:
    """Return `(allocated_gib, driver_gib)` on MPS (or `(0.0, 0.0)` on CPU)."""
    if device.type == "mps":
        alloc = torch.mps.current_allocated_memory() / BYTES_PER_GIB
        driver = torch.mps.driver_allocated_memory() / BYTES_PER_GIB
        return alloc, driver
    if device.type == "cuda":
        alloc = torch.cuda.memory_allocated() / BYTES_PER_GIB
        reserved = torch.cuda.memory_reserved() / BYTES_PER_GIB
        return alloc, reserved
    return 0.0, 0.0


def autocast_context(device: torch.device, dtype: str):
    """Return matching mixed-precision context manager for `device` and `dtype`."""
    if dtype == "bfloat16" and device.type in ("mps", "cuda"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    elif device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])
    elif device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def seed_everything(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


class DeterministicBatchStream:
    """O(1)-resumable deterministic micro-batch stream over `TokenShardDataset`.

    Persists `(epoch, sample_idx, micro_batch_idx, batch_size, seed, dataset_len)`
    and builds each epoch's permutation via `torch.randperm(len(dataset), generator=g)`
    seeded by `seed + epoch`. Resuming slices directly from `sample_idx` without
    repeating or dropping samples even if `micro_batch_size` or outer `seed` changes.
    """

    def __init__(
        self,
        dataset: TokenShardDataset,
        batch_size: int,
        seed: int,
        *,
        epoch: int = 0,
        micro_batch_idx: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.batches_per_epoch = len(dataset) // batch_size
        if self.batches_per_epoch < 1:
            raise ValueError(
                f"Dataset length ({len(dataset)}) is smaller than batch_size ({batch_size})."
            )
        self.epoch = epoch
        self.micro_batch_idx = micro_batch_idx
        self.sample_idx = micro_batch_idx * batch_size
        self._perm = self._build_perm(epoch)

    def _build_perm(self, epoch: int) -> torch.Tensor:
        g = torch.Generator()
        g.manual_seed(self.seed + epoch)
        return torch.randperm(len(self.dataset), generator=g)

    def state_dict(self) -> dict[str, int]:
        return {
            "epoch": self.epoch,
            "micro_batch_idx": self.micro_batch_idx,
            "sample_idx": self.sample_idx,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "dataset_len": len(self.dataset),
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        if "dataset_len" in state and int(state["dataset_len"]) != len(self.dataset):
            raise ValueError(
                f"Checkpoint dataset_len ({state['dataset_len']}) does not match "
                f"current dataset length ({len(self.dataset)})."
            )
        self.epoch = int(state["epoch"])
        if "seed" in state:
            self.seed = int(state["seed"])
        if "sample_idx" in state:
            self.sample_idx = int(state["sample_idx"])
        else:
            saved_bs = int(state.get("batch_size", self.batch_size))
            self.sample_idx = int(state["micro_batch_idx"]) * saved_bs
        if self.sample_idx < 0:
            raise ValueError(f"sample_idx must be >= 0, got {self.sample_idx}")
        self.micro_batch_idx = self.sample_idx // self.batch_size
        self._perm = self._build_perm(self.epoch)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.sample_idx + self.batch_size > len(self.dataset):
            self.epoch += 1
            self.sample_idx = 0
            self.micro_batch_idx = 0
            self._perm = self._build_perm(self.epoch)

        start = self.sample_idx
        indices = self._perm[start : start + self.batch_size]
        self.sample_idx += self.batch_size
        self.micro_batch_idx += 1

        xs, ys = zip(*(self.dataset[int(idx)] for idx in indices))
        return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_dataset: TokenShardDataset,
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    dtype: str,
) -> float:
    """Compute mean validation cross-entropy loss (nats/token) in isolated eval mode."""
    was_training = model.training
    model.eval()
    try:
        n_available = len(val_dataset) // batch_size
        n_batches = min(max_batches, n_available)
        if n_batches < 1:
            raise ValueError(
                f"Validation dataset ({len(val_dataset)} blocks) smaller than batch_size ({batch_size})."
            )
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        for b in range(n_batches):
            start = b * batch_size
            xs, ys = zip(*(val_dataset[start + i] for i in range(batch_size)))
            x = torch.stack(xs).to(device)
            y = torch.stack(ys).to(device)
            with autocast_context(device, dtype):
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            total_loss = total_loss + loss.detach().float()
        return float((total_loss / n_batches).item())
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def generate_sample_isolated(
    model: BMOLM,
    tokenizer: Tokenizer,
    *,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
    dtype: str,
) -> str:
    """Generate a qualitative sample without disturbing training mode or RNG state."""
    was_training = model.training
    rng_backup = capture_rng_state(device)
    model.eval()
    try:
        prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        with autocast_context(device, dtype):
            out_ids = model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=40 if temperature > 0.0 else None,
                eos_token_id=tokenizer.eot_id,
                use_cache=True,
            )
        return tokenizer.decode(out_ids[0].tolist())
    finally:
        restore_rng_state(rng_backup, device)
        if was_training:
            model.train()


def _atomic_link_or_copy(src: Path, dst: Path) -> None:
    """Atomically point `dst` to `src` via hard link (falling back to copy)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    tmp_dst.unlink(missing_ok=True)
    try:
        os.link(src, tmp_dst)
    except OSError:
        shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)


def _prune_step_checkpoints(ckpt_dir: Path, keep_last_k: int) -> None:
    """Delete older `ckpt_step_*.pt` files beyond `keep_last_k` (0 keeps all).

    Never touches `latest.pt`, `best.pt`, or `ckpt_pre_cooldown_step_*.pt`.
    """
    if keep_last_k <= 0:
        return
    step_ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    for old_path in step_ckpts[:-keep_last_k]:
        old_path.unlink(missing_ok=True)


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _write_run_meta(
    run_dir: Path,
    *,
    model_config: ModelConfig,
    train_config: TrainConfig,
    total_params: int,
    flops_per_token: int,
    device: torch.device,
) -> None:
    """Write self-describing `run_meta.json` atomically (preserving `started_at` on resume)."""
    meta_path = run_dir / "run_meta.json"
    now = datetime.now(timezone.utc).isoformat()
    started_at = now
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            started_at = str(existing.get("started_at", now))
        except Exception:
            pass

    payload = {
        "run_name": run_dir.name,
        "started_at": started_at,
        "updated_at": now,
        "git_commit": _current_git_commit(),
        "device": str(device),
        "total_params": total_params,
        "flops_per_token": flops_per_token,
        "planned_tokens": train_config.max_steps * train_config.tokens_per_step,
        "planned_total_flops": flops_per_token * train_config.max_steps * train_config.tokens_per_step,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
    }
    tmp_path = meta_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, meta_path)


def save_checkpoint(
    path: Path,
    *,
    model: BMOLM,
    optimizer: torch.optim.Optimizer,
    stream: DeterministicBatchStream,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    train_config: TrainConfig,
    device: torch.device,
) -> None:
    """Atomically serialize a full resumable training checkpoint once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "data_stream": stream.state_dict(),
        "model_config": asdict(model.config),
        "train_config": asdict(train_config),
        "rng_state": capture_rng_state(device),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    *,
    model: BMOLM,
    optimizer: torch.optim.Optimizer,
    stream: DeterministicBatchStream,
    device: torch.device,
) -> tuple[int, int, float]:
    """Load checkpoint in-place and return `(next_step, tokens_seen, best_val_loss)`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "model_config" in ckpt:
        ckpt_model_cfg = ModelConfig(**ckpt["model_config"])
        if ckpt_model_cfg != model.config:
            raise ValueError(
                f"Checkpoint model_config ({ckpt_model_cfg}) does not match "
                f"current model.config ({model.config})."
            )
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    stream.load_state_dict(ckpt["data_stream"])
    restore_rng_state(ckpt["rng_state"], device)
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    return int(ckpt["step"]), int(ckpt["tokens_seen"]), best_val_loss


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    stream: DeterministicBatchStream,
    *,
    train_config: TrainConfig,
    lr: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Execute one gradient-accumulated step with zero host-device syncs.

    Returns 0-D device tensors (`ce_loss`, `grad_norm`, and optional `z_loss`)
    so the caller only synchronizes and extracts `.item()` at log boundaries.
    """
    set_optimizer_lr(optimizer, lr)
    optimizer.zero_grad(set_to_none=True)

    accum = train_config.grad_accum_steps
    ce_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    z_loss_acc = (
        torch.zeros((), device=device, dtype=torch.float32)
        if train_config.z_loss_weight > 0.0
        else None
    )

    for _ in range(accum):
        x, y = stream.next_batch()
        x = x.to(device)
        y = y.to(device)

        with autocast_context(device, train_config.dtype):
            logits, ce_loss, _ = model(x, targets=y)
            assert ce_loss is not None
            loss = ce_loss
            if z_loss_acc is not None:
                z_loss = torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
                loss = loss + train_config.z_loss_weight * z_loss
                z_loss_acc = z_loss_acc + z_loss.detach().float()

        (loss / accum).backward()
        ce_loss_acc = ce_loss_acc + ce_loss.detach().float()

    if train_config.grad_clip > 0.0:
        pre_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), train_config.grad_clip
        )
    else:
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        pre_clip_grad_norm = torch.nn.utils.get_total_norm(grads)
    optimizer.step()

    out: dict[str, torch.Tensor] = {
        "ce_loss": ce_loss_acc / accum,
        "grad_norm": pre_clip_grad_norm.detach(),
    }
    if z_loss_acc is not None:
        out["z_loss"] = z_loss_acc / accum
    return out


def run_training(
    model_config: ModelConfig,
    train_config: TrainConfig,
    *,
    device: torch.device,
    tokenizer: Tokenizer | None = None,
    resume_from: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run full pretraining loop with windowed MPS timing, retention, and TensorBoard."""
    if train_config.seq_len > model_config.max_seq_len:
        raise ValueError(
            f"train_config.seq_len ({train_config.seq_len}) exceeds "
            f"model_config.max_seq_len ({model_config.max_seq_len})."
        )

    run_dir = Path(train_config.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = load_dataset_meta(train_config.data_dir)
    train_bpt = float(meta["train"]["bytes_per_token"])
    val_bpt = float(meta["val"]["bytes_per_token"])

    train_ds = TokenShardDataset.from_dir(train_config.data_dir, "train", train_config.seq_len)
    val_ds = TokenShardDataset.from_dir(train_config.data_dir, "val", train_config.seq_len)

    seed_everything(train_config.seed, device)
    raw_model = BMOLM(model_config).to(device)
    optimizer = build_optimizer(
        raw_model,
        optimizer_name=train_config.optimizer_name,
        lr=train_config.max_lr,
        weight_decay=train_config.weight_decay,
        betas=train_config.betas,
        eps=train_config.eps,
        decay_embeddings=train_config.decay_embeddings,
    )
    stream = DeterministicBatchStream(
        train_ds,
        batch_size=train_config.micro_batch_size,
        seed=train_config.seed,
    )

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    if resume_from is not None:
        start_step, tokens_seen, best_val_loss = load_checkpoint(
            resume_from, model=raw_model, optimizer=optimizer, stream=stream, device=device
        )

    # Keep `raw_model` unwrapped for clean prefix-free checkpoints and dynamic KV-cache
    # generation, while running fixed-shape training/eval through `exec_model`.
    exec_model: torch.nn.Module = (
        torch.compile(raw_model) if train_config.compile_model else raw_model
    )  # type: ignore[assignment]

    pre_cooldown_step: int | None = None
    if train_config.schedule == "wsd":
        ds_step = wsd_decay_start(
            train_config.max_steps, train_config.warmup_steps, train_config.decay_frac
        )
        if 0 < ds_step < train_config.max_steps:
            pre_cooldown_step = ds_step

    flops_per_tok = raw_model.config.flops_per_token(seq_len=train_config.seq_len)
    _write_run_meta(
        run_dir,
        model_config=model_config,
        train_config=train_config,
        total_params=raw_model.num_parameters(),
        flops_per_token=flops_per_tok,
        device=device,
    )
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    metrics_path = run_dir / "metrics.jsonl"
    last_metrics: dict[str, Any] = {}
    completed_step = start_step
    last_saved_step = start_step
    completed_stream_state = stream.state_dict()
    interrupted = False

    def _save_bundle(
        *,
        step_num: int,
        save_periodic: bool,
        save_pre_cooldown: bool,
        save_best_now: bool,
    ) -> None:
        nonlocal last_saved_step
        # Serialize once atomically, then hard-link any additional targets.
        targets: list[Path] = []
        if save_periodic:
            targets.append(ckpt_dir / f"ckpt_step_{step_num:06d}.pt")
        if save_pre_cooldown:
            targets.append(ckpt_dir / f"ckpt_pre_cooldown_step_{step_num:06d}.pt")
        if save_best_now:
            targets.append(ckpt_dir / "best.pt")

        if not targets:
            return

        primary = targets[0]
        save_checkpoint(
            primary,
            model=raw_model,
            optimizer=optimizer,
            stream=stream,
            step=step_num,
            tokens_seen=tokens_seen,
            best_val_loss=best_val_loss,
            train_config=train_config,
            device=device,
        )
        for extra in targets[1:]:
            _atomic_link_or_copy(primary, extra)

        if save_periodic or save_pre_cooldown:
            _atomic_link_or_copy(primary, ckpt_dir / "latest.pt")
            last_saved_step = step_num
        if save_periodic:
            _prune_step_checkpoints(ckpt_dir, train_config.keep_last_k)

    raw_model.train()
    window_steps = 0
    window_elapsed_s = 0.0
    sync_device(device)
    window_t0 = time.perf_counter()

    try:
        for step in range(start_step, train_config.max_steps):
            lr = get_lr(
                step,
                max_steps=train_config.max_steps,
                max_lr=train_config.max_lr,
                min_lr=train_config.min_lr,
                warmup_steps=train_config.warmup_steps,
                schedule=train_config.schedule,
                decay_frac=train_config.decay_frac,
            )

            step_tensors = train_step(
                exec_model,
                optimizer,
                stream,
                train_config=train_config,
                lr=lr,
                device=device,
            )
            next_step = step + 1
            tokens_seen += train_config.tokens_per_step
            window_steps += 1
            # Commit clean post-step boundary immediately after optimizer.step().
            completed_step = next_step
            completed_stream_state = stream.state_dict()

            is_last = next_step == train_config.max_steps
            should_log = (
                step == start_step
                or next_step % train_config.log_interval == 0
                or is_last
            )
            should_eval = (
                train_config.eval_interval > 0
                and (next_step % train_config.eval_interval == 0 or is_last)
            )
            should_sample = (
                tokenizer is not None
                and train_config.sample_interval > 0
                and (next_step % train_config.sample_interval == 0 or is_last)
            )
            should_ckpt = (
                train_config.checkpoint_interval > 0
                and (next_step % train_config.checkpoint_interval == 0 or is_last)
            )
            should_pin_pre_cooldown = (
                pre_cooldown_step is not None and next_step == pre_cooldown_step
            )

            need_sync = (
                should_log
                or should_eval
                or should_sample
                or should_ckpt
                or should_pin_pre_cooldown
            )
            if not need_sync:
                continue

            # Close training-only timing segment before any eval/sampling/checkpoint I/O.
            sync_device(device)
            window_elapsed_s += time.perf_counter() - window_t0

            step_metrics: dict[str, float] = {}
            if should_log or should_eval or is_last:
                train_loss = float(step_tensors["ce_loss"].item())
                grad_norm = float(step_tensors["grad_norm"].item())
                if not math.isfinite(train_loss) or not math.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Non-finite training state at step {next_step}: "
                        f"loss={train_loss}, grad_norm={grad_norm}"
                    )

                total_window_s = max(window_elapsed_s, 1e-9)
                avg_step_s = total_window_s / window_steps
                tok_per_sec = (window_steps * train_config.tokens_per_step) / total_window_s
                achieved_tflops = (flops_per_tok * tok_per_sec) / 1e12
                mfu_pct = 100.0 * achieved_tflops / train_config.resolved_peak_tflops

                alloc_gib, driver_gib = get_memory_stats_gib(device)
                step_metrics = {
                    "train/loss": train_loss,
                    "train/bpb": loss_to_bpb(train_loss, train_bpt),
                    "train/lr": lr,
                    "train/grad_norm": grad_norm,
                    "perf/step_ms": avg_step_s * 1000.0,
                    "perf/tokens_per_sec": tok_per_sec,
                    "perf/mfu_pct": mfu_pct,
                    "memory/mps_allocated_gib": alloc_gib,
                    "memory/mps_driver_gib": driver_gib,
                }
                if "z_loss" in step_tensors:
                    step_metrics["train/z_loss"] = float(step_tensors["z_loss"].item())

                window_steps = 0
                window_elapsed_s = 0.0

            improved_best = False
            if should_eval:
                val_loss = evaluate(
                    exec_model,
                    val_ds,
                    batch_size=train_config.micro_batch_size,
                    max_batches=train_config.eval_batches,
                    device=device,
                    dtype=train_config.dtype,
                )
                step_metrics["val/loss"] = val_loss
                step_metrics["val/bpb"] = loss_to_bpb(val_loss, val_bpt)
                step_metrics["val/perplexity"] = math.exp(min(val_loss, 20.0))
                if train_config.save_best and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    improved_best = True

            if should_sample and tokenizer is not None:
                sample_text = generate_sample_isolated(
                    raw_model,
                    tokenizer,
                    prompt=train_config.sample_prompt,
                    max_new_tokens=train_config.sample_max_new_tokens,
                    temperature=train_config.sample_temperature,
                    device=device,
                    dtype=train_config.dtype,
                )
                writer.add_text("samples/generated", sample_text, global_step=next_step)

            if step_metrics:
                for key, val in step_metrics.items():
                    writer.add_scalar(key, val, global_step=next_step)
                record = {"step": next_step, "tokens_seen": tokens_seen, **step_metrics}
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                last_metrics = record
                if not quiet:
                    val_str = (
                        f" | val_loss={step_metrics['val/loss']:.4f} "
                        f"val_bpb={step_metrics['val/bpb']:.4f}"
                        if "val/loss" in step_metrics
                        else ""
                    )
                    print(
                        f"step {next_step:5d}/{train_config.max_steps} | "
                        f"loss={step_metrics['train/loss']:.4f} "
                        f"bpb={step_metrics['train/bpb']:.4f}{val_str} | "
                        f"gnorm={step_metrics['train/grad_norm']:.2f} | "
                        f"lr={lr:.2e} | {step_metrics['perf/tokens_per_sec']:,.0f} tok/s "
                        f"({step_metrics['perf/mfu_pct']:.1f}% MFU) | "
                        f"mem={step_metrics['memory/mps_allocated_gib']:.2f} GiB"
                    )

            if should_ckpt or should_pin_pre_cooldown or improved_best:
                _save_bundle(
                    step_num=next_step,
                    save_periodic=should_ckpt,
                    save_pre_cooldown=should_pin_pre_cooldown,
                    save_best_now=improved_best,
                )

            # Restart training-only timing window after all non-training work finishes.
            sync_device(device)
            window_t0 = time.perf_counter()
    except KeyboardInterrupt:
        interrupted = True
        if completed_step > last_saved_step:
            # Roll back stream pointer if Ctrl-C landed mid-gradient-accumulation.
            stream.load_state_dict(completed_stream_state)
            optimizer.zero_grad(set_to_none=True)
            _save_bundle(
                step_num=completed_step,
                save_periodic=True,
                save_pre_cooldown=False,
                save_best_now=False,
            )
            if not quiet:
                print(
                    f"\nInterrupted! Saved clean checkpoint at step {completed_step} -> "
                    f"{ckpt_dir / f'ckpt_step_{completed_step:06d}.pt'}"
                )
    finally:
        writer.flush()
        writer.close()

    return {
        "final_step": completed_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "interrupted": interrupted,
        "last_metrics": last_metrics,
        "model": raw_model,
    }
