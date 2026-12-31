"""Phase 3 MPS profiling, precision, micro-batch, and throughput tuning (Chunk 3.3).

Measures on Apple Silicon MPS with strict `torch.mps.synchronize()` timing:
  1. `float32` vs `bfloat16` autocast (fwd / bwd / opt breakdown, tok/s, MFU, memory)
  2. Micro-batch size sweep for `bmo_nano` (T=512) and `bmo_flagship` (T=512 & T=1024)
  3. `AdamW(fused=True)` and `torch.compile()` viability on current PyTorch + MPS
  4. Zero-CPU-fallback verification (`PYTORCH_ENABLE_MPS_FALLBACK=0`)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch

from bmo_llm.config import ModelConfig
from bmo_llm.model import BMOLM
from bmo_llm.optim import build_adamw
from bmo_llm.train import DEFAULT_PEAK_TFLOPS, autocast_context, get_memory_stats_gib, sync_device


@dataclass
class ProfileResult:
    label: str
    fwd_ms: float
    bwd_ms: float
    opt_ms: float
    total_ms: float
    tok_per_sec: float
    mfu_pct: float
    alloc_gib: float
    driver_gib: float


def profile_config(
    cfg: ModelConfig,
    *,
    label: str,
    batch_size: int,
    seq_len: int,
    dtype: str = "bfloat16",
    warmup: int = 2,
    iters: int = 5,
    use_compile: bool = False,
) -> ProfileResult:
    device = torch.device("mps")
    torch.mps.empty_cache()

    model = BMOLM(cfg).to(device)
    if use_compile:
        model = torch.compile(model)  # type: ignore[assignment]
    optimizer = build_adamw(model, lr=6e-4, weight_decay=0.1)

    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

    def one_step() -> tuple[float, float, float]:
        optimizer.zero_grad(set_to_none=True)

        sync_device(device)
        t0 = time.perf_counter()
        with autocast_context(device, dtype):
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        sync_device(device)
        t1 = time.perf_counter()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        sync_device(device)
        t2 = time.perf_counter()

        optimizer.step()
        sync_device(device)
        t3 = time.perf_counter()

        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

    for _ in range(warmup):
        one_step()

    fwds, bwds, opts = [], [], []
    peak_alloc, peak_driver = 0.0, 0.0
    for _ in range(iters):
        f_ms, b_ms, o_ms = one_step()
        fwds.append(f_ms)
        bwds.append(b_ms)
        opts.append(o_ms)
        a_gib, d_gib = get_memory_stats_gib(device)
        peak_alloc = max(peak_alloc, a_gib)
        peak_driver = max(peak_driver, d_gib)

    fwd_ms = sum(fwds) / len(fwds)
    bwd_ms = sum(bwds) / len(bwds)
    opt_ms = sum(opts) / len(opts)
    total_ms = fwd_ms + bwd_ms + opt_ms

    tok_per_sec = (batch_size * seq_len) / (total_ms / 1000.0)
    flops_per_tok = cfg.flops_per_token(seq_len=seq_len)
    mfu_pct = 100.0 * (flops_per_tok * tok_per_sec / 1e12) / DEFAULT_PEAK_TFLOPS[dtype]

    del model, optimizer, x, y
    torch.mps.empty_cache()

    return ProfileResult(
        label=label,
        fwd_ms=fwd_ms,
        bwd_ms=bwd_ms,
        opt_ms=opt_ms,
        total_ms=total_ms,
        tok_per_sec=tok_per_sec,
        mfu_pct=mfu_pct,
        alloc_gib=peak_alloc,
        driver_gib=peak_driver,
    )


def print_table(title: str, results: list[ProfileResult]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Config':<28} {'fwd':>7} {'bwd':>7} {'opt':>7} {'tot_ms':>8} "
        f"{'tok/s':>9} {'MFU%':>6} {'alloc':>7} {'drv_GiB':>8}"
    )
    for r in results:
        print(
            f"{r.label:<28} {r.fwd_ms:>7.1f} {r.bwd_ms:>7.1f} {r.opt_ms:>7.1f} {r.total_ms:>8.1f} "
            f"{r.tok_per_sec:>9,.0f} {r.mfu_pct:>5.1f}% {r.alloc_gib:>6.2f}G {r.driver_gib:>7.2f}G"
        )


def main() -> None:
    if not torch.backends.mps.is_available():
        raise SystemExit("ERROR: MPS not available.")

    print(f"PyTorch {torch.__version__} | PYTORCH_ENABLE_MPS_FALLBACK={os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'unset')}")
    print(f"MPS recommended max memory: {torch.mps.recommended_max_memory() / (1024**3):.2f} GiB")

    nano = ModelConfig.bmo_nano()
    flagship = ModelConfig.bmo_flagship()

    # 1. Precision comparison (Nano, B=8, T=512)
    prec_results = [
        profile_config(nano, label="nano fp32 B=8 T=512", batch_size=8, seq_len=512, dtype="float32"),
        profile_config(nano, label="nano bf16 B=8 T=512", batch_size=8, seq_len=512, dtype="bfloat16"),
    ]
    print_table("1. Precision Comparison (FP32 vs BF16)", prec_results)

    # 2. Nano micro-batch sweep (BF16, T=512)
    nano_sweep = [
        profile_config(nano, label=f"nano bf16 B={b:2d} T=512", batch_size=b, seq_len=512, dtype="bfloat16")
        for b in (4, 8, 16, 32)
    ]
    print_table("2. bmo_nano Micro-Batch Sweep (25.2M, BF16, T=512)", nano_sweep)

    # 3. Flagship micro-batch sweep (BF16, T=512 and T=1024)
    flag_sweep = [
        profile_config(flagship, label="flagship bf16 B=4  T=512", batch_size=4, seq_len=512, dtype="bfloat16"),
        profile_config(flagship, label="flagship bf16 B=8  T=512", batch_size=8, seq_len=512, dtype="bfloat16"),
        profile_config(flagship, label="flagship bf16 B=16 T=512", batch_size=16, seq_len=512, dtype="bfloat16"),
        profile_config(flagship, label="flagship bf16 B=2  T=1024", batch_size=2, seq_len=1024, dtype="bfloat16"),
        profile_config(flagship, label="flagship bf16 B=4  T=1024", batch_size=4, seq_len=1024, dtype="bfloat16"),
        profile_config(flagship, label="flagship bf16 B=8  T=1024", batch_size=8, seq_len=1024, dtype="bfloat16"),
    ]
    print_table("3. bmo_flagship Micro-Batch Sweep (73.2M, BF16)", flag_sweep)

    # 4. Check AdamW(fused=True) and torch.compile() on PyTorch MPS
    print("\n=== 4. MPS Feature Probes ===")
    device = torch.device("mps")
    try:
        m = BMOLM(nano).to(device)
        _ = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
        print("AdamW(fused=True) on MPS : SUPPORTED")
        del m
    except Exception as exc:
        print(f"AdamW(fused=True) on MPS : NOT SUPPORTED ({type(exc).__name__}: {exc})")
    torch.mps.empty_cache()

    try:
        comp = profile_config(
            nano, label="nano compile B=16 T=512", batch_size=16, seq_len=512, dtype="bfloat16", use_compile=True
        )
        print(
            f"torch.compile() on MPS   : SUPPORTED — "
            f"{comp.total_ms:.1f} ms ({comp.tok_per_sec:,.0f} tok/s, {comp.mfu_pct:.1f}% MFU)"
        )
    except Exception as exc:
        print(f"torch.compile() on MPS   : FAILED ({type(exc).__name__}: {str(exc)[:180]})")


if __name__ == "__main__":
    main()
