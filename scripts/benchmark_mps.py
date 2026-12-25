"""Phase 0 hardware baseline benchmark for Apple Silicon MPS.

Measures:
1. MPS availability and macOS recommended GPU working-set size.
2. Sustained matrix-multiply throughput (TFLOPS) in FP32, BF16, and FP16.
3. Causal scaled_dot_product_attention (forward + backward) latency in FP32, BF16, and FP16.

Note: MPS dispatches GPU kernels asynchronously, so we call
`torch.mps.synchronize()` before starting and stopping wall-clock timers.
"""

from __future__ import annotations

import platform
import time

import torch
import torch.nn.functional as F

BYTES_PER_GIB = 1024**3


def sync() -> None:
    torch.mps.synchronize()


def benchmark_matmul(
    n: int = 4096,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 5,
    iters: int = 20,
) -> tuple[float, float]:
    """Return (avg_ms, tflops) for an (n, n) @ (n, n) matmul on MPS."""
    device = torch.device("mps")
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)

    for _ in range(warmup):
        _ = a @ b
    sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    sync()
    elapsed = time.perf_counter() - t0

    avg_s = elapsed / iters
    # (N, N) @ (N, N) performs 2 * N^3 floating-point ops (multiply + add).
    tflops = (2.0 * n**3) / avg_s / 1e12
    return avg_s * 1e3, tflops


def benchmark_sdpa_fwd_bwd(
    batch: int = 8,
    heads: int = 12,
    seq_len: int = 1024,
    head_dim: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 3,
    iters: int = 10,
) -> tuple[float, float]:
    """Return (fwd_ms, fwd_bwd_ms) for causal SDPA on MPS."""
    device = torch.device("mps")

    def make_qkv() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
        return q, k, v

    q, k, v = make_qkv()

    # Forward only
    with torch.no_grad():
        for _ in range(warmup):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        sync()
        fwd_ms = (time.perf_counter() - t0) / iters * 1e3

    # Forward + Backward
    for _ in range(warmup):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out.sum().backward()
        q.grad = k.grad = v.grad = None
    sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out.sum().backward()
        q.grad = k.grad = v.grad = None
    sync()
    fwd_bwd_ms = (time.perf_counter() - t0) / iters * 1e3

    return fwd_ms, fwd_bwd_ms


def main() -> None:
    print("=== System & PyTorch Info ===")
    print(f"Python:   {platform.python_version()} ({platform.machine()})")
    print(f"PyTorch:  {torch.__version__}")
    print(f"MPS built / available: {torch.backends.mps.is_built()} / {torch.backends.mps.is_available()}")

    if not torch.backends.mps.is_available():
        raise SystemExit("ERROR: MPS is not available.")

    rec_max_gib = torch.mps.recommended_max_memory() / BYTES_PER_GIB
    print(f"MPS recommended max working set: {rec_max_gib:.2f} GiB")
    print()

    dtypes = [
        ("float32", torch.float32),
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
    ]

    print("=== Matmul Benchmark (4096 x 4096) ===")
    print(f"{'dtype':<10} {'avg_ms':>10} {'TFLOPS':>10}")
    for name, dt in dtypes:
        try:
            avg_ms, tflops = benchmark_matmul(n=4096, dtype=dt)
            print(f"{name:<10} {avg_ms:>10.2f} {tflops:>10.2f}")
        except Exception as exc:
            print(f"{name:<10} FAILED: {exc}")
        torch.mps.empty_cache()

    print()
    print("=== Causal SDPA Benchmark (B=8, H=12, T=1024, D=64) ===")
    print(f"{'dtype':<10} {'fwd_ms':>10} {'fwd+bwd_ms':>12}")
    for name, dt in dtypes:
        try:
            fwd_ms, fwd_bwd_ms = benchmark_sdpa_fwd_bwd(dtype=dt)
            print(f"{name:<10} {fwd_ms:>10.2f} {fwd_bwd_ms:>12.2f}")
        except Exception as exc:
            print(f"{name:<10} FAILED: {exc}")
        torch.mps.empty_cache()

    print()
    cur_mb = torch.mps.current_allocated_memory() / (1024**2)
    drv_mb = torch.mps.driver_allocated_memory() / (1024**2)
    print(f"Post-benchmark MPS memory — current: {cur_mb:.1f} MiB, driver: {drv_mb:.1f} MiB")


if __name__ == "__main__":
    main()
