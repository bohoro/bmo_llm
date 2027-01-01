"""Summarize experiment runs and generate scaling-ladder PNG plots (Phase 4).

Scans `runs/*` (or explicit `--runs ...`), reads each run's `run_meta.json`,
`metrics.jsonl`, and latest `eval_*.json`, then:
  1. Prints a clean Markdown comparison table (ready for `EXPERIMENTS.md`).
  2. Optionally saves a 2-panel `matplotlib` PNG scaling-ladder plot:
     - Left:  log10(Training FLOPs) vs. Best Val BPB (with fitted power-law slope)
     - Right: Downstream zero-shot accuracy vs. FLOPs (or Val BPB vs. Tokens curves)

Example:
    .venv/bin/python scripts/report.py \
        --runs runs/fw_micro runs/fw_nano runs/fw_flagship \
        --plot docs/scaling_ladder.png
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class RunSummary:
    run_name: str
    run_dir: Path
    git_commit: str
    params: int
    flops_per_token: int
    steps: int
    tokens_seen: int
    total_flops: float
    best_val_loss: float | None
    best_val_bpb: float | None
    final_val_bpb: float | None
    avg_tok_per_sec: float | None
    avg_mfu_pct: float | None
    peak_driver_gib: float | None
    val_curve: list[tuple[int, float]] = field(default_factory=list)
    benchmarks: dict[str, dict[str, float]] = field(default_factory=dict)


def _find_latest_eval_json(run_dir: Path) -> dict[str, Any] | None:
    eval_files = sorted(run_dir.glob("eval*.json"), key=lambda p: p.stat().st_mtime)
    if not eval_files:
        return None
    return json.loads(eval_files[-1].read_text(encoding="utf-8"))


def summarize_run(run_dir: Path) -> RunSummary:
    """Aggregate `run_meta.json`, `metrics.jsonl`, and latest `eval*.json` for one run."""
    meta_path = run_dir / "run_meta.json"
    metrics_path = run_dir / "metrics.jsonl"

    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    records: list[dict[str, Any]] = []
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))

    params = int(meta.get("total_params", 0))
    flops_per_tok = int(meta.get("flops_per_token", 0))
    git_commit = str(meta.get("git_commit", "unknown"))

    steps = int(records[-1]["step"]) if records else 0
    tokens_seen = int(records[-1]["tokens_seen"]) if records else 0
    total_flops = float(flops_per_tok * tokens_seen)

    val_losses = [float(r["val/loss"]) for r in records if "val/loss" in r]
    val_bpbs = [float(r["val/bpb"]) for r in records if "val/bpb" in r]
    val_curve = [
        (int(r["tokens_seen"]), float(r["val/bpb"])) for r in records if "val/bpb" in r
    ]

    # Skip step 1 warmup/compile noise when averaging throughput if multiple records exist.
    perf_rows = records[1:] if len(records) > 1 else records
    tps_vals = [float(r["perf/tokens_per_sec"]) for r in perf_rows if "perf/tokens_per_sec" in r]
    mfu_vals = [float(r["perf/mfu_pct"]) for r in perf_rows if "perf/mfu_pct" in r]
    drv_vals = [float(r["memory/mps_driver_gib"]) for r in records if "memory/mps_driver_gib" in r]

    eval_data = _find_latest_eval_json(run_dir)
    benchmarks: dict[str, dict[str, float]] = {}
    if eval_data:
        benchmarks = eval_data.get("benchmarks", {}) or {}
        if not val_bpbs and "val" in eval_data and "val_bpb" in eval_data["val"]:
            val_bpbs = [float(eval_data["val"]["val_bpb"])]
            val_losses = [float(eval_data["val"]["val_loss"])]

    return RunSummary(
        run_name=str(meta.get("run_name", run_dir.name)),
        run_dir=run_dir,
        git_commit=git_commit,
        params=params,
        flops_per_token=flops_per_tok,
        steps=steps,
        tokens_seen=tokens_seen,
        total_flops=total_flops,
        best_val_loss=min(val_losses) if val_losses else None,
        best_val_bpb=min(val_bpbs) if val_bpbs else None,
        final_val_bpb=val_bpbs[-1] if val_bpbs else None,
        avg_tok_per_sec=(sum(tps_vals) / len(tps_vals)) if tps_vals else None,
        avg_mfu_pct=(sum(mfu_vals) / len(mfu_vals)) if mfu_vals else None,
        peak_driver_gib=max(drv_vals) if drv_vals else None,
        val_curve=val_curve,
        benchmarks=benchmarks,
    )


def _fmt_count(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{int(n)}"


def _fmt_opt(val: float | None, fmt: str) -> str:
    return "—" if val is None else format(val, fmt)


def render_markdown_table(summaries: Sequence[RunSummary]) -> str:
    """Render a clean Markdown comparison table sorted by compute (total FLOPs)."""
    ordered = sorted(summaries, key=lambda s: (s.total_flops, s.run_name))
    header = (
        "| Run | Params | Tokens | FLOPs | Best Val BPB | Avg tok/s | MFU | "
        "HellaSwag | PIQA | ARC-E | LAMBADA (acc / ppl) |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, sep]

    for s in ordered:
        hs = s.benchmarks.get("hellaswag", {}).get("acc_norm")
        piqa = s.benchmarks.get("piqa", {}).get("acc_norm")
        arc = s.benchmarks.get("arc_easy", {}).get("acc_norm")
        lam = s.benchmarks.get("lambada")
        lam_str = (
            f"{lam['acc']*100:.1f}% / {lam['ppl']:.1f}"
            if lam and "acc" in lam and "ppl" in lam
            else "—"
        )
        flops_str = f"{s.total_flops:.2e}" if s.total_flops > 0 else "—"
        mfu_str = f"{s.avg_mfu_pct:.1f}%" if s.avg_mfu_pct is not None else "—"
        rows.append(
            f"| `{s.run_name}` | {_fmt_count(s.params)} | {_fmt_count(s.tokens_seen)} | "
            f"{flops_str} | {_fmt_opt(s.best_val_bpb, '.4f')} | "
            f"{_fmt_opt(s.avg_tok_per_sec, ',.0f')} | {mfu_str} | "
            f"{'—' if hs is None else f'{hs*100:.1f}%'} | "
            f"{'—' if piqa is None else f'{piqa*100:.1f}%'} | "
            f"{'—' if arc is None else f'{arc*100:.1f}%'} | {lam_str} |"
        )
    return "\n".join(rows)


def plot_scaling_ladder(summaries: Sequence[RunSummary], out_path: Path) -> None:
    """Save a 2-panel scaling-ladder PNG (BPB vs FLOPs + Benchmarks or Val Curves)."""
    ordered = sorted(summaries, key=lambda s: s.total_flops)
    valid_bpb = [s for s in ordered if s.total_flops > 0 and s.best_val_bpb is not None]
    has_bench = any(bool(s.benchmarks) for s in ordered)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    # Panel 1: Scaling Law (Compute FLOPs vs Best Val BPB)
    if valid_bpb:
        xs = np.array([s.total_flops for s in valid_bpb], dtype=np.float64)
        ys = np.array([s.best_val_bpb for s in valid_bpb], dtype=np.float64)
        ax1.scatter(xs, ys, s=75, zorder=5, color="#1f77b4", edgecolors="white", linewidth=1.2)
        for s in valid_bpb:
            assert s.best_val_bpb is not None
            ax1.annotate(
                f"{s.run_name}\n({_fmt_count(s.params)})",
                (s.total_flops, s.best_val_bpb),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8,
            )
        if len(set(xs.tolist())) >= 2:
            # Fit power law: log(BPB) = a - alpha * log(FLOPs)
            log_x = np.log10(xs)
            log_y = np.log10(ys)
            slope, intercept = np.polyfit(log_x, log_y, 1)
            fit_x = np.logspace(log_x.min(), log_x.max(), 100)
            fit_y = 10 ** (intercept + slope * np.log10(fit_x))
            ax1.plot(
                fit_x,
                fit_y,
                linestyle="--",
                color="#d62728",
                alpha=0.85,
                label=f"Power-law fit (slope={slope:.3f})",
            )
            ax1.legend(frameon=False, fontsize=8.5)
        ax1.set_xscale("log")
        ax1.set_yscale("log")
    ax1.set_title("Scaling Ladder: Best Val BPB vs. Compute", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Training Compute (FLOPs, log scale)")
    ax1.set_ylabel("Best Validation BPB (lower is better)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)

    # Panel 2: Downstream Benchmarks vs FLOPs (if available), else Val BPB vs Tokens curves
    if has_bench:
        bench_specs = [
            ("hellaswag", "acc_norm", "HellaSwag", "#1f77b4", 25.0),
            ("piqa", "acc_norm", "PIQA", "#2ca02c", 50.0),
            ("arc_easy", "acc_norm", "ARC-Easy", "#ff7f0e", 25.0),
            ("lambada", "acc", "LAMBADA", "#9467bd", None),
        ]
        for key, metric, label, color, chance in bench_specs:
            pts = [
                (s.total_flops, s.benchmarks[key][metric] * 100.0)
                for s in ordered
                if s.total_flops > 0 and key in s.benchmarks and metric in s.benchmarks[key]
            ]
            if pts:
                bx, by = zip(*pts)
                ax2.plot(bx, by, marker="o", label=label, color=color, linewidth=1.8)
                if chance is not None:
                    ax2.axhline(chance, linestyle=":", color=color, alpha=0.35)
        ax2.set_xscale("log")
        ax2.set_title("Zero-Shot Benchmark Accuracy vs. Compute", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Training Compute (FLOPs, log scale)")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend(frameon=False, fontsize=8.5)
    else:
        for s in ordered:
            if s.val_curve:
                tx, ty = zip(*s.val_curve)
                ax2.plot(tx, ty, marker="o", markersize=3, linewidth=1.6, label=s.run_name)
        ax2.set_title("Validation BPB vs. Tokens Seen", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Tokens Seen")
        ax2.set_ylabel("Validation BPB (lower is better)")
        if any(s.val_curve for s in ordered):
            ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def discover_run_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        p
        for p in root.iterdir()
        if p.is_dir() and ((p / "run_meta.json").exists() or (p / "metrics.jsonl").exists())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Report experiment tables and scaling plots.")
    parser.add_argument(
        "--runs",
        nargs="*",
        type=Path,
        default=None,
        help="Specific run directories to include (default: all runs under --runs-root).",
    )
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Optional output path for 2-panel matplotlib PNG scaling-ladder chart.",
    )
    args = parser.parse_args()

    run_dirs = args.runs if args.runs else discover_run_dirs(args.runs_root)
    if not run_dirs:
        raise SystemExit(f"No runs found in {args.runs_root}")

    summaries = [summarize_run(d) for d in run_dirs]
    print(render_markdown_table(summaries))

    if args.plot is not None:
        plot_scaling_ladder(summaries, args.plot)
        print(f"\nSaved scaling-ladder plot to {args.plot}")


if __name__ == "__main__":
    main()
