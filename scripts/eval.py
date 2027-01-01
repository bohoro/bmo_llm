"""CLI evaluation runner for Phase 4 checkpoints (BPB, prompts, and zero-shot benchmarks).

Example:
    .venv/bin/python scripts/eval.py \
        --checkpoint runs/nano_ts/checkpoints/best.pt \
        --data-dir data/tinystories \
        --prompt-suite tinystories \
        --benchmarks hellaswag piqa arc_easy lambada \
        --max-examples 500
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from bmo_llm.eval import (
    BENCHMARK_RANDOM_BASELINES,
    PROMPT_SUITES,
    evaluate_lambada,
    evaluate_multiple_choice,
    evaluate_val_bpb,
    load_benchmark_examples,
    load_model_from_checkpoint,
    run_prompt_suite,
)
from bmo_llm.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a bmo_llm checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/bmo_32k.json"))
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset dir for val BPB.")
    parser.add_argument("--val-batches", type=int, default=50, help="Val batches (0 = full shard).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--prompt-suite",
        choices=list(PROMPT_SUITES),
        default=None,
        help="Optional qualitative prompt suite to generate.",
    )
    parser.add_argument("--prompt-max-new-tokens", type=int, default=64)
    parser.add_argument("--prompt-temperature", type=float, default=0.0)
    parser.add_argument(
        "--benchmarks",
        nargs="*",
        choices=list(BENCHMARK_RANDOM_BASELINES),
        default=[],
        help="Zero-shot benchmarks to run.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=500,
        help="Cap examples per benchmark (0 = full split).",
    )
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    device = (
        torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    model, meta = load_model_from_checkpoint(args.checkpoint, device=device)
    tok = Tokenizer.from_file(args.tokenizer)
    print(
        f"Loaded {args.checkpoint} on {device} | params={model.num_parameters():,} | "
        f"step={meta['step']} | tokens_seen={meta['tokens_seen']}"
    )

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "dtype": args.dtype,
        "params": model.num_parameters(),
        **meta,
    }

    if args.data_dir is not None:
        t0 = time.perf_counter()
        val_stats = evaluate_val_bpb(
            model,
            args.data_dir,
            batch_size=args.batch_size,
            max_batches=None if args.val_batches <= 0 else args.val_batches,
            device=device,
            dtype=args.dtype,
        )
        report["val"] = val_stats
        print(
            f"\n[Val BPB — {args.data_dir}] "
            f"loss={val_stats['val_loss']:.4f} | "
            f"bpb={val_stats['val_bpb']:.4f} | "
            f"ppl={val_stats['val_perplexity']:.2f} "
            f"({int(val_stats['val_tokens']):,} tokens in {time.perf_counter() - t0:.1f}s)"
        )

    if args.benchmarks:
        bench_results: dict[str, dict[str, float]] = {}
        cap = None if args.max_examples <= 0 else args.max_examples
        print("\n=== Zero-Shot Benchmarks ===")
        for name in args.benchmarks:
            t0 = time.perf_counter()
            examples = load_benchmark_examples(name, max_examples=cap)
            if name == "lambada":
                res = evaluate_lambada(
                    model,
                    tok,
                    examples,
                    max_seq_len=model.config.max_seq_len,
                    device=device,
                    dtype=args.dtype,
                )
                print(
                    f"  {name:<10} | acc={res['acc']*100:5.2f}% | ppl={res['ppl']:8.2f} "
                    f"| n={int(res['n'])} ({time.perf_counter() - t0:.1f}s)"
                )
            else:
                res = evaluate_multiple_choice(
                    model,
                    tok,
                    examples,
                    max_seq_len=model.config.max_seq_len,
                    device=device,
                    dtype=args.dtype,
                )
                chance = BENCHMARK_RANDOM_BASELINES[name] * 100
                print(
                    f"  {name:<10} | acc_norm={res['acc_norm']*100:5.2f}% "
                    f"(raw={res['acc']*100:5.2f}%, random={chance:.0f}%) "
                    f"| n={int(res['n'])} ({time.perf_counter() - t0:.1f}s)"
                )
            bench_results[name] = res
        report["benchmarks"] = bench_results

    if args.prompt_suite is not None:
        samples = run_prompt_suite(
            model,
            tok,
            args.prompt_suite,
            max_new_tokens=args.prompt_max_new_tokens,
            temperature=args.prompt_temperature,
            device=device,
            dtype=args.dtype,
        )
        report["samples"] = samples
        print(f"\n=== Prompt Suite: {args.prompt_suite} (temp={args.prompt_temperature}) ===")
        for i, item in enumerate(samples, 1):
            print(f"\n[{i}] {item['completion']}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()
