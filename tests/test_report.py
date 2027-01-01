"""Unit tests for run_meta.json persistence and scripts/report.py tables + PNG plots."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from bmo_llm.config import ModelConfig
from bmo_llm.train import TrainConfig, run_training


def _load_report_module():
    spec = importlib.util.spec_from_file_location("bmo_report", Path("scripts/report.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_dataset(root: Path, vocab_size: int = 256) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rng.integers(0, vocab_size, size=512, dtype=np.uint16).tofile(root / "train_000.bin")
    rng.integers(0, vocab_size, size=512, dtype=np.uint16).tofile(root / "val_000.bin")
    meta = {
        "vocab_size": vocab_size,
        "train": {"bytes_per_token": 4.0},
        "val": {"bytes_per_token": 4.25},
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_run_meta_created_and_report_generates_table_and_png(tmp_path: Path) -> None:
    report = _load_report_module()
    data_dir = tmp_path / "data"
    _make_tiny_dataset(data_dir)
    device = torch.device("cpu")

    # Run two tiny models at different scales to test multi-rung reporting & power-law plot.
    runs: list[Path] = []
    for name, d_model, steps in [("rung1_small", 32, 3), ("rung2_larger", 64, 5)]:
        run_dir = tmp_path / name
        cfg = ModelConfig(
            vocab_size=256,
            d_model=d_model,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=d_model * 2,
            max_seq_len=16,
        )
        tc = TrainConfig(
            data_dir=str(data_dir),
            run_dir=str(run_dir),
            seq_len=16,
            micro_batch_size=4,
            grad_accum_steps=1,
            max_steps=steps,
            warmup_steps=1,
            dtype="float32",
            log_interval=1,
            eval_interval=steps,
            eval_batches=2,
            sample_interval=0,
            checkpoint_interval=steps,
            seed=42,
        )
        run_training(cfg, tc, device=device, quiet=True)
        assert (run_dir / "run_meta.json").exists()
        runs.append(run_dir)

    # Drop a mock eval report into rung2 to verify downstream benchmark column extraction.
    (runs[1] / "eval_best.json").write_text(
        json.dumps(
            {
                "benchmarks": {
                    "hellaswag": {"acc_norm": 0.312, "acc": 0.29},
                    "piqa": {"acc_norm": 0.585, "acc": 0.57},
                    "arc_easy": {"acc_norm": 0.341, "acc": 0.32},
                    "lambada": {"acc": 0.145, "ppl": 42.7},
                }
            }
        ),
        encoding="utf-8",
    )

    summaries = [report.summarize_run(r) for r in runs]
    assert summaries[0].total_flops < summaries[1].total_flops
    assert summaries[0].best_val_bpb is not None

    md = report.render_markdown_table(summaries)
    assert "`rung1_small`" in md and "`rung2_larger`" in md
    assert "31.2%" in md and "58.5%" in md and "14.5% / 42.7" in md

    png_path = tmp_path / "scaling_ladder.png"
    report.plot_scaling_ladder(summaries, png_path)
    assert png_path.exists() and png_path.stat().st_size > 1000
