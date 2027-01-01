"""CLI entrypoint for pretraining `bmo_llm` with TensorBoard monitoring (Chunk 3.2).

Example (quick Nano smoke run on TinyStories):
    .venv/bin/python scripts/train.py \
        --preset nano \
        --data-dir data/tinystories \
        --run-dir runs/nano_smoke \
        --max-steps 200

Watch live in TensorBoard:
    .venv/bin/tensorboard --logdir runs
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from bmo_llm.config import ModelConfig
from bmo_llm.tokenizer import Tokenizer
from bmo_llm.train import TrainConfig, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain bmo_llm on MPS or CPU.")
    parser.add_argument("--preset", choices=["micro", "nano", "flagship"], default="nano")
    parser.add_argument("--data-dir", type=str, default="data/tinystories")
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/bmo_32k.json"))
    parser.add_argument("--run-dir", type=str, default="runs/bmo_nano")
    parser.add_argument("--resume", type=Path, default=None)

    # Model toggles for quick ablations
    parser.add_argument("--qk-norm", action="store_true", help="Enable per-head QK-Norm.")
    parser.add_argument("--no-tie-weights", action="store_true", help="Untie tok_emb and lm_head.")

    # Training hyperparameters
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--decay-frac", type=float, default=0.15)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--no-decay-embeddings", action="store_true")
    parser.add_argument("--z-loss-weight", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile() for training/eval.")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--sample-interval", type=int, default=200)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--keep-last-k", type=int, default=3, help="Rolling periodic checkpoints to keep (0=all).")
    parser.add_argument("--no-save-best", action="store_true", help="Disable tracking/saving best.pt.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    args = parser.parse_args()

    preset_map = {
        "micro": ModelConfig.bmo_micro,
        "nano": ModelConfig.bmo_nano,
        "flagship": ModelConfig.bmo_flagship,
    }
    base_cfg = preset_map[args.preset]()
    model_cfg = replace(
        base_cfg,
        qk_norm=args.qk_norm,
        tie_weights=not args.no_tie_weights,
    )

    seq_len = args.seq_len if args.seq_len is not None else model_cfg.max_seq_len
    train_cfg = TrainConfig(
        data_dir=args.data_dir,
        run_dir=args.run_dir,
        seq_len=seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        max_lr=args.max_lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        schedule=args.schedule,
        decay_frac=args.decay_frac,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        decay_embeddings=not args.no_decay_embeddings,
        z_loss_weight=args.z_loss_weight,
        grad_clip=args.grad_clip,
        dtype=args.dtype,
        compile_model=args.compile,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        sample_interval=args.sample_interval,
        checkpoint_interval=args.checkpoint_interval,
        keep_last_k=args.keep_last_k,
        save_best=not args.no_save_best,
        seed=args.seed,
    )

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    tok = Tokenizer.from_file(args.tokenizer) if args.tokenizer.exists() else None
    print(
        f"Starting bmo_llm ({args.preset}, {model_cfg.total_params():,} params) on {device} | "
        f"opt={train_cfg.optimizer_name} | dtype={train_cfg.dtype} | "
        f"compile={train_cfg.compile_model} | tokens/step={train_cfg.tokens_per_step:,} | "
        f"schedule={train_cfg.schedule} | run_dir={train_cfg.run_dir}"
    )

    run_training(
        model_cfg,
        train_cfg,
        device=device,
        tokenizer=tok,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()
