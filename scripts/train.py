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
from typing import Any

import torch

from bmo_llm.config import ModelConfig
from bmo_llm.tokenizer import Tokenizer
from bmo_llm.train import TrainConfig, run_training

PRESET_MAP = {
    "micro": ModelConfig.bmo_micro,
    "nano": ModelConfig.bmo_nano,
    "flagship": ModelConfig.bmo_flagship,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrain bmo_llm on MPS or CPU.")
    parser.add_argument("--preset", choices=list(PRESET_MAP), default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/bmo_32k.json"))
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None)

    # Model toggles for quick ablations
    parser.add_argument("--qk-norm", action="store_true", default=None, help="Enable per-head QK-Norm.")
    parser.add_argument("--no-tie-weights", action="store_true", default=None, help="Untie tok_emb and lm_head.")

    # Training hyperparameters (`default=None` so `--resume` inherits saved checkpoint values unless overridden)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default=None)
    parser.add_argument("--decay-frac", type=float, default=None)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--no-decay-embeddings", action="store_true", default=None)
    parser.add_argument("--z-loss-weight", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default=None)
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use torch.compile() for training/eval (supports --no-compile on --resume).",
    )
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--sample-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--keep-last-k", type=int, default=None, help="Rolling periodic checkpoints to keep (0=all).")
    parser.add_argument("--no-save-best", action="store_true", default=None, help="Disable tracking/saving best.pt.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    return parser


def resolve_configs(args: argparse.Namespace) -> tuple[ModelConfig, TrainConfig]:
    """Build `(ModelConfig, TrainConfig)`, inheriting checkpoint configs on `--resume`."""
    overrides: dict[str, Any] = {}
    if args.data_dir is not None:
        overrides["data_dir"] = args.data_dir
    if args.run_dir is not None:
        overrides["run_dir"] = args.run_dir
    if args.seq_len is not None:
        overrides["seq_len"] = args.seq_len
    if args.micro_batch_size is not None:
        overrides["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum_steps is not None:
        overrides["grad_accum_steps"] = args.grad_accum_steps
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
    if args.max_lr is not None:
        overrides["max_lr"] = args.max_lr
    if args.min_lr is not None:
        overrides["min_lr"] = args.min_lr
    if args.warmup_steps is not None:
        overrides["warmup_steps"] = args.warmup_steps
    if args.schedule is not None:
        overrides["schedule"] = args.schedule
    if args.decay_frac is not None:
        overrides["decay_frac"] = args.decay_frac
    if args.optimizer is not None:
        overrides["optimizer_name"] = args.optimizer
    if args.weight_decay is not None:
        overrides["weight_decay"] = args.weight_decay
    if args.no_decay_embeddings is True:
        overrides["decay_embeddings"] = False
    if args.z_loss_weight is not None:
        overrides["z_loss_weight"] = args.z_loss_weight
    if args.grad_clip is not None:
        overrides["grad_clip"] = args.grad_clip
    if args.dtype is not None:
        overrides["dtype"] = args.dtype
    if args.compile is not None:
        overrides["compile_model"] = args.compile
    if args.log_interval is not None:
        overrides["log_interval"] = args.log_interval
    if args.eval_interval is not None:
        overrides["eval_interval"] = args.eval_interval
    if args.eval_batches is not None:
        overrides["eval_batches"] = args.eval_batches
    if args.sample_interval is not None:
        overrides["sample_interval"] = args.sample_interval
    if args.checkpoint_interval is not None:
        overrides["checkpoint_interval"] = args.checkpoint_interval
    if args.keep_last_k is not None:
        overrides["keep_last_k"] = args.keep_last_k
    if args.no_save_best is True:
        overrides["save_best"] = False
    if args.seed is not None:
        overrides["seed"] = args.seed

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_cfg = ModelConfig(**ckpt["model_config"])
        if args.preset is not None:
            preset_cfg = replace(
                PRESET_MAP[args.preset](),
                qk_norm=model_cfg.qk_norm if args.qk_norm is None else True,
                tie_weights=model_cfg.tie_weights if args.no_tie_weights is None else False,
            )
            if preset_cfg != model_cfg:
                raise ValueError(
                    f"CLI model flags ({preset_cfg}) conflict with resumed checkpoint ({model_cfg})."
                )
        elif (args.qk_norm is True and not model_cfg.qk_norm) or (
            args.no_tie_weights is True and model_cfg.tie_weights
        ):
            raise ValueError(
                f"CLI --qk-norm/--no-tie-weights conflict with resumed checkpoint ({model_cfg})."
            )

        saved_tc = dict(ckpt["train_config"])
        if "betas" in saved_tc:
            saved_tc["betas"] = tuple(saved_tc["betas"])
        base_train_cfg = TrainConfig(**saved_tc)
        train_cfg = replace(base_train_cfg, **overrides)
        return model_cfg, train_cfg

    preset = args.preset or "nano"
    base_cfg = PRESET_MAP[preset]()
    model_cfg = replace(
        base_cfg,
        qk_norm=bool(args.qk_norm),
        tie_weights=not bool(args.no_tie_weights),
    )
    overrides.setdefault("data_dir", "data/tinystories")
    overrides.setdefault("run_dir", "runs/bmo_nano")
    overrides.setdefault("seq_len", model_cfg.max_seq_len)
    train_cfg = TrainConfig(**overrides)
    return model_cfg, train_cfg


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    model_cfg, train_cfg = resolve_configs(args)

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    tok = Tokenizer.from_file(args.tokenizer) if args.tokenizer.exists() else None
    label = args.preset or ("resume" if args.resume is not None else "nano")
    print(
        f"Starting bmo_llm ({label}, {model_cfg.total_params():,} params) on {device} | "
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
