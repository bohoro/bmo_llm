# ROADMAP.md — `bmo_llm`

> **Living Document:** This roadmap guides our co-building of `bmo_llm`—the best LLM we can pretrain from off-the-shelf PyTorch components on a **Mac M4 (48 GB Unified Memory, MPS backend)**.
>
> **V1 Scope:** End-to-end **Pretraining** (from scratch BPE intuition → modern Llama/Qwen-style Transformer → MPS-optimized training & profiling → flagship pretraining run & evals). Mid-training, post-training, and CUDA scaling are tracked in **Future Phases (V2+)**.

---

## Target Specs & Constraints (Calibrated in Phase 0)

| Dimension | V1 Target |
| :--- | :--- |
| **Hardware** | Apple M4 Pro, 48 GB Unified Memory (**37.44 GiB** MPS working set), PyTorch 2.16 MPS |
| **Measured Peak** | **7.53 TFLOPS** BF16 (`4096×4096` GEMM) / 7.52 FP16 / 6.84 FP32 → standardize on **BF16** |
| **Architecture** | Modern Llama/Qwen-style (RMSNorm, RoPE, GQA, SwiGLU, KV-cache) |
| **Tokenizer** | Educational BPE from scratch → fast helper (`tiktoken` / `tokenizers`) for scale |
| **Datasets** | `TinyStories` (fast validation & iteration) → `FineWeb-Edu` (flagship run) |
| **Compute Budget** | **Nano:** ~15M–25M (30–60 min, ~50M–140M tok) · **Flagship:** ~65M–85M (36–48 hr, ~1.0B–1.5B tok) |
| **Verification** | Every component paired with unit tests, sanity checks, and MPS profiling |

---

## Phase 0 — Environment, Repo Layout & Hardware Baseline ✅

Establish a clean Python/PyTorch project and measure our actual Mac M4 MPS speed and memory ceiling before committing to exact model dimensions.

- [x] **Project setup:** Clean repo layout (`src/bmo_llm/`, `tests/`, `scripts/`, `configs/`), `pyproject.toml`, `pytest`, `tensorboard`, and pinned dependencies (`Python 3.12.13`, `PyTorch 2.16.0`, `uv`).
- [x] **MPS verification:** Verify `torch.backends.mps.is_available()`, check `float32` / `float16` / `bfloat16` support (`5/5` tests passing in `tests/test_mps_env.py`).
- [x] **Hardware micro-benchmark (`scripts/benchmark_mps.py`):** Measured **7.53 TFLOPS** BF16, **7.52 TFLOPS** FP16, **6.84 TFLOPS** FP32 (`4096×4096`), SDPA `fwd=2.14 ms` / `fwd+bwd=30.22 ms` (BF16), and **37.44 GiB** recommended MPS working set.
- [x] **Compute-budget sizing:** Calibrated using $C \approx 6ND$ at ~3.5 effective TFLOPS (~45% MFU):
  - **Nano:** ~15M–25M params (~23k–39k tok/s, 30–60 min runs)
  - **Flagship:** ~65M–85M params (~7k–9k tok/s, ~1.0B–1.5B tokens in 36–48 hrs; ~50M–65M for a 16–24 hr overnight run)

**Exit Gate:** Passing smoke test on MPS + recorded hardware baseline numbers (`TFLOPS`, usable GB) and agreed Nano/Flagship model configs. ✅

---

## Phase 1 — Tokenization & Pretraining Data Pipeline ✅

Build deep intuition for how raw text becomes token IDs, then construct a fast, reproducible binary data pipeline that never bottlenecks MPS.

### 1A. Educational BPE Tokenizer (From Scratch) ✅
- [x] Implement a minimal byte-level BPE trainer, encoder, and decoder on a small text sample (`src/bmo_llm/bpe.py`).
- [x] Inspect merge tables, compression ratio (bytes/token), UTF-8 handling, and special tokens (`<|endoftext|>`).
- [x] **Verify:** Round-trip lossless test (`decode(encode(text)) == text`) on edge cases (Unicode, emojis, whitespace, repeated spaces) (`tests/test_bpe.py`, `13/13` passing).

### 1B. Production Tokenizer & Vocab-Size Tradeoff ✅
- [x] Analyzed vocab size vs. embedding budget at Nano (~20M) & Flagship (~70M) scale; locked in `vocab_size = 32,768` (`uint16`, power-of-2, ~76% of Flagship params in Transformer layers).
- [x] Built [src/bmo_llm/tokenizer.py](src/bmo_llm/tokenizer.py) + [scripts/train_tokenizer.py](scripts/train_tokenizer.py) with Llama-3/GPT-4 digit-aware regex and 16 reserved special tokens (`IDs 0..15`, ready for V2 chat).
- [x] Trained foundational `data/tokenizer/bmo_32k.json` on **1.5 GiB** multi-domain mix (**75%** `FineWeb-Edu`, **15%** `codeparrot-clean`, **10%** `TinyStories`; 456,300 docs in 68.9s) and verified with `tests/test_tokenizer.py`.

### 1C. Pretraining Data Pipeline (`TinyStories` → `FineWeb-Edu`) ✅
- [x] Built [scripts/prepare_data.py](scripts/prepare_data.py) streaming into flat `uint16` binary shards (`data/tinystories/`: `train` = **449.5M tokens** across 5 shards at `4.23 bytes/tok`, `val` = **4.53M tokens** at `4.25 bytes/tok`, strict disjoint official splits).
- [x] Built [src/bmo_llm/data.py](src/bmo_llm/data.py) (`TokenShardDataset` via `np.memmap`, `create_dataloader`, `load_dataset_meta`) packing sequences with `<|endoftext|>` boundaries and yielding `(x, y)` pairs of shape `(B, T)`.
- [x] **Verify & Profile:** `22/22` tests passing (`tests/test_data.py`), visually inspected shifted `(x, y)` batches with `<|endoftext|>` boundaries, and benchmarked dataloader + MPS transfer at **0.53 ms/batch (15.4M tok/s)** — ~0.2% of a training step (well under our <2% target).

**Exit Gate:** Verified BPE understanding + foundational `bmo_32k` tokenizer trained + `TinyStories` train/val shards ready on disk + fast dataloader passing unit tests. ✅

---

## Phase 2 — Modern LLM Architecture (Build & Verify Piece-by-Piece) ✅

Implement a clean, readable **Llama/Qwen-style** Transformer from PyTorch primitives. Every sub-module is aligned on math/shapes first, then implemented and tested before moving to the next.

- [x] **Model Config & Parameter Accounting ([src/bmo_llm/config.py](src/bmo_llm/config.py)):** Frozen `kw_only` `ModelConfig` + exact parameter count (`bmo_micro` 12.52M, `bmo_nano` 25.17M, `bmo_flagship` 73.16M), memory estimator, and `flops_per_token()` helper (for live MFU tracking).
- [x] **Token Embeddings & LM Head ([src/bmo_llm/model.py](src/bmo_llm/model.py)):** `nn.Embedding` → hidden states `(B, T, D)` and bias-free `lm_head` projection `(B, T, V)` with optional weight tying.
- [x] **RMSNorm ([src/bmo_llm/norm.py](src/bmo_llm/norm.py)):** Fused `F.rms_norm` with matched weight dtype (benchmarked 14× faster forward on MPS with zero fallback warnings; verified against manual FP32 reference).
- [x] **Rotary Positional Embeddings ([src/bmo_llm/rope.py](src/bmo_llm/rope.py)):** Precomputed FP32 `cos`/`sin` caches with pure real half-split rotation directly in `x.dtype` (benchmarked 2.8×–3.5× faster on MPS).
- [x] **Grouped-Query Attention ([src/bmo_llm/attention.py](src/bmo_llm/attention.py)):** Bias-free GQA projections (`Q`, `K`, `V`, `O`), optional per-head QK-Norm, RoPE, KV-cache (stored post-RoPE / pre-expansion), explicit manual causal attention (`use_sdpa=False`) verified against fused `F.scaled_dot_product_attention(..., enable_gqa=True)` (benchmarked 3.9× faster fwd / 1.8× faster fwd+bwd on MPS).
- [x] **SwiGLU Feed-Forward Network ([src/bmo_llm/ffn.py](src/bmo_llm/ffn.py)):** Bias-free `W_down(SiLU(W_gate(x)) * W_up(x))` with `d_ff ≈ (8/3) d_model` rounded to multiples of 128.
- [x] **Transformer Block & Full LM ([src/bmo_llm/model.py](src/bmo_llm/model.py)):** Pre-norm residual `TransformerBlock`, `BMOLM` with depth-scaled residual output init (`0.02 / sqrt(2 * n_layers)`), non-persistent RoPE buffers, and FP32 cross-entropy loss.
- [x] **Inference & KV-Cache ([src/bmo_llm/model.py](src/bmo_llm/model.py)):** Autoregressive `generate()` with greedy, temperature, top-k, top-p, EOS stopping, and KV-cache support.

**Unit Tests & Sanity Checks (Phase 2 — `61/61` passing in `3.00s`):**
- [x] Exact tensor shape & integer parameter count checks (`tests/test_config.py`, `tests/test_model.py` — verified exact match for `bmo_nano` and `bmo_flagship`).
- [x] **Causality test:** Modifying future tokens has zero effect on earlier logits and zero gradient leakage (`tests/test_attention.py`, `tests/test_model.py`).
- [x] **RoPE relative-position test:** `dot(RoPE(q, m), RoPE(k, n))` depends only on `m - n` (`tests/test_rope.py`).
- [x] **Manual attention vs. SDPA equivalence test** (forward & gradients, `tests/test_attention.py`, `tests/test_model.py`).
- [x] **KV-cache equivalence test:** Cached greedy generation matches uncached pass token-for-token (`tests/test_model.py`).
- [x] **Initial loss check:** Step-0 cross-entropy loss is $\approx \ln(\text{vocab\_size})$ (`tests/test_model.py`).
- [x] **Gradient flow check:** Every trainable parameter receives finite, non-zero gradients on both CPU and MPS BF16 (`tests/test_model.py`).

**Exit Gate:** All Phase 2 unit tests pass on both CPU and MPS; model generates random tokens smoothly with and without KV-cache. ✅

---

## Phase 3 — Training Loop, MPS Optimization & Profiling ✅

Turn our verified model into a fast, rock-solid training engine tailored to 48 GB Unified Memory on Mac M4.

- [x] **Sanity Check #1 — Overfit One Batch (`tests/test_optim.py`):** Verified single-batch overfit on MPS BF16 from $\approx \ln(V)$ down to `< 0.1` (plus live 50-step `bmo_nano` check on real `TinyStories`: `10.49 → 2.48`).
- [x] **Core Training Loop ([src/bmo_llm/optim.py](src/bmo_llm/optim.py), [src/bmo_llm/train.py](src/bmo_llm/train.py), [scripts/train.py](scripts/train.py)):**
  - `AdamW` (`betas=(0.9, 0.95)`, `eps=1e-8`) with decoupled weight decay (2D+ weights decayed, 1D norms undecayed, optional `decay_embeddings=False`), plus optional auxiliary **z-loss** (`z_loss_weight`).
  - Stateless LR scheduler supporting both **Cosine** and **WSD** (Warmup–Stable–Decay).
  - Gradient accumulation (`(loss / accum).backward()`), verified mathematically equivalent to single large batches (`tests/test_train.py`).
  - Global gradient norm clipping (`clip_grad_norm_`) logging pre-clip L2 `train/grad_norm` + NaN/Inf guard before `optimizer.step()`.
  - Atomic single-write checkpointing (`*.tmp` + `os.replace`) with hard-linked `latest.pt`, rolling `keep_last_k` pruning, `best.pt` (`best_val_loss` persisted across resume), pinned WSD pre-cooldown checkpoint (`ckpt_pre_cooldown_step_*.pt`), graceful `KeyboardInterrupt` rollback & save, and **O(1) deterministic resume** (`DeterministicBatchStream` persisting `(epoch, micro_batch_idx)` + full RNG state; isolated eval/sampling RNG; windowed MPS timing with zero per-step sync bubbles).
  - **Live Training Visualization (TensorBoard + JSONL):** Logs `train/loss`, split-specific `train/bpb` & `val/bpb`, `val/loss`, `val/perplexity`, `train/lr`, `train/grad_norm`, `perf/tokens_per_sec`, `perf/mfu_pct`, `perf/step_ms`, `memory/mps_allocated_gib`, `memory/mps_driver_gib`, and periodic KV-cached text samples.
- [x] **MPS Precision & Performance Profiling ([scripts/profile_mps.py](scripts/profile_mps.py)):**
  - Confirmed **zero CPU fallbacks** under `PYTORCH_ENABLE_MPS_FALLBACK=0`.
  - **BF16 vs. FP32 (`bmo_nano B=8, T=512`):** BF16 is faster (`21,933` vs. `20,976 tok/s`) and uses 23% less driver memory (`3.13` vs. `4.08 GiB`).
  - **Optimal eager micro-batch configs (BF16):**
    - **`bmo_nano` (`25.2M, T=512`):** `B=16` → **`22,100 tok/s` (`49.9% MFU`)**, `0.39 GiB` alloc / `6.19 GiB` driver.
    - **`bmo_flagship` (`73.2M, T=512`):** `B=16` → **`8,253 tok/s` (`55.0% MFU`)**, `1.09 GiB` alloc / `10.86 GiB` driver.
    - **`bmo_flagship` (`73.2M, T=1024`):** `B=8` → **`6,835 tok/s` (`51.3% MFU`)**, `1.09 GiB` alloc / `10.86 GiB` driver.
  - **MPS Feature Probes (PyTorch 2.16):** `AdamW(fused=True)` is **supported**; **`torch.compile()` is supported and boosts `bmo_nano B=16, T=512` to `27,982 tok/s` (`63.1% MFU`, `+26.6%` speedup!)**.

**Exit Gate:** Stable, resumable training loop (`74/74` tests passing) + documented MPS profiling report (tok/s, peak memory GB, optimal dtype & batch config). ✅

---

## Phase 4 — Pretraining Runs & Evaluation Suite

Execute our two-stage pretraining plan (`TinyStories` → `FineWeb-Edu`) with disciplined, stage-appropriate evaluations.

### 4A. Evaluation Harness ✅
Build a lightweight, reusable eval runner before kicking off long runs:
- [x] **Validation Loss & Bits-Per-Byte (BPB):** Tokenizer-independent compression quality on held-out `TinyStories` and `FineWeb-Edu` validation shards (`evaluate_val_bpb` in [src/bmo_llm/eval.py](src/bmo_llm/eval.py)).
- [x] **Fixed Qualitative Prompt Suite:** Curated `tinystories` and `general` prompt suites (`PROMPT_SUITES`) with isolated RNG + KV-cache generation.
- [x] **Downstream Zero-Shot / Log-Likelihood Benchmarks:** Implemented continuation-only byte-normalized log-likelihood evaluators in [src/bmo_llm/eval.py](src/bmo_llm/eval.py) + [scripts/eval.py](scripts/eval.py) (verified offline with `tests/test_eval.py`, `85/85` suite passing):
  - **HellaSwag** (`Rowan/hellaswag`, commonsense completion, 25% random)
  - **PIQA** (`baber/piqa`, physical commonsense, 50% random)
  - **LAMBADA** (`EleutherAI/lambada_openai`, long-range word exact-match + perplexity)
  - **ARC-Easy** (`allenai/ai2_arc`, grade-school science, 25% random)

### 4B. Stage 1 — `TinyStories` End-to-End Run (Nano: ~15M–30M) ✅
- [x] Run a fast 15–60 min training run on `TinyStories` to validate the full loop end-to-end (`runs/ts_nano_baseline`: 2,000 steps / 32.8M tokens in **19m16s**, **29,326 tok/s**, **66.2% MFU**, `val_bpb=0.6439` on 410K val tokens / `ppl=6.65`).
- [x] Inspect loss curves, grad norms, throughput, and generated stories (smooth `gnorm 8.48 → 0.39`, sharp WSD cooldown drop, coherent multi-paragraph stories logged in [EXPERIMENTS.md](EXPERIMENTS.md)).
- [x] Ran all 3 targeted ablations at identical compute (`5.57e+15` FLOPs) and compared in TensorBoard + [EXPERIMENTS.md](EXPERIMENTS.md):
  - **QK-Norm + 2× LR (`2e-3`):** `-0.0134 BPB` (`0.6439 → 0.6305`, `ppl 6.40`), smoother `gnorm`.
  - **WSD vs. Cosine:** WSD beat Cosine by `-0.0056 BPB` (`0.6305` vs `0.6361`) while pinning pre-cooldown checkpoints.
  - **Muon (`MuonAdamW`) vs. AdamW:** Landslide `-0.0263 BPB` win (`0.6305 → 0.6042`, **`ppl 5.92`** — **`-0.0397 BPB` total over baseline!**) for only +2.9% wall-clock overhead and 12.5% less static memory (`0.35 GiB`). **Locked in `--qk-norm --optimizer muon --schedule wsd --compile` for Stage 2!**

### 4C. Stage 2 — `FineWeb-Edu` 3-Rung Scaling Ladder & Flagship Run *(🔄 In Progress — Rungs 1 & 2 Complete)*
- [x] Prepare tokenized `FineWeb-Edu` shards (`data/fineweb-edu/`: `1,500,630,130` train tokens across 16 shards at `4.5848 bytes/tok`, `10,653,252` document-disjoint val tokens at `4.5464 bytes/tok`; streamed & tokenized in `3m 48s` @ `6.78M tok/s`).
- [x] **Rung 1 — `bmo_micro` (`12.5M`, `d=256, L=6`):** Trained `250.0M` tokens (`3,815` steps, `2.11e+16` FLOPs, `1h 15m`, `56,056 tok/s`, `62.9% MFU`, `0.17 GiB` alloc); 819K-tok eval `val_bpb=1.2563` (`ppl=52.40`), all 4 zero-shot benchmarks above chance (`HellaSwag 34.8%`, `PIQA 57.6%`, `ARC-Easy 39.6%`, `LAMBADA 11.6% / ppl 1328.2`).
- [x] **Rung 2 — `bmo_nano` (`25.2M`, `d=384, L=8`):** Trained `500.0M` tokens (`7,630` steps, `8.49e+16` FLOPs, `28,467 tok/s`, `64.2% MFU`, `0.35 GiB` alloc); clean power-law drop to `val_bpb=1.1604` (`-0.0959 BPB`, `ppl=38.74`, `α ≈ -0.057`) with monotonic gains across every benchmark (`HellaSwag 36.4%`, `PIQA 58.4%`, `ARC-Easy 41.8%`, `LAMBADA 12.6% / ppl 499.8`).
- [ ] **Rung 3 — `bmo_flagship` (`73.2M`, `d=512, L=20`):** Pre-flight verified on MPS (`8,188 tok/s` / `54.6% MFU` at `accum=1`, `0.88 GiB` alloc / `7.28 GiB` driver, compiled `MuonAdamW` save/resume passed). Next: run a short 30-min pilot to confirm LR/stability, then execute the **35–46 hr flagship (hero) pretraining run** (`~1.1B–1.5B` tokens) with live **TensorBoard** monitoring and periodic checkpointing.
- [ ] Run final evaluation suite across all 3 rungs, regenerate `docs/scaling_ladder.png` with all 3 points, and complete the **Post-Mortem / Results Summary** in [EXPERIMENTS.md](EXPERIMENTS.md).

**Exit Gate:** Trained `bmo_llm` flagship checkpoint on `FineWeb-Edu`, reproducible eval table (BPB + downstream scores + generations), and clear takeaways for V2.

---

## Future Phases (V2+ Follow-Up — Out of Scope for V1)

Once V1 pretraining is complete and thoroughly understood:
- **Phase 5 — Mid-Training:** Context-length extension (RoPE `theta` scaling), high-quality curated data annealing (e.g., textbooks, `python-edu` code, math/reasoning), and learning-rate cooldown.
- **Phase 6 — Post-Training:** Chat template & special tokens, Supervised Fine-Tuning (SFT) on instruction/chat datasets, preference optimization (DPO / simple RLVR), and chat/instruction evals.
- **Phase 7 — Scaling Beyond M4 (Optional):** Porting to CUDA, experimenting with Triton kernels / `torch.compile`, and distributed training (DDP / FSDP).
