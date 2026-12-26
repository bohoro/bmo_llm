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
- [x] Built [src/bmo_llm/tokenizer.py](file:///Users/bohoro/Documents/github/bmo_llm/src/bmo_llm/tokenizer.py) + [scripts/train_tokenizer.py](file:///Users/bohoro/Documents/github/bmo_llm/scripts/train_tokenizer.py) with Llama-3/GPT-4 digit-aware regex and 16 reserved special tokens (`IDs 0..15`, ready for V2 chat).
- [x] Trained foundational `data/tokenizer/bmo_32k.json` on **1.5 GiB** multi-domain mix (**75%** `FineWeb-Edu`, **15%** `codeparrot-clean`, **10%** `TinyStories`; 456,300 docs in 68.9s) and verified with `tests/test_tokenizer.py`.

### 1C. Pretraining Data Pipeline (`TinyStories` → `FineWeb-Edu`) ✅
- [x] Built [scripts/prepare_data.py](file:///Users/bohoro/Documents/github/bmo_llm/scripts/prepare_data.py) streaming into flat `uint16` binary shards (`data/tinystories/`: `train` = **449.5M tokens** across 5 shards at `4.23 bytes/tok`, `val` = **4.53M tokens** at `4.25 bytes/tok`, strict disjoint official splits).
- [x] Built [src/bmo_llm/data.py](file:///Users/bohoro/Documents/github/bmo_llm/src/bmo_llm/data.py) (`TokenShardDataset` via `np.memmap`, `create_dataloader`, `load_dataset_meta`) packing sequences with `<|endoftext|>` boundaries and yielding `(x, y)` pairs of shape `(B, T)`.
- [x] **Verify & Profile:** `22/22` tests passing (`tests/test_data.py`), visually inspected shifted `(x, y)` batches with `<|endoftext|>` boundaries, and benchmarked dataloader + MPS transfer at **0.53 ms/batch (15.4M tok/s)** — ~0.2% of a training step (well under our <2% target).

**Exit Gate:** Verified BPE understanding + foundational `bmo_32k` tokenizer trained + `TinyStories` train/val shards ready on disk + fast dataloader passing unit tests. ✅

---

## Phase 2 — Modern LLM Architecture (Build & Verify Piece-by-Piece)

Implement a clean, readable **Llama/Qwen-style** Transformer from PyTorch primitives. Every sub-module is aligned on math/shapes first, then implemented and tested before moving to the next.

- [ ] **Model Config & Parameter Accounting:** Dataclass config (`d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `d_ff`, `vocab_size`, `max_seq_len`, `rope_theta`, `tie_weights`) + exact parameter count, memory estimator, and `flops_per_token()` helper (for live MFU tracking).
- [ ] **Token Embeddings & LM Head:** `nn.Embedding` → hidden states `(B, T, D)` and output projection `(B, T, V)` (plus optional weight tying).
- [ ] **RMSNorm:** Pre-norm layer without mean-centering; understand `eps` and `float32` upcasting for numerical stability.
- [ ] **Rotary Positional Embeddings (RoPE):** Precomputed `cos`/`sin` caches and rotation applied to `Q` and `K` — understand relative-position inner products.
- [ ] **Grouped-Query Attention (GQA):**
  - Projections for `Q` (`n_heads`) and `K, V` (`n_kv_heads`), head reshaping `(B, H, T, D_h)`.
  - Implement explicit manual causal attention first (dot product, scaling by $1/\sqrt{d_h}$, causal mask, softmax) to verify math, then compare & benchmark against `F.scaled_dot_product_attention(..., is_causal=True)` on MPS.
  - Optional: explore **QK-Norm** for training stability.
- [ ] **SwiGLU Feed-Forward Network:** Gate, up, and down projections (`SiLU(xW_g) * (xW_u)`) and why hidden dim is typically scaled by $\sim \frac{8}{3} d_{\text{model}}$ (rounded to hardware-friendly multiples).
- [ ] **Transformer Block & Full LM:** Pre-norm residual connections, weight initialization (including scaled residual output init), and forward pass returning logits + optional cross-entropy loss.
- [ ] **Inference & KV-Cache:** Autoregressive generation (greedy, temperature, top-k, top-p) + KV-cache implementation.

**Unit Tests & Sanity Checks (Phase 2):**
- [ ] Exact tensor shape checks for every module.
- [ ] **Causality test:** Modifying token $t+1$ must have zero effect on logits at positions $\le t$ (and zero gradient leakage).
- [ ] **RoPE relative-position test:** Dot product between rotated `q` at pos $m$ and `k` at pos $n$ depends only on $m - n$.
- [ ] **Manual attention vs. SDPA equivalence test** (within numerical tolerance).
- [ ] **KV-cache equivalence test:** Cached step-by-step decoding matches full uncached forward pass.
- [ ] **Initial loss check:** Untrained model cross-entropy loss at step 0 is $\approx \ln(\text{vocab\_size})$.
- [ ] **Gradient flow check:** Every trainable parameter receives finite, non-zero gradients after one backward pass.

**Exit Gate:** All Phase 2 unit tests pass on both CPU and MPS; model generates random tokens smoothly with and without KV-cache.

---

## Phase 3 — Training Loop, MPS Optimization & Profiling

Turn our verified model into a fast, rock-solid training engine tailored to 48 GB Unified Memory on Mac M4.

- [ ] **Sanity Check #1 — Overfit One Batch:** Train on a single fixed batch and drive loss near 0.0 (proves optimizer, masking, shifting, and gradients are bug-free).
- [ ] **Core Training Loop:**
  - `AdamW` with proper **decoupled weight decay parameter groups** (decay 2D weights; no weight decay on 1D norms/biases).
  - **Learning rate schedule:** Linear warmup + Cosine decay (or WSD — Warmup-Stable-Decay, great for flexible run lengths).
  - **Gradient accumulation** to decouple micro-batch size (memory) from effective global batch size (tokens/step).
  - **Gradient norm clipping** (`clip_grad_norm_`) + logging gradient norms & parameter update ratios.
  - **Checkpointing & deterministic resume:** Save/load model, optimizer, scheduler, RNG states, and step metadata.
  - **Live Training Visualization (TensorBoard):** Log train/val loss, BPB, learning rate, gradient norms, **tokens/sec, MFU (%)** (against our measured M4 Pro BF16 peak), MPS memory (`current_allocated_memory` / `driver_allocated_memory`), and periodic generated text samples via `torch.utils.tensorboard.SummaryWriter` (plus a local JSONL mirror for easy scripting/archiving), enabling real-time run monitoring and side-by-side ablation comparisons.
- [ ] **MPS Precision & Performance Profiling:**
  - Compare `float32` vs. `torch.autocast(device_type="mps", dtype=torch.bfloat16)` vs. `float16` (check loss stability, NaN behavior, and throughput).
  - Profile forward/backward/optimizer breakdown using `torch.mps.synchronize()` and PyTorch Profiler; detect any silent CPU fallbacks.
  - Tune micro-batch size, sequence length, gradient checkpointing (if needed), and vocab padding multiples for max **tokens/sec** and **MFU** within safe unified memory bounds.
  - Check whether `torch.compile` helps or hurts on our current PyTorch + MPS version.

**Exit Gate:** Stable, resumable training loop + documented MPS profiling report (tok/s, peak memory GB, optimal dtype & batch config).

---

## Phase 4 — Pretraining Runs & Evaluation Suite

Execute our two-stage pretraining plan (`TinyStories` → `FineWeb-Edu`) with disciplined, stage-appropriate evaluations.

### 4A. Evaluation Harness
Build a lightweight, reusable eval runner before kicking off long runs:
- [ ] **Validation Loss & Bits-Per-Byte (BPB):** Tokenizer-independent measure of compression quality on held-out `TinyStories` and `FineWeb-Edu` validation sets.
- [ ] **Fixed Qualitative Prompt Suite:** A curated set of prompts evaluated at regular checkpoints so we can watch fluency and knowledge emerge over training.
- [ ] **Downstream Zero-Shot / Log-Likelihood Benchmarks (for FineWeb-Edu scale):** Clean, minimal log-likelihood evaluators for small-model-appropriate benchmarks where 50M–150M models show clear signal above random chance:
  - **HellaSwag** (commonsense completion)
  - **PIQA** (physical commonsense)
  - **LAMBADA** (long-range word prediction)
  - **ARC-Easy** (grade-school science)
  - *(Optional)* **Winogrande** / **BLiMP** (grammar)

### 4B. Stage 1 — `TinyStories` End-to-End Run (Nano: ~15M–30M)
- [ ] Run a fast 15–60 min training run on `TinyStories` to validate the full loop end-to-end.
- [ ] Inspect loss curves, grad norms, throughput, and generated stories.
- [ ] Run 2–3 targeted **ablation / tuning experiments** (e.g., learning rate sweep, weight tying vs. untied, GQA head ratio, or QK-Norm), comparing curves side-by-side in **TensorBoard** to lock in our best recipe before spending flagship compute.

### 4C. Stage 2 — `FineWeb-Edu` Flagship Run (~50M–150M)
- [ ] Prepare tokenized `FineWeb-Edu` shards sized to our calibrated Chinchilla/over-trained token budget (e.g., 1B–3B+ tokens depending on Phase 0 throughput).
- [ ] Run a short 30-min pilot at flagship model size to verify stability, LR, and ETA before launching the overnight/weekend run.
- [ ] Execute the **8–48 hr flagship (hero) pretraining run** with periodic checkpointing, live **TensorBoard** monitoring (loss/BPB, grad norms, tokens/sec, **MFU**, MPS memory, and text samples), and intermediate evals.
- [ ] Run final evaluation suite, compare checkpoints across training, and write a brief **Post-Mortem / Results Summary** (what worked, bottlenecks hit, ideas for V2).

**Exit Gate:** Trained `bmo_llm` flagship checkpoint on `FineWeb-Edu`, reproducible eval table (BPB + downstream scores + generations), and clear takeaways for V2.

---

## Future Phases (V2+ Follow-Up — Out of Scope for V1)

Once V1 pretraining is complete and thoroughly understood:
- **Phase 5 — Mid-Training:** Context-length extension (RoPE `theta` scaling), high-quality curated data annealing (e.g., textbooks, `python-edu` code, math/reasoning), and learning-rate cooldown.
- **Phase 6 — Post-Training:** Chat template & special tokens, Supervised Fine-Tuning (SFT) on instruction/chat datasets, preference optimization (DPO / simple RLVR), and chat/instruction evals.
- **Phase 7 — Scaling Beyond M4 (Optional):** Porting to CUDA, experimenting with Triton kernels / `torch.compile`, and distributed training (DDP / FSDP).
