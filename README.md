# `bmo_llm`

An educational large language model co-built from off-the-shelf PyTorch primitives—without pre-built model architectures or high-level training frameworks (`transformers`, `Trainer`, or PyTorch Lightning).

The V1 goal is to pretrain the strongest modern LLM we can using the compute and memory of an **Apple M4 Pro (48 GB Unified Memory, PyTorch MPS backend)**, verifying every component with unit tests, numerical checks, and hardware profiling along the way.

---

## Project Status

| Phase | Milestone | Status |
| :---: | :--- | :---: |
| **0** | Environment (`Python 3.12`, `PyTorch 2.16`, `uv`) & M4 Pro MPS hardware baseline | ✅ Complete |
| **1** | Educational BPE from scratch → foundational `bmo_32k` Rust BPE → `uint16` shard data pipeline | ✅ Complete |
| **2** | Modern Llama/Qwen-style `BMOLM` (RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, KV-cache) | ✅ Complete |
| **3** | Training loop, WSD/Cosine schedules, O(1) deterministic resume, TensorBoard + MPS profiling | ✅ Complete |
| **4** | Evaluation suite (BPB, HellaSwag/PIQA/LAMBADA/ARC-Easy), `TinyStories` ablations, `FineWeb-Edu` hero run | 🔜 Next |
| **V2+** | Mid-training (long context & curated data), Post-training (chat SFT / DPO), optional CUDA scaling | Planned |

All **74 unit & integration tests** currently pass across CPU and MPS (`pytest`).

---

## Architecture & Model Presets

`BMOLM` ([src/bmo_llm/model.py](src/bmo_llm/model.py)) implements a modern decoder-only Transformer:

- **Pre-Norm Residual Blocks** using fused `RMSNorm` ([src/bmo_llm/norm.py](src/bmo_llm/norm.py))
- **Rotary Positional Embeddings (RoPE)** using pure real-valued `cos`/`sin` rotations in `x.dtype` ([src/bmo_llm/rope.py](src/bmo_llm/rope.py))
- **Grouped-Query Attention (GQA)** with native `F.scaled_dot_product_attention(..., enable_gqa=True)`, optional per-head **QK-Norm**, explicit manual attention reference path, and post-RoPE/pre-expansion **KV-cache** ([src/bmo_llm/attention.py](src/bmo_llm/attention.py))
- **SwiGLU Feed-Forward Network** (`d_ff ≈ (8/3) d_model`, bias-free) ([src/bmo_llm/ffn.py](src/bmo_llm/ffn.py))
- **Weight Tying** between `tok_emb` and `lm_head` (toggleable for ablations) and depth-scaled residual output init (`0.02 / sqrt(2 * n_layers)`)
- **Tokenizer (`bmo_32k`):** Power-of-2 `32,768` Byte-Level BPE (`uint16`-friendly) with Llama-3/GPT-4 digit-aware regex (`\p{N}{1,3}`) and 16 reserved special-token slots (`IDs 0..15`, ready for V2 chat without embedding surgery)

Presets calibrated via Chinchilla scaling ($C \approx 6ND$) to our measured M4 Pro throughput:

| Preset | `d_model` | `n_layers` | `H / H_kv` | `d_ff` | `max_seq_len` | Total Params | Layer Share | Static State (16 B/p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bmo_nano`** *(iteration & ablations)* | `384` | `8` | `6 / 2` | `1024` | `512` | **25,172,352** | 50% | `0.38 GiB` |
| **`bmo_flagship`** *(weekend hero run)* | `512` | `20` | `8 / 2` | `1408` | `1024` | **73,159,168** | 77% | `1.09 GiB` |

---

## Measured Apple M4 Pro (MPS) Benchmarks

All timings measured with strict `torch.mps.synchronize()` on **Apple M4 Pro (48 GB Unified Memory, `37.44 GiB` MPS working set, Python 3.12.13, PyTorch 2.16.0)** with `PYTORCH_ENABLE_MPS_FALLBACK=0` (**zero CPU fallbacks**).

### Hardware Baseline (`scripts/benchmark_mps.py`)
- **`4096×4096` GEMM sustained peak:** **`7.53 TFLOPS` (`bfloat16`)**, `7.52 TFLOPS` (`float16`), `6.84 TFLOPS` (`float32`) → standardized on **`bfloat16`** (full speed, no `GradScaler`).

### Component Micro-Benchmarks (BF16 on MPS)
- **Fused `F.rms_norm` (matched weight dtype):** `0.040 ms` vs. `0.569 ms` manual forward (**14× faster**).
- **Direct `x.dtype` RoPE rotation (FP32 cache):** `0.623 ms` vs. `1.733 ms` FP32-upcast fwd+bwd (**2.8× faster**).
- **GQA SDPA (`enable_gqa=True`) vs. manual attention:** `3.53 ms` vs. `13.91 ms` fwd (**3.9× faster**); `22.46 ms` vs. `40.59 ms` fwd+bwd (**1.8× faster**).
- **KV-cached greedy generation (`bmo_nano`, 64 tokens):** `64.1 ms` (`999 tok/s`) vs. `1,785 ms` uncached (**27.9× speedup**, bitwise identical).

### End-to-End Training Profiling (`scripts/profile_mps.py`)

| Config (`PYTORCH_ENABLE_MPS_FALLBACK=0`) | `fwd` | `bwd` | `opt` | Total | Throughput | MFU (`7.53 TF` peak) | Alloc / Driver Mem |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bmo_nano` FP32 `B=8, T=512` | 55.8 ms | 131.5 ms | 7.9 ms | 195.3 ms | `20,976 tok/s` | 52.1%* | `0.39 / 4.08 GiB` |
| `bmo_nano` BF16 `B=8, T=512` | 54.6 ms | 124.6 ms | 7.6 ms | 186.7 ms | `21,933 tok/s` | 49.5% | `0.38 / 3.13 GiB` |
| **`bmo_nano` BF16 `B=16, T=512`** | 108.6 ms | 254.1 ms | 8.0 ms | 370.7 ms | **`22,100 tok/s`** | **49.9%** | `0.39 / 6.19 GiB` |
| **`bmo_nano` BF16 `B=16, T=512` (`torch.compile`)** | — | — | — | **292.8 ms** | **`27,982 tok/s`** | **63.1%** | *(+26.6% speedup!)* |
| **`bmo_flagship` BF16 `B=16, T=512`** | 270.5 ms | 701.6 ms | 20.5 ms | 992.6 ms | **`8,253 tok/s`** | **55.0%** | `1.09 / 10.86 GiB` |
| **`bmo_flagship` BF16 `B=8, T=1024`** | 283.5 ms | 894.8 ms | 20.3 ms | 1198.6 ms | **`6,835 tok/s`** | **51.3%** | `1.09 / 10.86 GiB` |

*\*FP32 MFU is normalized against the measured `6.84 TFLOPS` FP32 peak.*

---

## Repository Layout

```text
bmo_llm/
├── AGENTS.md                 # Co-building & teaching guidelines
├── ROADMAP.md                # Living phase-by-phase curriculum & baseline log
├── pyproject.toml            # Python 3.12 + uv dependency manifest
├── src/bmo_llm/
│   ├── bpe.py                # Phase 1A: educational byte-level BPE from scratch
│   ├── tokenizer.py          # Phase 1B: Rust BPE wrapper + Llama-3 regex + 16 specials
│   ├── data.py               # Phase 1C: np.memmap uint16 shard dataset & dataloader
│   ├── config.py             # Phase 2: ModelConfig, exact param & FLOPs/token accounting
│   ├── norm.py               # Phase 2: Fused RMSNorm
│   ├── rope.py               # Phase 2: Real-valued RoPE cache & rotation
│   ├── attention.py          # Phase 2: GQA + optional QK-Norm + KV-cache + manual/SDPA
│   ├── ffn.py                # Phase 2: SwiGLU FFN
│   ├── model.py              # Phase 2: TransformerBlock, BMOLM & KV-cached generate()
│   ├── optim.py              # Phase 3: Decoupled AdamW + stateless Cosine/WSD schedules
│   └── train.py              # Phase 3: Training loop, O(1) resume, checkpoints, TensorBoard
├── scripts/
│   ├── benchmark_mps.py      # Phase 0: M4 MPS matmul & SDPA baseline
│   ├── train_tokenizer.py    # Phase 1B: Stream 1.5 GiB multi-domain mix -> bmo_32k.json
│   ├── prepare_data.py       # Phase 1C: Tokenize TinyStories / FineWeb-Edu -> uint16 .bin
│   ├── profile_mps.py        # Phase 3: Precision, micro-batch, memory & torch.compile sweep
│   └── train.py              # Phase 3: Pretraining CLI entrypoint
└── tests/                    # 74 pytest unit & integration tests (CPU + MPS)
```

---

## Reproducing Everything Through Phase 3

### Prerequisites
- macOS on Apple Silicon (tested on **M4 Pro, 48 GB Unified Memory**; CPU fallback also supported for tests)
- [`uv`](https://docs.astral.sh/uv/) installed

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/bohoro/bmo_llm.git
cd bmo_llm
uv sync
```

### 2. Run the Full Test Suite (CPU + MPS)
```bash
.venv/bin/pytest -v
```
Verifies all 74 tests across BPE, `bmo_32k` tokenizer, memory-mapped shards, exact parameter counts, strict causality, RoPE relative-position invariance, manual vs. SDPA parity, KV-cache equivalence, 1-batch MPS BF16 overfit, gradient accumulation, atomic checkpoints, rolling retention (`keep_last_k`), WSD pre-cooldown pinning, `best.pt` persistence, and O(1) deterministic resume (including mid-step `Ctrl-C` rollback).

### 3. Reproduce the Phase 0 Hardware Baseline
```bash
.venv/bin/python scripts/benchmark_mps.py
```

### 4. Train the Foundational `bmo_32k` Tokenizer (Phase 1B, ~70s)
Streams **1.5 GiB** (`75%` `HuggingFaceFW/fineweb-edu`, `15%` `codeparrot/codeparrot-clean`, `10%` `roneneldan/TinyStories`) into `data/tokenizer/bmo_32k.json`:
```bash
.venv/bin/python scripts/train_tokenizer.py --target-mb 1500
```
*(Optional: export `HF_TOKEN=...` for higher Hugging Face Hub rate limits.)*

### 5. Prepare Tokenized `TinyStories` Shards (Phase 1C, ~70s)
Writes `uint16` shards (`449.5M` train tokens, `4.53M` val tokens, `~908 MB` total) + `meta.json` into `data/tinystories/`:
```bash
.venv/bin/python scripts/prepare_data.py --dataset tinystories
```

### 6. Run the Phase 3 MPS Profiler (~60s)
```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python scripts/profile_mps.py
```

### 7. Launch a Training Run & Watch Live in TensorBoard
Start a quick `bmo_nano` smoke run on `TinyStories`:
```bash
.venv/bin/python scripts/train.py \
  --preset nano \
  --data-dir data/tinystories \
  --run-dir runs/nano_smoke \
  --micro-batch-size 16 \
  --grad-accum-steps 2 \
  --max-steps 500 \
  --eval-interval 100 \
  --sample-interval 100 \
  --checkpoint-interval 250
```

In a second terminal, launch **TensorBoard** to watch live loss, split-specific BPB, gradient norms, `tokens/sec`, **MFU (%)**, MPS memory, and generated text samples:
```bash
.venv/bin/tensorboard --logdir runs
```

To resume seamlessly from any checkpoint (including after pressing `Ctrl-C`, which atomically saves the last clean step):
```bash
.venv/bin/python scripts/train.py \
  --preset nano \
  --data-dir data/tinystories \
  --run-dir runs/nano_smoke \
  --resume runs/nano_smoke/checkpoints/latest.pt \
  --max-steps 1000
```

---

## Documentation
- [ROADMAP.md](ROADMAP.md) — Detailed phase-by-phase plan, exit gates, and recorded benchmarks.
- [AGENTS.md](AGENTS.md) — Working agreement and teaching/verification guidelines for co-building `bmo_llm`.
