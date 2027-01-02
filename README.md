# `bmo_llm`

An educational large language model co-built from off-the-shelf PyTorch primitives—without pre-built model architectures or high-level training frameworks (`transformers`, `Trainer`, or PyTorch Lightning).

The V1 goal is to pretrain the strongest modern LLM we can within the compute and memory of an **Apple M4 Pro (48 GB Unified Memory, PyTorch MPS backend)**, verifying every component with unit tests, numerical checks, controlled ablations, and hardware profiling along the way.

---

## Project Status

| Phase | Milestone | Status |
| :---: | :--- | :---: |
| **0** | Environment (`Python 3.12`, `PyTorch 2.16`, `uv`) & M4 Pro MPS hardware baseline | ✅ Complete |
| **1** | Educational BPE from scratch → foundational `bmo_32k` Rust BPE → `uint16` shard pipeline | ✅ Complete |
| **2** | Modern Llama/Qwen-style `BMOLM` (RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, KV-cache) | ✅ Complete |
| **3** | Training loop, WSD/Cosine schedules, O(1) deterministic resume, TensorBoard & MPS profiling | ✅ Complete |
| **4A** | Evaluation harness (BPB, prompt suites, HellaSwag/PIQA/ARC-Easy/LAMBADA) & reporting | ✅ Complete |
| **4B** | `TinyStories` Nano baseline & controlled ablations (QK-Norm + LR, Cosine vs. WSD, **Muon vs. AdamW**) | ✅ Complete |
| **4C** | `FineWeb-Edu` 3-rung scaling ladder (`bmo_micro` ✅ → `bmo_nano` ✅ → `bmo_flagship` next) | 🔄 In Progress |
| **V2+** | Mid-training (long context & curated data), Post-training (chat SFT / DPO), optional CUDA scaling | Planned |

All **85 unit & integration tests** pass across CPU and MPS (`pytest`).

---

## Architecture & Model Presets

`BMOLM` ([src/bmo_llm/model.py](src/bmo_llm/model.py)) implements a modern decoder-only Transformer:

- **Pre-Norm Residual Blocks** using fused `RMSNorm` ([src/bmo_llm/norm.py](src/bmo_llm/norm.py))
- **Rotary Positional Embeddings (RoPE)** using pure real-valued `cos`/`sin` rotations in `x.dtype` ([src/bmo_llm/rope.py](src/bmo_llm/rope.py))
- **Grouped-Query Attention (GQA)** with native `F.scaled_dot_product_attention(..., enable_gqa=True)`, optional per-head **QK-Norm**, explicit manual attention reference path, and post-RoPE / pre-expansion **KV-cache** ([src/bmo_llm/attention.py](src/bmo_llm/attention.py))
- **SwiGLU Feed-Forward Network** (`d_ff ≈ (8/3) d_model`, bias-free) ([src/bmo_llm/ffn.py](src/bmo_llm/ffn.py))
- **Optimizers & Schedules:** Decoupled `AdamW` and hybrid **`MuonAdamW`** (5-step quintic Newton-Schulz orthogonalized Nesterov momentum with RMS-matched scaling on 2D hidden Transformer weights + AdamW on embeddings/LM head/1D norms), paired with stateless **WSD** (Warmup–Stable–Decay) or **Cosine** LR schedules ([src/bmo_llm/optim.py](src/bmo_llm/optim.py))
- **Tokenizer (`bmo_32k`):** Power-of-2 `32,768` Byte-Level BPE (`uint16`-friendly) trained on a 1.5 GiB multi-domain mix (`FineWeb-Edu` + `codeparrot-clean` + `TinyStories`) with Llama-3/GPT-4 digit-aware regex (`\p{N}{1,3}`) and 16 reserved special-token slots (`IDs 0..15`, ready for V2 chat without embedding resizing) ([src/bmo_llm/tokenizer.py](src/bmo_llm/tokenizer.py))

Presets calibrated via Chinchilla scaling ($C \approx 6ND$) to our measured M4 Pro throughput (all with `vocab_size=32,768`, `head_dim=64`, `tie_weights=True`):

| Preset | `d_model` | `n_layers` | `H / H_kv` | `d_ff` | `max_seq_len` | Total Params | Layer Share | Static State (AdamW 16 B/p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bmo_micro`** *(Rung 1 scaling ladder)* | `256` | `6` | `4 / 2` | `640` | `512` | **12,520,704** | 33% | `0.19 GiB` |
| **`bmo_nano`** *(Rung 2 & ablations)* | `384` | `8` | `6 / 2` | `1024` | `512` | **25,172,352** | 50% | `0.38 GiB` |
| **`bmo_flagship`** *(Rung 3 weekend hero)* | `512` | `20` | `8 / 2` | `1408` | `1024` | **73,159,168** | 77% | `1.09 GiB` |

*(Enabling `--qk-norm` adds `2 × head_dim` parameters per layer; `MuonAdamW` further lowers static optimizer memory by ~12–25% by storing 1 momentum buffer instead of 2 on hidden 2D weights.)*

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

## Phase 4B Results — `TinyStories` Ablations (`bmo_nano`)

Four matched `2,000`-step runs (`32.8M` tokens, `5.57e+15` FLOPs, `B=16 × accum=2 × T=512`, `--compile`, ~20 min each on M4 Pro) evaluated on the same `409,600`-token held-out `TinyStories` validation slice:

| Run | Configuration | Eval Val BPB (410K tok) | Perplexity | Avg tok/s | MFU | Alloc Mem |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ts_nano_baseline` | AdamW, `lr=1e-3 → 1e-4`, WSD | `0.6439` | `6.65` | `29,326` | 66.2% | `0.40 GiB` |
| `ts_nano_qknorm_cosine` | + `--qk-norm`, `lr=2e-3 → 2e-4`, Cosine | `0.6361` | `6.50` | `28,630` | 64.6% | `0.40 GiB` |
| `ts_nano_qknorm_lr2e3` | + `--qk-norm`, `lr=2e-3 → 2e-4`, WSD | `0.6305` | `6.40` | `28,501` | 64.3% | `0.40 GiB` |
| **`ts_nano_qknorm_muon`** | **+ `--optimizer muon` (`MuonAdamW`), WSD** | **`0.6042`** *(-0.0397)* | **`5.92`** | `27,464` | 62.0% | **`0.35 GiB`** |

- **Key result:** **`MuonAdamW`** cut `0.0263 BPB` (`-0.48` perplexity) off AdamW at identical FLOPs for only `+2.9%` wall-clock overhead and `12.5%` less static memory, locking in **`--qk-norm --optimizer muon --schedule wsd --decay-frac 0.15 --compile`** for our `FineWeb-Edu` 3-rung scaling ladder. See [EXPERIMENTS.md](EXPERIMENTS.md) for full notes.

![TinyStories Ablations](docs/tinystories_ablations.png)

---

## Phase 4C Results — `FineWeb-Edu` Scaling Ladder (Rungs 1–2 Complete)

Trained on `1.50B` `FineWeb-Edu` tokens (`10.65M` document-disjoint val tokens, `4.58 bytes/tok`) at Chinchilla-matched `~20× N` budgets using our locked-in Stage 1 winning recipe (`--qk-norm --optimizer muon --schedule wsd --decay-frac 0.15 --compile`, `seq_len=512`, `65,536` tok/step), evaluated on `819,200` held-out validation tokens and `n=500` examples per zero-shot benchmark:

| Rung | Run | Params | Tokens | FLOPs | Eval Val BPB | Perplexity | Avg tok/s | MFU | HellaSwag | PIQA | ARC-E | LAMBADA (acc / ppl) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `fw_micro` | `12.5M` | `250.0M` | `2.11e+16` | `1.2563` | `52.40` | `56,056` | `62.9%` | `34.8%` | `57.6%` | `39.6%` | `11.6%` / `1328.2` |
| **2** | `fw_nano` | `25.2M` | `500.0M` | `8.49e+16` | **`1.1604`** | **`38.74`** | `28,467` | **`64.2%`** | **`36.4%`** | **`58.4%`** | **`41.8%`** | **`12.6%` / `499.8`** |
| **3** | `fw_flagship` | `73.2M` | `~1.1–1.5B` | *(next)* | — | — | *~8.2–9.0k* | *~55–60%* | — | — | — | — |

- **Key results:** Doubling model & data scale (`4.0×` FLOPs) dropped validation BPB by **`-0.0959 BPB`** (`-26.1%` perplexity, compute power-law exponent `α ≈ -0.057`), lifted every zero-shot benchmark monotonically above chance (`+7.6` to `+16.8 pp`), and cut LAMBADA perplexity **2.66×** (`1328.2 → 499.8`). Rung 3 (`bmo_flagship`, `73.2M`) is pre-flight verified on MPS and queued next.

![FineWeb-Edu Scaling Ladder](docs/scaling_ladder.png)

---

## Repository Layout

```text
bmo_llm/
├── AGENTS.md                   # Co-building & teaching guidelines
├── ROADMAP.md                  # Phase-by-phase curriculum, exit gates & baseline log
├── EXPERIMENTS.md              # Lab notebook: ablations, scaling ladder & takeaways
├── LICENSE                     # MIT License
├── pyproject.toml              # Python 3.12 + uv dependency manifest
├── docs/
│   ├── tinystories_ablations.png
│   └── scaling_ladder.png
├── src/bmo_llm/
│   ├── bpe.py                  # Phase 1A: educational byte-level BPE from scratch
│   ├── tokenizer.py            # Phase 1B: Rust BPE wrapper + Llama-3 regex + 16 specials
│   ├── data.py                 # Phase 1C: np.memmap uint16 shard dataset & dataloader
│   ├── config.py               # Phase 2: ModelConfig (micro/nano/flagship), params & FLOPs/tok
│   ├── norm.py                 # Phase 2: Fused RMSNorm
│   ├── rope.py                 # Phase 2: Real-valued RoPE cache & rotation
│   ├── attention.py            # Phase 2: GQA + optional QK-Norm + KV-cache + manual/SDPA
│   ├── ffn.py                  # Phase 2: SwiGLU FFN
│   ├── model.py                # Phase 2: TransformerBlock, BMOLM & KV-cached generate()
│   ├── optim.py                # Phase 3/4B: AdamW, MuonAdamW (Newton-Schulz) & Cosine/WSD LRs
│   ├── train.py                # Phase 3: Training loop, windowed MPS timing, O(1) resume & TB
│   └── eval.py                 # Phase 4A: Val BPB, prompt suites & zero-shot log-likelihood evals
├── scripts/
│   ├── benchmark_mps.py        # Phase 0: M4 MPS matmul & SDPA baseline
│   ├── train_tokenizer.py      # Phase 1B: Stream 1.5 GiB multi-domain mix -> bmo_32k.json
│   ├── prepare_data.py         # Phase 1C: Tokenize TinyStories / FineWeb-Edu -> uint16 .bin
│   ├── profile_mps.py          # Phase 3: Precision, micro-batch, memory & torch.compile sweep
│   ├── train.py                # Phase 3/4: Pretraining CLI with auto-hydrating --resume
│   ├── eval.py                 # Phase 4A: Checkpoint evaluation CLI (BPB, prompts, benchmarks)
│   └── report.py               # Phase 4: Markdown comparison tables & matplotlib scaling plots
└── tests/                      # 85 pytest unit & integration tests (CPU + MPS)
```

---

## Reproducing Everything Through Phase 4C (Rungs 1–2)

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
Verifies all **85 tests** across BPE (including special-token training isolation), `bmo_32k` tokenizer, memory-mapped shards, exact parameter counts, strict causality, RoPE relative-position invariance, manual vs. SDPA parity, KV-cache equivalence, `AdamW` & `MuonAdamW`, 1-batch MPS BF16 overfit, gradient accumulation, atomic checkpoints, rolling retention (`keep_last_k`), WSD pre-cooldown pinning, `best.pt` persistence, sample-indexed O(1) resume (across `micro_batch_size`, `seed`, `--compile`, and mid-step `Ctrl-C`), offline evaluation scoring, and scaling-ladder reporting.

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

### 7. Train `bmo_nano` With Our Winning Phase 4B Recipe (~20 min)
```bash
.venv/bin/python scripts/train.py \
  --preset nano \
  --data-dir data/tinystories \
  --run-dir runs/ts_nano_qknorm_muon \
  --qk-norm \
  --optimizer muon \
  --micro-batch-size 16 \
  --grad-accum-steps 2 \
  --max-steps 2000 \
  --max-lr 2e-3 \
  --min-lr 2e-4 \
  --warmup-steps 100 \
  --schedule wsd \
  --decay-frac 0.15 \
  --compile \
  --log-interval 20 \
  --eval-interval 100 \
  --sample-interval 100 \
  --checkpoint-interval 400
```

Watch live loss, split-specific BPB, gradient norms, `tokens/sec`, **MFU (%)**, MPS memory, and generated stories in **TensorBoard**:
```bash
.venv/bin/tensorboard --logdir runs
```

Resume cleanly from any checkpoint (`--resume` automatically hydrates saved `ModelConfig` & `TrainConfig`—only pass flags you want to override, such as `--max-steps` or `--no-compile`):
```bash
.venv/bin/python scripts/train.py \
  --resume runs/ts_nano_qknorm_muon/checkpoints/latest.pt \
  --max-steps 3000
```

### 8. Evaluate Checkpoints & Generate Comparison Reports
```bash
# Val BPB + story completions (add `--benchmarks hellaswag piqa arc_easy lambada` for FineWeb-Edu runs)
.venv/bin/python scripts/eval.py \
  --checkpoint runs/ts_nano_qknorm_muon/checkpoints/best.pt \
  --data-dir data/tinystories \
  --val-batches 100 \
  --prompt-suite tinystories \
  --prompt-max-new-tokens 120 \
  --prompt-temperature 0.7 \
  --output-json runs/ts_nano_qknorm_muon/eval_best.json

# Markdown comparison table + 2-panel scaling/ablation PNG chart
.venv/bin/python scripts/report.py \
  --runs runs/ts_nano_baseline runs/ts_nano_qknorm_cosine runs/ts_nano_qknorm_lr2e3 runs/ts_nano_qknorm_muon \
  --plot docs/tinystories_ablations.png
```

### 9. Reproduce the `FineWeb-Edu` Scaling Ladder (Phase 4C, Rungs 1–2)
Tokenize `1.5B` `FineWeb-Edu` train tokens + `10M` document-disjoint val tokens (~`3.0 GiB`, ~4 min):
```bash
.venv/bin/python scripts/prepare_data.py \
  --dataset fineweb-edu \
  --val-tokens 10000000 \
  --max-train-tokens 1500000000
```

Train Rung 1 (`fw_micro`, ~1h 15m) and Rung 2 (`fw_nano`, ~5 hrs):
```bash
# Rung 1: bmo_micro (12.5M, 250M tokens, 65,536 tok/step)
.venv/bin/python scripts/train.py \
  --preset micro --data-dir data/fineweb-edu --run-dir runs/fw_micro \
  --qk-norm --optimizer muon --schedule wsd --decay-frac 0.15 --compile \
  --seq-len 512 --micro-batch-size 32 --grad-accum-steps 4 --max-steps 3815 \
  --max-lr 2e-3 --min-lr 2e-4 --warmup-steps 200 \
  --log-interval 25 --eval-interval 250 --eval-batches 40 \
  --sample-interval 500 --checkpoint-interval 500 --keep-last-k 3

# Rung 2: bmo_nano (25.2M, 500M tokens, 65,536 tok/step)
.venv/bin/python scripts/train.py \
  --preset nano --data-dir data/fineweb-edu --run-dir runs/fw_nano \
  --qk-norm --optimizer muon --schedule wsd --decay-frac 0.15 --compile \
  --seq-len 512 --micro-batch-size 16 --grad-accum-steps 8 --max-steps 7630 \
  --max-lr 2e-3 --min-lr 2e-4 --warmup-steps 300 \
  --log-interval 50 --eval-interval 500 --eval-batches 80 \
  --sample-interval 1000 --checkpoint-interval 1000 --keep-last-k 3
```

Evaluate each rung across Val BPB, all 4 zero-shot benchmarks, and general prompts, then regenerate the scaling plot:
```bash
for run in fw_micro fw_nano; do
  .venv/bin/python scripts/eval.py \
    --checkpoint runs/${run}/checkpoints/best.pt \
    --data-dir data/fineweb-edu --val-batches 100 --batch-size 16 \
    --benchmarks hellaswag piqa arc_easy lambada --max-examples 500 \
    --prompt-suite general --output-json runs/${run}/eval_best.json
done

.venv/bin/python scripts/report.py \
  --runs runs/fw_micro runs/fw_nano \
  --plot docs/scaling_ladder.png
```

---

## Documentation
- [ROADMAP.md](ROADMAP.md) — Detailed phase-by-phase plan, exit gates, and recorded benchmarks.
- [EXPERIMENTS.md](EXPERIMENTS.md) — Controlled ablation results, winning recipe, and scaling-ladder log.
- [AGENTS.md](AGENTS.md) — Working agreement and teaching/verification guidelines for co-building `bmo_llm`.

## License
MIT — see [LICENSE](LICENSE).
