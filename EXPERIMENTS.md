# EXPERIMENTS.md — `bmo_llm` Lab Notebook

Version-controlled record of our Phase 4 pretraining experiments, ablations, and 3-rung scaling ladder on **Apple M4 Pro (48 GB Unified Memory, MPS, BF16)**.

- **Live curves & text samples:** `.venv/bin/tensorboard --logdir runs`
- **Regenerate Markdown summary & scaling PNG:**
  ```bash
  .venv/bin/python scripts/report.py \
    --runs runs/<run1> runs/<run2> runs/<run3> \
    --plot docs/scaling_ladder.png
  ```

---

## Stage 1 — `TinyStories` Nano Baseline & Ablations (`bmo_nano`, 25.2M)

Goal: Validate the full training pipeline end-to-end on `TinyStories` (`449.5M` train / `4.53M` val tokens), verify coherent story generation, and lock in our best recipe via 3 matched ablations (`seed=42`, `B=16 × accum=2 × T=512 = 16,384 tok/step`, `2,000` steps = `32.8M` tokens, ~20 min each) before committing compute to `FineWeb-Edu`.

| Run | Hypothesis / Diff | Params | Tokens | FLOPs | Eval Val BPB (410K tok) | Avg tok/s | MFU | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ts_nano_baseline` | Baseline `bmo_nano` (AdamW, WSD `lr=1e-3→1e-4`, `--compile`, 2000 steps, 19m16s) | 25.2M | 32.8M | `5.57e+15` | **0.6439** *(20-batch: 0.6123, ppl 6.65)* | `29,326` | **66.2%** | Strong clean baseline; textbook WSD cooldown drop (`1.95 → 1.80` in final 300 steps), fluent stories |
| `ts_nano_qknorm_lr2e3` | **Ablation #1:** `--qk-norm --max-lr 2e-3 --min-lr 2e-4` (2× LR + QK-Norm, WSD, 19m55s) | 25.2M | 32.8M | `5.57e+15` | **0.6305** *(20-batch: 0.5995, ppl 6.40)* | `28,501` | **64.3%** | **Clear win (-0.0134 BPB, -0.25 ppl)**; smoother `gnorm` (`0.25` vs `0.39`) at 2× LR — adopt `--qk-norm` + `2e-3`! |
| `ts_nano_qknorm_cosine` | **Ablation #3:** `--schedule cosine` (same `--qk-norm`, `lr=2e-3→2e-4`, 19m43s) | 25.2M | 32.8M | `5.57e+15` | **0.6361** *(20-batch: 0.6048, ppl 6.50)* | `28,630` | **64.6%** | **WSD beats Cosine (-0.0056 BPB, -0.10 ppl)** — Cosine led at step 1700 (`1.81` vs `1.93`), then WSD's 15% cooldown blew past it! Keep **WSD**. |
| `ts_nano_qknorm_muon` | **Ablation #2 (WINNER):** `--optimizer muon` (`MuonAdamW`, `--qk-norm`, `lr=2e-3→2e-4`, WSD, 20m30s) | 25.2M | 32.8M | `5.57e+15` | **0.6042** *(20-batch: 0.5734, ppl 5.92)* | `27,464` | **62.0%** | **Massive landslide win (-0.0263 BPB / -0.48 ppl over AdamW, -0.0397 BPB over baseline!)**, only +2.9% wall-clock overhead and 12.5% less static memory (`0.35` vs `0.40 GiB`). **Locked in for Stage 2!** |

**Locked-in Winning Recipe for Stage 2 (`FineWeb-Edu`):** `--qk-norm --optimizer muon --schedule wsd --decay-frac 0.15 --compile`

![TinyStories Ablations](docs/tinystories_ablations.png)

---

## Stage 2 — `FineWeb-Edu` 3-Rung Scaling Ladder & Flagship Run

Goal: Train `bmo_micro` → `bmo_nano` → `bmo_flagship` on `data/fineweb-edu` (`1.50B` train tokens at `4.5848 bytes/tok`, `10.65M` document-disjoint val tokens at `4.5464 bytes/tok`, tokenized in `3m 48s` @ `6.78M tok/s`) at Chinchilla-matched `~20× N` token budgets using our locked-in Stage 1 winning recipe (`--qk-norm --optimizer muon --schedule wsd --decay-frac 0.15 --compile`, `seq_len=512`, `65,536` tok/step), verify clean power-law `val/bpb` scaling on `log(FLOPs)`, and track zero-shot benchmark lift-off above random chance (`HellaSwag 25%`, `PIQA 50%`, `ARC-Easy 25%`, `LAMBADA 0%`).

| Rung | Run | Params | Tokens | FLOPs | Val BPB *(819K eval / train best)* | Perplexity | Avg tok/s | MFU | HellaSwag | PIQA | ARC-E | LAMBADA (acc / ppl) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `fw_micro` (`bmo_micro`) | 12.5M | 250.0M | `2.11e+16` | **1.2563** *(1.2525)* | `52.40` | `56,056` | **62.9%** | `34.8%` | `57.6%` | `39.6%` | `11.6%` / `1328.2` |
| **2** | `fw_nano` (`bmo_nano`) | 25.2M | 500.0M | `8.49e+16` | **1.1604** *(1.1568)* | `38.74` | `28,467` | **64.2%** | `36.4%` | `58.4%` | `41.8%` | `12.6%` / `499.8` |
| **3** | `fw_flagship` (`bmo_flagship`) | 73.2M | ~1.1–1.5B *(queued)* | — | — | — | *~8.2–9.0k* | *~55–60%* | — | — | — | — |

*(Zero-shot scores evaluated via `scripts/eval.py` with `--max-examples 500`, reporting byte-normalized `acc_norm` for HellaSwag/PIQA/ARC-Easy and exact-match final-word accuracy + perplexity for LAMBADA.)*

### Rungs 1–2 Key Observations
- **Textbook compute scaling (`4.0×` FLOPs):** Scaling from `fw_micro` (`2.11e+16` FLOPs) to `fw_nano` (`8.49e+16` FLOPs) dropped standardized `val_bpb` by **`-0.0959 BPB`** (`1.2563 → 1.1604`, perplexity **`-26.1%`** from `52.40 → 38.74`), corresponding to a compute power-law exponent of **`α ≈ -0.057`** right in line with Chinchilla scaling theory.
- **Monotonic zero-shot lift-off:** Every benchmark cleared random chance on Rung 1 (`+7.6` to `+14.6 pp` above chance) and improved monotonically on Rung 2, with LAMBADA perplexity falling **2.66×** (`1328.2 → 499.8`) and raw ARC-Easy reaching `44.0%` (`acc_norm 41.8%`).
- **WSD cooldown & Muon amortization:** Both rungs saw crisp drops across the final 15% linear cooldown (`-0.0462 BPB` on `fw_micro`, `-0.0546 BPB` on `fw_nano`) with zero gradient spikes (`gnorm 2.77 → 0.30` and `4.35 → 0.26`). Using `grad_accum_steps=4/8` amortized Muon's Newton-Schulz steps across micro-batches, sustaining **`62.9%–64.2% MFU`** at `0.17–0.35 GiB` allocated MPS memory.
- **Rung 3 (`fw_flagship`) pre-flight status:** Verified zero CPU fallbacks (`PYTORCH_ENABLE_MPS_FALLBACK=0`), compiled `MuonAdamW` MPS save/resume parity, `8,188 tok/s` (`54.6% MFU` at `accum=1`, expected `~8.6–9.0k tok/s` at `accum=8`), and `0.88 GiB` alloc / `7.28 GiB` driver memory. Paused prior to launching the ~30-min Flagship pilot + full hero run.

![FineWeb-Edu Scaling Ladder](docs/scaling_ladder.png)

---

## Post-Mortem & V2 Takeaways

*(Preliminary takeaways logged above for Rungs 1–2; final post-mortem to be completed after Rung 3 `fw_flagship` finishes.)*
