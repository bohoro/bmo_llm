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

Goal: Validate the full training pipeline end-to-end on `TinyStories` (`449.5M` train / `4.53M` val tokens), verify coherent story generation, and lock in our best recipe via 2–3 fast ablations (~15–60 min each) before committing compute to `FineWeb-Edu`.

| Run | Hypothesis / Diff | Params | Tokens | FLOPs | Best Val BPB | Avg tok/s | MFU | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *(pending)* | Baseline `bmo_nano` (AdamW, WSD, `lr=6e-4`) | 25.2M | — | — | — | — | — | — |

---

## Stage 2 — `FineWeb-Edu` 3-Rung Scaling Ladder & Flagship Run

Goal: Train `bmo_micro` → `bmo_nano` → `bmo_flagship` at matched token/parameter budgets (`~15–20× N`), verify clean power-law `val/bpb` scaling on `log(FLOPs)`, and track zero-shot benchmark lift-off above random chance (`HellaSwag 25%`, `PIQA 50%`, `ARC-Easy 25%`, `LAMBADA`).

| Rung | Run | Params | Tokens | FLOPs | Best Val BPB | Avg tok/s | MFU | HellaSwag | PIQA | ARC-E | LAMBADA (acc / ppl) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `fw_micro` (`bmo_micro`) | 11.6M | ~180–230M | — | — | — | — | — | — | — | — |
| **2** | `fw_nano` (`bmo_nano`) | 25.2M | ~380–500M | — | — | — | — | — | — | — | — |
| **3** | `fw_flagship` (`bmo_flagship`) | 73.2M | ~1.1–1.5B | — | — | — | — | — | — | — | — |

*(Scaling-ladder PNG plot will be embedded here once Rungs 1–3 complete: `![Scaling Ladder](docs/scaling_ladder.png)`.)*

---

## Post-Mortem & V2 Takeaways

*(To be filled in after the Flagship run completes.)*
