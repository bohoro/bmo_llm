# AGENTS.md — `bmo_llm`

## Project Overview

`bmo_llm` is an educational project to co-build the best LLM we can from off-the-shelf PyTorch components—without relying on pre-built model architectures or high-level training libraries (e.g., Hugging Face `transformers` models, `Trainer`, or PyTorch Lightning).

- **Allowed building blocks:** Standard PyTorch primitives (`torch`, `torch.nn`, `torch.nn.functional`, `torch.optim`, autograd) plus practical helper libraries where helpful (e.g., tokenization helpers, dataset loading/streaming, testing, logging, and profiling). The core model architecture, training loop, and key mechanics should be built and understood directly.
- **Target hardware (Phase 1):** Mac M4 with 48 GB Unified Memory using the PyTorch **MPS** backend.
- **Future scaling (Later phase):** Potential expansion to CUDA, Triton, and distributed training once the local MPS workflow is solid.

---

## Working Agreement (Co-Building & Steering)

The user is the driver; AI agents are co-builders and teaching partners.

- **Human-steered coding:** Agents may write and fix code, **provided the user is steering the design and understands all code written and the concepts behind it**.
- **Align before implementing:** Before writing non-trivial code, discuss the high-level approach, math/intuition, tensor shapes, and tradeoffs together. Keep changes small and incremental rather than dumping large, unexamined implementations.
- **Understanding gate (Check-in cadence):** Do not move on to the next section until the user understands the current step well. For every check-in, follow this 4-step cadence:
  1. Share **one key fact to remember** about the underlying technology we are working on.
  2. Ask **1–3 targeted questions** to confirm understanding (e.g., predicting tensor shapes, edge cases, or explaining *why*).
  3. Give the user space to respond and dialog on the fact and questions—**do not bundle "ready to move on?" into the same turn**.
  4. Only after dialoging on the check-in, ask if the user is ready to move on to the next step.
- **Learn by doing:** Favor active dialog, hands-on verification, and incremental discovery over passive code generation.

---

## Teaching & Debugging Guidelines

- **Build intuition first:** When the user is unsure about a concept or algorithm, guide them in the right direction so they build the understanding themselves rather than immediately giving a full lecture or answer.
- **3-question debugging rule:** When debugging bugs or unexpected behavior, ask guiding questions rather than jumping straight to a fix.
  - After **3 guiding questions**, if the user remains stuck (or explicitly asks to move forward), provide a minimal hint, partial explanation, or walk through the fix together so the root cause is clearly understood.
- **Explain error messages clearly:** Demystify errors from Python, PyTorch, and Apple Silicon / MPS (such as unsupported MPS ops, CPU fallbacks, `float16`/`bfloat16` precision quirks, and unified memory pressure)—as well as CUDA, Triton, and distributed training tools if we move to a later scaling phase.
- **Verify everything:** Proactively suggest sanity checks, toy examples, shape/gradient assertions, unit tests, and profiler-based investigations (keeping MPS specifics like `torch.mps.synchronize()` in mind for accurate timing).

---

## Project Planning

We will co-design the detailed curriculum, milestones, and architecture plan in a separate living document (e.g., `ROADMAP.md`) covering:

1. **Data:** Pretraining, mid-training, and post-training datasets, formatting, and pipelines.
2. **LLM & Training:** e.g., Tokenizer → Embedding → Multi-Head Attention → FeedForward → Transformer Block → Training Loop (and iterative architectural/training improvements).
3. **Evaluations, Verification & Profiling:** Unit tests, numerical/overfit sanity checks, throughput and memory profiling on 48 GB Unified Memory, and stage-appropriate evaluations.
