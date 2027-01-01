"""Model configuration, exact parameter accounting, and FLOPs/token (Chunk 2.1).

Defines `ModelConfig` for our modern Llama/Qwen-style decoder-only Transformer:
  - Pre-Norm with RMSNorm
  - Rotary Positional Embeddings (RoPE)
  - Grouped-Query Attention (GQA) with optional QK-Norm
  - SwiGLU Feed-Forward Network (no linear biases)
  - Optional input/output embedding weight tying
"""

from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_GIB = 1024**3


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """Hyperparameters and analytical accounting for `BMOLM`."""

    vocab_size: int = 32_768
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    tie_weights: bool = True
    qk_norm: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 1 or self.d_model < 1 or self.n_layers < 1:
            raise ValueError("vocab_size, d_model, and n_layers must be positive.")
        if self.d_ff < 1 or self.max_seq_len < 1:
            raise ValueError("d_ff and max_seq_len must be positive.")
        if self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("n_heads and n_kv_heads must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even so RoPE can rotate feature pairs."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def kv_group_size(self) -> int:
        """Number of query heads sharing each KV head."""
        return self.n_heads // self.n_kv_heads

    def param_breakdown(self) -> dict[str, int]:
        """Exact trainable parameter count matching `BMOLM` down to the integer."""
        embeddings = self.vocab_size * self.d_model

        # Per-layer GQA projections: W_q (D->D), W_k (D->kv_dim), W_v (D->kv_dim), W_o (D->D)
        attn_proj = 2 * self.d_model * self.d_model + 2 * self.d_model * self.kv_dim
        # Optional per-head QK-Norm: one RMSNorm(head_dim) for Q and one for K
        attn_qk_norm = (2 * self.head_dim) if self.qk_norm else 0
        # Per-layer SwiGLU: W_gate, W_up, W_down (each D x d_ff)
        ffn = 3 * self.d_model * self.d_ff
        # Per-layer pre-norms: attn_norm + ffn_norm
        layer_norms = 2 * self.d_model

        transformer_blocks = self.n_layers * (attn_proj + attn_qk_norm + ffn + layer_norms)
        final_norm = self.d_model
        lm_head = 0 if self.tie_weights else self.vocab_size * self.d_model
        total = embeddings + transformer_blocks + final_norm + lm_head

        return {
            "embeddings": embeddings,
            "transformer_blocks": transformer_blocks,
            "final_norm": final_norm,
            "lm_head": lm_head,
            "total": total,
        }

    def total_params(self) -> int:
        return self.param_breakdown()["total"]

    def flops_per_token(self, seq_len: int | None = None) -> int:
        """Estimated forward+backward training FLOPs per token (PaLM / Chinchilla convention).

        Every linear matmul parameter costs 6 FLOPs/token (2 fwd + 4 bwd).
        - Includes the LM head matmul even when `tie_weights=True`.
        - Excludes `nn.Embedding` (indexing lookup, 0 matmul FLOPs) and 1D norms.
        - Adds the standard `12 * n_layers * d_model * T` attention QK^T & PV term.
        """
        t = self.max_seq_len if seq_len is None else seq_len
        attn_proj = 2 * self.d_model * self.d_model + 2 * self.d_model * self.kv_dim
        ffn = 3 * self.d_model * self.d_ff
        matmul_params = self.n_layers * (attn_proj + ffn) + self.vocab_size * self.d_model
        return 6 * matmul_params + 12 * self.n_layers * self.d_model * t

    def estimate_state_memory_gib(self, bytes_per_param: float = 16.0) -> float:
        """Static training memory in GiB (excludes activations).

        Default 16 B/param = FP32 master weights (4) + FP32 grads (4) + AdamW m,v (4+4)
        under `torch.autocast('mps', dtype=torch.bfloat16)`.
        """
        return self.total_params() * bytes_per_param / BYTES_PER_GIB

    @classmethod
    def bmo_micro(cls) -> ModelConfig:
        """~11.6M Rung-1 preset for fast scaling-ladder runs (~1-1.5 hrs on M4 Pro)."""
        return cls(
            vocab_size=32_768,
            d_model=256,
            n_layers=6,
            n_heads=4,
            n_kv_heads=2,
            d_ff=640,
            max_seq_len=512,
        )

    @classmethod
    def bmo_nano(cls) -> ModelConfig:
        """~25.2M preset for fast 15-60 min TinyStories runs & ablations."""
        return cls(
            vocab_size=32_768,
            d_model=384,
            n_layers=8,
            n_heads=6,
            n_kv_heads=2,
            d_ff=1024,
            max_seq_len=512,
        )

    @classmethod
    def bmo_flagship(cls) -> ModelConfig:
        """~73.2M deep-and-narrow preset for 36-48 hr FineWeb-Edu hero run."""
        return cls(
            vocab_size=32_768,
            d_model=512,
            n_layers=20,
            n_heads=8,
            n_kv_heads=2,
            d_ff=1408,
            max_seq_len=1024,
        )
