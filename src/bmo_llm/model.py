"""TransformerBlock, full BMOLM decoder-only LLM, and KV-cached generation (Chunks 2.5–2.6)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from bmo_llm.attention import GroupedQueryAttention, KVCache
from bmo_llm.config import ModelConfig
from bmo_llm.ffn import SwiGLU
from bmo_llm.norm import RMSNorm
from bmo_llm.rope import build_rope_cache


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: RMSNorm -> GQA -> Residual -> RMSNorm -> SwiGLU -> Residual."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = SwiGLU(config.d_model, config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
        use_sdpa: bool = True,
    ) -> tuple[torch.Tensor, KVCache | None]:
        attn_out, next_cache = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            kv_cache=kv_cache,
            use_cache=use_cache,
            use_sdpa=use_sdpa,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, next_cache


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Sample next token IDs `(B, 1)` from final-step logits `(B, V)`."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / temperature

    if top_k is not None and 0 < top_k < scaled.shape[-1]:
        kth_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = kth_vals[:, -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative probability over top_p.
        remove_mask = (cum_probs - sorted_probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class BMOLM(nn.Module):
    """Llama/Qwen-style causal language model built from PyTorch primitives."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(
            max_seq_len=config.max_seq_len,
            head_dim=config.head_dim,
            theta=config.rope_theta,
        )
        # Non-persistent buffers follow `.to(device)` without bloating checkpoints.
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Standard GPT/Llama initialization with depth-scaled residual projections."""
        base_std = 0.02
        residual_std = base_std / math.sqrt(2.0 * self.config.n_layers)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        # Scale each residual branch's output projection so residual variance stays O(1).
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kv_caches: list[KVCache] | None = None,
        use_cache: bool = False,
        use_sdpa: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache] | None]:
        """Forward pass returning `(logits, loss, next_caches)`.

        Args:
            input_ids: Token IDs of shape `(B, T)`, dtype `torch.long`.
            targets: Optional shifted target IDs of shape `(B, T)`, dtype `torch.long`.
            kv_caches: Optional list of `n_layers` `(K, V)` cache tuples.
            use_cache: If True, return updated per-layer KV-caches.
            use_sdpa: Use fused SDPA (True) or explicit manual attention (False).
        """
        if kv_caches is not None and len(kv_caches) != self.config.n_layers:
            raise ValueError(
                f"Expected {self.config.n_layers} KV-cache entries, got {len(kv_caches)}."
            )

        x = self.tok_emb(input_ids)
        next_caches: list[KVCache] | None = [] if use_cache else None

        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, updated_cache = block(
                x,
                self.rope_cos,
                self.rope_sin,
                kv_cache=layer_cache,
                use_cache=use_cache,
                use_sdpa=use_sdpa,
            )
            if next_caches is not None:
                assert updated_cache is not None
                next_caches.append(updated_cache)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            # Compute cross-entropy in float32 for accurate log-sum-exp over vocab_size.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets.reshape(-1),
            )

        return logits, loss, next_caches

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively generate up to `max_new_tokens` tokens from `prompt_ids (B, T)`."""
        if prompt_ids.ndim != 2:
            raise ValueError(f"prompt_ids must be 2D (B, T), got shape {tuple(prompt_ids.shape)}")
        if prompt_ids.shape[1] == 0:
            raise ValueError("prompt_ids must have at least 1 token.")
        if prompt_ids.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"Prompt length {prompt_ids.shape[1]} exceeds max_seq_len {self.config.max_seq_len}."
            )

        generated = prompt_ids
        remaining = min(max_new_tokens, self.config.max_seq_len - prompt_ids.shape[1])
        if remaining <= 0:
            return generated

        kv_caches: list[KVCache] | None = None
        finished = torch.zeros(prompt_ids.shape[0], dtype=torch.bool, device=prompt_ids.device)

        for step in range(remaining):
            if use_cache:
                step_input = generated if step == 0 else generated[:, -1:]
                logits, _, kv_caches = self(step_input, kv_caches=kv_caches, use_cache=True)
            else:
                logits, _, _ = self(generated, use_cache=False)

            next_token = _sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            generated = torch.cat((generated, next_token), dim=1)

            if eos_token_id is not None:
                finished = finished | (next_token.squeeze(-1) == eos_token_id)
                if finished.all():
                    break

        return generated
