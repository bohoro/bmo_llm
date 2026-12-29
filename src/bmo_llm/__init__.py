"""bmo_llm: Educational LLM co-built from PyTorch primitives."""

from bmo_llm.attention import GroupedQueryAttention, KVCache
from bmo_llm.config import ModelConfig
from bmo_llm.ffn import SwiGLU
from bmo_llm.model import BMOLM, TransformerBlock
from bmo_llm.norm import RMSNorm

__version__ = "0.1.0"

__all__ = [
    "BMOLM",
    "GroupedQueryAttention",
    "KVCache",
    "ModelConfig",
    "RMSNorm",
    "SwiGLU",
    "TransformerBlock",
    "__version__",
]
