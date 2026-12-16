"""Model configuration for Kestrel (recurrent-depth hybrid-attention VLM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class KestrelConfig:
    """Configuration for a Kestrel looped language / vision-language model.

    Architecture:
        embed -> prelude (n_prelude layers)
              -> shared recurrent block (n_recurrent layers, looped k times)
              -> coda (n_coda layers) -> LM head
    """

    vocab_size: int = 32768
    d_model: int = 1024
    n_heads: int = 16
    n_kv_heads: int = 4  # Grouped-Query Attention (GQA)
    ffn_mult: float = 8 / 3  # SwiGLU hidden dim = round_64(ffn_mult * d_model)

    # Recurrent-depth layout
    n_prelude: int = 4
    n_recurrent: int = 8
    n_coda: int = 4
    k_max: int = 4  # Max loops sampled during training
    p_one_loop: float = 0.10  # Extra probability mass on k=1
    bptt: int = 1  # Trailing loops that receive gradients

    # Hybrid attention & long-context RoPE / YaRN
    window: int = 1024  # Sliding-window size for SWA layers
    full_attn_every: int = 4  # Every Nth layer in each block uses full attention
    max_seq: int = 4096
    rope_base: float = 10000.0
    rope_base_full: float = 500000.0
    yarn_scale: float = 0.0  # > 1 enables YaRN on full-attention layers only
    yarn_orig: int = 8192  # Base context length before YaRN extension

    # Normalization & loop injection
    tie_embeddings: bool = True
    qk_norm: bool = True
    attn_gate: bool = True  # Learned sigmoid attention output gate (False for Llama/SmolLM2 upcycles)
    per_head_gate: bool = False  # Lightweight LFM3-style per-head sigmoid gate (d -> n_heads, 64x smaller than attn_gate)
    partial_rope_full: float = 1.0  # Fraction of head_dim rotated by RoPE on full-attn layers (e.g. 0.5 like LFM3)
    rms_eps: float = 1e-6  # RMSNorm epsilon (1e-5 for Llama/SmolLM2 upcycles)
    inject: str = "add"  # "add" | "concat" | "depth" | "residual" (zero-shock loop-upcycle)
    depth_window: int = 3  # Window of past loop states for "depth" injection
    per_pass_attn: bool = False  # Untie Q/K/V/O + RMSNorms per recurrent pass while sharing SwiGLU MLPs (MiMiMo-style)

    # Multimodal vision path ("" = text only, "siglip2" | "patch")
    vision: str = ""
    vision_model: str = "google/siglip2-base-patch16-naflex"
    vision_cfg: dict[str, Any] | None = None
    image_size: int = 512
    patch_size: int = 16
    vision_shuffle: int = 4  # Pixel shuffle: 32x32 patches -> 8x8 = 64 image tokens
    image_token_id: int = 4  # <|image|> special token id

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_layers(self) -> int:
        return self.n_prelude + self.k_max * self.n_recurrent + self.n_coda


# Backward-compatible alias
Config = KestrelConfig
