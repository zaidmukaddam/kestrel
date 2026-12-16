"""Core building blocks for Kestrel: RMSNorm, RoPE/YaRN, FlexAttention, GQA, SwiGLU, and TransformerBlock."""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from kestrel.model.config import KestrelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def yarn_inv_freq(
    hd: int,
    base: float,
    scale: float,
    orig: int,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute YaRN inverse frequencies (Peng et al., 2023).

    High-frequency dims (> beta_fast rotations over `orig`) extrapolate untouched;
    low-frequency dims (< beta_slow rotations) scale by `scale`; intermediate dims ramp linearly.
    """
    pos = base ** (torch.arange(0, hd, 2, device=device).float() / hd)
    extrap = 1.0 / pos
    interp = 1.0 / (scale * pos)

    def _pair_idx(rotations: float) -> float:
        return hd * math.log(orig / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

    lo = max(math.floor(_pair_idx(beta_fast)), 0)
    hi = min(math.ceil(_pair_idx(beta_slow)), hd // 2 - 1)
    ramp = ((torch.arange(hd // 2, device=device).float() - lo) / max(hi - lo, 1e-3)).clamp(0.0, 1.0)
    return interp * ramp + extrap * (1.0 - ramp)


_ROPE_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}


def rope_cache(
    seq_len: int,
    hd: int,
    base: float,
    device: torch.device | str,
    yarn: tuple[float, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (cos, sin) tables of length `seq_len`.

    When YaRN is active (scale > 1), cos/sin include the attention temperature factor `0.1 * ln(s) + 1`.
    """
    yarn_key = yarn if (yarn and yarn[0] > 1) else None
    key = (hd, float(base), yarn_key, str(device))
    cached = _ROPE_CACHE.get(key)
    if cached is None or cached[0].shape[0] < seq_len:
        alloc_len = max(seq_len, 1 << (seq_len - 1).bit_length()) if seq_len > 0 else 1
        with torch.no_grad():
            if yarn_key is not None:
                inv = yarn_inv_freq(hd, base, yarn_key[0], yarn_key[1], device=device)
                temp = 0.1 * math.log(yarn_key[0]) + 1.0
            else:
                inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
                temp = 1.0
            freqs = torch.outer(torch.arange(alloc_len, device=device).float(), inv)
            cached = (freqs.cos() * temp, freqs.sin() * temp)
            _ROPE_CACHE[key] = cached
    return cached[0][:seq_len], cached[1][:seq_len]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to tensor of shape (B, H, T, hd)."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(x.dtype)


_FLEX_COMPILED: dict[str, Any] = {}


def flex_attention_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: Any,
) -> torch.Tensor:
    """FlexAttention wrapper with separate train/eval compiled caches on CUDA."""
    from torch.nn.attention.flex_attention import flex_attention

    if q.device.type != "cuda":
        return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)
    mode = "train" if torch.is_grad_enabled() else "eval"
    if mode not in _FLEX_COMPILED:
        _FLEX_COMPILED[mode] = torch.compile(flex_attention, dynamic=False)
    return _FLEX_COMPILED[mode](q, k, v, block_mask=block_mask, enable_gqa=True)


# Backward-compatible alias
flex = flex_attention_fn


def doc_masks(seg: torch.Tensor, window: int) -> dict[bool, Any]:
    """Build FlexAttention document masks for full (`True`) and sliding-window (`False`) layers."""
    from torch.nn.attention.flex_attention import create_block_mask

    batch_size, seq_len = seg.shape

    def _doc_mask(b: int, h: int, q: int, kv: int) -> torch.Tensor:
        return (q >= kv) & (seg[b, q] == seg[b, kv])

    def _swa_doc_mask(b: int, h: int, q: int, kv: int) -> torch.Tensor:
        return (q >= kv) & (seg[b, q] == seg[b, kv]) & (q - kv < window)

    kw = {"_compile": True} if seg.device.type == "cuda" else {}
    return {
        True: create_block_mask(_doc_mask, batch_size, None, seq_len, seq_len, device=seg.device, **kw),
        False: create_block_mask(_swa_doc_mask, batch_size, None, seq_len, seq_len, device=seg.device, **kw),
    }


@functools.lru_cache(maxsize=8)
def swa_mask(seq_len: int, window: int, device: torch.device) -> Any:
    """Cached causal sliding-window BlockMask for SWA training and long-prompt prefill."""
    from torch.nn.attention.flex_attention import create_block_mask

    kw = {"_compile": True} if device.type == "cuda" else {}
    return create_block_mask(
        lambda b, h, q, kv: (q >= kv) & (q - kv < window),
        None,
        None,
        seq_len,
        seq_len,
        device=device,
        **kw,
    )


class Attention(nn.Module):
    """Grouped-Query Attention with optional QK-Norm, sigmoid output gate, YaRN, SWA, and KV cache."""

    def __init__(self, c: KestrelConfig, full: bool) -> None:
        super().__init__()
        self.c = c
        self.full = full
        self.hd = c.d_model // c.n_heads
        self.q = nn.Linear(c.d_model, c.n_heads * self.hd, bias=False)
        self.kv = nn.Linear(c.d_model, 2 * c.n_kv_heads * self.hd, bias=False)
        self.gate = nn.Linear(c.d_model, c.n_heads * self.hd, bias=False) if c.attn_gate else None
        self.head_gate = nn.Linear(c.d_model, c.n_heads, bias=False) if (c.per_head_gate and not c.attn_gate) else None
        self.rot_dim = (
            max(2, (int(self.hd * c.partial_rope_full) // 2) * 2)
            if (full and 0.0 < c.partial_rope_full < 1.0)
            else self.hd
        )
        self.o = nn.Linear(c.n_heads * self.hd, c.d_model, bias=False)
        self.q_norm = RMSNorm(self.hd, eps=c.rms_eps)
        self.k_norm = RMSNorm(self.hd, eps=c.rms_eps)

    def _project_out(self, y: torch.Tensor, x: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        if self.head_gate is not None:
            g = torch.sigmoid(self.head_gate(x)).transpose(1, 2).unsqueeze(-1)
            y = y * g
        out = y.transpose(1, 2).reshape(batch_size, seq_len, -1)
        if self.gate is not None:
            out = out * torch.sigmoid(self.gate(x))
        return self.o(out)

    def forward(
        self,
        x: torch.Tensor,
        pos0: int = 0,
        cache: dict[str, torch.Tensor] | None = None,
        masks: dict[bool, Any] | None = None,
        commit: bool = True,
        pad_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        c, hd = self.c, self.hd

        q = self.q(x).view(batch_size, seq_len, c.n_heads, hd).transpose(1, 2)
        k, v = self.kv(x).view(batch_size, seq_len, 2, c.n_kv_heads, hd).permute(2, 0, 3, 1, 4)

        if c.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        yarn = (c.yarn_scale, c.yarn_orig) if (self.full and c.yarn_scale > 1) else None
        base = c.rope_base_full if self.full else c.rope_base
        cos, sin = rope_cache(pos0 + seq_len, self.rot_dim, base, x.device, yarn)
        if pad_lens is None:
            cos_slice = cos[pos0 : pos0 + seq_len]
            sin_slice = sin[pos0 : pos0 + seq_len]
        else:
            pos_ids = (torch.arange(pos0, pos0 + seq_len, device=x.device)[None, :] - pad_lens[:, None]).clamp(min=0)
            cos_slice = cos[pos_ids].unsqueeze(1)
            sin_slice = sin[pos_ids].unsqueeze(1)
        if self.rot_dim < hd:
            q = torch.cat([apply_rope(q[..., : self.rot_dim], cos_slice, sin_slice), q[..., self.rot_dim :]], dim=-1).to(v.dtype)
            k = torch.cat([apply_rope(k[..., : self.rot_dim], cos_slice, sin_slice), k[..., self.rot_dim :]], dim=-1).to(v.dtype)
        else:
            q = apply_rope(q, cos_slice, sin_slice).to(v.dtype)
            k = apply_rope(k, cos_slice, sin_slice).to(v.dtype)

        if cache is not None:
            if "k" in cache and pos0 > 0:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            if commit:
                if self.full or k.shape[2] <= c.window:
                    cache["k"], cache["v"] = k, v
                else:
                    cache["k"] = k[:, :, -c.window :]
                    cache["v"] = v[:, :, -c.window :]

        kv_len = k.shape[2]

        # 0. Left-padded batched prefill / cached decode (exact per-row RoPE + pad masking)
        if pad_lens is not None:
            qi_abs = torch.arange(pos0, pos0 + seq_len, device=x.device)[None, None, :, None]
            kj_start = (pos0 + seq_len) - kv_len
            kj_abs = torch.arange(kj_start, pos0 + seq_len, device=x.device)[None, None, None, :]
            mask = (kj_abs <= qi_abs) & (kj_abs >= pad_lens[:, None, None, None])
            if not self.full:
                mask = mask & ((qi_abs - kj_abs) < c.window)
            mask = mask | (kj_abs == qi_abs)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            return self._project_out(y, x, batch_size, seq_len)

        # 1. Document-masked training (packed / long-context sequences)
        if masks is not None:
            y = flex_attention_fn(q, k, v, masks[self.full])
            return self._project_out(y, x, batch_size, seq_len)

        # 2. Sliding-window training or long-prompt prefill on CUDA (power-of-2 bucketed FlexAttention)
        if kv_len == seq_len and not self.full and seq_len > c.window and x.is_cuda:
            padded = 1 << (seq_len - 1).bit_length()
            if padded > seq_len:
                q_p, k_p, v_p = (F.pad(t, (0, 0, 0, padded - seq_len)) for t in (q, k, v))
                y = flex_attention_fn(q_p, k_p, v_p, swa_mask(padded, c.window, x.device))[:, :, :seq_len]
            else:
                y = flex_attention_fn(q, k, v, swa_mask(seq_len, c.window, x.device))
            return self._project_out(y, x, batch_size, seq_len)

        # 3. Standard causal FlashAttention / SDPA
        if kv_len == seq_len and (self.full or seq_len <= c.window):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            return self._project_out(y, x, batch_size, seq_len)

        # 4. Cached decoding or CPU fallback with explicit mask
        qi = torch.arange(kv_len - seq_len, kv_len, device=x.device)[:, None]
        kj = torch.arange(kv_len, device=x.device)[None, :]
        mask = kj <= qi
        if not self.full:
            mask &= (qi - kj) < c.window
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self._project_out(y, x, batch_size, seq_len)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network with 64-aligned hidden dimension."""

    def __init__(self, c: KestrelConfig) -> None:
        super().__init__()
        hidden = int(c.ffn_mult * c.d_model)
        hidden = 64 * ((hidden + 63) // 64)
        self.up = nn.Linear(c.d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, c.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(a) * b)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer layer with GQA attention and SwiGLU MLP."""

    def __init__(self, c: KestrelConfig, full: bool) -> None:
        super().__init__()
        self.n1 = RMSNorm(c.d_model, eps=c.rms_eps)
        self.n2 = RMSNorm(c.d_model, eps=c.rms_eps)
        self.attn = Attention(c, full)
        self.mlp = SwiGLU(c)

    def forward(
        self,
        x: torch.Tensor,
        pos0: int = 0,
        cache: dict[str, torch.Tensor] | None = None,
        masks: dict[bool, Any] | None = None,
        commit: bool = True,
        pad_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.n1(x), pos0, cache, masks, commit=commit, pad_lens=pad_lens)
        return x + self.mlp(self.n2(x))


# Backward-compatible alias
Layer = TransformerBlock


class PassAttnNorm(nn.Module):
    """Per-pass attention + pre-attn/pre-MLP RMSNorms paired with a shared SwiGLU MLP (MiMiMo-style)."""

    def __init__(self, c: KestrelConfig, full: bool) -> None:
        super().__init__()
        self.n1 = RMSNorm(c.d_model, eps=c.rms_eps)
        self.n2 = RMSNorm(c.d_model, eps=c.rms_eps)
        self.attn = Attention(c, full)

    def forward(
        self,
        x: torch.Tensor,
        mlp: nn.Module,
        pos0: int = 0,
        cache: dict[str, torch.Tensor] | None = None,
        masks: dict[bool, Any] | None = None,
        commit: bool = True,
        pad_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.n1(x), pos0, cache, masks, commit=commit, pad_lens=pad_lens)
        return x + mlp(self.n2(x))


def make_block(c: KestrelConfig, n_layers: int) -> nn.ModuleList:
    """Create a ModuleList of `n_layers` blocks where every `full_attn_every`-th layer uses full attention."""
    return nn.ModuleList(
        TransformerBlock(c, full=((i + 1) % c.full_attn_every == 0)) for i in range(n_layers)
    )


def make_pass_attn_block(c: KestrelConfig, n_layers: int) -> nn.ModuleList:
    """Create a ModuleList of `n_layers` per-pass attention + norm modules."""
    return nn.ModuleList(
        PassAttnNorm(c, full=((i + 1) % c.full_attn_every == 0)) for i in range(n_layers)
    )
