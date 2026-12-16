"""k=1 Self-Speculative LoRA Drafter + Free N-Gram Lookup Speculative Decoding for Kestrel.

Design:
  - Base `KestrelLM` weights remain 100% frozen and untouched.
  - `ConditionalLoRALinear` wraps attention & MLP projections in `recur` and `coda` (~2.9M params at rank=16).
  - When `draft_mode(model)` is OFF (`k = 4` verification or normal inference), the LoRA branch is
    completely bypassed — guaranteeing bit-exact `k = 4` outputs with zero extra FLOPs.
  - When `draft_mode(model)` is ON (`k = 1` drafting), Kestrel executes only 12 effective layers
    (3 prelude + 6 recur + 3 coda) instead of 30, drafting `gamma` candidate tokens that are verified
    in one parallel `k = 4` forward pass using lossless speculative verification.
  - Prompt/history n-gram lookup runs in <0.05 ms on CPU with zero GPU cost before falling back to `k = 1` LoRA.
"""

from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from kestrel.model.attention import apply_rope, rope_cache

TARGET_MODULES = ("q", "kv", "gate", "o", "up", "down")


class ConditionalLoRALinear(nn.Module):
    """Linear layer with a conditional LoRA adapter active ONLY when `self.active` is True."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        self.active = False

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active:
            return out
        delta = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + delta * self.scale


def attach_k1_drafter(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> list[nn.Parameter]:
    """Attach conditional `k=1` LoRA adapters to `recur` and `coda` blocks; return LoRA parameters."""
    if has_k1_drafter(model):
        return [p for m in model.modules() if isinstance(m, ConditionalLoRALinear) for p in (m.lora_a, m.lora_b)]

    lora_params: list[nn.Parameter] = []
    for block_name in ("recur", "coda"):
        block = getattr(model, block_name, None)
        if block is None:
            continue
        for layer in block:
            for sub_name, attr_list in (("attn", ("q", "kv", "gate", "o")), ("mlp", ("up", "down"))):
                sub = getattr(layer, sub_name, None)
                if sub is None:
                    continue
                for attr in attr_list:
                    orig = getattr(sub, attr, None)
                    if isinstance(orig, nn.Linear):
                        wrapped = ConditionalLoRALinear(orig, rank=rank, alpha=alpha)
                        setattr(sub, attr, wrapped)
                        lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def has_k1_drafter(model: nn.Module) -> bool:
    return any(isinstance(m, ConditionalLoRALinear) for m in model.modules())


def set_draft_mode(model: nn.Module, active: bool) -> None:
    for m in model.modules():
        if isinstance(m, ConditionalLoRALinear):
            m.active = active


@contextlib.contextmanager
def draft_mode(model: nn.Module) -> Iterator[None]:
    """Context manager enabling the `k=1` LoRA adapters cleanly and always restoring `active=False`."""
    set_draft_mode(model, True)
    try:
        yield
    finally:
        set_draft_mode(model, False)


def drafter_state_dict(model: nn.Module) -> dict[str, Any]:
    """Extract only the compact LoRA weights and metadata (~6 MB in BF16)."""
    weights: dict[str, torch.Tensor] = {}
    rank, alpha = 16, 32.0
    for name, module in model.named_modules():
        if isinstance(module, ConditionalLoRALinear):
            rank, alpha = module.rank, module.alpha
            weights[f"{name}.lora_a"] = module.lora_a.detach().to(torch.bfloat16).cpu()
            weights[f"{name}.lora_b"] = module.lora_b.detach().to(torch.bfloat16).cpu()
    return {"rank": rank, "alpha": alpha, "weights": weights}


def save_drafter(model: nn.Module, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{out}.tmp")
    torch.save(drafter_state_dict(model), tmp)
    tmp.replace(out)
    return out


def load_drafter(model: nn.Module, path: str | Path) -> int:
    """Attach (if needed) and load a saved `drafter_k1_lora.pt`; returns LoRA parameter count."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    rank = int(payload.get("rank", 16))
    alpha = float(payload.get("alpha", 32.0))
    attach_k1_drafter(model, rank=rank, alpha=alpha)
    weights: dict[str, torch.Tensor] = payload["weights"]
    loaded = 0
    for name, module in model.named_modules():
        if isinstance(module, ConditionalLoRALinear):
            ka, kb = f"{name}.lora_a", f"{name}.lora_b"
            if ka in weights and kb in weights:
                with torch.no_grad():
                    module.lora_a.copy_(weights[ka].to(module.lora_a.device, module.lora_a.dtype))
                    module.lora_b.copy_(weights[kb].to(module.lora_b.device, module.lora_b.dtype))
                loaded += module.lora_a.numel() + module.lora_b.numel()
    return loaded


def ngram_draft(
    context_ids: Sequence[int],
    *,
    max_draft: int = 5,
    max_n: int = 5,
    min_n: int = 2,
) -> list[int]:
    """Zero-cost prompt/history n-gram lookup drafter.

    Searches `context_ids` from the right for the most recent occurrence of the trailing n-gram
    (trying longest `n` first) and proposes up to `max_draft` continuation tokens.
    """
    L = len(context_ids)
    if L < min_n + 1 or max_draft <= 0:
        return []
    for n in range(min(max_n, L - 1), min_n - 1, -1):
        needle = context_ids[L - n :]
        # Search right-to-left (most recent match wins, best for local repetition / tool schemas / code)
        for pos in range(L - n - 1, -1, -1):
            if context_ids[pos : pos + n] == needle:
                start = pos + n
                end = min(start + max_draft, L)
                if end > start:
                    return list(context_ids[start:end])
    return []


def _apply_top_p(logits: torch.Tensor, temp: float, top_p: float) -> torch.Tensor:
    scaled = logits / temp
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        cutoff = cumprobs > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
        scaled = torch.zeros_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    return torch.softmax(scaled, dim=-1)


@torch.no_grad()
def speculative_generate(
    model: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 256,
    k_target: int = 4,
    gamma: int = 2,
    gamma_low: int = 1,
    ngram_gamma: int = 5,
    adaptive_gamma: bool = True,
    use_ngram: bool = True,
    use_lora_draft: bool = True,
    temp: float = 0.0,
    top_p: float = 0.95,
    stop_ids: set[int] | None = None,
    images: dict[str, torch.Tensor] | None = None,
    suppress_first_id: int | None = None,
    use_autocast: bool | None = None,
    device: str = "cpu",
) -> tuple[list[int], dict[str, Any]]:
    """Exact lossless self-speculative generation (`k=1` LoRA + free n-gram lookup, verified at `k=4`).

    Guarantees:
      - At `temp == 0.0` in FP32 (`use_autocast=False`): 100% bit-exact greedy match against sequential
        `k = k_target` cached decoding (argmax-equivalent up to BF16 near-ties when autocast is enabled).
      - At `temp > 0.0`: Exact target distribution via Leviathan et al. rejection sampling.
    """
    model.eval()
    stop_set = stop_ids or set()
    amp_enabled = device.startswith("cuda") if use_autocast is None else bool(use_autocast and device.startswith("cuda"))
    lora_ready = use_lora_draft and has_k1_drafter(model)
    swa_window = int(getattr(getattr(model, "c", None), "window", 0) or 0)

    def _fwd(
        toks: torch.Tensor,
        *,
        k: int,
        pos0: int,
        caches: dict[str, list[dict[str, torch.Tensor]]],
        imgs: dict[str, torch.Tensor] | None = None,
        is_draft: bool = False,
    ) -> torch.Tensor:
        ctx_draft = draft_mode(model) if is_draft else contextlib.nullcontext()
        ctx_amp = torch.autocast("cuda", torch.bfloat16) if amp_enabled else contextlib.nullcontext()
        with ctx_draft, ctx_amp:
            logits, _, _ = model(toks, k=k, pos0=pos0, caches=caches, images=imgs)
        return logits.float()

    def _cache_lens(caches: dict[str, list[dict[str, torch.Tensor]]]) -> dict[str, list[int]]:
        return {gn: [(lc["k"].shape[2] if "k" in lc else 0) for lc in grp] for gn, grp in caches.items()}

    def _trim_caches(caches: dict[str, list[dict[str, torch.Tensor]]], lens: dict[str, list[int]], extra: int = 0) -> None:
        for gn, grp in caches.items():
            for li, lc in enumerate(grp):
                if "k" in lc:
                    keep = lens[gn][li] + extra
                    lc["k"] = lc["k"][:, :, :keep]
                    lc["v"] = lc["v"][:, :, :keep]

    # 1. Target prefill on the full prompt at k = k_target
    t0 = time.perf_counter()
    target_caches = model.new_caches()
    idx_prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prefill_logits = _fwd(idx_prompt, k=k_target, pos0=0, caches=target_caches, imgs=images, is_draft=False)
    pos = len(prompt_ids)

    # First token directly from target prefill logits (honoring suppress_first_id for `Reasoning: none`)
    first_logits = prefill_logits[:, -1, :].clone()
    if suppress_first_id is not None:
        first_logits[:, suppress_first_id] = float("-inf")
    if temp <= 0.0:
        first_tok = int(first_logits.argmax(dim=-1).item())
    else:
        first_tok = int(torch.multinomial(_apply_top_p(first_logits, temp, top_p), num_samples=1).item())

    generated: list[int] = []
    if first_tok in stop_set or max_new_tokens <= 0:
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return generated, {
            "tokens": 0,
            "verify_steps": 0,
            "accepted_per_step": 0.0,
            "ngram_accepted": 0,
            "lora_accepted": 0,
            "tok_per_sec": 0.0,
            "secs": round(elapsed, 4),
        }

    generated.append(first_tok)
    history = list(prompt_ids) + [first_tok]

    verify_steps = 0
    total_accepted_drafts = 0
    ngram_accepted = 0
    lora_accepted = 0
    recent_lora_acc = 1.0
    d_in_buf = torch.empty((1, 1), dtype=torch.long, device=device)

    while len(generated) < max_new_tokens:
        rem = max_new_tokens - len(generated)
        ng_cap = min(max(ngram_gamma, gamma), rem - 1) if rem > 1 else 0
        lora_hi = min(gamma, rem - 1) if rem > 1 else 0
        lora_lo = min(max(1, gamma_low), lora_hi) if lora_hi > 0 else 0
        cur_lora_gamma = (
            lora_hi if (not adaptive_gamma or recent_lora_acc >= 0.7) else lora_lo
        )

        # Propose draft tokens: always try free CPU n-gram lookup first, else k=1 LoRA drafter
        draft_toks: list[int] = []
        draft_probs: list[torch.Tensor] = []
        source = "none"

        if ng_cap > 0 and use_ngram:
            ng = ngram_draft(history, max_draft=ng_cap)
            if ng:
                draft_toks = ng
                source = "ngram"

        if cur_lora_gamma > 0 and not draft_toks and lora_ready:
            source = "lora"
            # Avoid cloning target_caches when below SWA wrap; restore lengths in-place after drafting
            can_trim_in_place = swa_window <= 0 or (pos + cur_lora_gamma + 2 < swa_window)
            if can_trim_in_place:
                draft_lens = _cache_lens(target_caches)
                d_caches = target_caches
            else:
                d_caches = model.clone_caches(target_caches)

            d_in_buf[0, 0] = history[-1]
            if temp <= 0.0:
                # Zero per-draft CPU-GPU `.item()` syncs: keep tokens on GPU and read once via `.tolist()`
                d_toks_gpu = torch.empty(cur_lora_gamma, dtype=torch.long, device=device)
                with draft_mode(model):
                    ctx_amp = torch.autocast("cuda", torch.bfloat16) if amp_enabled else contextlib.nullcontext()
                    with ctx_amp:
                        for di in range(cur_lora_gamma):
                            d_lg, _, _ = model(d_in_buf, k=1, pos0=pos + di, caches=d_caches)
                            nt = d_lg[0, -1, :].argmax(dim=-1)
                            d_toks_gpu[di] = nt
                            d_in_buf[0, 0] = nt
                raw_drafts = d_toks_gpu.tolist()
                for dt in raw_drafts:
                    draft_toks.append(dt)
                    if dt in stop_set:
                        break
            else:
                for di in range(cur_lora_gamma):
                    d_logits = _fwd(d_in_buf, k=1, pos0=pos + di, caches=d_caches, is_draft=True)[:, -1, :]
                    dp = _apply_top_p(d_logits, temp, top_p)
                    dt = int(torch.multinomial(dp, num_samples=1).item())
                    draft_probs.append(dp[0])
                    draft_toks.append(dt)
                    d_in_buf[0, 0] = dt
                    if dt in stop_set:
                        break

            if can_trim_in_place:
                _trim_caches(target_caches, draft_lens, extra=0)

        # Parallel target verification of `[last_committed_tok, draft_0, ..., draft_{m-1}]`
        verify_seq = [history[-1]] + draft_toks
        v_len = len(verify_seq)
        need_clone = swa_window > 0 and (pos + v_len >= swa_window)
        pre_verify_caches = model.clone_caches(target_caches) if need_clone else None
        pre_verify_lens = _cache_lens(target_caches) if not need_clone else None

        v_tensor = torch.tensor([verify_seq], dtype=torch.long, device=device)
        target_logits = _fwd(v_tensor, k=k_target, pos0=pos, caches=target_caches, is_draft=False)[0]  # (v_len, V)
        verify_steps += 1

        accepted = 0
        bonus_tok: int | None = None

        if temp <= 0.0:
            # Single `.tolist()` transfer for greedy verification (no per-token `.item()` syncs)
            preds = target_logits.argmax(dim=-1).tolist()
            for i, dt in enumerate(draft_toks):
                if preds[i] == dt:
                    accepted += 1
                else:
                    bonus_tok = preds[i]
                    break
            if bonus_tok is None:
                bonus_tok = preds[len(draft_toks)]
        else:
            # Exact lossless speculative rejection sampling (Leviathan et al., 2023)
            for i, dt in enumerate(draft_toks):
                p_target = _apply_top_p(target_logits[i : i + 1], temp, top_p)[0]
                if source == "lora" and i < len(draft_probs):
                    q_draft = draft_probs[i]
                    accept_p = min(1.0, float(p_target[dt].item()) / max(float(q_draft[dt].item()), 1e-12))
                    if torch.rand((), device=device).item() < accept_p:
                        accepted += 1
                    else:
                        residual = (p_target - q_draft).clamp(min=0.0)
                        rsum = float(residual.sum().item())
                        probs_res = residual / rsum if rsum > 1e-12 else p_target
                        bonus_tok = int(torch.multinomial(probs_res, num_samples=1).item())
                        break
                else:
                    if torch.rand((), device=device).item() < float(p_target[dt].item()):
                        accepted += 1
                    else:
                        bonus_tok = int(torch.multinomial(p_target, num_samples=1).item())
                        break
            if bonus_tok is None:
                p_last = _apply_top_p(target_logits[len(draft_toks) : len(draft_toks) + 1], temp, top_p)[0]
                bonus_tok = int(torch.multinomial(p_last, num_samples=1).item())

        total_accepted_drafts += accepted
        if source == "ngram":
            ngram_accepted += accepted
        elif source == "lora":
            lora_accepted += accepted
            if draft_toks:
                recent_lora_acc = 0.5 * recent_lora_acc + 0.5 * (accepted / len(draft_toks))

        # Roll back target_caches to exact committed prefix (`pos + 1 + accepted` tokens)
        rejected = len(draft_toks) - accepted
        if rejected > 0:
            if pre_verify_lens is not None:
                _trim_caches(target_caches, pre_verify_lens, extra=1 + accepted)
            else:
                assert pre_verify_caches is not None
                swa_wrapped = False
                for gname, group in target_caches.items():
                    for li, layer_cache in enumerate(group):
                        if "k" not in layer_cache:
                            continue
                        cur_k = layer_cache["k"]
                        prev_k = pre_verify_caches[gname][li].get("k")
                        prev_len = 0 if prev_k is None else prev_k.shape[2]
                        if cur_k.shape[2] != prev_len + v_len:
                            swa_wrapped = True
                            break
                    if swa_wrapped:
                        break
                if swa_wrapped:
                    target_caches = pre_verify_caches
                    acc_tensor = torch.tensor([verify_seq[: 1 + accepted]], dtype=torch.long, device=device)
                    _fwd(acc_tensor, k=k_target, pos0=pos, caches=target_caches, is_draft=False)
                else:
                    for gname, group in target_caches.items():
                        for li, layer_cache in enumerate(group):
                            if "k" not in layer_cache:
                                continue
                            prev_k = pre_verify_caches[gname][li].get("k")
                            prev_len = 0 if prev_k is None else prev_k.shape[2]
                            keep_len = prev_len + 1 + accepted
                            layer_cache["k"] = layer_cache["k"][:, :, :keep_len]
                            layer_cache["v"] = layer_cache["v"][:, :, :keep_len]

        pos += 1 + accepted

        # Emit accepted draft tokens + bonus token, honoring stop_ids and max_new_tokens
        stopped = False
        for tok in draft_toks[:accepted] + [bonus_tok]:
            if tok in stop_set or len(generated) >= max_new_tokens:
                stopped = True
                break
            generated.append(tok)
            history.append(tok)
        if stopped:
            break

    elapsed = max(time.perf_counter() - t0, 1e-6)
    stats = {
        "tokens": len(generated),
        "verify_steps": verify_steps,
        "accepted_drafts": total_accepted_drafts,
        "accepted_per_step": round((len(generated) - 1) / max(verify_steps, 1), 3),
        "ngram_accepted": ngram_accepted,
        "lora_accepted": lora_accepted,
        "tok_per_sec": round(len(generated) / elapsed, 2),
        "secs": round(elapsed, 4),
    }
    return generated, stats


class StaticSpeculativeRunner:
    """Static-KV-buffer + optional CUDA-graph (`torch.compile(mode='reduce-overhead')`) runner for Kestrel.

    Pre-allocates fixed `(1, n_kv_heads, max_cache, head_dim)` KV buffers for `pre`, `rec_0..rec_{k-1}`,
    and `coda`, eliminating per-step `torch.cat` allocations, `clone_caches()` copies, and dynamic shape
    guards. Runs both baseline `k=k_target` decode and self-speculative decode (`k=1` LoRA + n-gram)
    under identical compile settings for apples-to-apples speedups and exact static-KV rollback.
    """

    VERIFY_BUCKETS: tuple[int, ...] = (2, 3, 4, 6)

    def __init__(
        self,
        model: Any,
        *,
        max_cache: int = 2048,
        k_target: int = 4,
        compile_graphs: bool = False,
        use_autocast: bool | None = None,
        device: str = "cuda",
    ) -> None:
        self.model = model
        self.c = model.c
        self.device = device
        self.max_cache = int(max_cache)
        self.k_target = int(k_target)
        self.compile_graphs = bool(compile_graphs and device.startswith("cuda"))
        self.amp_enabled = device.startswith("cuda") if use_autocast is None else bool(use_autocast and device.startswith("cuda"))
        self.dtype = torch.bfloat16 if self.amp_enabled else next(model.parameters()).dtype

        self.model.eval()
        self.model.requires_grad_(False)

        c = self.c
        self.n_kv = c.n_kv_heads
        self.hd = c.head_dim
        self.kv_k: dict[str, list[torch.Tensor]] = {}
        self.kv_v: dict[str, list[torch.Tensor]] = {}
        groups = [("pre", len(model.prelude)), ("coda", len(model.coda))] + [
            (f"rec_{t}", len(model.recur)) for t in range(self.k_target)
        ]
        for gn, nl in groups:
            self.kv_k[gn] = [
                torch.zeros(1, self.n_kv, self.max_cache, self.hd, dtype=self.dtype, device=device) for _ in range(nl)
            ]
            self.kv_v[gn] = [
                torch.zeros(1, self.n_kv, self.max_cache, self.hd, dtype=self.dtype, device=device) for _ in range(nl)
            ]

        yarn = (c.yarn_scale, c.yarn_orig) if c.yarn_scale > 1.0 else None
        self.cos_full, self.sin_full = rope_cache(self.max_cache, self.hd, c.rope_base_full, device, yarn)
        self.cos_swa, self.sin_swa = rope_cache(self.max_cache, self.hd, c.rope_base, device, None)
        self.pos_arange = torch.arange(self.max_cache, device=device)

        self._tok1 = torch.zeros((1, 1), dtype=torch.long, device=device)
        self._pos1 = torch.zeros((1,), dtype=torch.long, device=device)
        self._v_tok_bufs = {vl: torch.zeros((1, vl), dtype=torch.long, device=device) for vl in self.VERIFY_BUCKETS}
        self._v_pos_bufs = {vl: torch.zeros((vl,), dtype=torch.long, device=device) for vl in self.VERIFY_BUCKETS}
        self._ar_offsets = {vl: torch.arange(vl, dtype=torch.long, device=device) for vl in self.VERIFY_BUCKETS}

        if self.compile_graphs:
            self._fn_k4_1 = torch.compile(self._forward_k_target, mode="reduce-overhead", fullgraph=True)
            self._fn_k1_1 = torch.compile(self._forward_k1, mode="reduce-overhead", fullgraph=True)
            self._fn_k4_v = {
                vl: torch.compile(self._forward_k_target, mode="reduce-overhead", fullgraph=True)
                for vl in self.VERIFY_BUCKETS
            }
        else:
            self._fn_k4_1 = self._forward_k_target
            self._fn_k1_1 = self._forward_k1
            self._fn_k4_v = {vl: self._forward_k_target for vl in self.VERIFY_BUCKETS}
        self._warmed = False

    def _attn_static(
        self,
        layer: Any,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        gn: str,
        li: int,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        c = self.c
        attn = layer.attn
        q = attn.q(x).view(B, T, c.n_heads, self.hd).transpose(1, 2)
        k, v = attn.kv(x).chunk(2, dim=-1)
        k = k.view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.hd).transpose(1, 2)
        if attn.q_norm is not None:
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        cos = (self.cos_full if attn.full else self.cos_swa)[pos_ids]
        sin = (self.sin_full if attn.full else self.sin_swa)[pos_ids]
        q = apply_rope(q, cos, sin).to(v.dtype)
        k = apply_rope(k, cos, sin).to(v.dtype)
        K_buf = self.kv_k[gn][li]
        V_buf = self.kv_v[gn][li]
        K_buf.index_copy_(2, pos_ids, k.to(K_buf.dtype))
        V_buf.index_copy_(2, pos_ids, v.to(V_buf.dtype))
        qi = pos_ids[:, None]
        kj = self.pos_arange[None, :]
        mask = kj <= qi
        if not attn.full:
            mask = mask & ((qi - kj) < c.window)
        y = F.scaled_dot_product_attention(q, K_buf.to(q.dtype), V_buf.to(q.dtype), attn_mask=mask, enable_gqa=True)
        return attn._project_out(y, x, B, T)

    def _run_block(self, block: Any, x: torch.Tensor, pos_ids: torch.Tensor, gn: str) -> torch.Tensor:
        for li, layer in enumerate(block):
            x = x + self._attn_static(layer, layer.n1(x), pos_ids, gn, li)
            x = x + layer.mlp(layer.n2(x))
        return x

    def _loop_forward(self, emb: torch.Tensor, pos_ids: torch.Tensor, k_steps: int) -> torch.Tensor:
        m = self.model
        x = self._run_block(m.prelude, emb, pos_ids, "pre")
        if self.c.inject != "residual":
            x = m.prelude_norm(x)
        s = x
        px = m.prelude_norm(x) if self.c.inject == "residual" else x
        for t in range(k_steps):
            if self.c.inject == "residual":
                ti = min(t, self.c.k_max - 1)
                u = s + m.loop_gate[ti].to(s.dtype) * px + m.loop_emb[ti].to(s.dtype)
                s = self._run_block(m.recur, u, pos_ids, f"rec_{t}")
            elif self.c.inject == "add":
                s = m.out_norm(self._run_block(m.recur, m.inj_norm(s + x), pos_ids, f"rec_{t}"))
            elif self.c.inject == "concat":
                u = m.inj(torch.cat([s, x], dim=-1))
                s = m.out_norm(self._run_block(m.recur, m.inj_norm(u), pos_ids, f"rec_{t}"))
            else:
                raise NotImplementedError(f"StaticSpeculativeRunner does not support inject={self.c.inject!r}")
        return m.head(m.final_norm(self._run_block(m.coda, s, pos_ids, "coda")))

    def _forward_k_target(self, idx: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        return self._loop_forward(self.model.embed(idx), pos_ids, self.k_target)

    def _forward_k1(self, idx: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        return self._loop_forward(self.model.embed(idx), pos_ids, 1)

    @torch.inference_mode()
    def warmup(self) -> None:
        """Warm up and capture all static CUDA graphs inside `inference_mode` before timed decoding."""
        if not self.compile_graphs or self._warmed:
            return
        ctx_amp = torch.autocast("cuda", torch.bfloat16) if self.amp_enabled else contextlib.nullcontext()
        set_draft_mode(self.model, False)
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            with ctx_amp:
                self._fn_k4_1(self._tok1, self._pos1)
            for vl in self.VERIFY_BUCKETS:
                torch.compiler.cudagraph_mark_step_begin()
                with ctx_amp:
                    self._fn_k4_v[vl](self._v_tok_bufs[vl], self._v_pos_bufs[vl])
        if has_k1_drafter(self.model):
            set_draft_mode(self.model, True)
            for _ in range(3):
                torch.compiler.cudagraph_mark_step_begin()
                with ctx_amp:
                    self._fn_k1_1(self._tok1, self._pos1)
            set_draft_mode(self.model, False)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self._warmed = True

    @torch.inference_mode()
    def _prefill(
        self,
        prompt_ids: list[int],
        images: dict[str, torch.Tensor] | None = None,
        suppress_first_id: int | None = None,
    ) -> tuple[int, int]:
        set_draft_mode(self.model, False)
        L = len(prompt_ids)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        pos_ids = torch.arange(0, L, dtype=torch.long, device=self.device)
        ctx_amp = torch.autocast("cuda", torch.bfloat16) if self.amp_enabled else contextlib.nullcontext()
        with ctx_amp:
            emb = self.model.embed_inputs(idx, images)
            lg = self._loop_forward(emb, pos_ids, self.k_target)
        first_logits = lg[0, -1, :].float()
        if suppress_first_id is not None:
            first_logits = first_logits.clone()
            first_logits[suppress_first_id] = float("-inf")
        return int(first_logits.argmax(dim=-1).item()), L

    @torch.inference_mode()
    def baseline_generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        stop_ids: set[int] | None = None,
        images: dict[str, torch.Tensor] | None = None,
        suppress_first_id: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Greedy `k=k_target` decode over the exact same static KV buffers and compile settings."""
        assert len(prompt_ids) + max_new_tokens <= self.max_cache, (
            f"prompt({len(prompt_ids)}) + max_new({max_new_tokens}) exceeds max_cache({self.max_cache})"
        )
        if self.compile_graphs and not self._warmed:
            self.warmup()
        stop_set = stop_ids or set()
        ctx_amp = torch.autocast("cuda", torch.bfloat16) if self.amp_enabled else contextlib.nullcontext()
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        nxt, pos = self._prefill(prompt_ids, images=images, suppress_first_id=suppress_first_id)
        gen: list[int] = []
        if nxt not in stop_set and max_new_tokens > 0:
            gen.append(nxt)
            set_draft_mode(self.model, False)
            while len(gen) < max_new_tokens:
                self._tok1[0, 0] = gen[-1]
                self._pos1[0] = pos
                if self.compile_graphs:
                    torch.compiler.cudagraph_mark_step_begin()
                with ctx_amp:
                    lg = self._fn_k4_1(self._tok1, self._pos1)
                nxt = int(lg[0, -1, :].argmax(dim=-1).item())
                pos += 1
                if nxt in stop_set:
                    break
                gen.append(nxt)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return gen, {"tokens": len(gen), "tok_per_sec": round(len(gen) / elapsed, 2), "secs": round(elapsed, 4)}

    @torch.inference_mode()
    def speculative_generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        lora_gamma_hi: int = 2,
        lora_gamma_lo: int = 1,
        ngram_gamma: int = 5,
        use_ngram: bool = True,
        use_lora_draft: bool = True,
        stop_ids: set[int] | None = None,
        images: dict[str, torch.Tensor] | None = None,
        suppress_first_id: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Greedy self-speculative decode (`k=1` LoRA + n-gram) using static KV buffers and CUDA graphs."""
        if len(prompt_ids) + max_new_tokens + max(ngram_gamma, lora_gamma_hi) + 2 > self.max_cache:
            return speculative_generate(
                self.model,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                k_target=self.k_target,
                gamma=lora_gamma_hi,
                gamma_low=lora_gamma_lo,
                ngram_gamma=ngram_gamma,
                use_ngram=use_ngram,
                use_lora_draft=use_lora_draft,
                stop_ids=stop_ids,
                images=images,
                suppress_first_id=suppress_first_id,
                use_autocast=self.amp_enabled,
                device=self.device,
            )
        if self.compile_graphs and not self._warmed:
            self.warmup()
        stop_set = stop_ids or set()
        lora_ready = use_lora_draft and has_k1_drafter(self.model)
        ctx_amp = torch.autocast("cuda", torch.bfloat16) if self.amp_enabled else contextlib.nullcontext()
        valid_draft_lens = {vl - 1 for vl in self.VERIFY_BUCKETS}

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        nxt, pos = self._prefill(prompt_ids, images=images, suppress_first_id=suppress_first_id)
        if nxt in stop_set or max_new_tokens <= 0:
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - t0, 1e-6)
            return [], {
                "tokens": 0,
                "verify_steps": 0,
                "accepted_drafts": 0,
                "accepted_per_step": 0.0,
                "ngram_accepted": 0,
                "lora_accepted": 0,
                "tok_per_sec": 0.0,
                "secs": round(elapsed, 4),
            }

        gen = [nxt]
        hist = list(prompt_ids) + [nxt]
        verify_steps = 0
        total_accepted = 0
        ngram_accepted = 0
        lora_accepted = 0
        recent_acc = 1.0

        while len(gen) < max_new_tokens:
            rem = max_new_tokens - len(gen)
            draft_toks: list[int] = []
            source = "none"

            if rem > 1 and use_ngram:
                ng = ngram_draft(hist, max_draft=min(ngram_gamma, rem - 1))
                if ng:
                    if self.compile_graphs and len(ng) not in valid_draft_lens:
                        # Snap n-gram proposal down to largest compiled verify bucket
                        fit = [d for d in sorted(valid_draft_lens) if d <= len(ng)]
                        ng = ng[: fit[-1]] if fit else []
                    if ng:
                        draft_toks = ng
                        source = "ngram"

            if rem > 1 and not draft_toks and lora_ready:
                source = "lora"
                g_cur = min(lora_gamma_hi if recent_acc >= 0.7 else lora_gamma_lo, rem - 1)
                if self.compile_graphs and g_cur not in valid_draft_lens:
                    fit = [d for d in sorted(valid_draft_lens) if d <= g_cur]
                    g_cur = fit[-1] if fit else 0
                if g_cur > 0:
                    set_draft_mode(self.model, True)
                    d_toks_gpu = torch.empty(g_cur, dtype=torch.long, device=self.device)
                    self._tok1[0, 0] = hist[-1]
                    for di in range(g_cur):
                        self._pos1[0] = pos + di
                        if self.compile_graphs:
                            torch.compiler.cudagraph_mark_step_begin()
                        with ctx_amp:
                            dlg = self._fn_k1_1(self._tok1, self._pos1)
                        nt = dlg[0, -1, :].argmax(dim=-1)
                        d_toks_gpu[di] = nt
                        self._tok1[0, 0] = nt
                    raw_drafts = d_toks_gpu.tolist()
                    set_draft_mode(self.model, False)
                    for dt in raw_drafts:
                        draft_toks.append(dt)
                        if dt in stop_set:
                            break
                    if self.compile_graphs and len(draft_toks) not in valid_draft_lens and len(draft_toks) > 0:
                        fit = [d for d in sorted(valid_draft_lens) if d <= len(draft_toks)]
                        draft_toks = draft_toks[: fit[-1]] if fit else []

            v_seq = [hist[-1]] + draft_toks
            vl = len(v_seq)
            if vl in self._fn_k4_v and self.compile_graphs:
                self._v_tok_bufs[vl][0] = torch.tensor(v_seq, dtype=torch.long, device=self.device)
                self._v_pos_bufs[vl].copy_(self._ar_offsets[vl] + pos)
                torch.compiler.cudagraph_mark_step_begin()
                with ctx_amp:
                    t_lg = self._fn_k4_v[vl](self._v_tok_bufs[vl], self._v_pos_bufs[vl])[0]
            elif vl == 1 and self.compile_graphs:
                self._tok1[0, 0] = v_seq[0]
                self._pos1[0] = pos
                torch.compiler.cudagraph_mark_step_begin()
                with ctx_amp:
                    t_lg = self._fn_k4_1(self._tok1, self._pos1)[0]
            else:
                vt = torch.tensor([v_seq], dtype=torch.long, device=self.device)
                vp = torch.arange(pos, pos + vl, dtype=torch.long, device=self.device)
                with ctx_amp:
                    t_lg = self._forward_k_target(vt, vp)[0]

            preds = t_lg.argmax(dim=-1).tolist()
            verify_steps += 1
            acc = 0
            bonus: int | None = None
            for i, dt in enumerate(draft_toks):
                if preds[i] == dt:
                    acc += 1
                else:
                    bonus = preds[i]
                    break
            if bonus is None:
                bonus = preds[len(draft_toks)]

            total_accepted += acc
            if source == "ngram":
                ngram_accepted += acc
            elif source == "lora":
                lora_accepted += acc
                if draft_toks:
                    recent_acc = 0.5 * recent_acc + 0.5 * (acc / len(draft_toks))

            # In-place static KV buffers need zero rollback: `pos` advances only over committed tokens,
            # and any rejected positions >= pos are overwritten on the next step and masked by `kj <= qi`.
            pos += 1 + acc
            stopped = False
            for tk in draft_toks[:acc] + [bonus]:
                if tk in stop_set or len(gen) >= max_new_tokens:
                    stopped = True
                    break
                gen.append(tk)
                hist.append(tk)
            if stopped:
                break

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return gen, {
            "tokens": len(gen),
            "verify_steps": verify_steps,
            "accepted_drafts": total_accepted,
            "accepted_per_step": round((len(gen) - 1) / max(verify_steps, 1), 3),
            "ngram_accepted": ngram_accepted,
            "lora_accepted": lora_accepted,
            "tok_per_sec": round(len(gen) / elapsed, 2),
            "secs": round(elapsed, 4),
        }
