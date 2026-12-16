"""KestrelLM — from-scratch recurrent-depth decoder LM and vision-language model.

Architecture:
    prelude (unique layers) -> shared recurrent block looped k times -> coda (unique layers) -> LM head

    x   = prelude_norm(prelude(embed_inputs(tokens, images)))
    s_0 = x
    u_t = inj_norm(inject(s_{t-1}, x))
    s_t = out_norm(R(u_t))
    logits = head(final_norm(coda(s_k)))
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from kestrel.model.attention import RMSNorm, doc_masks, make_block, make_pass_attn_block
from kestrel.model.config import KestrelConfig


class KestrelLM(nn.Module):
    """Recurrent-depth hybrid-attention language and vision-language model."""

    act_ckpt: bool = False  # Enable gradient checkpointing per layer for long context

    def __init__(self, c: KestrelConfig) -> None:
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        self.prelude = make_block(c, c.n_prelude)
        self.recur = make_block(c, c.n_recurrent)
        self.recur_pass_attn = (
            nn.ModuleList(make_pass_attn_block(c, c.n_recurrent) for _ in range(max(0, c.k_max - 1)))
            if c.per_pass_attn
            else None
        )
        self.coda = make_block(c, c.n_coda)

        self.prelude_norm = RMSNorm(c.d_model, eps=c.rms_eps)
        self.inj_norm = RMSNorm(c.d_model, eps=c.rms_eps)

        if c.inject == "concat":
            self.inj = nn.Linear(2 * c.d_model, c.d_model, bias=False)
        elif c.inject == "depth":
            self.depth_q = nn.Parameter(torch.zeros(c.k_max, c.d_model))
            self.depth_norm = nn.ModuleList(RMSNorm(c.d_model, eps=c.rms_eps) for _ in range(c.k_max))
        elif c.inject == "residual":
            # Zero-init per-loop step conditioning + prelude anchor gate for smooth Loop-Upcycling
            self.loop_gate = nn.Parameter(torch.zeros(c.k_max))
            self.loop_emb = nn.Parameter(torch.zeros(c.k_max, c.d_model))

        self.out_norm = RMSNorm(c.d_model, eps=c.rms_eps)

        if c.vision:
            from kestrel.model.vision import VisionTower

            self.vision = VisionTower(c)

        self.final_norm = RMSNorm(c.d_model, eps=c.rms_eps)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.head.weight = self.embed.weight

        self.loop_norms: list[torch.Tensor] = []
        self._init_weights()

    def _init_weights(self) -> None:
        c = self.c
        for name, module in self.named_modules():
            if not name.startswith("vision.enc") and not list(module.children()):
                self._init(module)

        eff_layers = c.effective_layers
        resid_std = 0.02 / math.sqrt(2 * eff_layers)
        for name, param in self.named_parameters():
            if name.endswith(("o.weight", "down.weight")):
                nn.init.normal_(param, std=resid_std)

        if c.inject == "concat":
            with torch.no_grad():
                eye = torch.eye(c.d_model)
                self.inj.weight.copy_(torch.cat([eye, eye], dim=1))

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def sample_k(self) -> int:
        if random.random() < self.c.p_one_loop:
            return 1
        return random.randint(1, self.c.k_max)

    def _run(
        self,
        block: nn.ModuleList,
        h: torch.Tensor,
        pos0: int,
        caches: list[dict[str, torch.Tensor]] | None,
        masks: dict[bool, Any] | None = None,
        commit: bool = True,
        pad_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for i, layer in enumerate(block):
            if self.act_ckpt and self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(layer, h, pos0, None, masks, use_reentrant=False)
            else:
                layer_cache = None if caches is None else caches[i]
                h = layer(h, pos0, layer_cache, masks, commit=commit, pad_lens=pad_lens)
        return h

    def _run_recur_pass(
        self,
        pass_idx: int,
        h: torch.Tensor,
        pos0: int,
        caches: list[dict[str, torch.Tensor]] | None,
        masks: dict[bool, Any] | None = None,
        commit: bool = True,
        pad_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.recur_pass_attn is None or pass_idx == 0:
            return self._run(self.recur, h, pos0, caches, masks, commit=commit, pad_lens=pad_lens)
        pass_block = self.recur_pass_attn[min(pass_idx, self.c.k_max - 1) - 1]
        for i, (pass_attn, shared_layer) in enumerate(zip(pass_block, self.recur)):
            if self.act_ckpt and self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(
                    pass_attn, h, shared_layer.mlp, pos0, None, masks, use_reentrant=False
                )
            else:
                layer_cache = None if caches is None else caches[i]
                h = pass_attn(h, shared_layer.mlp, pos0, layer_cache, masks, commit=commit, pad_lens=pad_lens)
        return h

    def _chunked_loss(self, h: torch.Tensor, targets: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        """Compute mean cross-entropy without materializing full (B*T, vocab) logits."""
        h_flat = h.flatten(0, 1)
        t_flat = targets.flatten()

        def _ce(hh: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(self.head(hh).float(), tt, ignore_index=-1, reduction="sum")

        if torch.is_grad_enabled():
            total = sum(
                torch.utils.checkpoint.checkpoint(
                    _ce,
                    h_flat[i : i + chunk],
                    t_flat[i : i + chunk],
                    use_reentrant=False,
                )
                for i in range(0, len(t_flat), chunk)
            )
        else:
            total = sum(_ce(h_flat[i : i + chunk], t_flat[i : i + chunk]) for i in range(0, len(t_flat), chunk))

        return total / (t_flat != -1).sum().clamp(min=1)

    def _loop(
        self,
        x: torch.Tensor,
        k: int,
        pos0: int = 0,
        caches: dict[str, list[dict[str, torch.Tensor]]] | list[dict[str, torch.Tensor]] | None = None,
        keep_first: bool = False,
        masks: dict[bool, Any] | None = None,
        pad_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        s = x
        s1: torch.Tensor | None = None
        self.loop_norms = []
        n_nograd = max(0, k - self.c.bptt) if self.training else 0
        history: list[torch.Tensor] = []

        for t in range(k):
            if t < n_nograd or not self.training:
                ctx = torch.no_grad()
            else:
                ctx = torch.enable_grad()

            # Exact per-loop KV cache: each loop t reads and writes its own (K_t, V_t)
            # so cached decoding is 100% bit-exact with full-sequence recomputation at any k!
            if isinstance(caches, dict):
                ti_c = min(t, self.c.k_max - 1)
                loop_caches = caches.get(f"rec_{ti_c}")
                commit_t = True
            else:
                loop_caches = caches
                commit_t = (t == k - 1)

            prev = s
            with ctx:
                if self.c.inject == "residual":
                    ti = min(t, self.c.k_max - 1)
                    u = s + self.loop_gate[ti].to(s.dtype) * self.prelude_norm(x) + self.loop_emb[ti].to(s.dtype)
                    s = self._run_recur_pass(t, u, pos0, loop_caches, masks, commit=commit_t, pad_lens=pad_lens)
                else:
                    if self.c.inject == "add":
                        u = s + x
                    elif self.c.inject == "concat":
                        u = self.inj(torch.cat([s, x], dim=-1))
                    else:
                        ti = min(t, self.c.k_max - 1)
                        values = torch.stack([x] + history[-self.c.depth_window :])
                        weights = (
                            (self.depth_norm[ti](values) * self.depth_q[ti])
                            .sum(-1)
                            .float()
                            .softmax(0)
                            .to(values.dtype)
                        )
                        u = (weights.unsqueeze(-1) * values).sum(0)

                    s = self.out_norm(
                        self._run_recur_pass(
                            t, self.inj_norm(u), pos0, loop_caches, masks, commit=commit_t, pad_lens=pad_lens
                        )
                    )

            if t < n_nograd:
                s = s.detach()
            history.append(s)
            self.loop_norms.append((s.detach() - prev.detach()).float().norm(dim=-1).mean())
            if keep_first and t == 0:
                s1 = s

        return s, s1

    def logits_from(
        self,
        s: torch.Tensor,
        pos0: int = 0,
        caches: list[dict[str, torch.Tensor]] | None = None,
        masks: dict[bool, Any] | None = None,
        pad_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.head(self.final_norm(self._run(self.coda, s, pos0, caches, masks, pad_lens=pad_lens)))

    def embed_inputs(
        self,
        idx: torch.Tensor,
        images: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Embed tokens and scatter projected image features into `<|image|>` slots."""
        emb = self.embed(idx)
        if images is None:
            return emb
        img_feats = self.vision(**images).to(emb.dtype).flatten(0, 1)
        slots = idx == self.c.image_token_id
        assert int(slots.sum()) == img_feats.shape[0], (
            f"{int(slots.sum())} image slots for {img_feats.shape[0]} image tokens"
        )
        return emb.masked_scatter(slots.unsqueeze(-1), img_feats)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        k: int | None = None,
        seg: torch.Tensor | None = None,
        images: dict[str, torch.Tensor] | None = None,
        pos0: int = 0,
        caches: dict[str, list[dict[str, torch.Tensor]]] | None = None,
        pad_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        k = k or (self.sample_k() if self.training else self.c.k_max)
        masks = None if seg is None else doc_masks(seg, self.c.window)

        if targets is not None and self.c.vision:
            targets = targets.masked_fill(targets == self.c.image_token_id, -1)

        cp = None if caches is None else caches["pre"]
        cr = None if caches is None else (caches if "rec_0" in caches else caches.get("rec"))
        cc = None if caches is None else caches["coda"]

        x = self._run(self.prelude, self.embed_inputs(idx, images), pos0, cp, masks, pad_lens=pad_lens)
        if self.c.inject != "residual":
            x = self.prelude_norm(x)
        s, _ = self._loop(x, k, pos0=pos0, caches=cr, masks=masks, pad_lens=pad_lens)

        if targets is None:
            return self.logits_from(s, pos0=pos0, caches=cc, masks=masks, pad_lens=pad_lens), None, k

        h = self.final_norm(self._run(self.coda, s, pos0, cc, masks, pad_lens=pad_lens))
        if h.shape[0] * h.shape[1] > 8192:
            return None, self._chunked_loss(h, targets), k

        logits = self.head(h)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), ignore_index=-1)
        return logits, loss, k

    def new_caches(self) -> dict[str, list[dict[str, torch.Tensor]]]:
        """Allocate fresh per-layer, per-loop KV caches for prelude, recurrent core (loops 0..k_max-1), and coda."""
        c = self.c
        out: dict[str, list[dict[str, torch.Tensor]]] = {
            "pre": [{} for _ in range(c.n_prelude)],
            "coda": [{} for _ in range(c.n_coda)],
            "coda1": [{} for _ in range(c.n_coda)],
        }
        for t in range(c.k_max):
            out[f"rec_{t}"] = [{} for _ in range(c.n_recurrent)]
        return out

    @staticmethod
    def truncate_caches(caches: dict[str, list[dict[str, torch.Tensor]]], new_len: int) -> None:
        """Roll back KV caches to `new_len` tokens (used for lossless speculative rollback).

        Note: SWA layers hold at most `window` tokens; callers pass the exact prior cache length
        or snapshot lengths via `snapshot_cache_lens`.
        """
        for group in caches.values():
            for layer_cache in group:
                if "k" in layer_cache and layer_cache["k"].shape[2] > new_len:
                    layer_cache["k"] = layer_cache["k"][:, :, :new_len]
                    layer_cache["v"] = layer_cache["v"][:, :, :new_len]

    @staticmethod
    def clone_caches(caches: dict[str, list[dict[str, torch.Tensor]]]) -> dict[str, list[dict[str, torch.Tensor]]]:
        """Shallow-copy cache dicts (tensors are immutable across cat/slice, so rollback is O(layers) zero-copy!)."""
        return {
            name: [dict(lc) for lc in group]
            for name, group in caches.items()
        }

    @torch.no_grad()
    def loopcd_logits(
        self,
        idx: torch.Tensor,
        k: int = 4,
        pos0: int = 0,
        caches: dict[str, list[dict[str, torch.Tensor]]] | None = None,
        images: dict[str, torch.Tensor] | None = None,
        loopcd_w: float = 0.5,
    ) -> torch.Tensor:
        """Compute LoopCD contrastive logits `z_k + w * (z_k - z_1)` using `k=1` LoRA drafter if attached."""
        cp = None if caches is None else caches["pre"]
        cr = None if caches is None else (caches if "rec_0" in caches else caches.get("rec"))
        cc = None if caches is None else caches["coda"]
        cc1 = None if caches is None else caches["coda1"]

        x = self._run(self.prelude, self.embed_inputs(idx, images), pos0, cp)
        if self.c.inject != "residual":
            x = self.prelude_norm(x)
        s, s1 = self._loop(x, k, pos0=pos0, caches=cr, keep_first=True)
        logits_k = self.logits_from(s, pos0=pos0, caches=cc).float()
        if k <= 1 or s1 is None:
            return logits_k

        # If a k=1 LoRA drafter is attached, compute coherent k=1 coda logits under draft mode.
        from kestrel.model.drafter import draft_mode, has_k1_drafter

        if has_k1_drafter(self):
            with draft_mode(self):
                logits_1 = self.logits_from(s1, pos0=pos0, caches=cc1).float()
        else:
            logits_1 = self.logits_from(s1, pos0=pos0, caches=cc1).float()

        top2 = logits_k[:, -1].softmax(-1).topk(2, dim=-1).values
        w = (loopcd_w * (1.0 - (top2[:, 0] - top2[:, 1]))).clamp(max=loopcd_w)[:, None, None]
        return logits_k + w * (logits_k - logits_1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def _last_logits(
        self,
        s: torch.Tensor,
        pos: int,
        caches: list[dict[str, torch.Tensor]],
        masks: dict[bool, Any] | None = None,
    ) -> torch.Tensor:
        return self.head(self.final_norm(self._run(self.coda, s, pos, caches, masks)[:, -1:]))[:, -1].float()

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new: int = 64,
        k: int | None = None,
        temperature: float = 0.8,
        loopcd_w: float = 0.0,
        w_max: float | None = None,
        stop: Sequence[int] | set[int] = (),
        images: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Autoregressive decoding with last-loop KV cache and optional LoopCD contrastive logits."""
        self.eval()
        c = self.c
        k = k or c.k_max
        wm = loopcd_w if w_max is None else w_max

        cp = [{} for _ in range(c.n_prelude)]
        cr = {f"rec_{t}": [{} for _ in range(c.n_recurrent)] for t in range(max(k, c.k_max))}
        cc = [{} for _ in range(c.n_coda)]
        cc1 = [{} for _ in range(c.n_coda)] if loopcd_w > 0 else None

        pos = 0
        inp = idx
        for _ in range(max_new):
            step_images = images if pos == 0 else None
            x = self._run(self.prelude, self.embed_inputs(inp, step_images), pos, cp)
            if self.c.inject != "residual":
                x = self.prelude_norm(x)
            s, s1 = self._loop(x, k, pos, cr, keep_first=(loopcd_w > 0))
            logits = self._last_logits(s, pos, cc)

            if loopcd_w > 0 and k > 1 and s1 is not None and cc1 is not None:
                logits_1 = self._last_logits(s1, pos, cc1)
                top2 = logits.softmax(-1).topk(2, dim=-1).values
                w = (wm * (1.0 - (top2[:, 0] - top2[:, 1]))).clamp(max=loopcd_w)[:, None]
                logits = logits + w * (logits - logits_1)

            if temperature > 0:
                nxt = torch.multinomial((logits / temperature).softmax(-1), num_samples=1)
            else:
                nxt = logits.argmax(dim=-1, keepdim=True)

            pos += inp.shape[1]
            inp = nxt
            idx = torch.cat([idx, nxt], dim=1)
            if stop and idx.shape[0] == 1 and int(nxt) in stop:
                break

        return idx


# Backward-compatible alias
LoopedLM = KestrelLM


def _smoke_test() -> None:
    torch.manual_seed(0)
    cfg = KestrelConfig(
        vocab_size=512,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        n_prelude=2,
        n_recurrent=2,
        n_coda=2,
        window=16,
        max_seq=128,
    )
    model = KestrelLM(cfg)
    print(f"params: {model.num_params() / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
    data = torch.randint(0, 512, (64, 65))
    data[:, 1::2] = data[:, 0:-1:2]

    for step in range(150):
        batch = data[torch.randint(0, 64, (16,))]
        model.train()
        _, loss, k = model(batch[:, :-1], batch[:, 1:])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} k={k} loss {loss.item():.3f}")

    model.eval()
    for kk in (1, 2, 4):
        _, loss, _ = model(data[:, :-1], data[:, 1:], k=kk)
        print(f"eval k={kk} loss {loss.item():.3f}")

    prompt = data[:2, :20]
    for kk in (1, 3):
        gen = model.generate(prompt, max_new=8, k=kk, temperature=0)
        ref = prompt
        for _ in range(8):
            logits, _, _ = model(ref, k=kk)
            ref = torch.cat([ref, logits[:, -1].argmax(dim=-1, keepdim=True)], dim=1)
        agree = (gen[:, 20:] == ref[:, 20:]).float().mean().item()
        if kk == 1:
            assert agree == 1.0, f"k=1 cached decode diverged: {agree}"
        print(f"k={kk}: cached decode vs full recompute token agreement {agree:.2f}")

    print("LoopCD sample:", model.generate(prompt, max_new=8, k=4, temperature=0, loopcd_w=0.5).shape)
    default_model = KestrelLM(KestrelConfig())
    print(f"default config unique params: {default_model.num_params() / 1e6:.0f}M")


if __name__ == "__main__":
    _smoke_test()
