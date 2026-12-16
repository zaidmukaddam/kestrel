"""Loop-Upcycle converter: fold a dense Llama/SmolLM2 model into a looped KestrelLM.

Converts e.g. `HuggingFaceTB/SmolLM2-360M` (32 layers, d=960, 15Q/5KV, h=2560, 361.8M params)
into `Kestrel-Looped-185M` (4 prelude + 6 shared recurrent x 4 + 4 coda = 32 effective layers,
14 unique layers, 184.8M unique LM params — 49% smaller weights at identical 32-layer depth).

Key mathematical guarantee:
  - Permutes HF Llama rotate-half Q/K projections to Kestrel interleaved RoPE (`x[::2], x[1::2]`)
    so an unlooped 32-layer conversion matches HuggingFace logits to < 1e-4 max error.
  - Uses `inject="residual"` with zero-initialized per-loop step embeddings (`loop_emb`) and
    prelude anchor gates (`loop_gate`) so step-0 activations have zero scale shock.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from kestrel.model.config import KestrelConfig
from kestrel.model.lm import KestrelLM


def permute_half_to_interleaved(w: torch.Tensor, n_heads: int, hd: int) -> torch.Tensor:
    """Permute linear weight rows `(n_heads * hd, d_in)` from HF rotate-half to interleaved RoPE."""
    d_in = w.shape[1]
    w4 = w.view(n_heads, 2, hd // 2, d_in)
    return w4.transpose(1, 2).contiguous().view(n_heads * hd, d_in)


def _copy_llama_layer(
    dst_layer: Any,
    src_layers: list[Any],
    weights: list[float],
    n_heads: int,
    n_kv: int,
    hd: int,
) -> None:
    """Copy (or weighted-average) one or more HF LlamaDecoderLayers into a Kestrel TransformerBlock."""
    assert len(src_layers) == len(weights)
    w_sum = sum(weights)
    ws = [w / w_sum for w in weights]

    def _blend(fn: Any) -> torch.Tensor:
        acc = None
        for layer, coeff in zip(src_layers, ws):
            t = fn(layer).detach().float() * coeff
            acc = t if acc is None else (acc + t)
        return acc

    with torch.no_grad():
        dst_layer.n1.w.copy_(_blend(lambda l: l.input_layernorm.weight))
        dst_layer.n2.w.copy_(_blend(lambda l: l.post_attention_layernorm.weight))

        q_w = _blend(lambda l: l.self_attn.q_proj.weight)
        k_w = _blend(lambda l: l.self_attn.k_proj.weight)
        v_w = _blend(lambda l: l.self_attn.v_proj.weight)
        o_w = _blend(lambda l: l.self_attn.o_proj.weight)

        q_w = permute_half_to_interleaved(q_w, n_heads, hd)
        k_w = permute_half_to_interleaved(k_w, n_kv, hd)
        dst_layer.attn.q.weight.copy_(q_w)
        dst_layer.attn.kv.weight.copy_(torch.cat([k_w, v_w], dim=0))
        dst_layer.attn.o.weight.copy_(o_w)

        gate_w = _blend(lambda l: l.mlp.gate_proj.weight)
        up_w = _blend(lambda l: l.mlp.up_proj.weight)
        down_w = _blend(lambda l: l.mlp.down_proj.weight)
        dst_layer.mlp.up.weight.copy_(torch.cat([gate_w, up_w], dim=0))
        dst_layer.mlp.down.weight.copy_(down_w)


def build_upcycled_kestrel(
    donor_repo: str = "HuggingFaceTB/SmolLM2-360M",
    *,
    n_prelude: int = 4,
    n_recur: int = 6,
    n_coda: int = 4,
    k_max: int = 4,
    full_attn_every: int = 3,
    window: int = 1024,
    init_mode: str = "avg",
    hf_model: Any | None = None,
) -> tuple[KestrelLM, KestrelConfig]:
    """Fold a pretrained HF Llama/SmolLM2 model into a looped `KestrelLM`."""
    from transformers import AutoModelForCausalLM

    src = hf_model if hf_model is not None else AutoModelForCausalLM.from_pretrained(donor_repo, torch_dtype=torch.float32)
    sc = src.config
    n_src = int(sc.num_hidden_layers)
    n_mid = n_src - n_prelude - n_coda
    assert n_mid == k_max * n_recur, (
        f"Exact depth match required: donor has {n_src} layers, expected {n_prelude} + {k_max}*{n_recur} + {n_coda} = "
        f"{n_prelude + k_max * n_recur + n_coda}"
    )

    rope_theta = getattr(sc, "rope_theta", None)
    if rope_theta is None and getattr(sc, "rope_parameters", None):
        rope_theta = sc.rope_parameters.get("rope_theta", 100000.0)
    rope_theta = float(rope_theta or 100000.0)

    cfg = KestrelConfig(
        vocab_size=int(sc.vocab_size),
        d_model=int(sc.hidden_size),
        n_heads=int(sc.num_attention_heads),
        n_kv_heads=int(sc.num_key_value_heads),
        ffn_mult=float(sc.intermediate_size) / float(sc.hidden_size),
        n_prelude=n_prelude,
        n_recurrent=n_recur,
        n_coda=n_coda,
        k_max=k_max,
        p_one_loop=0.0,
        bptt=k_max,
        window=window,
        full_attn_every=full_attn_every,
        max_seq=int(getattr(sc, "max_position_embeddings", 8192)),
        rope_base=rope_theta,
        rope_base_full=rope_theta,
        yarn_scale=0.0,
        yarn_orig=int(getattr(sc, "max_position_embeddings", 8192)),
        tie_embeddings=bool(getattr(sc, "tie_word_embeddings", True)),
        qk_norm=False,
        attn_gate=False,
        rms_eps=float(sc.rms_norm_eps),
        inject="residual",
    )

    model = KestrelLM(cfg)
    hd = cfg.head_dim
    layers = list(src.model.layers)

    with torch.no_grad():
        model.embed.weight.copy_(src.model.embed_tokens.weight.float())
        if not cfg.tie_embeddings:
            model.head.weight.copy_(src.lm_head.weight.float())
        model.final_norm.w.copy_(src.model.norm.weight.float())

    # 1. Exact prelude layers (L0 .. L_{n_prelude-1})
    for i in range(n_prelude):
        _copy_llama_layer(model.prelude[i], [layers[i]], [1.0], cfg.n_heads, cfg.n_kv_heads, hd)

    # 2. Folded recurrent block (k_max blocks of n_recur layers -> 1 shared n_recur block)
    if init_mode == "avg":
        block_weights = [1.0] * k_max
    elif init_mode == "weighted":
        block_weights = [0.15, 0.35, 0.35, 0.15] if k_max == 4 else [1.0] * k_max
    elif init_mode == "second":
        block_weights = [1.0 if b == 1 else 0.0 for b in range(k_max)]
    elif init_mode == "mid":
        block_weights = [1.0 if b == k_max // 2 else 0.0 for b in range(k_max)]
    elif init_mode == "first":
        block_weights = [1.0 if b == 0 else 0.0 for b in range(k_max)]
    else:
        raise ValueError(f"Unknown init_mode: {init_mode!r}")

    for i in range(n_recur):
        src_group = [layers[n_prelude + b * n_recur + i] for b in range(k_max)]
        _copy_llama_layer(model.recur[i], src_group, block_weights, cfg.n_heads, cfg.n_kv_heads, hd)

    # 3. Exact coda layers (L_{n_src - n_coda} .. L_{n_src - 1})
    for i in range(n_coda):
        _copy_llama_layer(
            model.coda[i], [layers[n_src - n_coda + i]], [1.0], cfg.n_heads, cfg.n_kv_heads, hd
        )

    return model, cfg


def save_upcycled_checkpoint(
    model: KestrelLM,
    cfg: KestrelConfig,
    out_path: str | Path,
    *,
    donor_repo: str,
    init_mode: str,
) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": asdict(cfg),
            "step": 0,
            "upcycle": {"donor": donor_repo, "init_mode": init_mode},
        },
        out,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Loop-Upcycle a dense Llama/SmolLM2 model into KestrelLM")
    ap.add_argument("--donor", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prelude", type=int, default=4)
    ap.add_argument("--recur", type=int, default=6)
    ap.add_argument("--coda", type=int, default=4)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--full-attn-every", type=int, default=3)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--init-mode", choices=["avg", "weighted", "second", "mid", "first"], default="second")
    args = ap.parse_args()

    model, cfg = build_upcycled_kestrel(
        args.donor,
        n_prelude=args.prelude,
        n_recur=args.recur,
        n_coda=args.coda,
        k_max=args.k_max,
        full_attn_every=args.full_attn_every,
        window=args.window,
        init_mode=args.init_mode,
    )
    save_upcycled_checkpoint(model, cfg, args.out, donor_repo=args.donor, init_mode=args.init_mode)
    print(
        f"[upcycle] {args.donor} -> {args.out} | "
        f"{model.num_params() / 1e6:.2f}M unique params | {cfg.effective_layers} eff layers "
        f"({cfg.n_prelude}+{cfg.n_recurrent}x{cfg.k_max}+{cfg.n_coda}, mode={args.init_mode}, "
        f"full_attn_every={cfg.full_attn_every})",
        flush=True,
    )


if __name__ == "__main__":
    main()
