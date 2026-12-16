"""Shared training utilities for single-GPU and FSDP2 Kestrel training."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from kestrel.model.checkpoint import config_from_args, strip_orig_mod
from kestrel.model.config import KestrelConfig


def add_common_args(
    ap: argparse.ArgumentParser,
    *,
    default_d_model: int = 512,
    default_heads: int = 8,
    default_kv: int = 2,
    default_prelude: int = 2,
    default_recur: int = 4,
    default_coda: int = 2,
    default_bptt: int = 1,
    default_k_weights: str = "",
    default_seq: int = 1024,
    default_batch: int = 256,
    default_micro: int = 32,
    default_total_tokens: float = 2e9,
    default_yarn_orig: int = 4096,
    default_vision_frac: float = 0.3,
    default_lr: float = 3e-3,
    default_warmup: int = 300,
    default_log_every: int = 20,
    default_eval_every: int = 500,
    default_ckpt_every: int = 500,
) -> argparse.ArgumentParser:
    """Register CLI arguments shared across single-GPU and FSDP2 trainers."""
    # Run & data
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix", default="", help="JSON file with pretrain / anneal weights")

    # Model architecture
    ap.add_argument("--d-model", type=int, default=default_d_model)
    ap.add_argument("--heads", type=int, default=default_heads)
    ap.add_argument("--kv", type=int, default=default_kv)
    ap.add_argument("--prelude", type=int, default=default_prelude)
    ap.add_argument("--recur", type=int, default=default_recur)
    ap.add_argument("--coda", type=int, default=default_coda)
    ap.add_argument("--full-attn-every", type=int, default=4, help="every Nth layer uses full attention")
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--p-one", type=float, default=0.10)
    ap.add_argument("--bptt", type=int, default=default_bptt)
    ap.add_argument("--inject", default="add")
    ap.add_argument("--per-pass-attn", action="store_true", help="untie Q/K/V/O + norms per pass, share SwiGLU MLPs")
    ap.add_argument("--no-qk-norm", action="store_true")
    ap.add_argument("--no-attn-gate", action="store_true")
    ap.add_argument("--per-head-gate", action="store_true", help="lightweight per-head sigmoid attention gate (LFM3)")
    ap.add_argument("--partial-rope-full", type=float, default=1.0, help="partial RoPE fraction on full-attn layers (e.g. 0.5)")
    ap.add_argument("--rms-eps", type=float, default=1e-6)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--rope-base", type=float, default=10000.0)
    ap.add_argument("--k-weights", default=default_k_weights, help="comma weights for k=1..len(w), e.g. 1,1,0,8")
    ap.add_argument("--fixed-k", type=int, default=0, help="always run fixed k loops")
    ap.add_argument("--staged", type=float, default=0.0, help="run k=1 until this fraction of training")
    ap.add_argument("--eval-k", default="1,2,4")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=default_seq)
    ap.add_argument("--batch", type=int, default=default_batch, help="global sequences per step")
    ap.add_argument("--micro", type=int, default=default_micro, help="sequences per GPU per micro-step")
    ap.add_argument("--total-tokens", type=float, default=default_total_tokens)

    # Long-context & stage chaining
    ap.add_argument("--docs", action="store_true", help="DocMix document-masked long-context sequences")
    ap.add_argument("--long-frac", type=float, default=0.4, help="share of sequences from long sources")
    ap.add_argument("--long-sources", default="", help="comma list of long sources (default: prep.LONG)")
    ap.add_argument("--rope-full", type=float, default=0.0, help="RoPE base for full-attention layers")
    ap.add_argument("--yarn", type=float, default=0.0, help="YaRN scale for full-attention layers")
    ap.add_argument("--yarn-orig", type=int, default=default_yarn_orig, help="base context before extension")
    ap.add_argument("--act-ckpt", action="store_true", help="recompute layer activations in backward")
    ap.add_argument("--init-from", default="", help="initialize weights from a prior checkpoint")

    # Vision
    ap.add_argument("--vision", default="", help="siglip2 | patch")
    ap.add_argument("--vision-data", default="", help="vision_prep vclean directory")
    ap.add_argument("--vision-sources", default="", help="optional comma list of vclean sources to include")
    ap.add_argument("--vision-frac", type=float, default=default_vision_frac)
    ap.add_argument("--tokenizer", default="", help="tokenizer.json path")
    ap.add_argument("--freeze-vision", action="store_true")
    ap.add_argument("--vision-assistant-only", action="store_true")
    ap.add_argument("--anyres-tiles", type=int, default=1, help="AnyRes dynamic multi-tile max crops (1=off, 4=up to 1+4 tiles)")
    ap.add_argument("--vision-shuffle", type=int, default=4, help="Pixel shuffle factor (4=64 tok/tile, 2=256 tok/tile)")
    ap.add_argument("--image-token-id", type=int, default=4, help="Special token ID for <|image|>")

    # Chat / Reasoning / Agentic SFT (Stage 4)
    ap.add_argument("--sft-data", default="", help="prep clean directory containing SFT parquet sources")
    ap.add_argument("--sft-sources", default="", help="optional comma list of SFT sources (default: all SFT dirs)")
    ap.add_argument("--sft-replay-frac", type=float, default=0.05, help="text pretrain replay share during SFT")
    ap.add_argument("--compile", action="store_true", help="torch.compile each transformer layer")

    # Optimization & logging
    ap.add_argument("--lr", type=float, default=default_lr)
    ap.add_argument("--min-lr-frac", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=default_warmup)
    ap.add_argument("--decay", type=float, default=0.2, help="WSD linear decay tail fraction")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=default_log_every)
    ap.add_argument("--eval-every", type=int, default=default_eval_every)
    ap.add_argument("--ckpt-every", type=int, default=default_ckpt_every)
    ap.add_argument("--max-steps", type=int, default=0, help="optional early stop for tests")

    # Downstream benchmarks
    ap.add_argument("--bench-every", type=int, default=0)
    ap.add_argument("--bench-dir", default="/opt/dlami/nvme/evaldata/bench")
    ap.add_argument("--bench-n", type=int, default=500)
    ap.add_argument(
        "--bench-tasks",
        default="hellaswag,arc_easy,arc_challenge,winogrande,openbookqa,boolq,commonsense_qa,mmlu",
    )
    return ap


def build_model_config(args: argparse.Namespace) -> KestrelConfig:
    """Build a `KestrelConfig` from parsed training CLI arguments."""
    return config_from_args(vars(args))


def parse_k_weights(raw: str) -> list[float] | None:
    return [float(x) for x in raw.split(",")] if raw else None


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Split trainable parameters into weight-decay and no-decay AdamW groups."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "embed" in name or name.endswith(("depth_q", ".pos")):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def wsd_lr(
    step: int,
    lr: float,
    warmup: int,
    decay_start: int,
    total_steps: int,
    min_lr_frac: float,
) -> float:
    """Warmup-Stable-Decay learning rate schedule."""
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step < decay_start:
        return lr
    frac = (total_steps - step) / max(1, total_steps - decay_start)
    return lr * (min_lr_frac + (1.0 - min_lr_frac) * max(0.0, frac))


def eval_k_schedule(fixed_k: int, eval_k_csv: str) -> list[int]:
    """Return sorted list of loop depths `k` to evaluate."""
    if fixed_k == 1:
        return [1]
    ks = {int(x) for x in eval_k_csv.split(",")}
    if fixed_k:
        ks.add(fixed_k)
    return sorted(ks)


def is_vision_microstep(seed: int, step: int, micro_idx: int, enabled: bool, vision_frac: float) -> bool:
    """Deterministic vision-vs-text routing identical across all ranks."""
    if not enabled:
        return False
    return random.Random(seed * 7_919 + step * 1_009 + micro_idx).random() < vision_frac


def pick_microstep_stream(
    seed: int,
    step: int,
    micro_idx: int,
    has_vision: bool,
    vision_frac: float,
    has_sft: bool,
    sft_replay_frac: float,
) -> str:
    """Deterministically route a micro-step to `'vision'`, `'sft'`, or `'text'` across ranks."""
    u = random.Random(seed * 7_919 + step * 1_009 + micro_idx).random()
    if has_vision and u < vision_frac:
        return "vision"
    if has_sft:
        if u < vision_frac + sft_replay_frac:
            return "text"
        return "sft"
    return "text"


def move_batch_to_device(batch: tuple[Any, ...], device: str | torch.device) -> tuple[Any, ...]:
    """Transfer a `(x, y[, seg[, images]])` batch tuple to `device` with non_blocking=True."""
    out: list[Any] = []
    for item in batch:
        if isinstance(item, dict):
            out.append({k: v.to(device, non_blocking=True) for k, v in item.items()})
        elif item is None:
            out.append(None)
        else:
            out.append(item.to(device, non_blocking=True))
    return tuple(out)


def load_weights_into_model(model: nn.Module, path: str | Path, device: str | torch.device) -> str:
    """Load weights from `ckpt.pt` into `model`, handling compiled/uncompiled key prefixes cleanly."""
    state = torch.load(path, map_location=device, weights_only=False)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    cur_keys = set(model.state_dict().keys())
    has_cur_orig = any("._orig_mod." in k for k in cur_keys)
    has_sd_orig = any("._orig_mod." in k for k in sd)

    if has_cur_orig and not has_sd_orig:
        target = {k.replace("._orig_mod.", "."): k for k in cur_keys}
        sd = {target[k]: v for k, v in sd.items() if k in target}
    elif not has_cur_orig and has_sd_orig:
        sd = strip_orig_mod(sd)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"init_from {path}: missing={missing}, unexpected={unexpected}", flush=True)
    return str(path)


def compile_layers(model: Any) -> None:
    """Compile each transformer layer individually (k varies across steps)."""
    torch._dynamo.config.recompile_limit = 64
    for block in (model.prelude, model.recur, model.coda):
        for layer in block:
            layer.compile()
    if getattr(model, "recur_pass_attn", None) is not None:
        for pass_block in model.recur_pass_attn:
            for layer in pass_block:
                layer.compile()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record to a `.jsonl` log file."""
    line = json.dumps(record)
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")
