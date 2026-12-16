"""Checkpoint loading and config reconstruction helpers for Kestrel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from kestrel.model.config import KestrelConfig
from kestrel.model.lm import KestrelLM


def strip_orig_mod(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remove `._orig_mod.` prefixes added by `torch.compile`."""
    return {k.replace("._orig_mod.", "."): v for k, v in state_dict.items()}


def config_from_args(args: dict[str, Any], overrides: dict[str, Any] | None = None) -> KestrelConfig:
    """Reconstruct a `KestrelConfig` from saved training CLI args or a serialized KestrelConfig dict."""
    if "n_heads" in args and "n_prelude" in args:
        cfg = dict(args)
        if overrides:
            cfg.update(overrides)
        return KestrelConfig(**cfg)

    kw_raw = args.get("k_weights") or ""
    kw = [x for x in kw_raw.split(",") if x]
    k_max = args.get("fixed_k") or (len(kw) if kw else args["k_max"])

    cfg: dict[str, Any] = {
        "d_model": args["d_model"],
        "n_heads": args["heads"],
        "n_kv_heads": args["kv"],
        "n_prelude": args["prelude"],
        "n_recurrent": args["recur"],
        "n_coda": args["coda"],
        "k_max": k_max,
        "p_one_loop": args.get("p_one", 0.10),
        "bptt": args.get("bptt") or k_max,
        "full_attn_every": args.get("full_attn_every", 4),
        "qk_norm": not args.get("no_qk_norm", False),
        "attn_gate": not args.get("no_attn_gate", False) if "no_attn_gate" in args else args.get("attn_gate", True),
        "per_head_gate": bool(args.get("per_head_gate", False)),
        "partial_rope_full": float(args.get("partial_rope_full", 1.0)),
        "rms_eps": args.get("rms_eps", 1e-6),
        "inject": args.get("inject", "add"),
        "per_pass_attn": bool(args.get("per_pass_attn", False)),
        "window": args.get("window", 1024),
        "max_seq": args.get("seq", 4096),
    }
    for opt_key in ("vocab_size", "rope_base", "vision_shuffle", "image_token_id"):
        if opt_key in args and args[opt_key] is not None:
            cfg[opt_key] = args[opt_key]
    if args.get("vision"):
        cfg["vision"] = args["vision"]
    if args.get("rope_full"):
        cfg["rope_base_full"] = args["rope_full"]
    if args.get("yarn"):
        cfg["yarn_scale"] = args["yarn"]
        cfg["yarn_orig"] = args.get("yarn_orig", 4096)
    if overrides:
        cfg.update(overrides)
    return KestrelConfig(**cfg)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    overrides: dict[str, Any] | None = None,
) -> KestrelLM:
    """Load a single-GPU `ckpt.pt` or FSDP DCP directory into an eval-mode `KestrelLM`."""
    p = Path(path)
    if p.is_dir():
        if (p / "latest").exists():
            p = p / "ckpt" / (p / "latest").read_text().strip()
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        consolidated = p / "consolidated.pt"
        if not consolidated.exists():
            dcp_to_torch_save(str(p), str(consolidated))
        sd = torch.load(consolidated, weights_only=False)["model"]
        with open(p / "meta.json") as f:
            args = json.load(f)["args"]
    else:
        state = torch.load(p, weights_only=False, map_location="cpu")
        sd = state["model"]
        args = state["config"]

    merged_overrides = {"max_seq": 10**7, **(overrides or {})}
    model = KestrelLM(config_from_args(args, overrides=merged_overrides))
    model.load_state_dict(strip_orig_mod(sd))
    return model.to(device).eval()
