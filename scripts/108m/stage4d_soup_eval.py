#!/usr/bin/env python3
"""Weight-space Model Soup (0.5 * Stage 4b + 0.5 * Stage 4d) + 100% Full-Split 4x VQA Eval.

Interpolates model weights between Stage 4b (strong AI2D 51.55% + Stage 4a chat/tool SFT)
and Stage 4d (strong Stage 4c OCR/Chart/DocVQA + Open-SWE-Traces 16K agentic trajectories),
evaluates on all 11,937 official VQA items (--anyres-tiles 6), and uploads to Hugging Face.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    assert token, "HF_TOKEN env var required"
    src_repo = os.environ.get("KESTREL_HF_REPO", "")
    if not src_repo:
        raise SystemExit("Set KESTREL_HF_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)")
    alpha = float(os.environ.get("SOUP_ALPHA", "0.5"))
    anyres_tiles = int(os.environ.get("ANYRES_TILES", "6"))

    work = Path("/content/kestrel_work")
    code_dir = Path("/content/kestrel")
    ckpt_4b = work / "init" / "ckpt.pt"
    ckpt_4d = work / "M4_108M_stage4d_swe_vlm" / "ckpt.pt"
    tok_dst = work / "init" / "tokenizer.json"
    out_dir = work / "M4_108M_kestrel_soup"
    out_dir.mkdir(parents=True, exist_ok=True)
    soup_ckpt = out_dir / "ckpt.pt"

    assert ckpt_4b.exists() and ckpt_4d.exists(), f"Missing inputs: {ckpt_4b.exists()}, {ckpt_4d.exists()}"

    log(f"=== [1/3] Building Model Soup: {1 - alpha:.2f} * Stage4b + {alpha:.2f} * Stage4d ===")
    a = torch.load(ckpt_4b, map_location="cpu", weights_only=False)
    b = torch.load(ckpt_4d, map_location="cpu", weights_only=False)
    sd_a = a["model"]
    sd_b = b["model"]
    soup_sd = {}
    for k, va in sd_a.items():
        vb = sd_b[k]
        if va.is_floating_point():
            soup_sd[k] = ((1.0 - alpha) * va.float() + alpha * vb.float()).to(va.dtype)
        else:
            soup_sd[k] = vb.clone()

    # Save inference-clean checkpoint (preserves config & metadata, drops heavy optimizer state)
    out_obj = {
        "model": soup_sd,
        "config": b.get("config", a.get("config")),
        "soup": {"alpha": alpha, "a": "M4_108M_stage4b_anyres", "b": "M4_108M_stage4d_swe_vlm"},
        "step": b.get("step", 0),
    }
    torch.save(out_obj, soup_ckpt)
    log(f"Saved soup checkpoint {soup_ckpt} ({soup_ckpt.stat().st_size / 1e6:.1f} MB)")

    log(f"=== [2/3] Running 100% Full-Split 4x VQA on Model Soup (--anyres-tiles {anyres_tiles}) ===")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code_dir)
    vqa_out = out_dir / "vqa_soup.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kestrel.eval.post_sft_eval",
            "--ckpt",
            str(soup_ckpt),
            "--tokenizer",
            str(tok_dst),
            "--out",
            str(vqa_out),
            "--k",
            "4",
            "--anyres-tiles",
            str(anyres_tiles),
            "--skip-gsm8k",
            "--skip-when2call",
            "--vqa-n",
            "0",
        ],
        cwd=str(code_dir),
        env=env,
        check=True,
    )
    log(f"Model Soup VQA Results:\n{vqa_out.read_text()}")

    log(f"=== [3/3] Uploading Model Soup checkpoint & VQA JSON to {src_repo} ===")
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo="looped-slm/m4-108m/runs/M4_108M_kestrel_soup",
        repo_id=src_repo,
        repo_type="model",
        commit_message=f"Kestrel Model Soup ({1-alpha:.2f}*4b + {alpha:.2f}*4d) + full 11,937 VQA",
    )
    (out_dir / ".soup_done").write_text("done\n")
    log("=== MODEL SOUP COMPLETE & UPLOADED TO HF ===")


if __name__ == "__main__":
    main()
