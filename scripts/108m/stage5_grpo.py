#!/usr/bin/env python3
"""Colab Stage 5 driver: GRPO RLVR (verifiable GSM8K) on top of the best Kestrel VLM checkpoint.

1. Automatically picks the higher-mean VQA checkpoint between Stage 4d and the 4b/4d Model Soup.
2. Runs 150 steps of from-scratch GRPO RLVR (`16 prompts x 8 rollouts = 128 rollouts/step`,
   19,200 verifiable GSM8K rollouts, frozen SigLIP 2, KL beta=0.02, anti-repetition reward).
3. Evaluates 100% Full-Split GSM8K (`1,319` test items across `none` and `low` effort) +
   re-distills the synced `3.94 MB` `k = 1` LoRA drafter on top of the GRPO checkpoint.
4. Uploads `M4_108M_stage5_grpo/{ckpt.pt, drafter_k1_lora.pt, drafter_bench.json, log.jsonl, gsm8k_grpo.json}`
   to Hugging Face.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    log(f"RUN: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def vqa_mean(path: Path) -> float:
    if not path.exists():
        return -1.0
    d = json.loads(path.read_text()).get("vqa", {})
    vals = [v["acc"] for v in d.values() if isinstance(v, dict) and "acc" in v]
    return sum(vals) / len(vals) if vals else -1.0


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    assert token, "HF_TOKEN env var required"
    src_repo = os.environ.get("KESTREL_HF_REPO", "")
    if not src_repo:
        raise SystemExit("Set KESTREL_HF_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)")
    steps = int(os.environ.get("GRPO_STEPS", "150"))

    work = Path("/content/kestrel_work")
    code_dir = Path("/content/kestrel")
    tok_dst = work / "init" / "tokenizer.json"
    tok_dir = work / "tokens"
    sft_dir = work / "sft_clean"
    out_dir = work / "M4_108M_stage5_grpo"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick higher VQA mean between 4b/4d Model Soup and Stage 4d
    soup_ckpt = work / "M4_108M_kestrel_soup" / "ckpt.pt"
    s4d_ckpt = work / "M4_108M_stage4d_swe_vlm" / "ckpt.pt"
    m_soup = vqa_mean(work / "M4_108M_kestrel_soup" / "vqa_soup.json")
    m_4d = vqa_mean(work / "M4_108M_stage4d_swe_vlm" / "vqa_stage4d.json")
    if soup_ckpt.exists() and m_soup >= m_4d:
        init_ckpt = soup_ckpt
        log(f"Selected Model Soup as Stage 5 GRPO init (VQA mean {m_soup:.2f}% vs 4d {m_4d:.2f}%)")
    else:
        init_ckpt = s4d_ckpt
        log(f"Selected Stage 4d as Stage 5 GRPO init (VQA mean {m_4d:.2f}% vs soup {m_soup:.2f}%)")
    assert init_ckpt.exists(), f"Missing init checkpoint {init_ckpt}"

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code_dir)

    # 1. Stage 5 GRPO RLVR (150 steps x 128 rollouts = 19,200 GSM8K rollouts)
    log(f"=== [1/4] Stage 5 GRPO RLVR ({steps} steps, 16x8=128 rollouts/step, KL beta=0.02) ===")
    run(
        [
            sys.executable,
            "-m",
            "kestrel.training.train_grpo",
            "--ckpt",
            str(init_ckpt),
            "--tokenizer",
            str(tok_dst),
            "--out",
            str(out_dir),
            "--k",
            "4",
            "--reasoning",
            "low",
            "--steps",
            str(steps),
            "--prompts-per-step",
            "16",
            "--group-size",
            "8",
            "--micro",
            "8",
            "--max-new",
            "384",
            "--lr",
            "5e-6",
            "--kl-beta",
            "0.02",
            "--save-every",
            "50",
        ],
        cwd=code_dir,
        env=env,
    )

    # 2. 100% Full-Split GSM8K evaluation (`1,319` test items across all 4 efforts, B=128)
    log("=== [2/4] 100% Full-Split GSM8K Evaluation (1,319 x 4 efforts, B=128) ===")
    gsm_out = out_dir / "gsm8k_grpo.json"
    run(
        [
            sys.executable,
            "-m",
            "kestrel.eval.post_sft_eval",
            "--ckpt",
            str(out_dir / "ckpt.pt"),
            "--tokenizer",
            str(tok_dst),
            "--out",
            str(gsm_out),
            "--k",
            "4",
            "--skip-vqa",
            "--skip-when2call",
            "--batch-size",
            "128",
            "--gsm8k-n",
            "0",
        ],
        cwd=code_dir,
        env=env,
    )
    log(f"Stage 5 GRPO GSM8K Results:\n{gsm_out.read_text()}")

    # 3. Re-distill synced 3.94 MB k=1 LoRA drafter on top of Stage 5 GRPO checkpoint
    log("=== [3/4] Syncing 3.94 MB k=1 LoRA Drafter on Stage 5 GRPO checkpoint ===")
    mix_path = work / "mix_fwedu.json"
    mix_path.write_text(json.dumps({"pretrain": {"fwedu": 1.0}}, indent=2))
    run(
        [
            sys.executable,
            "-m",
            "kestrel.training.train_drafter",
            "--ckpt",
            str(out_dir / "ckpt.pt"),
            "--tokenizer",
            str(tok_dst),
            "--tokens",
            str(tok_dir),
            "--mix",
            str(mix_path),
            "--sft-data",
            str(sft_dir),
            "--out-dir",
            str(out_dir),
            "--steps",
            "400",
            "--seq",
            "2048",
            "--batch",
            "16",
            "--micro",
            "4",
            "--rank",
            "16",
            "--lr",
            "3e-4",
        ],
        cwd=code_dir,
        env=env,
    )

    # 4. Upload Stage 5 GRPO artifacts to HF
    log(f"=== [4/4] Uploading Stage 5 GRPO artifacts to {src_repo} ===")
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo="looped-slm/m4-108m/runs/M4_108M_stage5_grpo",
        repo_id=src_repo,
        repo_type="model",
        commit_message="Stage 5 GRPO RLVR (verifiable GSM8K) + full 1,319 GSM8K eval + synced k=1 drafter",
    )
    (out_dir / ".grpo_done").write_text("done\n")
    log("=== STAGE 5 GRPO COMPLETE & UPLOADED TO HF ===")


if __name__ == "__main__":
    main()
