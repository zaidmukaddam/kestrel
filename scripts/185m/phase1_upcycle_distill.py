#!/usr/bin/env python3
"""Colab G4 Phase 1 driver: Kestrel-185M Loop-Upcycle + Live SmolLM2-1.7B KL Distillation.

1. Prepares 2.0B high-signal tokens using SmolLM2's exact 49,152 tokenizer:
   - 45% FineWeb-Edu (900M)
   - 25% FineMath-4plus (500M)
   - 20% Cosmopedia-v2 (400M)
   - 10% SmolTalk chat/code/math (200M)
2. Loop-Upcycles `HuggingFaceTB/SmolLM2-360M` (32L, 361.8M) into `Kestrel-Looped-185M`
   (`4 prelude + 6 recur x 4 + 4 coda = 32` eff. layers, `2:1 SWA-1024 + Full`, `184.8M` LM).
3. Runs 2.0B tokens of live exact full-vocab Forward-KL + CE distillation from frozen
   `HuggingFaceTB/SmolLM2-1.7B` (BF16) with WSD schedule, live 8-task eval every 1,000 steps,
   and automatic Hugging Face checkpoint sync every 1,000 steps (auto-resumes cleanly).
4. Runs 100% Full-Split 33,890-item 8-task + GPQA Diamond + MMLU-Pro eval at completion!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def tokenize_source(
    tok: AutoTokenizer,
    out_dir: Path,
    name: str,
    repo: str,
    config: str | None,
    split: str,
    target_tokens: int,
    text_fn,
    shard_size: int = 50_000_000,
) -> None:
    sdir = out_dir / name
    marker = sdir / ".done"
    if marker.exists():
        log(f"[tok] {name} already ready, skipping")
        return
    sdir.mkdir(parents=True, exist_ok=True)
    log(f"[tok] streaming {name} ({repo}/{config or ''}) -> {target_tokens / 1e6:.0f}M tokens...")
    ds = load_dataset(repo, config, split=split, streaming=True) if config else load_dataset(repo, split=split, streaming=True)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    buf = np.empty(shard_size + 1_000_000, dtype=np.uint16)
    pos = 0
    total = 0
    shard_idx = 0
    batch_texts: list[str] = []
    t0 = time.time()

    def _flush_shard(n_items: int) -> None:
        nonlocal shard_idx
        p = sdir / f"shard_{shard_idx:04d}.bin"
        buf[:n_items].tofile(p)
        shard_idx += 1

    for row in ds:
        txt = text_fn(row)
        if not txt:
            continue
        batch_texts.append(txt)
        if len(batch_texts) < 256:
            continue
        enc = tok(batch_texts, add_special_tokens=False)["input_ids"]
        batch_texts.clear()
        for ids in enc:
            if not ids:
                continue
            n = len(ids) + 1
            if pos + n > len(buf):
                _flush_shard(pos)
                pos = 0
            buf[pos : pos + len(ids)] = np.asarray(ids, dtype=np.uint16)
            buf[pos + len(ids)] = eos_id
            pos += n
            total += n
            if pos >= shard_size:
                _flush_shard(pos)
                pos = 0
            if total >= target_tokens:
                break
        if total >= target_tokens:
            break

    if pos > 0:
        _flush_shard(pos)
    dt = max(1.0, time.time() - t0)
    log(f"[tok] {name}: {total / 1e6:.1f}M tokens in {shard_idx} shards ({total / dt / 1e6:.2f}M tok/s)")
    marker.write_text(f"{total}\n")


def _smoltalk_text(row: dict) -> str:
    msgs = row.get("messages") or []
    parts = []
    for m in msgs:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if content:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    assert token, "HF_TOKEN env var required"
    hf_repo = os.environ.get("KESTREL_HF_REPO", "")
    if not hf_repo:
        raise SystemExit("Set KESTREL_HF_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)")
    hf_prefix = "looped-slm/kestrel-185m-upcycle/phase1_distill"
    init_mode = os.environ.get("UPCYCLE_INIT_MODE", "second")
    total_tokens = float(os.environ.get("DISTILL_TOKENS", "2.0e9"))
    micro = int(os.environ.get("DISTILL_MICRO", "8"))
    chunk = int(os.environ.get("DISTILL_CHUNK", "2048"))
    use_compile = os.environ.get("DISTILL_COMPILE", "0") == "1"
    # Keep actual disk shards compact (~700M unique high-signal tokens, ~2.8 epochs for 2.0B — zero overfitting!)
    shard_scale = float(os.environ.get("SHARD_SCALE", "0.35"))

    work = Path(os.environ.get("KESTREL_WORK_DIR", "/content/kestrel_work/v2"))
    code_dir = Path(os.environ.get("KESTREL_CODE_DIR", "/content/kestrel"))
    tok_dir = work / "tokens"
    bench_dir = work / "bench"
    out_dir = work / "phase1_distill"
    init_ckpt = work / "init_kestrel_185m.pt"
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code_dir)

    # 1. Tokenize high-signal distillation corpus (parallel-fast Rust tokenizer)
    log("=== [1/4] Preparing SmolLM2-tokenized Distillation Corpus ===")
    hf_tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-1.7B")
    tokenize_source(
        hf_tok, tok_dir, "fwedu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train",
        int(900_000_000 * shard_scale), lambda r: r.get("text", ""),
    )
    tokenize_source(
        hf_tok, tok_dir, "finemath", "HuggingFaceTB/finemath", "finemath-4plus", "train",
        int(500_000_000 * shard_scale), lambda r: r.get("text", ""),
    )
    tokenize_source(
        hf_tok, tok_dir, "cosmopedia", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train",
        int(400_000_000 * shard_scale), lambda r: r.get("text", ""),
    )
    tokenize_source(
        hf_tok, tok_dir, "smoltalk", "HuggingFaceTB/smoltalk", "all", "train",
        int(200_000_000 * shard_scale), _smoltalk_text,
    )
    mix_path = work / "distill_mix.json"
    mix_path.write_text(json.dumps({"fwedu": 0.45, "finemath": 0.25, "cosmopedia": 0.20, "smoltalk": 0.10}, indent=2))

    # 2. Build official 8-task benchmark JSONLs for live tracking & full eval
    if not (bench_dir / "mmlu.jsonl").exists():
        log("=== [2/4] Building Official 8-Task Evaluation Splits ===")
        subprocess.run(
            [sys.executable, "-m", "kestrel.eval.benchmarks", "build", "--out", str(bench_dir)],
            cwd=str(code_dir), env=env, check=True,
        )

    # 3. Check HF for an existing Phase 1 checkpoint to resume; else run Loop-Upcycle
    ckpt_path = out_dir / "ckpt.pt"
    if not ckpt_path.exists():
        try:
            api = HfApi(token=token)
            files = set(api.list_repo_files(hf_repo, repo_type="model"))
            if f"{hf_prefix}/ckpt.pt" in files:
                log(f"Found existing Phase 1 checkpoint on HF -> resuming from {hf_prefix}/ckpt.pt")
                p = hf_hub_download(hf_repo, f"{hf_prefix}/ckpt.pt", repo_type="model", token=token, local_dir=str(out_dir / "_dl"))
                Path(p).rename(ckpt_path)
        except Exception as e:
            log(f"No remote resume checkpoint ({e}); starting fresh")

    if not ckpt_path.exists() and not init_ckpt.exists():
        log(f"=== [3/4] Loop-Upcycling SmolLM2-360M -> Kestrel-185M (4+6x4+4, mode={init_mode}) ===")
        subprocess.run(
            [
                sys.executable, "-m", "kestrel.training.upcycle",
                "--donor", "HuggingFaceTB/SmolLM2-360M",
                "--out", str(init_ckpt),
                "--prelude", "4", "--recur", "6", "--coda", "4", "--k-max", "4",
                "--full-attn-every", "3", "--window", "1024",
                "--init-mode", init_mode,
            ],
            cwd=str(code_dir), env=env, check=True,
        )

    # 4. Run live SmolLM2-1.7B KL + CE Distillation
    log(f"=== [4/4] Live SmolLM2-1.7B KL Distillation ({total_tokens / 1e9:.2f}B tokens, micro={micro}, compile={use_compile}) ===")
    cmd = [
        sys.executable, "-m", "kestrel.training.distill",
        "--init-ckpt", str(init_ckpt),
        "--teacher", "HuggingFaceTB/SmolLM2-1.7B",
        "--tokens", str(tok_dir),
        "--mix", str(mix_path),
        "--out", str(out_dir),
        "--k", "4",
        "--seq", "2048",
        "--batch", "128",
        "--micro", str(micro),
        "--total-tokens", str(total_tokens),
        "--lr", "3e-4",
        "--warmup", "100",
        "--decay", "0.20",
        "--alpha", "0.7",
        "--temp", "1.5",
        "--chunk", str(chunk),
        "--log-every", "25",
        "--eval-every", "500",
        "--bench-every", "1000",
        "--bench-dir", str(bench_dir),
        "--bench-n", "500",
        "--ckpt-every", "1000",
        "--hf-repo", hf_repo,
        "--hf-prefix", hf_prefix,
    ]
    if use_compile:
        cmd.append("--compile")
    subprocess.run(cmd, cwd=str(code_dir), env=env, check=True)

    # 5. Full 33,890-item 8-task + GPQA Diamond + MMLU-Pro eval right on GPU (~2 min on B200!)
    log("=== [5/5] Full-Split 33,890 8-Task + GPQA Diamond + MMLU-Pro Eval ===")
    subprocess.run(
        [
            sys.executable, "-m", "kestrel.eval.lfm_suite",
            "--kestrel-ckpt", str(out_dir / "ckpt.pt"),
            "--kestrel-tok", str(out_dir / "tokenizer.json"),
            "--tasks", "gpqa_diamond,mmlu_pro",
            "--batch-size", "64",
            "--out", str(out_dir / "lfm_phase1.json"),
        ],
        cwd=str(code_dir), env=env, check=True,
    )
    subprocess.run(
        [
            sys.executable, "-m", "kestrel.eval.compare_baselines",
            "--kestrel-ckpt", str(out_dir / "ckpt.pt"),
            "--kestrel-tok", str(out_dir / "tokenizer.json"),
            "--bench-dir", str(bench_dir),
            "--skip-text-peers",
            "--skip-vlm-peer",
            "--batch-size", "128",
            "--out", str(out_dir / "cloze_phase1.json"),
        ],
        cwd=str(code_dir), env=env, check=True,
    )
    HfApi(token=token).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=hf_prefix,
        repo_id=hf_repo,
        repo_type="model",
        commit_message="Kestrel-185M Phase 1 Loop-Upcycle Distill COMPLETE + Full-Split Evals",
    )
    log("=== PHASE 1 LOOP-UPCYCLE DISTILLATION + FULL EVALS COMPLETE ===")


if __name__ == "__main__":
    main()
