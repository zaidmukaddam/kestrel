#!/usr/bin/env python3
"""Colab Stage 4d driver: Long-Context Agentic SWE Polish (nvidia/Open-SWE-Traces v2.0) + Vision/Text Replay.

Runs directly on top of the Stage 4c checkpoint on the Colab G4 (98 GB Blackwell):
1. Streams `resolved == 1` trajectories from `nvidia/Open-SWE-Traces` v2.0 across
   `claudecode`, `opencode`, `minisweagent`, `openhands`, and `sweagent`, formatting
   `reasoning_content` -> `<think>`, `tool_calls` -> `<tool_call>`, `tools` -> `<tools>`
   with calibrated `Reasoning: low | medium | high` system directives.
2. Trains Stage 4d (`M4_108M_stage4d_swe_vlm`) at `seq_len = 16,384` with:
   - 65% Open-SWE-Traces (`ChatMix`, assistant-only loss)
   - 25% Stage 4c AnyRes Vision replay (`the_cauldron`, `--anyres-tiles 6`)
   - 10% FineWeb-Edu base text replay
3. Re-distills the 3.94 MB `k = 1` LoRA drafter on top of the final Stage 4d checkpoint.
4. Evaluates full 11,937-item 4x VQA and uploads everything to Hugging Face.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    log(f"RUN: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def pick_effort(think_chars: int) -> str:
    if think_chars <= 0:
        return "none"
    if think_chars <= 1000:
        return "low"
    if think_chars <= 3500:
        return "medium"
    return "high"


def format_swe_trajectory(row: dict) -> str | None:
    if row.get("resolved") != 1:
        return None
    msgs = row.get("messages") or []
    if len(msgs) < 3:
        return None

    # Compute median/mean reasoning length across assistant turns to calibrate effort tag
    think_lens = [len(str(m.get("reasoning_content") or "").strip()) for m in msgs if m.get("role") == "assistant"]
    max_think = max(think_lens) if think_lens else 0
    effort = pick_effort(max_think)

    sys_parts = [f"Reasoning: {effort}"]
    raw_sys = [str(m.get("content") or "").strip() for m in msgs if m.get("role") == "system" and m.get("content")]
    if raw_sys:
        sys_parts.append(raw_sys[0][:2000])

    tools = row.get("tools") or []
    if tools:
        tool_lines = [t if isinstance(t, str) else json.dumps(t, ensure_ascii=False) for t in tools[:16]]
        sys_parts.append("<tools>\n" + "\n".join(tool_lines) + "\n</tools>")

    chunks = [f"<|im_start|>system\n" + "\n".join(sys_parts) + "<|im_end|>\n"]
    has_asst = False
    for m in msgs:
        role = str(m.get("role") or "").strip()
        if role == "system":
            continue
        if role == "assistant":
            body_parts = []
            rc = str(m.get("reasoning_content") or "").strip()
            if rc:
                body_parts.append(f"<think>\n{rc}\n</think>")
            content = str(m.get("content") or "").strip()
            if content:
                body_parts.append(content)
            tcs = m.get("tool_calls") or []
            for tc in tcs:
                if isinstance(tc, str):
                    body_parts.append(f"<tool_call>{tc}</tool_call>")
                else:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict):
                        payload = {"name": fn.get("name"), "arguments": fn.get("arguments")}
                    else:
                        payload = tc
                    body_parts.append(f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>")
            if not body_parts:
                continue
            chunks.append("<|im_start|>assistant\n" + "\n".join(body_parts) + "<|im_end|>\n")
            has_asst = True
        else:
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            # Truncate huge terminal stdout blobs so full multi-turn trajectories fit inside 16K
            if role == "tool" and len(content) > 3000:
                content = content[:1800] + "\n...[truncated]...\n" + content[-900:]
            chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if not has_asst:
        return None
    full = "".join(chunks)
    # Keep trajectories that fit comfortably inside 16K context (~56K chars max)
    if len(full) > 56000:
        return None
    return full


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    assert token, "HF_TOKEN env var is required"

    src_repo = os.environ.get("KESTREL_HF_REPO", "")
    if not src_repo:
        raise SystemExit("Set KESTREL_HF_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)")
    anyres_tiles = int(os.environ.get("ANYRES_TILES", "6"))
    total_tokens = os.environ.get("TOTAL_TOKENS", "0.10e9")
    per_split_cap = int(os.environ.get("SWE_PER_SPLIT", "800"))

    work = Path("/content/kestrel_work")
    code_dir = Path("/content/kestrel")
    tok_dst = work / "init" / "tokenizer.json"
    tok_dir = work / "tokens"
    vclean = work / "vclean"
    sft_dir = work / "sft_clean"
    init_ckpt = work / "M4_108M_stage4c_ocr_vqa" / "ckpt.pt"
    run_dir = work / "M4_108M_stage4d_swe_vlm"
    run_dir.mkdir(parents=True, exist_ok=True)
    sft_dir.mkdir(parents=True, exist_ok=True)

    assert init_ckpt.exists(), f"Stage 4c checkpoint not found yet at {init_ckpt}"

    # 1. Stream resolved==1 trajectories from nvidia/Open-SWE-Traces v2.0 across all 5 harnesses
    log(f"=== [1/4] Streaming nvidia/Open-SWE-Traces v2.0 (resolved==1, cap {per_split_cap}/split) ===")
    from datasets import load_dataset
    from huggingface_hub import HfApi

    splits = ["claudecode", "opencode", "minisweagent", "openhands", "sweagent"]
    schema = pa.schema([("text", pa.string()), ("h", pa.uint64())])
    built_sources: list[str] = []

    for sp in splits:
        src_name = f"sft_swe_{sp}"
        out_s = sft_dir / src_name
        if (out_s / "00000.parquet").exists():
            log(f"[skip] {src_name} already built")
            built_sources.append(src_name)
            continue
        out_s.mkdir(parents=True, exist_ok=True)
        log(f"Streaming Open-SWE-Traces v2.0 :: {sp} ...")
        ds = load_dataset("nvidia/Open-SWE-Traces", "v2.0", split=sp, streaming=True)
        texts: list[str] = []
        hashes: list[int] = []
        seen = 0
        for row in ds:
            seen += 1
            txt = format_swe_trajectory(row)
            if txt is None:
                continue
            h = int.from_bytes(hashlib.blake2b(txt.encode("utf-8"), digest_size=8).digest(), "little")
            texts.append(txt)
            hashes.append(h)
            if len(texts) >= per_split_cap or seen >= per_split_cap * 12:
                break
        if texts:
            pq.write_table(
                pa.table({"text": texts, "h": pa.array(hashes, pa.uint64())}, schema=schema),
                out_s / "00000.parquet",
            )
            (out_s / "files.json").write_text(json.dumps(["00000.parquet"]))
            built_sources.append(src_name)
            log(f"  -> {src_name}: kept {len(texts)} resolved trajectories (scanned {seen})")
        else:
            log(f"  -> {src_name}: 0 matched, skipping")

    assert built_sources, "No Open-SWE-Traces splits built!"

    # 2. Train Stage 4d at seq=16384 (65% Open-SWE-Traces + 25% AnyRes Vision replay + 10% Text replay)
    log(f"=== [2/4] Training Stage 4d Long-Context Agentic SWE + Vision Replay ({total_tokens} tok @ 16K) ===")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code_dir)
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    v_sources = "docvqa,infographic_vqa,chartqa,textvqa,st_vqa,ocrvqa,rendered_text,ai2d,plotqa,dvqa,tabmwp"
    run(
        [
            sys.executable,
            "-m",
            "kestrel.training.train",
            "--name",
            "M4_108M_stage4d_swe_vlm",
            "--tokens",
            str(tok_dir),
            "--out",
            str(run_dir),
            "--init-from",
            str(init_ckpt),
            "--tokenizer",
            str(tok_dst),
            "--sft-data",
            str(sft_dir),
            "--sft-sources",
            ",".join(built_sources),
            "--sft-replay-frac",
            "0.10",
            "--vision",
            "siglip2",
            "--vision-data",
            str(vclean),
            "--vision-sources",
            v_sources,
            "--vision-frac",
            "0.25",
            "--vision-assistant-only",
            "--anyres-tiles",
            str(anyres_tiles),
            "--d-model",
            "768",
            "--heads",
            "12",
            "--kv",
            "4",
            "--prelude",
            "3",
            "--recur",
            "6",
            "--coda",
            "3",
            "--full-attn-every",
            "3",
            "--fixed-k",
            "4",
            "--bptt",
            "4",
            "--inject",
            "add",
            "--seq",
            "16384",
            "--window",
            "1024",
            "--rope-full",
            "500000",
            "--yarn",
            "64",
            "--yarn-orig",
            "4096",
            "--batch",
            "32",
            "--micro",
            "1",
            "--act-ckpt",
            "--total-tokens",
            total_tokens,
            "--lr",
            "2e-5",
            "--min-lr-frac",
            "0.0",
            "--warmup",
            "20",
            "--decay",
            "0.30",
            "--eval-every",
            "60",
            "--ckpt-every",
            "60",
            "--eval-k",
            "4",
        ],
        cwd=code_dir,
        env=env,
    )

    # 3. Re-distill 3.94 MB k=1 LoRA drafter on top of final Stage 4d checkpoint (~10 min)
    log("=== [3/4] Re-distilling k=1 LoRA Drafter on Stage 4d checkpoint ===")
    run(
        [
            sys.executable,
            "-m",
            "kestrel.training.train_drafter",
            "--ckpt",
            str(run_dir / "ckpt.pt"),
            "--tokenizer",
            str(tok_dst),
            "--tokens",
            str(tok_dir),
            "--sft-data",
            str(sft_dir),
            "--out",
            str(run_dir / "drafter_k1_lora.pt"),
            "--bench-out",
            str(run_dir / "drafter_bench.json"),
            "--steps",
            "400",
            "--seq",
            "2048",
            "--micro",
            "4",
            "--accum",
            "4",
            "--rank",
            "16",
            "--lr",
            "3e-4",
        ],
        cwd=code_dir,
        env=env,
    )

    # 4. Full 11,937-item 4x VQA verification + HF upload
    log("=== [4/4] Full 11,937-item 4x VQA verification + HF upload ===")
    vqa_out = run_dir / "vqa_stage4d.json"
    run(
        [
            sys.executable,
            "-m",
            "kestrel.eval.post_sft_eval",
            "--ckpt",
            str(run_dir / "ckpt.pt"),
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
        cwd=code_dir,
        env=env,
    )
    log(f"Stage 4d VQA Results:\n{vqa_out.read_text()}")

    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(run_dir),
        path_in_repo="looped-slm/m4-108m/runs/M4_108M_stage4d_swe_vlm",
        repo_id=src_repo,
        repo_type="model",
        commit_message="Stage 4d Open-SWE-Traces 16K agentic SFT + AnyRes VQA + synced k=1 drafter",
    )
    (run_dir / ".stage4d_done").write_text("done\n")
    log("=== STAGE 4D COMPLETE & UPLOADED TO HF ===")


if __name__ == "__main__":
    main()
