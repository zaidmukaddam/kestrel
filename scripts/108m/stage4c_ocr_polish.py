#!/usr/bin/env python3
"""Colab Stage 4c driver: High-Res AnyRes OCR / DocVQA / ChartQA Vision Polish for Kestrel.

1. Extracts latest kestrel package + downloads Stage 4b ckpt.pt and tokenizer.json from HF.
2. Prepares 15M-token FineWeb-Edu text replay + 11 high-ROI OCR/Doc/Chart/Diagram VQA splits
   from HuggingFaceM4/the_cauldron (resumable per source).
3. Trains Stage 4c (`M4_108M_stage4c_ocr_vqa`, --anyres-tiles 6, --vision-frac 0.85,
   --vision-assistant-only, unfrozen SigLIP 2 + LM, 0.25B tokens).
4. Runs 100% full-split 4x VQA (AI2D 3,088 + ChartQA 2,500 + OCRBench 1,000 + DocVQA 5,349).
5. Uploads final checkpoint, logs, and VQA metrics to Hugging Face.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    log(f"RUN: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    assert token, "HF_TOKEN env var is required"

    src_repo = os.environ.get("KESTREL_HF_REPO", "")
    if not src_repo:
        raise SystemExit("Set KESTREL_HF_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)")
    anyres_tiles = int(os.environ.get("ANYRES_TILES", "6"))
    total_tokens = os.environ.get("TOTAL_TOKENS", "0.25e9")
    micro = int(os.environ.get("MICRO_BATCH", "2"))

    work = Path("/content/kestrel_work")
    code_dir = Path("/content/kestrel")
    init_dir = work / "init"
    tok_dir = work / "tokens"
    vclean = work / "vclean"
    run_dir = work / "M4_108M_stage4c_ocr_vqa"
    for d in (init_dir, tok_dir, vclean, run_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Install deps + extract kestrel package
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "datasets",
            "huggingface_hub",
            "pyarrow",
            "pillow",
            "tokenizers",
            "transformers",
            "accelerate",
        ]
    )

    from huggingface_hub import HfApi, hf_hub_download

    log("=== [1/5] Downloading Kestrel source, Stage 4b checkpoint, and tokenizer from HF ===")
    tar_path = hf_hub_download(src_repo, "looped-slm/m4-108m/code/kestrel_src.tar.gz", repo_type="model", token=token)
    code_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(code_dir)
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(code_dir)])

    ckpt_dst = init_dir / "ckpt.pt"
    if not ckpt_dst.exists():
        p = hf_hub_download(src_repo, "looped-slm/m4-108m/runs/M4_108M_stage4b_anyres/ckpt.pt", repo_type="model", token=token)
        shutil.copyfile(p, ckpt_dst)
    tok_dst = init_dir / "tokenizer.json"
    if not tok_dst.exists():
        p = hf_hub_download(src_repo, "looped-slm/m4-108m/data/tokenizer.json", repo_type="model", token=token)
        shutil.copyfile(p, tok_dst)
    log(f"Init ready: ckpt={ckpt_dst.stat().st_size / 1e6:.1f} MB, tok={tok_dst.stat().st_size / 1e6:.2f} MB")

    # 2. Prepare 15M-token FineWeb-Edu text replay + 11 crisp OCR/DocVQA/ChartQA splits from the_cauldron
    log("=== [2/5] Preparing text replay + HuggingFaceM4/the_cauldron OCR/Doc/Chart shards ===")
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_dst))
    eos_id = tok.token_to_id("<|endoftext|>")

    if not (tok_dir / "index.json").exists():
        fw_dir = tok_dir / "fwedu"
        fw_dir.mkdir(parents=True, exist_ok=True)
        log("Streaming FineWeb-Edu text replay (15M tokens)...")
        ds_txt = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        buf: list[int] = []
        for row in ds_txt:
            buf.extend(tok.encode(row["text"], add_special_tokens=False).ids)
            buf.append(eos_id)
            if len(buf) >= 15_000_000:
                break
        arr = np.array(buf, dtype=np.uint16)
        arr.tofile(fw_dir / "00000.bin")
        (tok_dir / "index.json").write_text(json.dumps({"fwedu": {"00000.bin": int(len(arr))}}, indent=2))
        log(f"Text replay ready: {len(arr):,} tokens")

    cauldron_splits = {
        "docvqa": 25000,
        "infographic_vqa": 15000,
        "chartqa": 18000,
        "textvqa": 20000,
        "st_vqa": 15000,
        "ocrvqa": 20000,
        "rendered_text": 12000,
        "ai2d": 12000,
        "plotqa": 10000,
        "dvqa": 10000,
        "tabmwp": 10000,
    }
    schema = pa.schema([("text", pa.string()), ("images", pa.list_(pa.binary())), ("h", pa.uint64())])

    def pil_to_jpeg(im) -> bytes:
        b = io.BytesIO()
        im.convert("RGB").save(b, format="JPEG", quality=92)
        return b.getvalue()

    def fmt_row(row):
        imgs = row.get("images") or []
        texts = row.get("texts") or []
        if not imgs or not texts:
            return None
        try:
            im_bytes = [pil_to_jpeg(imgs[0])]
        except Exception:
            return None
        parts = ["<|im_start|>system\nReasoning: none<|im_end|>\n"]
        for ti, turn in enumerate(texts):
            u = str(turn.get("user") or "").strip()
            a = str(turn.get("assistant") or "").strip()
            if not u or not a:
                continue
            prefix = "<|image|>\n" if ti == 0 else ""
            parts.append(f"<|im_start|>user\n{prefix}{u}<|im_end|>\n")
            parts.append(f"<|im_start|>assistant\n{a}<|im_end|>\n")
        if len(parts) < 3:
            return None
        full = "".join(parts)
        h = int.from_bytes(hashlib.blake2b(im_bytes[0], digest_size=8).digest(), "little")
        return full, im_bytes, h

    for name, limit in cauldron_splits.items():
        sdir = vclean / name
        if (sdir / "files.json").exists():
            log(f"[skip] {name} already built")
            continue
        sdir.mkdir(parents=True, exist_ok=True)
        log(f"Streaming the_cauldron :: {name} (cap {limit})...")
        ds = load_dataset("HuggingFaceM4/the_cauldron", name, split="train", streaming=True)
        shard_idx, rt, ri, rh, files = 0, [], [], [], []
        kept = 0
        for raw in ds:
            parsed = fmt_row(raw)
            if parsed is None:
                continue
            t, im, h = parsed
            rt.append(t)
            ri.append(im)
            rh.append(h)
            kept += 1
            if len(rt) >= 2000:
                fn = f"{shard_idx:05d}.parquet"
                pq.write_table(
                    pa.table({"text": rt, "images": ri, "h": pa.array(rh, pa.uint64())}, schema=schema),
                    sdir / fn,
                )
                files.append(fn)
                shard_idx += 1
                rt, ri, rh = [], [], []
            if kept >= limit:
                break
        if rt:
            fn = f"{shard_idx:05d}.parquet"
            pq.write_table(
                pa.table({"text": rt, "images": ri, "h": pa.array(rh, pa.uint64())}, schema=schema),
                sdir / fn,
            )
            files.append(fn)
        (sdir / "files.json").write_text(json.dumps(files))
        log(f"  -> {name}: {kept} rows across {len(files)} shards")

    # 3. Train Stage 4c High-Res AnyRes Vision Polish
    log(f"=== [3/5] Training Stage 4c (anyres_tiles={anyres_tiles}, total_tokens={total_tokens}, micro={micro}) ===")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code_dir)
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    sources_csv = ",".join(cauldron_splits.keys())
    run(
        [
            sys.executable,
            "-m",
            "kestrel.training.train",
            "--name",
            "M4_108M_stage4c_ocr_vqa",
            "--tokens",
            str(tok_dir),
            "--out",
            str(run_dir),
            "--init-from",
            str(ckpt_dst),
            "--tokenizer",
            str(tok_dst),
            "--vision",
            "siglip2",
            "--vision-data",
            str(vclean),
            "--vision-sources",
            sources_csv,
            "--vision-frac",
            "0.85",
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
            "4096",
            "--window",
            "1024",
            "--rope-full",
            "500000",
            "--yarn",
            "64",
            "--yarn-orig",
            "4096",
            "--batch",
            "128",
            "--micro",
            str(micro),
            "--act-ckpt",
            "--total-tokens",
            total_tokens,
            "--lr",
            "3e-5",
            "--min-lr-frac",
            "0.0",
            "--warmup",
            "30",
            "--decay",
            "0.30",
            "--eval-every",
            "100",
            "--ckpt-every",
            "100",
            "--eval-k",
            "4",
        ],
        cwd=code_dir,
        env=env,
    )

    # 4. Run 100% Full-Split 4x VQA Evaluation (AI2D 3,088 + ChartQA 2,500 + OCRBench 1,000 + DocVQA 5,349)
    log("=== [4/5] Running 100% Full-Split 4x VQA Evaluation (11,937 items) ===")
    vqa_out = run_dir / "vqa_stage4c.json"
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
    log(f"Stage 4c VQA Results:\n{vqa_out.read_text()}")

    # 5. Upload checkpoint, logs, and VQA JSON to Hugging Face
    log(f"=== [5/5] Uploading Stage 4c artifacts to {src_repo} ===")
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(run_dir),
        path_in_repo="looped-slm/m4-108m/runs/M4_108M_stage4c_ocr_vqa",
        repo_id=src_repo,
        repo_type="model",
        commit_message="Stage 4c High-Res AnyRes OCR/DocVQA/ChartQA vision polish + full 11,937 VQA",
    )
    (run_dir / ".stage4c_done").write_text("done\n")
    log("=== STAGE 4C COMPLETE & UPLOADED TO HF ===")


if __name__ == "__main__":
    main()
