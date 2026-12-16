#!/usr/bin/env python3
"""RunPod H100 80GB HBM3 Chained Pipeline: Phases 2 -> 3 -> 4 -> 5 for Kestrel-185M Loop-Upcycle.

Runs seamlessly after Phase 1 (`phase1_distill/ckpt.pt`) completes:
  - Phase 2: 256K Native Context Extension (YaRN s=32 on Full layers, 2:1 SWA-1024, 3.20 GiB BF16 KV)
  - Phase 3: Unfrozen SigLIP 2 NaFlex + 2x2 Pixel Shuffle (256 visual tokens/tile, 4x OCR density!)
             (3a frozen projector align -> 3b unfrozen end-to-end joint VLM)
  - Phase 4: Balanced Reasoning (none/low/medium/high) + Tools (When2Call) + Open-SWE-Traces + Balanced VQA SFT
  - Phase 5: Verifiable GRPO RLVR (150 steps, 19,200 GSM8K rollouts) + Synced k=1 LoRA Drafter
             + 100% Zero-Subset Single-Checkpoint Final Benchmarks (33,890 cloze + 12,230 GPQA/MMLU-Pro
               + 11,937 4x VQA + 5,276 4-effort GSM8K + generative 4-effort GPQA/MATH-500).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from PIL import Image
from tokenizers import Tokenizer

IMG_TOKEN_ID = 16  # Replaces unused `<empty_output>` in SmolLM2 49,152 vocab (zero vocab resize!)

COMMON_ARCH_FLAGS = [
    "--d-model", "960",
    "--heads", "15",
    "--kv", "5",
    "--prelude", "4",
    "--recur", "6",
    "--coda", "4",
    "--full-attn-every", "3",
    "--fixed-k", "4",
    "--bptt", "4",
    "--eval-k", "4",
    "--inject", "residual",
    "--no-qk-norm",
    "--no-attn-gate",
    "--rms-eps", "1e-5",
    "--vocab-size", "49152",
    "--rope-base", "100000",
    "--rope-full", "100000",
    "--window", "1024",
    "--vision-shuffle", "2",
    "--image-token-id", str(IMG_TOKEN_ID),
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    log(f"RUN: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def build_vlm_tokenizer(src_tok_json: Path, dst_tok_json: Path) -> None:
    """Create a 49,152-vocab tokenizer JSON mapping unused ID 16 (<empty_output>) -> <|image|>."""
    if dst_tok_json.exists():
        return
    data = json.loads(src_tok_json.read_text())
    replaced = False
    for tok_obj in data.get("added_tokens", []):
        if tok_obj.get("id") == IMG_TOKEN_ID:
            tok_obj["content"] = "<|image|>"
            tok_obj["special"] = True
            replaced = True
            break
    assert replaced, f"Could not find added_token id={IMG_TOKEN_ID} in {src_tok_json}"
    vocab = data.get("model", {}).get("vocab", {})
    if "<empty_output>" in vocab:
        del vocab["<empty_output>"]
    vocab["<|image|>"] = IMG_TOKEN_ID
    dst_tok_json.write_text(json.dumps(data))
    t = Tokenizer.from_file(str(dst_tok_json))
    assert t.token_to_id("<|image|>") == IMG_TOKEN_ID
    assert t.token_to_id("<|im_start|>") == 1
    assert t.token_to_id("<|im_end|>") == 2
    assert t.get_vocab_size() == 49152
    log(f"[tok] built VLM tokenizer {dst_tok_json} (<|image|>={IMG_TOKEN_ID}, vocab=49152)")


def ensure_token_index(tok_dir: Path) -> None:
    """Build index.json for kestrel.data.loader.Mix from Phase 1 uint16 .bin shards."""
    idx_path = tok_dir / "index.json"
    if idx_path.exists():
        return
    index: dict[str, dict[str, int]] = {}
    for sub in sorted(tok_dir.iterdir()):
        if not sub.is_dir():
            continue
        bins = sorted(sub.glob("*.bin"))
        if not bins:
            continue
        index[sub.name] = {b.name: int(b.stat().st_size // 2) for b in bins}
    idx_path.write_text(json.dumps(index, indent=2))
    log(f"[tokens] wrote {idx_path}: { {k: sum(v.values()) for k, v in index.items()} }")


def _encode_jpeg(img: Any, max_side: int = 1024) -> bytes | None:
    try:
        if isinstance(img, dict) and img.get("bytes"):
            im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        elif isinstance(img, Image.Image):
            im = img.convert("RGB")
        else:
            return None
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    except Exception:
        return None


def _write_vision_source(
    vdir: Path,
    name: str,
    rows_iter,
    cap: int,
) -> bool:
    """Stream `(text, [jpeg_bytes, ...])` pairs into sharded parquet + `files.json` (`list[str]`)."""
    schema = pa.schema([("text", pa.string()), ("images", pa.list_(pa.binary())), ("h", pa.uint64())])
    sdir = vdir / name
    if (sdir / "files.json").exists():
        return True
    sdir.mkdir(parents=True, exist_ok=True)
    log(f"[vprep] streaming {name} (cap={cap})...")
    texts: list[str] = []
    imgs_col: list[list[bytes]] = []
    hashes: list[int] = []
    seen: set[int] = set()
    shard_idx = 0
    files_list: list[str] = []
    total = 0

    def _flush() -> None:
        nonlocal shard_idx
        if not texts:
            return
        fn = f"part_{shard_idx:04d}.parquet"
        tbl = pa.table({"text": texts, "images": imgs_col, "h": pa.array(hashes, type=pa.uint64())}, schema=schema)
        pq.write_table(tbl, sdir / fn)
        files_list.append(fn)
        texts.clear()
        imgs_col.clear()
        hashes.clear()
        shard_idx += 1

    try:
        for txt, jbs in rows_iter:
            if not txt or not jbs:
                continue
            h = int.from_bytes(
                hashlib.blake2b(b"".join(jbs) + txt.encode("utf-8", "ignore"), digest_size=8).digest(),
                "little",
            )
            if h in seen:
                continue
            seen.add(h)
            texts.append(txt)
            imgs_col.append(jbs)
            hashes.append(h)
            total += 1
            if len(texts) >= 2000:
                _flush()
            if total >= cap:
                break
    except Exception as e:
        log(f"[vprep] WARN {name} stream ended early after {total} rows: {e}")

    _flush()
    if not files_list:
        log(f"[vprep] SKIP {name}: 0 valid rows")
        return False
    (sdir / "files.json").write_text(json.dumps(files_list, indent=2))
    log(f"[vprep] {name}: {total} rows in {shard_idx} shards")
    return True


def _prep_one_vision_job(job: tuple[str, str, str, int]) -> str | None:
    """Top-level picklable worker for parallel vision dataset preparation."""
    vdir_s, kind, cfg_name, cap = job
    vdir = Path(vdir_s)

    if kind == "cauldron":
        src_name = cfg_name

        def _iter():
            ds = load_dataset("HuggingFaceM4/the_cauldron", cfg_name, split="train", streaming=True)
            for row in ds:
                raw_imgs = row.get("images") or []
                if not raw_imgs:
                    continue
                jb = _encode_jpeg(raw_imgs[0])
                if jb is None:
                    continue
                turns = row.get("texts") or []
                parts: list[str] = []
                for ti, turn in enumerate(turns):
                    u = (turn.get("user") or "").strip()
                    a = (turn.get("assistant") or "").strip()
                    if not u or not a:
                        continue
                    if ti == 0:
                        u = f"<|image|>\n{u}"
                    parts.append(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n")
                if parts:
                    yield "".join(parts), [jb]

        return src_name if _write_vision_source(vdir, src_name, _iter(), cap) else None

    if kind == "pixmo_docs":
        src_name = f"ai2_pixmo_docs_{cfg_name}"

        def _iter():
            ds = load_dataset("allenai/pixmo-docs", cfg_name, split="train", streaming=True)
            for row in ds:
                jb = _encode_jpeg(row.get("image"))
                if jb is None:
                    continue
                qobj = row.get("questions") or {}
                qs = qobj.get("question") or []
                anss = qobj.get("answer") or []
                parts: list[str] = []
                for ti, (q, a) in enumerate(zip(qs, anss)):
                    u = str(q or "").strip()
                    r = str(a or "").strip()
                    if not u or not r:
                        continue
                    if ti == 0:
                        u = f"<|image|>\n{u}"
                    parts.append(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{r}<|im_end|>\n")
                if parts:
                    yield "".join(parts), [jb]

        return src_name if _write_vision_source(vdir, src_name, _iter(), cap) else None

    if kind == "molmoweb2_vqa":
        src_name = "ai2_molmoweb2_vqa"

        def _iter():
            ds = load_dataset("allenai/MolmoWebMix2-VQA", "screenshot_qa", split="train", streaming=True)
            for row in ds:
                raw_imgs = row.get("images") or []
                if not raw_imgs:
                    continue
                jb = _encode_jpeg(raw_imgs[0])
                if jb is None:
                    continue
                raw_msgs = row.get("messages")
                try:
                    msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else raw_msgs
                except Exception:
                    continue
                if not isinstance(msgs, list):
                    continue
                parts: list[str] = []
                img_placed = False
                for m in msgs:
                    role = m.get("role")
                    content = str(m.get("content") or "").strip()
                    if role not in ("user", "assistant") or not content:
                        continue
                    if role == "user":
                        content = content.replace("<image>", "<|image|>")
                        if not img_placed:
                            if "<|image|>" not in content:
                                content = f"<|image|>\n{content}"
                            img_placed = True
                        else:
                            content = content.replace("<|image|>", "")
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
                txt = "".join(parts)
                if img_placed and txt.count("<|image|>") == 1 and "<|im_start|>assistant\n" in txt:
                    yield txt, [jb]

        return src_name if _write_vision_source(vdir, src_name, _iter(), cap) else None

    if kind == "molmo2_syn":
        src_name = f"ai2_molmo2_syn_{cfg_name}"

        def _iter():
            ds = load_dataset("allenai/Molmo2-SynMultiImageQA", cfg_name, split="train", streaming=True)
            for row in ds:
                raw_imgs = row.get("images") or []
                if not raw_imgs or len(raw_imgs) > 2:
                    continue
                jbs = [_encode_jpeg(im) for im in raw_imgs]
                if any(j is None for j in jbs):
                    continue
                qobj = row.get("qa_pairs") or {}
                qs = qobj.get("question") or []
                expls = qobj.get("explanation") or [""] * len(qs)
                anss = qobj.get("answer") or []
                parts: list[str] = []
                img_tags = "\n".join("<|image|>" for _ in jbs)
                for ti, (q, ex, a) in enumerate(zip(qs, expls, anss)):
                    u = str(q or "").strip()
                    a_s = str(a or "").strip()
                    ex_s = str(ex or "").strip()
                    if not u or not a_s:
                        continue
                    if ti == 0:
                        u = f"{img_tags}\n{u}"
                    reply = f"{ex_s}\n\nFinal answer: {a_s}" if ex_s else a_s
                    parts.append(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{reply}<|im_end|>\n")
                if parts:
                    yield "".join(parts), [j for j in jbs if j is not None]

        return src_name if _write_vision_source(vdir, src_name, _iter(), cap) else None

    return None


def prepare_cauldron_vision(vdir: Path) -> list[str]:
    """Prepare Cauldron OCR/Doc/Chart/Diagram + Ai2 PixMo-Docs, MolmoWebMix2-VQA & Molmo2-SynMultiImageQA in parallel."""
    jobs: list[tuple[str, str, str, int]] = [
        # 12 Cauldron OCR/Doc/Chart/Diagram splits
        (str(vdir), "cauldron", "docvqa", 8000),
        (str(vdir), "cauldron", "infographic_vqa", 6000),
        (str(vdir), "cauldron", "chartqa", 8000),
        (str(vdir), "cauldron", "textvqa", 8000),
        (str(vdir), "cauldron", "st_vqa", 6000),
        (str(vdir), "cauldron", "ocrvqa", 8000),
        (str(vdir), "cauldron", "rendered_text", 6000),
        (str(vdir), "cauldron", "ai2d", 8000),
        (str(vdir), "cauldron", "plotqa", 8000),
        (str(vdir), "cauldron", "dvqa", 8000),
        (str(vdir), "cauldron", "tabmwp", 6000),
        (str(vdir), "cauldron", "scienceqa", 6000),
        # Ai2 PixMo-Docs (charts, diagrams, tables, other — embedded PIL images)
        (str(vdir), "pixmo_docs", "charts", 8000),
        (str(vdir), "pixmo_docs", "diagrams", 6000),
        (str(vdir), "pixmo_docs", "tables", 6000),
        (str(vdir), "pixmo_docs", "other", 6000),
        # Ai2 MolmoWebMix2-VQA (high-res web/UI screenshot OCR & VQA)
        (str(vdir), "molmoweb2_vqa", "screenshot_qa", 8000),
        # Ai2 Molmo2-SynMultiImageQA (chart/diagram/chemical/circuit with explanations)
        (str(vdir), "molmo2_syn", "chart", 3000),
        (str(vdir), "molmo2_syn", "diagram", 3000),
        (str(vdir), "molmo2_syn", "chemical", 2000),
        (str(vdir), "molmo2_syn", "circuit", 2000),
    ]
    ready: list[str] = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_prep_one_vision_job, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                ready.append(res)
    ready.sort()
    log(f"[vprep] READY {len(ready)} vision sources: {ready}")
    return ready


def _prep_one_sft_job(job: tuple[str, str, int]) -> str | None:
    """Top-level picklable worker for parallel SFT dataset preparation."""
    from kestrel.data import prep

    sdir_s, name, cap = job
    sdir = Path(sdir_s)
    out_s = sdir / name
    if (out_s / "files.json").exists():
        return name

    schema = pa.schema([("text", pa.string()), ("h", pa.uint64()), ("hq", pa.bool_()), ("msgs", pa.string())])
    out_s.mkdir(parents=True, exist_ok=True)
    log(f"[sft] preparing {name} (cap={cap})...")

    def _rows():
        if name == "sft_smoltalk2":
            for subset in [
                "smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
                "smoltalk_smollm3_smol_magpie_ultra_no_think",
                "OpenThoughts3_1.2M_think_no_think",
            ]:
                try:
                    ds = load_dataset("HuggingFaceTB/smoltalk2", "SFT", split=subset, streaming=True)
                except Exception:
                    continue
                for r in ds:
                    res = prep.sft_session(r, "messages")
                    if res is not None:
                        yield res
        elif name == "sft_smoltalk_core":
            ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
            for r in ds:
                res = prep.sft_session(r, "messages")
                if res is not None:
                    yield res
        elif name == "sft_dolci_think":
            ds = load_dataset("allenai/Dolci-Think-SFT-Clean-v2", split="train", streaming=True)
            for r in ds:
                res = prep.sft_session(r, "messages")
                if res is not None:
                    yield res
        elif name == "sft_dolci_tools":
            ds = load_dataset("allenai/Dolci-Instruct-SFT-Tool-Use", split="train", streaming=True)
            for r in ds:
                res = prep.sft_session(r, "messages")
                if res is not None:
                    yield res
        elif name == "sft_gsm8k_cot":
            ds = load_dataset("openai/gsm8k", "main", split="train")
            for r in ds:
                q = r["question"].strip()
                parts = r["answer"].split("####")
                rationale = parts[0].strip()
                ans = parts[-1].strip()
                for with_think in (True, False):
                    if with_think:
                        msgs = [
                            {"role": "user", "content": f"{q}\nSolve step by step inside <think>...</think>, then write only the final numeric answer."},
                            {"role": "assistant", "content": f"<think>\n{rationale}\n</think>\n{ans}"},
                        ]
                    else:
                        msgs = [
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": f"{rationale}\n\nFinal answer: {ans}"},
                        ]
                    res = prep.sft_session({"messages": msgs}, "messages")
                    if res is not None:
                        yield res
        elif name == "sft_open_swe":
            ds = load_dataset("nvidia/Open-SWE-Traces", split="train", streaming=True)
            for r in ds:
                if r.get("resolved") != 1:
                    continue
                msgs = r.get("messages") or []
                if not msgs:
                    continue
                res = prep.sft_session({"messages": msgs}, "messages")
                if res is not None:
                    yield res

    texts, hashes, hqs, msgs_col = [], [], [], []
    files_list: list[str] = []
    shard_idx = 0
    total = 0
    seen: set[int] = set()

    def _flush() -> None:
        nonlocal shard_idx
        if not texts:
            return
        fn = f"part_{shard_idx:04d}.parquet"
        pq.write_table(
            pa.table({"text": texts, "h": pa.array(hashes, type=pa.uint64()), "hq": hqs, "msgs": msgs_col}, schema=schema),
            out_s / fn,
        )
        files_list.append(fn)
        texts.clear(); hashes.clear(); hqs.clear(); msgs_col.clear()
        shard_idx += 1

    try:
        for rendered, norm_json in _rows():
            h = int.from_bytes(hashlib.blake2b(rendered.encode("utf-8", "ignore"), digest_size=8).digest(), "little")
            if h in seen:
                continue
            seen.add(h)
            texts.append(rendered)
            hashes.append(h)
            hqs.append(True)
            msgs_col.append(norm_json)
            total += 1
            if len(texts) >= 4000:
                _flush()
            if total >= cap:
                break
    except Exception as e:
        log(f"[sft] WARN {name} ended early after {total} rows: {e}")
    _flush()
    if not files_list:
        log(f"[sft] SKIP {name}: 0 valid conversations")
        return None
    (out_s / "files.json").write_text(json.dumps(files_list, indent=2))
    log(f"[sft] {name}: {total} conversations")
    return name


def prepare_balanced_sft(sdir: Path) -> list[str]:
    """Prepare balanced Reasoning, Ai2 Dolci Think/Tools, GSM8K & 5-harness SWE SFT in parallel."""
    jobs = [
        (str(sdir), "sft_smoltalk2", 35000),
        (str(sdir), "sft_smoltalk_core", 30000),
        (str(sdir), "sft_dolci_think", 15000),
        (str(sdir), "sft_dolci_tools", 10000),
        (str(sdir), "sft_gsm8k_cot", 15000),
        (str(sdir), "sft_open_swe", 12000),
    ]
    ready: list[str] = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_prep_one_sft_job, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                ready.append(res)
    ready.sort()
    log(f"[sft] READY {len(ready)} SFT sources: {ready}")
    return ready


def eval_generative_efforts(
    ckpt: Path,
    tok_path: Path,
    out_json: Path,
    *,
    device: str = "cuda",
) -> None:
    """Evaluate generative GPQA Diamond (198) and MATH-500 (500) across all 4 reasoning efforts."""
    import re
    from kestrel.cli.chat import EFFORT_BUDGETS, generate_replies_batch
    from kestrel.model.checkpoint import load_checkpoint

    model = load_checkpoint(ckpt, device=device)
    tok = Tokenizer.from_file(str(tok_path))

    gpqa_ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    gpqa_rows = [(str(r["question"]).strip(), str(r["answer"]).strip().upper()) for r in gpqa_ds]

    math_rows: list[tuple[str, str]] = []
    try:
        mds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        math_rows = [(str(r["problem"]).strip(), str(r["answer"]).strip()) for r in mds]
    except Exception as e:
        log(f"[gen_eval] MATH-500 unavailable ({e}), skipping MATH-500")

    results: dict[str, Any] = {"ckpt": str(ckpt), "gpqa_diamond_gen": {}, "math500_gen": {}}
    letter_re = re.compile(r"\b([A-D])\b")

    def _run_batched(prompts_list: list[list[dict[str, str]]], effort: str, max_new: int, bsz: int = 128) -> list[str]:
        out_raw: list[str] = []
        for s_i in range(0, len(prompts_list), bsz):
            res_list = generate_replies_batch(
                model, tok, prompts_list[s_i : s_i + bsz], k=4, reasoning=effort, max_new_tokens=max_new, device=device
            )
            out_raw.extend(str(r.get("raw") or r.get("answer") or "") for r in res_list)
        return out_raw

    for effort in ("none", "low", "medium", "high"):
        t0 = time.time()
        max_new = 64 if effort == "none" else min(1024, EFFORT_BUDGETS[effort] + 128)
        prompts = [
            [{"role": "user", "content": f"{q}\nRespond with the final answer letter (A, B, C, or D)."}]
            for q, _ in gpqa_rows
        ]
        replies = _run_batched(prompts, effort, max_new, bsz=32)
        correct = 0
        for rep, (_, gold) in zip(replies, gpqa_rows):
            tail = rep.split("</think>")[-1].strip().upper()
            ms = letter_re.findall(tail)
            pred = ms[-1] if ms else ""
            if pred == gold:
                correct += 1
        acc = round(100.0 * correct / max(1, len(gpqa_rows)), 2)
        results["gpqa_diamond_gen"][effort] = {"acc": acc, "correct": correct, "n": len(gpqa_rows), "secs": round(time.time() - t0, 1)}
        log(f"[gen_eval] GPQA Diamond effort={effort}: {acc}% ({correct}/{len(gpqa_rows)})")

        if math_rows:
            t1 = time.time()
            mprompts = [
                [{"role": "user", "content": f"{q}\nPut your final answer clearly at the end."}]
                for q, _ in math_rows
            ]
            mreps = _run_batched(mprompts, effort, max_new, bsz=32)
            mc = 0
            for rep, (_, gold) in zip(mreps, math_rows):
                tail = rep.split("</think>")[-1].strip()
                g_clean = gold.replace(" ", "").strip("$")
                if g_clean and g_clean in tail.replace(" ", ""):
                    mc += 1
            macc = round(100.0 * mc / max(1, len(math_rows)), 2)
            results["math500_gen"][effort] = {"acc": macc, "correct": mc, "n": len(math_rows), "secs": round(time.time() - t1, 1)}
            log(f"[gen_eval] MATH-500 effort={effort}: {macc}% ({mc}/{len(math_rows)})")

    out_json.write_text(json.dumps(results, indent=2))


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    assert token, "HF_TOKEN env var required"
    hf_repo = os.environ.get("KESTREL_HF_REPO", "")
    if not hf_repo:
        raise SystemExit("Set KESTREL_HF_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)")
    hf_base = "looped-slm/kestrel-185m-upcycle"

    work = Path(os.environ.get("KESTREL_WORK_DIR", "/workspace/kestrel_v2"))
    code = Path(os.environ.get("KESTREL_CODE_DIR", "/workspace/kestrel"))
    p1_dir = work / "phase1_distill"
    p1_ckpt = p1_dir / "ckpt.pt"
    assert p1_ckpt.exists(), f"Phase 1 checkpoint missing: {p1_ckpt}"

    tok_dir = work / "tokens"
    bench_dir = work / "bench"
    vlm_tok = work / "tokenizer_vlm.json"
    build_vlm_tokenizer(p1_dir / "tokenizer.json", vlm_tok)
    ensure_token_index(tok_dir)

    mix_file = work / "train_mix.json"
    mix_file.write_text(json.dumps({"pretrain": {"fwedu": 0.45, "finemath": 0.25, "cosmopedia": 0.20, "smoltalk": 0.10}}, indent=2))

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    api = HfApi(token=token)

    # =========================================================================
    # PHASE 2: 256K Native Context Extension (YaRN s=8 @ 64K -> s=32 @ 256K)
    # =========================================================================
    p2a_dir = work / "phase2a_64k"
    p2b_dir = work / "phase2b_256k"
    if not (p2a_dir / ".done").exists():
        log("=== [PHASE 2a] 64K Context Extension (YaRN s=8, 0.08B tok) ===")
        run(
            [
                sys.executable, "-m", "kestrel.training.train",
                "--name", "Kestrel_185M_phase2a_64k",
                "--tokens", str(tok_dir),
                "--mix", str(mix_file),
                "--out", str(p2a_dir),
                "--init-from", str(p1_ckpt),
                *COMMON_ARCH_FLAGS,
                "--yarn", "8", "--yarn-orig", "8192",
                "--seq", "32768", "--batch", "8", "--micro", "1",
                "--act-ckpt", "--total-tokens", "80e6",
                "--lr", "8e-5", "--warmup", "20", "--decay", "0.25",
                "--log-every", "20", "--eval-every", "100", "--ckpt-every", "150",
            ],
            code, env,
        )
        (p2a_dir / ".done").write_text("done\n")

    if not (p2b_dir / ".done").exists():
        log("=== [PHASE 2b] 256K Native Context Extension (YaRN s=32, 0.06B tok) ===")
        run(
            [
                sys.executable, "-m", "kestrel.training.train",
                "--name", "Kestrel_185M_phase2b_256k",
                "--tokens", str(tok_dir),
                "--mix", str(mix_file),
                "--out", str(p2b_dir),
                "--init-from", str(p2a_dir / "ckpt.pt"),
                *COMMON_ARCH_FLAGS,
                "--yarn", "32", "--yarn-orig", "8192",
                "--seq", "65536", "--batch", "4", "--micro", "1",
                "--act-ckpt", "--total-tokens", "60e6",
                "--lr", "4e-5", "--warmup", "15", "--decay", "0.30",
                "--log-every", "20", "--eval-every", "100", "--ckpt-every", "120",
            ],
            code, env,
        )
        api.upload_folder(folder_path=str(p2b_dir), path_in_repo=f"{hf_base}/phase2b_256k", repo_id=hf_repo, repo_type="model", commit_message="Kestrel-185M Phase 2b 256K YaRN")
        (p2b_dir / ".done").write_text("done\n")

    # =========================================================================
    # PHASE 3: Unfrozen SigLIP 2 NaFlex + 2x2 Pixel Shuffle (256 tokens/tile!)
    # =========================================================================
    vdir = work / "vclean"
    v_sources = prepare_cauldron_vision(vdir)
    v_csv = ",".join(v_sources)

    p3a_dir = work / "phase3a_vlm_align"
    if not (p3a_dir / ".done").exists():
        log("=== [PHASE 3a] Frozen SigLIP 2 2x2 Projector Align (0.15B tok, 256 tok/tile) ===")
        run(
            [
                sys.executable, "-m", "kestrel.training.train",
                "--name", "Kestrel_185M_phase3a_align",
                "--tokens", str(tok_dir),
                "--mix", str(mix_file),
                "--out", str(p3a_dir),
                "--init-from", str(p2b_dir / "ckpt.pt"),
                *COMMON_ARCH_FLAGS,
                "--yarn", "32", "--yarn-orig", "8192",
                "--vision", "siglip2", "--freeze-vision",
                "--vision-data", str(vdir), "--vision-sources", v_csv,
                "--vision-frac", "0.60", "--vision-assistant-only",
                "--anyres-tiles", "4", "--tokenizer", str(vlm_tok),
                "--seq", "4096", "--batch", "64", "--micro", "4",
                "--total-tokens", "150e6",
                "--lr", "2e-4", "--warmup", "40", "--decay", "0.25",
                "--log-every", "25", "--eval-every", "150", "--ckpt-every", "300",
            ],
            code, env,
        )
        (p3a_dir / ".done").write_text("done\n")

    p3b_dir = work / "phase3b_vlm_joint"
    if not (p3b_dir / ".done").exists():
        log("=== [PHASE 3b] Unfrozen SigLIP 2 2x2 End-to-End Joint VLM (0.22B tok) ===")
        run(
            [
                sys.executable, "-m", "kestrel.training.train",
                "--name", "Kestrel_185M_phase3b_joint",
                "--tokens", str(tok_dir),
                "--mix", str(mix_file),
                "--out", str(p3b_dir),
                "--init-from", str(p3a_dir / "ckpt.pt"),
                *COMMON_ARCH_FLAGS,
                "--yarn", "32", "--yarn-orig", "8192",
                "--vision", "siglip2",
                "--vision-data", str(vdir), "--vision-sources", v_csv,
                "--vision-frac", "0.55", "--vision-assistant-only",
                "--anyres-tiles", "4", "--tokenizer", str(vlm_tok),
                "--seq", "4096", "--batch", "64", "--micro", "4",
                "--total-tokens", "220e6",
                "--lr", "8e-5", "--warmup", "40", "--decay", "0.25",
                "--log-every", "25", "--eval-every", "250", "--ckpt-every", "400",
            ],
            code, env,
        )
        api.upload_folder(folder_path=str(p3b_dir), path_in_repo=f"{hf_base}/phase3b_vlm_joint", repo_id=hf_repo, repo_type="model", commit_message="Kestrel-185M Phase 3b Unfrozen 2x2 SigLIP 2 VLM")
        (p3b_dir / ".done").write_text("done\n")

    # =========================================================================
    # PHASE 4: Balanced Reasoning + Tools + Open-SWE + Balanced VQA SFT
    # =========================================================================
    sdir = work / "sft_clean"
    sft_sources = prepare_balanced_sft(sdir)
    sft_csv = ",".join(sft_sources)

    p4_dir = work / "phase4_sft"
    if not (p4_dir / ".done").exists():
        log("=== [PHASE 4] Balanced Reasoning (none/low/med/high) + SWE + 2x2 VQA SFT (0.16B tok) ===")
        run(
            [
                sys.executable, "-m", "kestrel.training.train",
                "--name", "Kestrel_185M_phase4_sft",
                "--tokens", str(tok_dir),
                "--mix", str(mix_file),
                "--out", str(p4_dir),
                "--init-from", str(p3b_dir / "ckpt.pt"),
                *COMMON_ARCH_FLAGS,
                "--yarn", "32", "--yarn-orig", "8192",
                "--vision", "siglip2",
                "--vision-data", str(vdir), "--vision-sources", v_csv,
                "--vision-frac", "0.40", "--vision-assistant-only",
                "--anyres-tiles", "4", "--tokenizer", str(vlm_tok),
                "--sft-data", str(sdir), "--sft-sources", sft_csv,
                "--sft-replay-frac", "0.10",
                "--seq", "4096", "--batch", "64", "--micro", "4",
                "--total-tokens", "160e6",
                "--lr", "4e-5", "--warmup", "30", "--decay", "0.40", "--wd", "0.05",
                "--log-every", "25", "--eval-every", "200", "--ckpt-every", "300",
            ],
            code, env,
        )
        api.upload_folder(folder_path=str(p4_dir), path_in_repo=f"{hf_base}/phase4_sft", repo_id=hf_repo, repo_type="model", commit_message="Kestrel-185M Phase 4 Balanced Reasoning/SWE/VQA SFT")
        (p4_dir / ".done").write_text("done\n")

    # =========================================================================
    # PHASE 5: Verifiable GRPO RLVR + Synced k=1 LoRA Drafter + 100% Full Evals
    # =========================================================================
    p5_dir = work / "phase5_final"
    p5_dir.mkdir(parents=True, exist_ok=True)
    if not (p5_dir / ".grpo_train_done").exists():
        log("=== [PHASE 5a] Pure-PyTorch Verifiable GRPO RLVR (50 steps, 6,400 GSM8K rollouts) ===")
        run(
            [
                sys.executable, "-m", "kestrel.training.train_grpo",
                "--ckpt", str(p4_dir / "ckpt.pt"),
                "--tokenizer", str(vlm_tok),
                "--out", str(p5_dir),
                "--k", "4", "--reasoning", "low",
                "--steps", "50", "--prompts-per-step", "16", "--group-size", "8",
                "--micro", "8", "--max-new", "384",
                "--lr", "5e-6", "--kl-beta", "0.02", "--save-every", "25",
            ],
            code, env,
        )
        (p5_dir / ".grpo_train_done").write_text("done\n")

    final_ckpt = p5_dir / "ckpt.pt"
    (p5_dir / "tokenizer.json").write_bytes(vlm_tok.read_bytes())

    if not (p5_dir / ".drafter_done").exists():
        log("=== [PHASE 5b] Syncing k=1 Self-Speculative LoRA Drafter on Final Weights ===")
        run(
            [
                sys.executable, "-m", "kestrel.training.train_drafter",
                "--ckpt", str(final_ckpt),
                "--tokenizer", str(vlm_tok),
                "--tokens", str(tok_dir),
                "--mix", str(mix_file),
                "--sft-data", str(sdir),
                "--out-dir", str(p5_dir),
                "--steps", "400", "--seq", "2048", "--batch", "16", "--micro", "4",
                "--rank", "16", "--lr", "3e-4",
            ],
            code, env,
        )
        (p5_dir / ".drafter_done").write_text("done\n")
        log("=== [PHASE 5b-upload] Early HF Backup of Final Weights + Drafter ===")
        api.upload_folder(
            folder_path=str(p5_dir),
            path_in_repo=f"{hf_base}/phase5_final",
            repo_id=hf_repo,
            repo_type="model",
            commit_message="Kestrel-185M FINAL v1 Weights + k=1 Drafter (pre-eval backup)",
        )

    # =========================================================================
    # 100% ZERO-SUBSET SINGLE-CHECKPOINT FINAL BENCHMARK SUITE
    # =========================================================================
    log("=== [PHASE 5c] 100% Zero-Subset Single-Checkpoint Final Benchmarks ===")
    if not (p5_dir / "cloze_final.json").exists():
        run(
            [
                sys.executable, "-m", "kestrel.eval.compare_baselines",
                "--kestrel-ckpt", str(final_ckpt),
                "--kestrel-tok", str(vlm_tok),
                "--bench-dir", str(bench_dir),
                "--skip-text-peers", "--skip-vlm-peer", "--batch-size", "128",
                "--out", str(p5_dir / "cloze_final.json"),
            ],
            code, env,
        )

    if not (p5_dir / "lfm_final.json").exists():
        run(
            [
                sys.executable, "-m", "kestrel.eval.lfm_suite",
                "--kestrel-ckpt", str(final_ckpt),
                "--kestrel-tok", str(vlm_tok),
                "--tasks", "gpqa_diamond,mmlu_pro", "--batch-size", "64",
                "--out", str(p5_dir / "lfm_final.json"),
            ],
            code, env,
        )

    if not (p5_dir / "post_sft_final.json").exists():
        run(
            [
                sys.executable, "-m", "kestrel.eval.post_sft_eval",
                "--ckpt", str(final_ckpt),
                "--tokenizer", str(vlm_tok),
                "--out", str(p5_dir / "post_sft_final.json"),
                "--k", "4", "--anyres-tiles", "4",
                "--skip-when2call", "--batch-size", "128",
                "--gsm8k-n", "0", "--vqa-n", "0",
            ],
            code, env,
        )

    if not (p5_dir / "gen_efforts_final.json").exists():
        eval_generative_efforts(final_ckpt, vlm_tok, p5_dir / "gen_efforts_final.json", device="cuda")

    # Copy VLM tokenizer into final release folder
    (p5_dir / "tokenizer.json").write_bytes(vlm_tok.read_bytes())

    log("=== [PHASE 5d] Uploading Final Kestrel-185M Release & Evals to HF ===")
    api.upload_folder(
        folder_path=str(p5_dir),
        path_in_repo=f"{hf_base}/phase5_final",
        repo_id=hf_repo,
        repo_type="model",
        commit_message="Kestrel-185M FINAL v1 Release (256K, 2x2 SigLIP 2, SFT, GRPO, Drafter, 100% Full-Split Evals)",
    )
    (p5_dir / ".all_done").write_text("done\n")
    log("=== ALL PHASES (2 -> 3 -> 4 -> 5 + FULL FINAL EVALS) COMPLETE ===")


if __name__ == "__main__":
    main()
