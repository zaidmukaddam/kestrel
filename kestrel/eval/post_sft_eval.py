"""Full-split post-SFT evaluation suite for Kestrel (reasoning effort sweep, tool-use, and multimodal VQA).

Runs 100% full official splits by default (`--*-n 0`, zero subsampling), using parallel GPU worker
processes on CUDA so all four reasoning efforts and all four VQA datasets evaluate concurrently:
  1. Reasoning effort sweep (`none`, `low`, `medium`, `high`) on full GSM8K test (1,319 items).
  2. Agentic tool-calling calibration on full `nvidia/When2Call` test split.
  3. Full multimodal VQA sweep: DocVQA val (5,349), ChartQA test (2,500), OCRBench test (1,000), AI2D test (3,088).

Usage:
    python -m kestrel.eval.post_sft_eval \\
        --ckpt runs/M4_108M_stage4_sft/ckpt.pt \\
        --tokenizer data/tokenizer.json \\
        --out runs/M4_108M_stage4_sft/post_sft_eval.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import time
from pathlib import Path
from typing import Any

import torch

from kestrel.cli.chat import EFFORT_BUDGETS, generate_replies_batch, generate_reply
from kestrel.model.checkpoint import load_checkpoint

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

VQA_SPECS: list[tuple[str, str, str | None, str]] = [
    ("docvqa", "lmms-lab/DocVQA", "DocVQA", "validation"),
    ("chartqa", "lmms-lab/ChartQA", None, "test"),
    ("ocrbench", "echo840/OCRBench", None, "test"),
    ("ai2d", "lmms-lab/ai2d", None, "test"),
]


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation/extra whitespace for VQA matching."""
    s = re.sub(r"[^a-z0-9.\-%]+", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", s)


def extract_last_number(text: str) -> str | None:
    """Extract the final numeric value from a math answer string."""
    matches = _NUM_RE.findall(text)
    if not matches:
        return None
    val = matches[-1].replace(",", "")
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    except ValueError:
        return val


def match_vqa_answer(pred: str, golds: list[str]) -> bool:
    """Return True if normalized prediction matches or cleanly contains any gold VQA answer."""
    p = normalize_answer(pred)
    if not p:
        return False
    for g in golds:
        gn = normalize_answer(str(g))
        if not gn:
            continue
        if p == gn or gn in p:
            return True
        pn, gnum = extract_last_number(p), extract_last_number(gn)
        if pn is not None and gnum is not None:
            try:
                pf, gf = float(pn), float(gnum)
                if gf == 0.0 and pf == 0.0:
                    return True
                if gf != 0.0 and abs(pf - gf) / abs(gf) <= 0.05:
                    return True
            except ValueError:
                pass
    return False


def _eval_one_gsm8k_effort_batched(
    model: Any,
    tokenizer: Any,
    ds: Any,
    effort: str,
    total: int,
    k: int,
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    t0 = time.time()
    max_new = 192 if effort == "none" else min(1280, EFFORT_BUDGETS[effort] + 192)
    items = [
        (
            i,
            extract_last_number(ds[i]["answer"].split("####")[-1].strip()),
            [{"role": "user", "content": f"{ds[i]['question']}\nGive your final numeric answer at the end."}],
        )
        for i in range(total)
    ]
    # Sort by prompt length so left-padding inside each batch is minimal
    items.sort(key=lambda x: len(x[2][0]["content"]))

    correct = 0
    think_hits = 0
    think_toks_sum = 0
    total_toks_sum = 0

    for start in range(0, total, batch_size):
        chunk = items[start : start + batch_size]
        replies = generate_replies_batch(
            model,
            tokenizer,
            [c[2] for c in chunk],
            reasoning=effort,
            k=k,
            max_new_tokens=max_new,
            device=device,
        )
        for (_, gold, _), res in zip(chunk, replies):
            pred = extract_last_number(res["answer"] or res["raw"])
            if gold is not None and pred == gold:
                correct += 1
            if res["thinking"]:
                think_hits += 1
                think_toks_sum += len(tokenizer.encode(res["thinking"], add_special_tokens=False).ids)
            total_toks_sum += res["n_tokens"]
        done = min(total, start + batch_size)
        if done == total or (start // batch_size) % 2 == 0:
            print(
                f"[post_sft] gsm8k effort={effort}: {done}/{total} "
                f"acc={100.0 * correct / done:.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    denom = max(1, total)
    summary = {
        "acc": round(100.0 * correct / denom, 2),
        "correct": correct,
        "n": total,
        "think_rate": round(100.0 * think_hits / denom, 1),
        "avg_think_toks": round(think_toks_sum / denom, 1),
        "avg_total_toks": round(total_toks_sum / denom, 1),
        "secs": round(time.time() - t0, 1),
    }
    print(f"[post_sft] gsm8k effort={effort} (n={total}): {summary}", flush=True)
    return summary


def eval_gsm8k_efforts(
    ckpt: str,
    tok_path: str,
    device: str,
    *,
    n: int = 0,
    k: int = 4,
    efforts: tuple[str, ...] = ("none", "low", "medium", "high"),
    parallel: bool = True,
    batch_size: int = 128,
    on_effort_done: Any = None,
) -> dict[str, dict[str, Any]]:
    """Sweep reasoning_effort across GSM8K (full 1,319 by default) using exact batched greedy decode."""
    from datasets import load_dataset
    from tokenizers import Tokenizer

    model = load_checkpoint(ckpt, device=device)
    tokenizer = Tokenizer.from_file(tok_path)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    total = len(ds) if n <= 0 else min(n, len(ds))
    bsz = batch_size if device.startswith("cuda") else min(batch_size, 8)

    out: dict[str, dict[str, Any]] = {}
    for effort in efforts:
        out[effort] = _eval_one_gsm8k_effort_batched(model, tokenizer, ds, effort, total, k, device, bsz)
        if on_effort_done is not None:
            on_effort_done(out)
    return out


def eval_when2call(
    ckpt: str,
    tok_path: str,
    device: str,
    *,
    n: int = 0,
    k: int = 4,
    reasoning: str = "low",
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate tool-call decision calibration on full nvidia/When2Call test split using batched decode."""
    from datasets import load_dataset
    from tokenizers import Tokenizer

    model = load_checkpoint(ckpt, device=device)
    tokenizer = Tokenizer.from_file(tok_path)
    try:
        ds = load_dataset("nvidia/When2Call", "test", split="llm_judge")
    except Exception:
        ds = load_dataset("nvidia/When2Call", split="test")

    total = len(ds) if n <= 0 else min(n, len(ds))
    t0 = time.time()
    decision_ok = 0
    call_expected = 0
    name_ok = 0

    rows = []
    for i in range(total):
        item = ds[i]
        raw_tools = item.get("tools") or []
        tools = [json.loads(t) if isinstance(t, str) else t for t in raw_tools]
        msgs = item.get("messages") or []
        if not msgs and item.get("question"):
            msgs = [{"role": "user", "content": item["question"]}]
        user_msgs = [{"role": "user", "content": str(m.get("content") or "")} for m in msgs if m.get("role") == "user"]
        target_call = item.get("target_tool") or item.get("expected_tool") or item.get("answer")
        should_call = bool(
            item.get("should_call")
            if "should_call" in item
            else (item.get("label") in ("tool_call", "call", 1, True) or bool(item.get("tool_calls")))
        )
        rows.append((user_msgs, tools or None, should_call, target_call))

    rows.sort(key=lambda r: sum(len(m["content"]) for m in r[0]) + len(str(r[1])))
    bsz = batch_size if device.startswith("cuda") else min(batch_size, 8)

    for start in range(0, total, bsz):
        chunk = rows[start : start + bsz]
        replies = generate_replies_batch(
            model,
            tokenizer,
            [r[0] for r in chunk],
            reasoning=reasoning,
            tools_batches=[r[1] for r in chunk],
            k=k,
            max_new_tokens=320,
            device=device,
        )
        for (_, _, should_call, target_call), res in zip(chunk, replies):
            did_call = len(res["tool_calls"]) > 0
            if did_call == should_call:
                decision_ok += 1
            if should_call:
                call_expected += 1
                if did_call and isinstance(target_call, str) and res["tool_calls"][0].get("name") == target_call:
                    name_ok += 1

    summary = {
        "decision_acc": round(100.0 * decision_ok / max(1, total), 2),
        "tool_name_acc": round(100.0 * name_ok / max(1, call_expected), 2) if call_expected else None,
        "n": total,
        "call_expected": call_expected,
        "secs": round(time.time() - t0, 1),
    }
    print(f"[post_sft] when2call (n={total}): {summary}", flush=True)
    return summary


def format_vqa_item(tag: str, row: dict[str, Any]) -> tuple[Any, str, list[str]] | None:
    """Extract `(pil_image, question_prompt, gold_answers)` for a VQA dataset row."""
    img = row.get("image")
    if img is None:
        return None
    q = str(row.get("question") or "")
    golds_raw = row.get("answers") or row.get("answer") or row.get("label") or []
    golds = golds_raw if isinstance(golds_raw, list) else [golds_raw]

    if tag == "ai2d" and row.get("options"):
        opts = row["options"]
        letters = [chr(ord("A") + j) for j in range(len(opts))]
        q = q + "\n" + "\n".join(f"{l}. {o}" for l, o in zip(letters, opts)) + "\nAnswer with the option letter."
        if golds and isinstance(golds[0], int) and 0 <= golds[0] < len(letters):
            golds = [letters[golds[0]], opts[golds[0]]]
        elif golds and isinstance(golds[0], str) and golds[0].isdigit() and int(golds[0]) < len(letters):
            idx_g = int(golds[0])
            golds = [letters[idx_g], opts[idx_g]]
    return img, q, [str(g) for g in golds]


def _eval_one_vqa(args_tuple: tuple[str, str, tuple[str, str, str | None, str], int, int, str, int]) -> tuple[str, dict[str, Any]]:
    ckpt, tok_path, spec, n, k, device, anyres_tiles = args_tuple
    tag, repo, cfg, split = spec
    from datasets import load_dataset
    from tokenizers import Tokenizer

    t0 = time.time()
    try:
        ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
    except Exception as exc:
        print(f"[post_sft] vqa {tag} error: {exc}", flush=True)
        return tag, {"error": str(exc)}

    model = load_checkpoint(ckpt, device=device)
    if getattr(model, "vision", None) is None:
        return tag, {"error": "model has no vision tower"}
    tokenizer = Tokenizer.from_file(tok_path)

    total = len(ds) if n <= 0 else min(n, len(ds))
    correct = 0
    scored = 0
    max_new = 12 if tag == "ai2d" else 32

    for i in range(total):
        parsed = format_vqa_item(tag, ds[i])
        if parsed is None:
            continue
        img, q, golds = parsed
        scored += 1
        res = generate_reply(
            model,
            tokenizer,
            [{"role": "user", "content": f"<|image|>\n{q}\nAnswer concisely."}],
            reasoning="none",
            images=[img],
            anyres_tiles=anyres_tiles,
            k=k,
            max_new_tokens=max_new,
            temp=0.0,
            device=device,
        )
        if match_vqa_answer(res["answer"] or res["raw"], golds):
            correct += 1

    summary = {
        "acc": round(100.0 * correct / max(1, scored), 2),
        "correct": correct,
        "n": scored,
        "secs": round(time.time() - t0, 1),
    }
    print(f"[post_sft] vqa {tag} (n={scored}): {summary}", flush=True)
    return tag, summary


def eval_vqa_suite(
    ckpt: str,
    tok_path: str,
    device: str,
    *,
    n: int = 0,
    k: int = 4,
    anyres_tiles: int = 4,
    parallel: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run full VQA splits (DocVQA, ChartQA, OCRBench, AI2D), parallelizing across 4 GPU workers."""
    jobs = [(ckpt, tok_path, spec, n, k, device, anyres_tiles) for spec in VQA_SPECS]
    if parallel and device.startswith("cuda") and len(jobs) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(jobs)) as pool:
            pairs = pool.map(_eval_one_vqa, jobs)
    else:
        pairs = [_eval_one_vqa(j) for j in jobs]
    return dict(pairs)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Kestrel Stage 4 full-split post-SFT evaluation suite")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--anyres-tiles", type=int, default=4, help="AnyRes dynamic multi-tile max crops for VQA (1=off, 4=default)")
    ap.add_argument("--gsm8k-n", type=int, default=0, help="0 = full 1,319 test split")
    ap.add_argument("--when2call-n", type=int, default=0, help="0 = full test split")
    ap.add_argument("--vqa-n", type=int, default=0, help="0 = full official splits")
    ap.add_argument("--batch-size", type=int, default=128, help="Batch size for GSM8K & When2Call greedy decode")
    ap.add_argument("--no-parallel", action="store_true", help="Disable multi-worker GPU parallelism")
    ap.add_argument("--skip-gsm8k", action="store_true")
    ap.add_argument("--skip-vqa", action="store_true")
    ap.add_argument("--skip-when2call", action="store_true")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    parallel = not args.no_parallel
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Preserve already-completed sections (e.g. VQA) if resuming into the same output file
    report: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {}
    report.update(
        {
            "ckpt": args.ckpt,
            "k": args.k,
            "full_splits": (args.gsm8k_n == 0 and args.when2call_n == 0 and args.vqa_n == 0),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }
    )

    if not args.skip_vqa:
        report["vqa"] = eval_vqa_suite(
            args.ckpt, args.tokenizer, device, n=args.vqa_n, k=args.k, anyres_tiles=args.anyres_tiles, parallel=parallel
        )
        out_path.write_text(json.dumps(report, indent=2))
    if not args.skip_gsm8k:
        def _save_gsm(partial: dict[str, dict[str, Any]]) -> None:
            report["gsm8k_efforts"] = partial
            out_path.write_text(json.dumps(report, indent=2))

        report["gsm8k_efforts"] = eval_gsm8k_efforts(
            args.ckpt,
            args.tokenizer,
            device,
            n=args.gsm8k_n,
            k=args.k,
            parallel=parallel,
            batch_size=args.batch_size,
            on_effort_done=_save_gsm,
        )
        out_path.write_text(json.dumps(report, indent=2))
    if not args.skip_when2call:
        try:
            report["when2call"] = eval_when2call(
                args.ckpt, args.tokenizer, device, n=args.when2call_n, k=args.k, batch_size=args.batch_size
            )
        except Exception as exc:
            report["when2call"] = {"error": str(exc)}
        out_path.write_text(json.dumps(report, indent=2))

    print(f"[post_sft] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
