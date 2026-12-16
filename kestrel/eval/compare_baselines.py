"""Apples-to-apples FULL-split benchmark comparison: Kestrel vs peer open SLMs & VLMs.

Evaluates Kestrel AND peer HuggingFace models on 100% FULL official splits (zero subsampling):
  - Full 8-task cloze suite (33,890 items total):
    HellaSwag (10,042), ARC-Easy (2,376), ARC-Challenge (1,172), WinoGrande (1,267),
    OpenBookQA (500), BoolQ (3,270), CommonsenseQA (1,221), MMLU (14,042).
  - Full 4-dataset VQA suite (11,937 items total) for SmolVLM-256M-Instruct:
    DocVQA val (5,349), ChartQA test (2,500), OCRBench test (1,000), AI2D test (3,088).

Usage:
    python -m kestrel.eval.compare_baselines \\
        --kestrel-ckpt runs/M4_108M_stage4_sft/ckpt.pt \\
        --kestrel-tok data/tokenizer.json \\
        --bench-dir data/bench \\
        --out runs/M4_108M_stage4_sft/compare_baselines.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from kestrel.eval.benchmarks import MC_TASKS, _requests, bench, load_bench
from kestrel.eval.post_sft_eval import VQA_SPECS, format_vqa_item, match_vqa_answer
from kestrel.model.checkpoint import load_checkpoint

DEFAULT_TEXT_PEERS: list[dict[str, Any]] = [
    {"name": "GPT-2 Small", "repo": "openai-community/gpt2", "params_m": 124, "train_tokens_b": 40, "ctx": "1K", "max_len": 1024},
    {"name": "Pythia-160M", "repo": "EleutherAI/pythia-160m", "params_m": 160, "train_tokens_b": 300, "ctx": "2K", "max_len": 2048},
    {"name": "SmolLM2-135M", "repo": "HuggingFaceTB/SmolLM2-135M", "params_m": 135, "train_tokens_b": 2000, "ctx": "8K", "max_len": 2048},
    {"name": "SmolLM2-360M", "repo": "HuggingFaceTB/SmolLM2-360M", "params_m": 360, "train_tokens_b": 4000, "ctx": "8K", "max_len": 2048},
    {"name": "Qwen3-0.6B", "repo": "Qwen/Qwen3-0.6B", "params_m": 600, "train_tokens_b": 36000, "ctx": "32K", "max_len": 2048},
    {"name": "SmolLM3-3B", "repo": "HuggingFaceTB/SmolLM3-3B", "params_m": 3000, "train_tokens_b": 11000, "ctx": "128K", "max_len": 2048},
]

DEFAULT_VLM_PEER = "HuggingFaceTB/SmolVLM-256M-Instruct"


@torch.no_grad()
def _score_hf_batch(
    model: Any,
    tokenizer: Any,
    reqs: list[tuple[str, str]],
    device: str,
    max_len: int,
    pad_id: int,
) -> list[float]:
    """Identical log-probability continuation scorer to `benchmarks._score_batch` for HF CausalLMs."""
    seqs: list[list[int]] = []
    spans: list[int] = []
    for ctx, cont in reqs:
        c_ids = tokenizer.encode(ctx, add_special_tokens=False)
        full_ids = tokenizer.encode(ctx + cont, add_special_tokens=False)
        if len(full_ids) > len(c_ids) and full_ids[: len(c_ids)] == c_ids:
            ids = full_ids[-max_len - 1 :]
            n_cont = len(full_ids) - len(c_ids)
        else:
            x_ids = tokenizer.encode(cont, add_special_tokens=False)
            ids = (c_ids + x_ids)[-max_len - 1 :]
            n_cont = len(x_ids)
        n_cont = max(1, min(n_cont, len(ids) - 1))
        seqs.append(ids)
        spans.append(n_cont)

    max_seq = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_seq - 1), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), max_seq - 1), dtype=torch.long)
    for i, s in enumerate(seqs):
        ln = len(s) - 1
        x[i, :ln] = torch.tensor(s[:-1], dtype=torch.long)
        attn[i, :ln] = 1

    with torch.autocast("cuda", torch.bfloat16, enabled=device.startswith("cuda")):
        logits = model(input_ids=x.to(device), attention_mask=attn.to(device), use_cache=False).logits
    log_probs = logits.float().log_softmax(-1)

    scores: list[float] = []
    for i, (s, n_cont) in enumerate(zip(seqs, spans)):
        tgt = torch.tensor(s[len(s) - n_cont :], device=log_probs.device)
        pos = torch.arange(len(s) - 1 - n_cont, len(s) - 1, device=log_probs.device)
        scores.append(float(log_probs[i, pos, tgt].sum()))
    return scores


def eval_hf_text_peer(
    spec: dict[str, Any],
    items: dict[str, list[dict[str, Any]]],
    device: str,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate a HuggingFace CausalLM on the 100% full 8-task suite using the exact Kestrel scorer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = spec["repo"]
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(repo)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype).to(device).eval()

    bs = min(batch_size, 32) if spec["params_m"] >= 2000 else batch_size
    max_len = min(spec.get("max_len", 1024), 1024)
    results: dict[str, Any] = {
        "name": spec["name"],
        "repo": repo,
        "params_m": spec["params_m"],
        "train_tokens_b": spec["train_tokens_b"],
        "ctx": spec["ctx"],
    }

    for task, task_items in items.items():
        reqs: list[tuple[str, str]] = []
        for it in task_items:
            reqs.extend(_requests(task, it))
        scores: list[float] = []
        for b in range(0, len(reqs), bs):
            scores.extend(_score_hf_batch(model, tokenizer, reqs[b : b + bs], device, max_len, pad_id))
        pos = 0
        raw_ok = 0
        norm_ok = 0
        for it in task_items:
            rq = _requests(task, it)
            s = scores[pos : pos + len(rq)]
            pos += len(rq)
            lens = [max(1, len(c)) for _, c in rq]
            raw_ok += int(max(range(len(s)), key=lambda idx: s[idx]) == it["gold"])
            norm_ok += int(max(range(len(s)), key=lambda idx: s[idx] / lens[idx]) == it["gold"])
        use_norm = task not in ("winogrande", "boolq")
        results[task] = round(100.0 * (norm_ok if use_norm else raw_ok) / max(1, len(task_items)), 2)

    results["avg"] = round(sum(results[t] for t in items) / max(1, len(items)), 2)
    results["secs"] = round(time.time() - t0, 1)
    print(f"[compare] {spec['name']} (full {sum(len(v) for v in items.values())} items): avg={results['avg']}% ({results['secs']}s)", flush=True)

    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return results


@torch.no_grad()
def eval_smolvlm_vqa(
    repo: str,
    device: str,
    batch_size: int = 16,
) -> dict[str, dict[str, Any]]:
    """Evaluate SmolVLM-256M-Instruct on the 100% full 4-dataset VQA suite using identical matching."""
    from datasets import load_dataset
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as _VLMCls
    except ImportError:
        from transformers import AutoModelForVision2Seq as _VLMCls

    processor = AutoProcessor.from_pretrained(repo)
    processor.tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = _VLMCls.from_pretrained(repo, dtype=dtype).to(device).eval()

    out: dict[str, dict[str, Any]] = {}
    for tag, ds_repo, cfg, split in VQA_SPECS:
        t0 = time.time()
        try:
            ds = load_dataset(ds_repo, cfg, split=split) if cfg else load_dataset(ds_repo, split=split)
        except Exception as exc:
            out[tag] = {"error": str(exc)}
            continue

        total = len(ds)
        correct = 0
        scored = 0
        max_new = 12 if tag == "ai2d" else 32

        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            batch_imgs = []
            batch_prompts = []
            batch_golds = []
            for i in range(start, end):
                parsed = format_vqa_item(tag, ds[i])
                if parsed is None:
                    continue
                img, q, golds = parsed
                msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{q}\nAnswer concisely."}]}]
                prompt = processor.apply_chat_template(msg, add_generation_prompt=True)
                batch_imgs.append([img.convert("RGB")])
                batch_prompts.append(prompt)
                batch_golds.append(golds)
            if not batch_prompts:
                continue

            inputs = processor(text=batch_prompts, images=batch_imgs, return_tensors="pt", padding=True).to(device)
            gen_ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
            preds = processor.batch_decode(trimmed, skip_special_tokens=True)
            for pred, golds in zip(preds, batch_golds):
                scored += 1
                if match_vqa_answer(pred, golds):
                    correct += 1

        out[tag] = {
            "acc": round(100.0 * correct / max(1, scored), 2),
            "correct": correct,
            "n": scored,
            "secs": round(time.time() - t0, 1),
        }
        print(f"[compare] {repo} vqa {tag} (n={scored}): {out[tag]}", flush=True)

    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Full-split peer comparison suite for Kestrel")
    ap.add_argument("--kestrel-ckpt", required=True)
    ap.add_argument("--kestrel-tok", required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--model-name", default="", help="Override model display name in report JSON")
    ap.add_argument("--train-tokens-b", type=float, default=None, help="Override train_tokens_b metadata (default: infer from ckpt)")
    ap.add_argument("--ctx", default="", help="Override context length label (default: infer from ckpt)")
    ap.add_argument("--skip-vlm-peer", action="store_true")
    ap.add_argument("--skip-text-peers", action="store_true")
    args = ap.parse_args(argv)

    from tokenizers import Tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load 100% FULL 8-task splits (n=0 => zero subsampling)
    items = load_bench(args.bench_dir, MC_TASKS, n=0)
    counts = {t: len(v) for t, v in items.items()}
    print(f"[compare] loaded FULL 8-task bench: {sum(counts.values())} items {counts}", flush=True)

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "task_counts": counts,
        "text_models": [],
        "vlm_peers": {},
    }

    # 1. Kestrel full 8-task evaluation (k=4)
    t0 = time.time()
    tok = Tokenizer.from_file(args.kestrel_tok)
    kestrel = load_checkpoint(args.kestrel_ckpt, device=device)
    k_res = bench(kestrel, tok, items, [4], dev=device, max_len=1024, batch=args.batch_size)

    # Derive accurate model metadata from the loaded checkpoint instead of hardcoding v1 values
    raw_ckpt = torch.load(args.kestrel_ckpt, map_location="cpu", weights_only=False) if Path(args.kestrel_ckpt).is_file() else {}
    ckpt_cfg = raw_ckpt.get("config") or {}
    ckpt_step = raw_ckpt.get("step")
    params_m = round(kestrel.num_params() / 1e6, 2)
    inferred_toks_b: float | None = None
    if args.train_tokens_b is not None:
        inferred_toks_b = round(args.train_tokens_b, 2)
    elif ckpt_step is not None and ckpt_cfg.get("batch") and ckpt_cfg.get("seq"):
        inferred_toks_b = round((int(ckpt_step) * int(ckpt_cfg["batch"]) * int(ckpt_cfg["seq"])) / 1e9, 2)
    if args.ctx:
        ctx_label = args.ctx
    else:
        yarn_s = float(ckpt_cfg.get("yarn") or ckpt_cfg.get("yarn_scale") or 0.0)
        base_seq = int(ckpt_cfg.get("yarn_orig") or ckpt_cfg.get("seq") or ckpt_cfg.get("max_seq") or 4096)
        eff_ctx = int(base_seq * yarn_s) if yarn_s > 1 else base_seq
        ctx_label = f"{eff_ctx // 1024}K" if eff_ctx >= 1024 else str(eff_ctx)

    k_entry: dict[str, Any] = {
        "name": args.model_name or ckpt_cfg.get("name") or "Kestrel (ours)",
        "repo": args.kestrel_ckpt,
        "params_m": params_m,
        **({"vlm_params_m": params_m} if kestrel.c.vision else {}),
        **({"train_tokens_b": inferred_toks_b} if inferred_toks_b is not None else {}),
        "ctx": ctx_label,
        **{t: k_res[f"{t}@k4"] for t in items},
        "avg": k_res["avg@k4"],
        "secs": round(time.time() - t0, 1),
    }
    report["text_models"].append(k_entry)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[compare] Kestrel (full {sum(counts.values())} items): avg={k_entry['avg']}% ({k_entry['secs']}s)", flush=True)
    del kestrel
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # 2. Peer HF CausalLMs on exact same 100% full 33,890 items
    if not args.skip_text_peers:
        for spec in DEFAULT_TEXT_PEERS:
            try:
                res = eval_hf_text_peer(spec, items, device=device, batch_size=args.batch_size)
                report["text_models"].append(res)
            except Exception as exc:
                print(f"[compare] {spec['name']} failed: {exc}", flush=True)
                report["text_models"].append({"name": spec["name"], "repo": spec["repo"], "error": str(exc)})
            out_path.write_text(json.dumps(report, indent=2))

    # 3. SmolVLM-256M-Instruct on exact same 100% full 4-dataset VQA suite
    if not args.skip_vlm_peer:
        try:
            report["vlm_peers"][DEFAULT_VLM_PEER] = eval_smolvlm_vqa(DEFAULT_VLM_PEER, device=device)
        except Exception as exc:
            report["vlm_peers"][DEFAULT_VLM_PEER] = {"error": str(exc)}
        out_path.write_text(json.dumps(report, indent=2))

    print(f"[compare] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
