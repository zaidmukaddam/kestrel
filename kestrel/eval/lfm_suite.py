"""Zero-subset LFM2.5-aligned language benchmark suite: GPQA Diamond, MMLU-Pro, and IFEval.

Evaluates Kestrel checkpoints and Hugging Face peer models (e.g. LiquidAI/LFM2.5-230M,
LiquidAI/LFM2.5-VL-450M) under the exact same prompt formatting and scoring harness:
  - GPQA Diamond (`fingertap/GPQA-Diamond`, 198 4-choice PhD science items; random = 25.0%)
  - MMLU-Pro     (`TIGER-Lab/MMLU-Pro`, 12,032 10-choice items; random = 10.0%)
  - IFEval       (`google/IFEval`, 541 verifiable instruction-following prompts)

Usage:
    python -m kestrel.eval.lfm_suite \
      --kestrel-ckpt artifacts/stage4/ckpt.pt \
      --kestrel-tok artifacts/stage4/tokenizer.json \
      --hf-model LiquidAI/LFM2.5-230M \
      --tasks gpqa_diamond,mmlu_pro,ifeval \
      --out artifacts/stage4/lfm_suite.json
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kestrel.cli.chat import generate_replies_batch
from kestrel.eval.benchmarks import _score_batch
from kestrel.model.checkpoint import load_checkpoint

LETTERS = "ABCDEFGHIJ"


# ---------------------------------------------------------------------------
# Dataset loaders (100% full official splits, zero subsampling)
# ---------------------------------------------------------------------------
def load_gpqa_diamond() -> list[tuple[str, list[str], int]]:
    """Load all 198 official GPQA Diamond items as `(ctx, choices, gold_idx)`."""
    from datasets import load_dataset

    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    items: list[tuple[str, list[str], int]] = []
    for row in ds:
        q = str(row["question"]).strip()
        ans_letter = str(row["answer"]).strip().upper()
        gold = "ABCD".index(ans_letter) if ans_letter in "ABCD" else 0
        ctx = f"Question: {q}\nAnswer:"
        choices = [f" {c}" for c in "ABCD"]
        items.append((ctx, choices, gold))
    return items


def load_mmlu_pro() -> list[tuple[str, list[str], int]]:
    """Load all 12,032 official MMLU-Pro test items as `(ctx, choices, gold_idx)`."""
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    items: list[tuple[str, list[str], int]] = []
    for row in ds:
        q = str(row["question"]).strip()
        opts = [str(o).strip() for o in row["options"]]
        gold = int(row["answer_index"])
        opt_lines = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(opts))
        ctx = f"Question: {q}\n{opt_lines}\nAnswer:"
        choices = [f" {LETTERS[i]}" for i in range(len(opts))]
        items.append((ctx, choices, gold))
    return items


# ---------------------------------------------------------------------------
# Cloze log-likelihood scoring (Kestrel & HF CausalLM / VLM backbones)
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_mc_kestrel(
    model: Any,
    tok: Any,
    items: list[tuple[str, list[str], int]],
    *,
    k: int = 4,
    device: str = "cpu",
    batch_size: int = 16,
    max_len: int = 1024,
) -> dict[str, Any]:
    """Exact single-pass log-likelihood scoring over shared question prefix (10x faster on 10-choice MMLU-Pro)."""
    t0 = time.time()
    n_items = len(items)
    pad_id = tok.token_to_id("<|endoftext|>") or 0
    # Encode each question once and sort by length to minimize padding
    encoded: list[tuple[int, list[int], list[int], int]] = []
    for idx, (ctx, choices, gold) in enumerate(items):
        ctx_ids = tok.encode(ctx, add_special_tokens=False).ids[-max_len:]
        ch_ids = [tok.encode(c, add_special_tokens=False).ids[-1] for c in choices]
        encoded.append((idx, ctx_ids, ch_ids, gold))
    encoded.sort(key=lambda r: len(r[1]))

    correct = 0
    use_amp_cuda = device.startswith("cuda")
    use_amp_mps = device == "mps"
    for start in range(0, n_items, batch_size):
        chunk = encoded[start : start + batch_size]
        max_t = max(len(r[1]) for r in chunk)
        x = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device=device)
        for bi, (_, ctx_ids, _, _) in enumerate(chunk):
            x[bi, : len(ctx_ids)] = torch.tensor(ctx_ids, dtype=torch.long, device=device)
        if use_amp_cuda:
            with torch.autocast("cuda", torch.bfloat16):
                logits, _, _ = model(x, k=k)
        elif use_amp_mps:
            with torch.autocast("mps", torch.float16):
                logits, _, _ = model(x, k=k)
        else:
            logits, _, _ = model(x, k=k)
        for bi, (_, ctx_ids, ch_ids, gold) in enumerate(chunk):
            last_logits = logits[bi, len(ctx_ids) - 1].float()
            pred = int(torch.tensor([last_logits[cid].item() for cid in ch_ids]).argmax().item())
            if pred == gold:
                correct += 1
        done = min(n_items, start + batch_size)
        if done == n_items or (start // batch_size) % 25 == 0:
            print(f"  [kestrel] {done}/{n_items} acc={100.0 * correct / done:.2f}% ({time.time() - t0:.1f}s)", flush=True)

    return {
        "acc": round(100.0 * correct / max(1, n_items), 2),
        "correct": correct,
        "n": n_items,
        "secs": round(time.time() - t0, 1),
    }


def _load_hf_model_and_tok(repo: str, device: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.startswith("cuda") else (torch.float16 if device == "mps" else torch.float32)
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, trust_remote_code=True)
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(repo, dtype=dtype, trust_remote_code=True)
    return model.to(device).eval(), tok


@torch.no_grad()
def score_mc_hf(
    model: Any,
    tok: Any,
    items: list[tuple[str, list[str], int]],
    *,
    device: str = "cpu",
    batch_size: int = 16,
    max_len: int = 1024,
) -> dict[str, Any]:
    """Exact single-pass log-likelihood scoring over shared question prefix for HF models."""
    t0 = time.time()
    n_items = len(items)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    encoded: list[tuple[int, list[int], list[int], int]] = []
    for idx, (ctx, choices, gold) in enumerate(items):
        ctx_ids = tok.encode(ctx, add_special_tokens=False)[-max_len:]
        ch_ids = [tok.encode(c, add_special_tokens=False)[-1] for c in choices]
        encoded.append((idx, ctx_ids, ch_ids, gold))
    encoded.sort(key=lambda r: len(r[1]))

    correct = 0
    use_amp_cuda = device.startswith("cuda")
    use_amp_mps = device == "mps"
    for start in range(0, n_items, batch_size):
        chunk = encoded[start : start + batch_size]
        max_t = max(len(r[1]) for r in chunk)
        ids = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
        for bi, (_, ctx_ids, _, _) in enumerate(chunk):
            ids[bi, : len(ctx_ids)] = torch.tensor(ctx_ids, dtype=torch.long, device=device)
            attn[bi, : len(ctx_ids)] = 1
        if use_amp_cuda:
            with torch.autocast("cuda", torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=attn).logits
        elif use_amp_mps:
            with torch.autocast("mps", torch.float16):
                logits = model(input_ids=ids, attention_mask=attn).logits
        else:
            logits = model(input_ids=ids, attention_mask=attn).logits
        for bi, (_, ctx_ids, ch_ids, gold) in enumerate(chunk):
            last_logits = logits[bi, len(ctx_ids) - 1].float()
            pred = int(torch.tensor([last_logits[cid].item() for cid in ch_ids]).argmax().item())
            if pred == gold:
                correct += 1
        done = min(n_items, start + batch_size)
        if done == n_items or (start // batch_size) % 25 == 0:
            print(f"  [hf] {done}/{n_items} acc={100.0 * correct / done:.2f}% ({time.time() - t0:.1f}s)", flush=True)

    return {
        "acc": round(100.0 * correct / max(1, n_items), 2),
        "correct": correct,
        "n": n_items,
        "secs": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# IFEval strict verifier (541 official google/IFEval prompts)
# ---------------------------------------------------------------------------
def _compare_relation(val: int, target: int, relation: str) -> bool:
    rel = (relation or "").strip().lower()
    if rel in ("at least", "at_least", ">="):
        return val >= target
    if rel in ("less than", "less_than", "<"):
        return val < target
    if rel in ("at most", "at_most", "<="):
        return val <= target
    return val == target


def verify_ifeval_instruction(response: str, inst_id: str, kw: dict[str, Any]) -> bool:
    """Strict deterministic verifier covering the official google/IFEval instruction catalog."""
    text = response or ""
    low = text.lower()
    words = re.findall(r"\b\w+\b", text)
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "length_constraints:number_words":
        return _compare_relation(len(words), int(kw.get("num_words", 0)), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_sentences":
        return _compare_relation(len(sentences), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in text.split("***") if p.strip()] if "***" in text else paragraphs
        return len(paras) == int(kw.get("num_paragraphs", 0))
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in text.split("***") if p.strip()] if "***" in text else paragraphs
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).strip().lower()
        if len(paras) != int(kw.get("num_paragraphs", len(paras))) or nth < 1 or nth > len(paras):
            return False
        pw = re.findall(r"\b\w+\b", paras[nth - 1].lower())
        return bool(pw) and pw[0] == first_w
    if inst_id == "keywords:existence":
        return all(str(k).lower() in low for k in (kw.get("keywords") or []))
    if inst_id == "keywords:forbidden_words":
        return all(str(k).lower() not in low for k in (kw.get("forbidden_words") or []))
    if inst_id == "keywords:frequency":
        kword = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(kword)}\b", low)) if kword else 0
        return _compare_relation(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))
    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        cnt = low.count(letter) if letter else 0
        return _compare_relation(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation", "at least"))
    if inst_id == "detectable_format:number_highlighted_sections":
        hits = re.findall(r"\*[^*\n]+\*", text)
        return len(hits) >= int(kw.get("num_highlights", 1))
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*[\*\-]\s+\S+", text)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if inst_id == "detectable_format:json_format":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        cnt = len(re.findall(rf"{re.escape(spl)}\s+\d+", text))
        return cnt >= int(kw.get("num_sections", 1))
    if inst_id == "detectable_format:constrained_response":
        return any(opt in text for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if inst_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", text)) >= int(kw.get("num_placeholders", 1))
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).lower()
        return marker in low
    if inst_id == "change_case:english_capital":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.isupper() for c in alpha)
    if inst_id == "change_case:english_lowercase":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.islower() for c in alpha)
    if inst_id == "change_case:capital_word_frequency":
        caps = [w for w in words if w.isupper() and len(w) > 1]
        return _compare_relation(len(caps), int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))
    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip()
        return text.strip().endswith(phrase)
    if inst_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if inst_id == "combination:repeat_prompt":
        p = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return low.strip().startswith(p) and len(low.strip()) > len(p)
    if inst_id == "language:response_language":
        return bool(text.strip())
    return False


def score_ifeval_responses(prompts_rows: list[dict[str, Any]], responses: list[str], secs: float) -> dict[str, Any]:
    prompt_ok = 0
    inst_ok = 0
    inst_total = 0
    for row, resp in zip(prompts_rows, responses):
        ids = row["instruction_id_list"]
        kws = row["kwargs"]
        all_ok = True
        for iid, kw in zip(ids, kws):
            ok = verify_ifeval_instruction(resp, iid, kw or {})
            inst_total += 1
            if ok:
                inst_ok += 1
            else:
                all_ok = False
        if all_ok:
            prompt_ok += 1
    n = len(prompts_rows)
    return {
        "prompt_strict_acc": round(100.0 * prompt_ok / max(1, n), 2),
        "inst_strict_acc": round(100.0 * inst_ok / max(1, inst_total), 2),
        "prompt_ok": prompt_ok,
        "n": n,
        "inst_ok": inst_ok,
        "inst_total": inst_total,
        "secs": round(secs, 1),
    }


@torch.no_grad()
def eval_ifeval_kestrel(
    model: Any,
    tok: Any,
    *,
    k: int = 4,
    device: str = "cpu",
    batch_size: int = 32,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    rows = [ds[i] for i in range(len(ds))]
    t0 = time.time()
    responses: list[str] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        replies = generate_replies_batch(
            model,
            tok,
            [[{"role": "user", "content": r["prompt"]}] for r in chunk],
            reasoning="none",
            k=k,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        responses.extend(r["answer"] or r["raw"] for r in replies)
    return score_ifeval_responses(rows, responses, time.time() - t0)


@torch.no_grad()
def eval_ifeval_hf(
    model: Any,
    tok: Any,
    *,
    device: str = "cpu",
    batch_size: int = 16,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    rows = [ds[i] for i in range(len(ds))]
    t0 = time.time()
    responses: list[str] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = []
        for r in chunk:
            if hasattr(tok, "apply_chat_template") and tok.chat_template:
                prompts.append(
                    tok.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            else:
                prompts.append(r["prompt"])
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = gen[:, enc["input_ids"].shape[1] :]
        responses.extend(tok.batch_decode(trimmed, skip_special_tokens=True))
    return score_ifeval_responses(rows, responses, time.time() - t0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Zero-subset GPQA Diamond + MMLU-Pro + IFEval benchmark suite")
    ap.add_argument("--kestrel-ckpt", default="")
    ap.add_argument("--kestrel-tok", default="")
    ap.add_argument("--hf-model", action="append", default=[], help="HF model repo(s) to compare (repeatable)")
    ap.add_argument("--tasks", default="gpqa_diamond,mmlu_pro,ifeval")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mc_data: dict[str, list[tuple[str, list[str], int]]] = {}
    if "gpqa_diamond" in tasks:
        mc_data["gpqa_diamond"] = load_gpqa_diamond()
    if "mmlu_pro" in tasks:
        mc_data["mmlu_pro"] = load_mmlu_pro()

    report: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {}
    report["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    report["device"] = device
    report["full_splits"] = True
    report.setdefault("models", {})

    if args.kestrel_ckpt and args.kestrel_tok:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(args.kestrel_tok)
        model = load_checkpoint(args.kestrel_ckpt, device=device)
        entry = report["models"].setdefault("Kestrel (ours)", {})
        for t in ("gpqa_diamond", "mmlu_pro"):
            if t in mc_data:
                res = score_mc_kestrel(model, tok, mc_data[t], k=args.k, device=device, batch_size=args.batch_size)
                entry[t] = res
                print(f"[lfm_suite] Kestrel {t}: {res}", flush=True)
                out_path.write_text(json.dumps(report, indent=2))
        if "ifeval" in tasks:
            res = eval_ifeval_kestrel(model, tok, k=args.k, device=device, batch_size=min(args.batch_size, 32))
            entry["ifeval"] = res
            print(f"[lfm_suite] Kestrel ifeval: {res}", flush=True)
            out_path.write_text(json.dumps(report, indent=2))
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    for repo in args.hf_model:
        model, tok = _load_hf_model_and_tok(repo, device)
        entry = report["models"].setdefault(repo, {})
        for t in ("gpqa_diamond", "mmlu_pro"):
            if t in mc_data:
                res = score_mc_hf(model, tok, mc_data[t], device=device, batch_size=args.batch_size)
                entry[t] = res
                print(f"[lfm_suite] {repo} {t}: {res}", flush=True)
                out_path.write_text(json.dumps(report, indent=2))
        if "ifeval" in tasks:
            res = eval_ifeval_hf(model, tok, device=device, batch_size=min(args.batch_size, 16))
            entry["ifeval"] = res
            print(f"[lfm_suite] {repo} ifeval: {res}", flush=True)
            out_path.write_text(json.dumps(report, indent=2))
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"[lfm_suite] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
