"""Downstream cloze and generative benchmarks for Kestrel, swept across loop depths k.

Usage:
    python -m kestrel.eval.benchmarks build --out E/bench
    python -m kestrel.eval.benchmarks run --ckpt CKPT --tok tokenizer.json --bench E/bench [--k 1,2,4]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

MC_TASKS = [
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "openbookqa",
    "boolq",
    "commonsense_qa",
    "mmlu",
]
GEN_TASKS = ["gsm8k"]


def _hs_clean(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def build_items(task: str) -> list[dict[str, Any]]:
    """Download and format benchmark items for a single task."""
    from datasets import load_dataset

    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        return [
            {
                "ctx": _hs_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()),
                "choices": [" " + _hs_clean(e) for e in r["endings"]],
                "gold": int(r["label"]),
            }
            for r in ds
        ]
    if task in ("arc_easy", "arc_challenge"):
        cfg = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = load_dataset("allenai/ai2_arc", cfg, split="test")
        return [
            {
                "ctx": f"Question: {r['question']}\nAnswer:",
                "choices": [" " + t for t in r["choices"]["text"]],
                "gold": r["choices"]["label"].index(r["answerKey"]),
            }
            for r in ds
            if r["answerKey"] in r["choices"]["label"]
        ]
    if task == "winogrande":
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        out: list[dict[str, Any]] = []
        for r in ds:
            pre, suf = r["sentence"].split("_", 1)
            out.append(
                {
                    "ctxs": [pre + r["option1"], pre + r["option2"]],
                    "cont": " " + suf.strip(),
                    "gold": int(r["answer"]) - 1,
                }
            )
        return out
    if task == "openbookqa":
        ds = load_dataset("allenai/openbookqa", "main", split="test")
        return [
            {
                "ctx": f"Question: {r['question_stem']}\nAnswer:",
                "choices": [" " + t for t in r["choices"]["text"]],
                "gold": r["choices"]["label"].index(r["answerKey"]),
            }
            for r in ds
        ]
    if task == "boolq":
        ds = load_dataset("google/boolq", split="validation")
        return [
            {
                "ctx": f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:",
                "choices": [" no", " yes"],
                "gold": int(r["answer"]),
            }
            for r in ds
        ]
    if task == "commonsense_qa":
        ds = load_dataset("tau/commonsense_qa", split="validation")
        return [
            {
                "ctx": f"Question: {r['question']}\nAnswer:",
                "choices": [" " + t for t in r["choices"]["text"]],
                "gold": r["choices"]["label"].index(r["answerKey"]),
            }
            for r in ds
        ]
    if task == "mmlu":
        ds = load_dataset("cais/mmlu", "all", split="test")
        return [
            {
                "ctx": (
                    f"The following is a question about {r['subject'].replace('_', ' ')}.\n\n"
                    f"Question: {r['question']}\nAnswer:"
                ),
                "choices": [" " + c for c in r["choices"]],
                "gold": int(r["answer"]),
            }
            for r in ds
        ]
    if task == "gsm8k":
        tr = load_dataset("openai/gsm8k", "main", split="train").select(range(5))
        shots = "".join(
            f"Question: {r['question']}\nAnswer: {r['answer'].split('####')[0].strip()} "
            f"The answer is {r['answer'].split('####')[1].strip()}.\n\n"
            for r in tr
        )
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [
            {"prompt": shots + f"Question: {r['question']}\nAnswer:", "answer": r["answer"].split("####")[1].strip()}
            for r in ds
        ]
    raise ValueError(f"Unknown benchmark task: {task!r}")


def cmd_build(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for task in MC_TASKS + GEN_TASKS:
        path = out / f"{task}.jsonl"
        if path.exists():
            continue
        items = build_items(task)
        random.Random(0).shuffle(items)
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        os.replace(tmp, path)
        print(f"{task}: {len(items)} items", flush=True)


def load_bench(
    bench_dir: str | Path,
    tasks: list[str] | None = None,
    n: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for task in tasks or (MC_TASKS + GEN_TASKS):
        path = Path(bench_dir) / f"{task}.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            items = [json.loads(line) for line in f]
        out[task] = items[:n] if n else items
    return out


def _requests(task: str, item: dict[str, Any]) -> list[tuple[str, str]]:
    if task == "winogrande":
        return [(ctx, item["cont"]) for ctx in item["ctxs"]]
    return [(item["ctx"], choice) for choice in item["choices"]]


def _score_batch(
    model: Any,
    tok: Any,
    reqs: list[tuple[str, str]],
    k: int,
    dev: str | Any,
    max_len: int,
) -> list[float]:
    """Compute summed log-probability of each continuation given its context."""
    import torch

    seqs: list[list[int]] = []
    spans: list[int] = []
    for ctx, cont in reqs:
        c_ids = tok.encode(ctx, add_special_tokens=False).ids
        full_ids = tok.encode(ctx + cont, add_special_tokens=False).ids
        if len(full_ids) > len(c_ids) and full_ids[: len(c_ids)] == c_ids:
            ids = full_ids[-max_len - 1 :]
            n_cont = len(full_ids) - len(c_ids)
        else:
            x_ids = tok.encode(cont, add_special_tokens=False).ids
            ids = (c_ids + x_ids)[-max_len - 1 :]
            n_cont = len(x_ids)
        n_cont = min(n_cont, len(ids) - 1)
        seqs.append(ids)
        spans.append(n_cont)

    max_seq = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_seq - 1), 1, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s) - 1] = torch.tensor(s[:-1])

    dev_s = str(dev)
    if dev_s.startswith("cuda"):
        amp_ctx = torch.autocast("cuda", torch.bfloat16)
    elif dev_s.startswith("mps"):
        amp_ctx = torch.autocast("mps", torch.float16)
    else:
        amp_ctx = torch.autocast("cpu", enabled=False)
    with torch.no_grad(), amp_ctx:
        logits, _, _ = model(x.to(dev), k=k)
    log_probs = logits.float().log_softmax(-1)

    scores: list[float] = []
    for i, (s, n_cont) in enumerate(zip(seqs, spans)):
        tgt = torch.tensor(s[len(s) - n_cont :], device=log_probs.device)
        pos = torch.arange(len(s) - 1 - n_cont, len(s) - 1, device=log_probs.device)
        scores.append(float(log_probs[i, pos, tgt].sum()))
    return scores


def _extract_number(text: str) -> str | None:
    matches = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return matches[-1].replace(",", "").rstrip(".") if matches else None


def bench(
    model: Any,
    tok: Any,
    items: dict[str, list[dict[str, Any]]],
    ks: list[int],
    dev: str | Any = "cuda",
    rank: int = 0,
    world: int = 1,
    max_len: int = 1024,
    batch: int = 32,
    gen_tokens: int = 192,
) -> dict[str, float]:
    """Evaluate a model on multiple-choice and generative benchmarks across loop counts `ks`."""
    import torch

    was_training = model.training
    model.eval()
    results: dict[str, float] = {}

    for k in ks:
        for task, task_items in items.items():
            correct = torch.zeros(2, device=dev)
            if task in GEN_TASKS:
                eos = tok.token_to_id("<|endoftext|>")
                stop = set() if world > 1 else {eos} | {i for t, i in tok.get_vocab().items() if "ĊĊ" in t}
                for it in task_items:
                    ids = tok.encode(it["prompt"], add_special_tokens=False).ids[-(max_len - gen_tokens) :]
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=str(dev).startswith("cuda")):
                        gen = model.generate(
                            torch.tensor([ids], device=dev),
                            max_new=gen_tokens,
                            k=k,
                            temperature=0,
                            stop=stop,
                        )
                    text = tok.decode(gen[0, len(ids) :].tolist()).split("Question:")[0]
                    correct[0] += float(_extract_number(text) == _extract_number(it["answer"]))
            else:
                reqs: list[tuple[str, str]] = []
                for it in task_items:
                    reqs.extend(_requests(task, it))
                scores: list[float] = []
                for b in range(0, len(reqs), batch):
                    scores.extend(_score_batch(model, tok, reqs[b : b + batch], k, dev, max_len))
                pos = 0
                for it in task_items:
                    rq = _requests(task, it)
                    s = scores[pos : pos + len(rq)]
                    pos += len(rq)
                    lens = [max(1, len(c)) for _, c in rq]
                    correct[0] += float(max(range(len(s)), key=lambda idx: s[idx]) == it["gold"])
                    correct[1] += float(max(range(len(s)), key=lambda idx: s[idx] / lens[idx]) == it["gold"])

            n = len(task_items)
            use_norm = task not in GEN_TASKS and task not in ("winogrande", "boolq")
            results[f"{task}@k{k}"] = round(100.0 * float(correct[1 if use_norm else 0]) / max(n, 1), 2)

        results[f"avg@k{k}"] = round(sum(results[f"{t}@k{k}"] for t in items) / max(len(items), 1), 2)

    if was_training:
        model.train()
    return results


def cmd_run(args: argparse.Namespace) -> None:
    from tokenizers import Tokenizer

    from kestrel.model.checkpoint import load_checkpoint

    tok = Tokenizer.from_file(args.tok)
    model = load_checkpoint(args.ckpt, "cuda", {})
    items = load_bench(args.bench, args.tasks.split(",") if args.tasks else None, args.n)
    t0 = time.time()
    res: dict[str, Any] = bench(model, tok, items, [int(x) for x in args.k.split(",")], max_len=args.max_len)
    res["_n"] = {t: len(v) for t, v in items.items()}
    res["_secs"] = round(time.time() - t0)
    print(json.dumps(res, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Kestrel downstream benchmark suite")
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt")
    ap.add_argument("--tok")
    ap.add_argument("--bench")
    ap.add_argument("--k", default="1,2,4")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args()
    {"build": cmd_build, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
