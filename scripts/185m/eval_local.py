#!/usr/bin/env python3
"""Evaluate all final Kestrel v1 candidate checkpoints (Stage 5 GRPO, Stage 4d, 50/50 Soup)
on 100% full official splits locally on Apple Silicon MPS ($0):
  - Full 8-task cloze suite (33,890 items)
  - Full GPQA Diamond (198 items)
  - Full MMLU-Pro (12,032 items)
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from kestrel.eval.benchmarks import MC_TASKS, bench, build_items, load_bench
from kestrel.eval.lfm_suite import load_gpqa_diamond, load_mmlu_pro, score_mc_kestrel
from kestrel.model.checkpoint import load_checkpoint

REPO = os.environ.get("KESTREL_HF_REPO", "")
CANDIDATES = [
    ("stage5_grpo", "looped-slm/m4-108m/runs/M4_108M_stage5_grpo/ckpt.pt", Path("artifacts/stage5/ckpt.pt")),
    ("stage4d_swe_vlm", "looped-slm/m4-108m/runs/M4_108M_stage4d_swe_vlm/ckpt.pt", Path("artifacts/stage4d/ckpt.pt")),
    ("kestrel_soup", "looped-slm/m4-108m/runs/M4_108M_kestrel_soup/ckpt.pt", Path("artifacts/stage4d/soup_ckpt.pt")),
]


def ensure_ckpts(token: str) -> None:
    for name, remote, dst in CANDIDATES:
        if dst.exists() and dst.stat().st_size > 100_000_000:
            print(f"[download] {name} already local ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        if not REPO:
            raise SystemExit("Set KESTREL_HF_REPO to download missing checkpoints (or place them under artifacts/)")
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download] fetching {name} from {REPO}/{remote}...", flush=True)
        tmp = dst.parent / f"_tmp_{name}"
        p = hf_hub_download(REPO, remote, repo_type="model", token=token, local_dir=str(tmp))
        shutil.move(p, dst)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[download] saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


def ensure_bench_dir(bench_dir: Path) -> None:
    bench_dir.mkdir(parents=True, exist_ok=True)
    for task in MC_TASKS:
        path = bench_dir / f"{task}.jsonl"
        if path.exists() and path.stat().st_size > 1000:
            continue
        print(f"[bench] building full official split: {task}...", flush=True)
        items = build_items(task)
        tmp = path.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        os.replace(tmp, path)
        print(f"[bench] {task}: {len(items)} items", flush=True)


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    assert token, "HF_TOKEN env var required"
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] device={dev}", flush=True)

    ensure_ckpts(token)
    bench_dir = Path("data/bench")
    ensure_bench_dir(bench_dir)

    tok = Tokenizer.from_file("artifacts/stage4/tokenizer.json")
    mc_items = load_bench(bench_dir, tasks=MC_TASKS, n=0)
    gpqa_items = load_gpqa_diamond()
    mmlu_pro_items = load_mmlu_pro()
    print(
        f"[eval] loaded 8-task ({sum(len(v) for v in mc_items.values())} items), "
        f"GPQA ({len(gpqa_items)}), MMLU-Pro ({len(mmlu_pro_items)})",
        flush=True,
    )

    out_path = Path("artifacts/final_candidates_eval.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for name, _, ckpt_path in CANDIDATES:
        if name in results and "mmlu_pro" in results[name]:
            print(f"[eval] skipping {name} (already complete)", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== Evaluating {name} ({ckpt_path}) on {dev} ===", flush=True)
        model = load_checkpoint(ckpt_path, device=dev)
        if dev == "mps":
            model = model.to(torch.float16)

        # 1. Full GPQA Diamond (198) + MMLU-Pro (12,032) first (~3 min)
        gpqa = score_mc_kestrel(model, tok, gpqa_items, k=4, device=dev, batch_size=16)
        print(f"[{name}] GPQA Diamond: {gpqa['acc']}% ({gpqa['correct']}/{gpqa['n']}) in {gpqa['secs']}s", flush=True)
        mpro = score_mc_kestrel(model, tok, mmlu_pro_items, k=4, device=dev, batch_size=16)
        print(f"[{name}] MMLU-Pro:     {mpro['acc']}% ({mpro['correct']}/{mpro['n']}) in {mpro['secs']}s", flush=True)

        # 2. Full 33,890-item 8-task cloze suite
        t_cloze = time.time()
        scores = bench(model, tok, mc_items, ks=[4], dev=dev, max_len=1024, batch=64)
        per_task = {t: round(scores[f"{t}@k4"] * 100.0, 2) for t in MC_TASKS}
        avg = round(sum(per_task.values()) / len(per_task), 2)
        cloze_secs = round(time.time() - t_cloze, 1)
        print(f"[{name}] 8-Task Avg:   {avg}% ({cloze_secs}s) | {per_task}", flush=True)

        results[name] = {
            "ckpt": str(ckpt_path),
            "avg_8task": avg,
            "per_task": per_task,
            "cloze_secs": cloze_secs,
            "gpqa_diamond": gpqa,
            "mmlu_pro": mpro,
            "total_secs": round(time.time() - t0, 1),
        }
        out_path.write_text(json.dumps(results, indent=2))
        del model
        gc.collect()
        if dev == "mps":
            torch.mps.empty_cache()

    print("\n=== ALL FINAL CANDIDATES EVALUATED ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
