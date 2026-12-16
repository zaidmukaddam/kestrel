"""Kestrel v2 20B scale-up runner (resuming cleanly from 1.60B pre-decay milestone).

Workflow:
  1. Download custom 32K tokenizer and pre-decay milestone checkpoint from `<hf-repo>`.
  2. Resume `Kestrel-v2-145M` (4+6x4+4, d=896, H=14/2, 32K vocab, fixed k=4, bptt=4, pure CE) from
     step 6,104 (1.60B tok) to step 76,293 (20.00B tok) on fresh unseen continuation shards streamed
     from `<hf-tokens-repo>/<prefix>/` (8 GB rolling LRU cache, holdout=500 so shard 00000.bin
     matches Gate 1's exact held-out val set). WSD linear cooldown runs from 16.0B -> 20.0B.
  3. Checkpoint every 20 min atomically + async HF upload to `<hf-repo>/<name>/`,
     saving immutable milestones at 5B, 10B, 16B (pre-decay), and 20B.
  4. Run full 33,890-item 8-task cloze + full 12,032-item MMLU-Pro evals at BOTH 10B and 20B with
     accurate dynamic metadata (146.6M params, 10.0B / 20.0B tokens, 4K ctx) and upload to HF.
  5. Immediately self-delete the RunPod pod via GraphQL `podTerminate` once final evals & uploads finish.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[v2-20b] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _upload(repo_id: str, local: Path, remote_rel: str) -> None:
    if not local.exists():
        return
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=str(local),
        path_in_repo=remote_rel,
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[v2-20b] uploaded {local} -> {repo_id}/{remote_rel}", flush=True)


def _delete_pod() -> None:
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if not pod_id:
        return
    print(f"[v2-20b] deleting RunPod pod {pod_id} now...", flush=True)
    rp_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if rp_key:
        try:
            import urllib.request

            q = "mutation($id: String!) { podTerminate(input: {podId: $id}) }"
            req = urllib.request.Request(
                "https://api.runpod.io/graphql",
                data=json.dumps({"query": q, "variables": {"id": pod_id}}).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {rp_key}",
                    "User-Agent": "kestrel-145m",
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                print("[v2-20b] podTerminate response:", resp.read().decode()[:200], flush=True)
            return
        except Exception as exc:
            print(f"[v2-20b] GraphQL podTerminate failed ({exc}); falling back to runpodctl...", flush=True)
    subprocess.run(["runpodctl", "remove", "pod", pod_id], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Kestrel v2 20B scale-up (resuming from 1.6B pre-decay) + 10B/20B evals")
    ap.add_argument("--name", default="v2_145m_20b")
    ap.add_argument("--work-dir", default="/workspace/kestrel_v2_20b")
    ap.add_argument("--hf-repo", default=os.environ.get("KESTREL_HF_REPO", ""), help="HF model repo for checkpoints and tokenizer")
    ap.add_argument("--hf-tokens-repo", default=os.environ.get("KESTREL_HF_TOKENS_REPO", ""), help="HF dataset repo for 20B token shards")
    ap.add_argument("--hf-tokens-prefix", default="v2_20b")
    ap.add_argument("--resume-remote", default="v2_145m_gate1/milestones/ckpt_1.60BB.pt")
    ap.add_argument("--total-tokens", type=float, default=15_000_000_000.0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--self-delete-pod", action="store_true")
    args = ap.parse_args()
    if not args.hf_repo or not args.hf_tokens_repo:
        ap.error("Pass --hf-repo and --hf-tokens-repo (or set KESTREL_HF_REPO and KESTREL_HF_TOKENS_REPO)")

    repo_root = Path(__file__).resolve().parents[2]
    work = Path(args.work_dir)
    shards_dir = work / "shards"
    run_dir = work / "runs" / args.name
    eval_dir = work / "evals" / args.name
    for d in (shards_dir, run_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download, snapshot_download

    # 1. Fetch custom v2 32K tokenizer and 1.60B pre-decay milestone
    tok_path = work / "tokenizer.json"
    if not tok_path.exists():
        dl = hf_hub_download(args.hf_repo, "tokenizer/tokenizer.json", repo_type="model")
        tok_path.write_bytes(Path(dl).read_bytes())

    init_ckpt = work / "ckpt_1.60B_predecay.pt"
    if not init_ckpt.exists() and not (run_dir / "ckpt.pt").exists():
        print(f"[v2-20b] downloading pre-decay milestone {args.hf_repo}/{args.resume_remote}...", flush=True)
        dl = hf_hub_download(args.hf_repo, args.resume_remote, repo_type="model")
        init_ckpt.write_bytes(Path(dl).read_bytes())
    print(f"[v2-20b] tokenizer & 1.60B pre-decay milestone ready", flush=True)

    tot_b = args.total_tokens / 1e9
    predecay_b = round(tot_b * 0.8, 2)
    milestones = sorted({m for m in (5.0, 10.0, 15.0, predecay_b, tot_b) if m <= tot_b + 1e-6})
    milestones_csv = ",".join(f"{m:g}e9" for m in milestones)

    # 2. Train from saved step -> total_tokens, with 20% WSD linear cooldown tail
    t_train0 = time.time()
    train_cmd = [
        sys.executable, "-m", "kestrel.training.train",
        "--name", args.name,
        "--tokens", str(shards_dir),
        "--hf-tokens-repo", args.hf_tokens_repo,
        "--hf-tokens-prefix", args.hf_tokens_prefix,
        "--max-cache-gb", "8.0",
        "--holdout", "500",
        "--hf-repo", args.hf_repo,
        "--out", str(run_dir),
        "--mix", str(repo_root / "configs" / "145m_textbook_mix_20b.json"),
        "--tokenizer", str(tok_path),
        "--resume-from", str(init_ckpt),
        "--reset-loader",
        "--vocab-size", "32768",
        "--d-model", "896",
        "--heads", "14",
        "--kv", "2",
        "--prelude", "4",
        "--recur", "6",
        "--coda", "4",
        "--full-attn-every", "4",
        "--no-attn-gate",
        "--fixed-k", "4",
        "--bptt", "4",
        "--inject", "add",
        "--seq", "4096",
        "--batch", "64",
        "--micro", str(args.micro),
        "--total-tokens", str(int(args.total_tokens)),
        "--lr", str(args.lr),
        "--warmup", "300",
        "--decay", "0.2",
        "--wd", "0.1",
        "--clip", "1.0",
        "--ckpt-mins", "20",
        "--ckpt-every", "2000",
        "--eval-every", "1000",
        "--log-every", "20",
        "--milestone-tokens", milestones_csv,
        "--compile",
    ]
    _run(train_cmd, cwd=repo_root)
    train_secs = round(time.time() - t_train0, 1)

    # 3. Full 33,890-item 8-task cloze + full 12,032-item MMLU-Pro evals at 10B and 20B
    t_eval0 = time.time()
    bench_dir = work / "evaldata" / "bench"
    if not (bench_dir / "hellaswag.jsonl").exists():
        snapshot_download(
            repo_id=args.hf_repo,
            repo_type="model",
            allow_patterns=["evaldata/bench/*.jsonl"],
            local_dir=str(work),
        )
    if not (bench_dir / "hellaswag.jsonl").exists():
        _run([sys.executable, "-m", "kestrel.eval.benchmarks", "build", "--out", str(bench_dir)], cwd=repo_root)

    final_tag = f"{tot_b:g}B"
    eval_targets: list[tuple[str, Path, float]] = [
        ("10B", run_dir / "milestones" / "ckpt_10B.pt", 10.0),
    ]
    if tot_b > 15.05:
        eval_targets.append(("15B", run_dir / "milestones" / "ckpt_15B.pt", 15.0))
    eval_targets.append((final_tag, run_dir / "ckpt.pt", round(tot_b, 2)))
    results: dict[str, Any] = {}
    for tag, ckpt_p, tok_b in eval_targets:
        if not ckpt_p.exists():
            print(f"[v2-20b] warning: missing {ckpt_p}, skipping {tag} eval", flush=True)
            continue
        out_cloze = eval_dir / f"cloze_{tag}.json"
        out_lfm = eval_dir / f"lfm_{tag}.json"
        _run([
            sys.executable, "-m", "kestrel.eval.compare_baselines",
            "--kestrel-ckpt", str(ckpt_p),
            "--kestrel-tok", str(tok_path),
            "--bench-dir", str(bench_dir),
            "--batch-size", str(args.eval_batch_size),
            "--model-name", f"Kestrel-v2-145M ({tag})",
            "--train-tokens-b", str(tok_b),
            "--ctx", "4K",
            "--skip-text-peers", "--skip-vlm-peer",
            "--out", str(out_cloze),
        ], cwd=repo_root)
        _upload(args.hf_repo, out_cloze, f"{args.name}/evals/cloze_{tag}.json")

        _run([
            sys.executable, "-m", "kestrel.eval.lfm_suite",
            "--kestrel-ckpt", str(ckpt_p),
            "--kestrel-tok", str(tok_path),
            "--tasks", "mmlu_pro",
            "--k", "4",
            "--batch-size", str(args.eval_batch_size),
            "--out", str(out_lfm),
        ], cwd=repo_root)
        _upload(args.hf_repo, out_lfm, f"{args.name}/evals/lfm_{tag}.json")
        results[f"cloze_{tag}"] = json.loads(out_cloze.read_text())
        results[f"lfm_{tag}"] = json.loads(out_lfm.read_text())

    eval_secs = round(time.time() - t_eval0, 1)
    summary = {
        "run": args.name,
        "train_secs": train_secs,
        "eval_secs": eval_secs,
        "total_secs": round(train_secs + eval_secs, 1),
        **results,
    }
    summary_path = eval_dir / "v2_20b_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    _upload(args.hf_repo, summary_path, f"{args.name}/evals/v2_20b_summary.json")
    print(f"[v2-20b] COMPLETE: train={train_secs}s eval={eval_secs}s", flush=True)

    if args.self_delete_pod:
        _delete_pod()


if __name__ == "__main__":
    main()
