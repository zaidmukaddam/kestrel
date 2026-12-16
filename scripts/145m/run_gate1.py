"""Kestrel v2 Gate 1 runner (2.0B textbook tokens, pure CE, RunPod H100 80GB).

Workflow:
  1. Stream Gate 1 shards from `<hf-tokens-repo>` (8 GB rolling LRU cache)
     and download `tokenizer.json` from `<hf-repo>`.
  2. Train `Kestrel-v2-145M` (4+6x4+4, d=896, H=14/2, 32K vocab, fixed k=4, bptt=4, pure CE)
     for 2.0B tokens (7,629 steps x 262K tok), saving immutable milestones at 1.31B (mid-plateau),
     1.60B (pre-decay resume point for 10B/20B/30B scale-up), and 2.00B (post-cooldown), with
     20-min atomic local + async HF checkpoints to `<hf-repo>`.
  3. Run full 33,890-item 8-task cloze eval at BOTH 1.31B (vs v1's 34.27%) and 2.00B
     (vs v1's 35.08% at 2.62B), plus full MMLU-Pro + GPQA cloze at 2.00B.
  4. Upload all eval JSONs + final summary to `<hf-repo>/<run>/`.
  5. If `--self-delete-pod` is passed and `RUNPOD_POD_ID` is set, terminate the RunPod pod
     immediately after uploads complete so idle spend is $0.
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
    print(f"[gate1] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _upload(repo_id: str, local: Path, remote_rel: str) -> None:
    if not local.exists():
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo=remote_rel,
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[gate1] uploaded {local} -> {repo_id}/{remote_rel}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Kestrel v2 Gate 1 (2.0B pure-CE) + full evals")
    ap.add_argument("--name", default="v2_145m_gate1")
    ap.add_argument("--work-dir", default="/workspace/kestrel_v2_gate1")
    ap.add_argument("--hf-repo", default=os.environ.get("KESTREL_HF_REPO", ""), help="HF model repo for checkpoints and tokenizer")
    ap.add_argument("--hf-tokens-repo", default=os.environ.get("KESTREL_HF_TOKENS_REPO", ""), help="HF dataset repo for Gate 1 token shards")
    ap.add_argument("--per-pass-attn", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--self-delete-pod", action="store_true", help="Delete RUNPOD_POD_ID once evals + uploads succeed")
    args = ap.parse_args()
    if not args.hf_repo or not args.hf_tokens_repo:
        ap.error("Pass --hf-repo and --hf-tokens-repo (or set KESTREL_HF_REPO and KESTREL_HF_TOKENS_REPO)")

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    repo_root = Path(__file__).resolve().parents[2]
    work = Path(args.work_dir)
    shards_dir = work / "shards"
    run_dir = work / "runs" / args.name
    eval_dir = work / "evals" / args.name
    for d in (shards_dir, run_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Fetch custom v2 32K tokenizer from dedicated private HF repo
    from huggingface_hub import hf_hub_download

    tok_path = work / "tokenizer.json"
    if not tok_path.exists():
        dl = hf_hub_download(args.hf_repo, "tokenizer/tokenizer.json", repo_type="model")
        tok_path.write_bytes(Path(dl).read_bytes())
    print(f"[gate1] tokenizer ready: {tok_path}", flush=True)

    # 2. Train 2.0B tokens (pure CE, 4+6x4+4, d=896, H=14/2, 32K vocab, fixed k=4, bptt=4)
    t_train0 = time.time()
    train_cmd = [
        sys.executable, "-m", "kestrel.training.train",
        "--name", args.name,
        "--tokens", str(shards_dir),
        "--hf-tokens-repo", args.hf_tokens_repo,
        "--max-cache-gb", "8.0",
        "--hf-repo", args.hf_repo,
        "--out", str(run_dir),
        "--mix", str(repo_root / "configs" / "145m_textbook_mix.json"),
        "--tokenizer", str(tok_path),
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
        "--total-tokens", "2000000000",
        "--lr", str(args.lr),
        "--warmup", "300",
        "--decay", "0.2",
        "--wd", "0.1",
        "--clip", "1.0",
        "--ckpt-mins", "20",
        "--ckpt-every", "1000",
        "--eval-every", "500",
        "--log-every", "20",
        "--milestone-tokens", "1.31e9,1.6e9,2.0e9",
        "--compile",
    ]
    if args.per_pass_attn:
        train_cmd.append("--per-pass-attn")
    _run(train_cmd, cwd=repo_root)
    train_secs = round(time.time() - t_train0, 1)

    # 3. Full 33,890-item 8-task cloze eval at 1.31B (vs v1 34.27%) and 2.00B (vs v1 35.08% @ 2.62B)
    t_eval0 = time.time()
    bench_dir = work / "bench"
    if not (bench_dir / "hellaswag.jsonl").exists():
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=args.hf_repo,
                repo_type="model",
                allow_patterns=["evaldata/bench/*.jsonl"],
                local_dir=str(work),
            )
            dl_bench = work / "evaldata" / "bench"
            if (dl_bench / "hellaswag.jsonl").exists():
                bench_dir = dl_bench
        except Exception as exc:
            print(f"[gate1] remote bench fetch skipped ({exc}); building locally...", flush=True)
    if not (bench_dir / "hellaswag.jsonl").exists():
        _run([sys.executable, "-m", "kestrel.eval.benchmarks", "build", "--out", str(bench_dir)], cwd=repo_root)

    ckpt_131 = run_dir / "milestones" / "ckpt_1.31B.pt"
    ckpt_200 = run_dir / "ckpt.pt"
    out_131 = eval_dir / "cloze_1.31B.json"
    out_200 = eval_dir / "cloze_2.00B.json"
    out_lfm = eval_dir / "lfm_2.00B.json"

    if ckpt_131.exists():
        _run([
            sys.executable, "-m", "kestrel.eval.compare_baselines",
            "--kestrel-ckpt", str(ckpt_131),
            "--kestrel-tok", str(tok_path),
            "--bench-dir", str(bench_dir),
            "--batch-size", str(args.eval_batch_size),
            "--skip-text-peers", "--skip-vlm-peer",
            "--out", str(out_131),
        ], cwd=repo_root)
        _upload(args.hf_repo, out_131, f"{args.name}/evals/cloze_1.31B.json")

    _run([
        sys.executable, "-m", "kestrel.eval.compare_baselines",
        "--kestrel-ckpt", str(ckpt_200),
        "--kestrel-tok", str(tok_path),
        "--bench-dir", str(bench_dir),
        "--batch-size", str(args.eval_batch_size),
        "--skip-text-peers", "--skip-vlm-peer",
        "--out", str(out_200),
    ], cwd=repo_root)
    _upload(args.hf_repo, out_200, f"{args.name}/evals/cloze_2.00B.json")

    # Full LFM suite (MMLU-Pro 12,032 + GPQA 198) at 2.00B
    _run([
        sys.executable, "-m", "kestrel.eval.lfm_suite",
        "--kestrel-ckpt", str(ckpt_200),
        "--kestrel-tok", str(tok_path),
        "--tasks", "gpqa,mmlu_pro",
        "--k", "4",
        "--batch-size", str(args.eval_batch_size),
        "--out", str(out_lfm),
    ], cwd=repo_root)
    _upload(args.hf_repo, out_lfm, f"{args.name}/evals/lfm_2.00B.json")

    eval_secs = round(time.time() - t_eval0, 1)
    summary = {
        "run": args.name,
        "train_secs": train_secs,
        "eval_secs": eval_secs,
        "total_secs": round(train_secs + eval_secs, 1),
        "cloze_1.31B": json.loads(out_131.read_text()) if out_131.exists() else None,
        "cloze_2.00B": json.loads(out_200.read_text()) if out_200.exists() else None,
        "lfm_2.00B": json.loads(out_lfm.read_text()) if out_lfm.exists() else None,
    }
    summary_path = eval_dir / "gate1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    _upload(args.hf_repo, summary_path, f"{args.name}/evals/gate1_summary.json")
    print(f"[gate1] COMPLETE: train={train_secs}s eval={eval_secs}s", flush=True)

    # 4. Immediate self-termination on RunPod if enabled (uses GraphQL API directly, falls back to runpodctl)
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if args.self_delete_pod and pod_id:
        print(f"[gate1] deleting RunPod pod {pod_id} now...", flush=True)
        rp_key = os.environ.get("RUNPOD_API_KEY", "").strip()
        deleted = False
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
                    print("[gate1] podTerminate response:", resp.read().decode()[:200], flush=True)
                deleted = True
            except Exception as exc:
                print(f"[gate1] GraphQL podTerminate failed ({exc}); falling back to runpodctl...", flush=True)
        if not deleted:
            subprocess.run(["runpodctl", "remove", "pod", pod_id], check=False)


if __name__ == "__main__":
    main()
