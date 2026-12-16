"""Build and upload the +18.6B unseen continuation shards for Kestrel v2 20B scale-up.

Runs fast on a cheap RunPod CPU/low-cost pod (16+ vCPU, datacenter HF link):
  - Copies Gate 1's exact `00000.bin` per source as shard 0 (so val split is 100% identical
    and directly comparable to Gate 1 when using `--holdout 500`).
  - Skips the exact parquet file indices already consumed in Gate 1 (zero overlap).
  - Packs `100M`-token (`200 MB`) uint16 `.bin` shards per source matching `configs/145m_textbook_mix_20b.json`
    (`35% cosmopedia`, `30% fwedu4`, `15% finemath4`, `12% code_edu`, `8% wikipedia`):
      cosmopedia : 66 train shards (6.60B) + val 00000.bin
      fwedu4     : 57 train shards (5.70B) + val 00000.bin (Yxanul remaining + HuggingFaceFW/fineweb-edu int_score>=4)
      finemath4  : 29 train shards (2.90B) + val 00000.bin
      code_edu   : 23 train shards (2.30B) + val 00000.bin
      wikipedia  : 15 train shards (1.50B) + val 00000.bin
      TOTAL      : 190 fresh train shards = 19.00B unseen train tokens + 0.20B val!
  - Applies exact 13-gram decontamination (`evalgrams.npy`) + cross-source `blake2b` exact dedup
    + raw-safe tokenization with our custom `32,768` tokenizer.
  - Uploads shards in batches of 10 to `<tokens-repo>/<prefix>/` and deletes local
    copies immediately so peak disk stays < 25 GB.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from kestrel.data import prep

SHARD_TOKENS = 100_000_000  # 200 MB uint16 per shard

# Gate 1 shuffled with Random(42) and consumed the first N files per source.
# We skip more than Gate 1 used so zero documents overlap with Gate 1's 1.6B pre-decay prefix.
SOURCES_20B: dict[str, dict[str, Any]] = {
    "cosmopedia": dict(
        repos=[("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/*.parquet", None, 4)],
        train_shards=66,  # 6.60B
    ),
    "fwedu4": dict(
        repos=[
            ("Yxanul/fineweb-edu-highest-quality-2025", "data/*.parquet", 4, 65),
            ("HuggingFaceFW/fineweb-edu", "sample/100BT/*.parquet", 4, 0),
        ],
        train_shards=57,  # 5.70B
    ),
    "finemath4": dict(
        repos=[("HuggingFaceTB/finemath", "finemath-4plus/*.parquet", None, 6)],
        train_shards=29,  # 2.90B
    ),
    "code_edu": dict(
        repos=[("OpenCoder-LLM/opc-fineweb-code-corpus", "data/*.parquet", None, 5)],
        train_shards=23,  # 2.30B
    ),
    "wikipedia": dict(
        repos=[("wikimedia/wikipedia", "20231101.en/*.parquet", None, 5)],
        train_shards=15,  # 1.50B
    ),
}

_EG: np.ndarray | None = None
_TOK_RAW: Any = None
_EOS: int = 0


def _init_worker(eg_path: str, tok_path: str) -> None:
    global _EG, _TOK_RAW, _EOS
    from tokenizers import Tokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _EG = np.load(eg_path, mmap_mode="r")
    tok = Tokenizer.from_file(tok_path)
    _EOS = tok.token_to_id("<|endoftext|>")
    raw_cfg = json.loads(tok.to_str())
    raw_cfg["added_tokens"] = []
    _TOK_RAW = Tokenizer.from_str(json.dumps(raw_cfg))


def _clean_and_tok_chunk(texts: list[str]) -> tuple[list[int], list[np.ndarray], int, int]:
    """Filter, 13-gram decontaminate, hash, and tokenize a batch of docs in one worker pass."""
    assert _EG is not None and _TOK_RAW is not None
    eg = _EG
    eg_max = len(eg) - 1
    kept_t: list[str] = []
    kept_h: list[int] = []
    contam = short = 0
    for t in texts:
        if not t or len(t) < 200:
            short += 1
            continue
        g = prep.ngram_hashes(t)
        if len(g):
            idx = np.searchsorted(eg, g).clip(max=eg_max)
            if (eg[idx] == g).any():
                contam += 1
                continue
        kept_t.append(t)
        kept_h.append(prep.doc_hash(t))
    if not kept_t:
        return [], [], contam, short
    enc = _TOK_RAW.encode_batch(kept_t, add_special_tokens=False)
    toks = [np.asarray(e.ids + [_EOS], dtype=np.uint16) for e in enc]
    return kept_h, toks, contam, short


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _upload_batch(api: Any, tokens_repo: str, prefix: str, batch: list[tuple[Path, str]]) -> None:
    if not batch:
        return
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=f"{prefix}/{rel}", path_or_fileobj=str(p)) for p, rel in batch]
    for attempt in range(5):
        try:
            api.create_commit(
                repo_id=tokens_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Add {len(ops)} shards under {prefix}",
            )
            break
        except Exception as exc:
            if attempt == 4:
                raise
            log(f"  upload commit retry {attempt + 1}: {exc}")
            time.sleep(10 * (attempt + 1))
    for p, _ in batch:
        try:
            p.unlink()
        except OSError:
            pass
    log(f"  uploaded & evicted {len(batch)} shards -> {tokens_repo}/{prefix}/")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 19B unseen continuation shards for Kestrel v2 20B")
    ap.add_argument("--work-dir", default="/workspace/prep_20b")
    ap.add_argument("--workers", type=int, default=max(4, min(16, (os.cpu_count() or 8) - 2)))
    ap.add_argument("--model-repo", default=os.environ.get("KESTREL_HF_REPO", ""), help="HF model repo holding tokenizer/tokenizer.json")
    ap.add_argument("--tokens-repo", default=os.environ.get("KESTREL_HF_TOKENS_REPO", ""), help="HF dataset repo for 20B token shards")
    ap.add_argument("--evalgrams", default="", help="Local path to evalgrams.npy (or run `python -m kestrel.data.prep evalgrams`)")
    ap.add_argument("--prefix", default="v2_20b")
    ap.add_argument("--self-delete-pod", action="store_true")
    args = ap.parse_args()
    if not args.model_repo or not args.tokens_repo:
        ap.error("Pass --model-repo and --tokens-repo (or set KESTREL_HF_REPO and KESTREL_HF_TOKENS_REPO)")

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    work = Path(args.work_dir)
    raw_dir = work / "raw_tmp"
    stage_dir = work / "shards_stage"
    for d in (work, raw_dir, stage_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Locate evalgrams.npy (or generate locally) and fetch custom 32K tokenizer
    eg_path = Path(args.evalgrams) if args.evalgrams else work / "evalgrams.npy"
    if not eg_path.exists():
        log("building evalgrams.npy locally via kestrel.data.prep evalgrams...")
        subprocess.run([sys.executable, "-m", "kestrel.data.prep", "evalgrams", "--dir", str(eg_path.parent)], check=True)
    tok_path = work / "tokenizer.json"
    if not tok_path.exists():
        dl = hf_hub_download(args.model_repo, "tokenizer/tokenizer.json", repo_type="model")
        shutil.copy2(dl, tok_path)

    # Load any existing index.json under prefix for resumability
    index: dict[str, dict[str, int]] = {}
    existing_remote = set(api.list_repo_files(args.tokens_repo, repo_type="dataset"))
    if f"{args.prefix}/index.json" in existing_remote:
        dl = hf_hub_download(args.tokens_repo, f"{args.prefix}/index.json", repo_type="dataset")
        index = json.loads(Path(dl).read_text())
        log(f"resumed existing remote index.json ({sum(len(v) for v in index.values())} shards)")

    # 2. Ensure exact Gate 1 00000.bin val shards are copied as shard 00000.bin under v2_20b/
    val_ops: list[tuple[Path, str]] = []
    for name in SOURCES_20B:
        rel = f"{name}/00000.bin"
        if f"{args.prefix}/{rel}" in existing_remote and name in index and "00000.bin" in index[name]:
            continue
        dl = hf_hub_download(args.tokens_repo, rel, repo_type="dataset")
        local_val = stage_dir / rel
        local_val.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dl, local_val)
        index.setdefault(name, {})["00000.bin"] = local_val.stat().st_size // 2
        val_ops.append((local_val, rel))
    if val_ops:
        _upload_batch(api, args.tokens_repo, args.prefix, val_ops)

    # 3. Build unseen continuation shards per source
    seen: set[int] = set()
    t_all = time.time()

    with Pool(args.workers, initializer=_init_worker, initargs=(str(eg_path), str(tok_path))) as pool:
        for name, spec in SOURCES_20B.items():
            want_train = spec["train_shards"]
            done_train = sum(1 for k in index.get(name, {}) if k != "00000.bin")
            if done_train >= want_train:
                log(f"{name}: already complete ({done_train}/{want_train} train shards), skipping")
                continue

            # Build ordered file queue skipping Gate 1 files
            file_queue: list[tuple[str, str, int | None]] = []
            for repo_id, glob_pat, min_score, skip_n in spec["repos"]:
                fs = sorted(
                    f for f in api.list_repo_files(repo_id, repo_type="dataset")
                    if fnmatch.fnmatch(f, glob_pat)
                )
                random.Random(42).shuffle(fs)
                for f in fs[skip_n:]:
                    file_queue.append((repo_id, f, min_score))

            log(f"start {name}: need {want_train - done_train} more 100M-tok train shards from {len(file_queue)} files")
            shard_idx = done_train + 1  # 00000.bin is held-out val
            buf: list[np.ndarray] = []
            buf_len = 0
            pending_upload: list[tuple[Path, str]] = []
            docs_tot = contam_tot = dup_tot = 0
            t_src = time.time()

            def _dl_one(item: tuple[str, str, int | None]) -> tuple[str, str, int | None, Path]:
                repo_id, fn_arg, ms = item
                for attempt in range(5):
                    try:
                        p = Path(hf_hub_download(repo_id, fn_arg, repo_type="dataset", local_dir=str(raw_dir)))
                        return repo_id, fn_arg, ms, p
                    except Exception as exc:
                        if attempt == 4:
                            raise
                        time.sleep(5 * (attempt + 1))
                raise RuntimeError(fn_arg)

            def _write_shard(arr_chunk: np.ndarray) -> None:
                nonlocal shard_idx
                rel = f"{name}/{shard_idx:05d}.bin"
                out_p = stage_dir / rel
                out_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = out_p.with_suffix(".bin.tmp")
                arr_chunk.astype(np.uint16, copy=False).tofile(tmp_p)
                os.replace(tmp_p, out_p)
                index.setdefault(name, {})[f"{shard_idx:05d}.bin"] = len(arr_chunk)
                pending_upload.append((out_p, rel))
                shard_idx += 1
                if len(pending_upload) >= 8:
                    _upload_batch(api, args.tokens_repo, args.prefix, pending_upload)
                    pending_upload.clear()
                    # Persist updated index.json incrementally
                    idx_p = stage_dir / "index.json"
                    idx_p.write_text(json.dumps(index, indent=2))
                    api.upload_file(
                        path_or_fileobj=str(idx_p),
                        path_in_repo=f"{args.prefix}/index.json",
                        repo_id=args.tokens_repo,
                        repo_type="dataset",
                    )

            with ThreadPoolExecutor(max_workers=3) as dl_pool:
                f_iter = iter(file_queue)
                inflight = [dl_pool.submit(_dl_one, nxt) for nxt in [next(f_iter, None) for _ in range(3)] if nxt]

                while inflight and shard_idx <= want_train:
                    repo_id, fn, min_score, raw_p = inflight.pop(0).result()
                    if shard_idx <= want_train - 1:
                        nxt = next(f_iter, None)
                        if nxt is not None:
                            inflight.append(dl_pool.submit(_dl_one, nxt))

                    cols = ["text", "int_score"] if min_score is not None else ["text"]
                    pf = pq.ParquetFile(raw_p)
                    chunks: list[list[str]] = []
                    for rb in pf.iter_batches(columns=cols, batch_size=2048):
                        texts = rb.column(0).to_pylist()
                        if min_score is not None:
                            scores = rb.column(1).to_pylist()
                            texts = [t for t, sc in zip(texts, scores) if sc is not None and sc >= min_score]
                        if texts:
                            chunks.append(texts)
                        if len(chunks) >= args.workers * 2:
                            for hs, toks, c_cnt, _ in pool.map(_clean_and_tok_chunk, chunks):
                                contam_tot += c_cnt
                                pieces = []
                                for h, arr in zip(hs, toks):
                                    if h in seen:
                                        dup_tot += 1
                                        continue
                                    seen.add(h)
                                    docs_tot += 1
                                    if len(arr):
                                        pieces.append(arr)
                                if pieces:
                                    cat = np.concatenate(pieces)
                                    buf.append(cat)
                                    buf_len += len(cat)
                            chunks.clear()
                            while buf_len >= SHARD_TOKENS and shard_idx <= want_train:
                                merged = np.concatenate(buf)
                                _write_shard(merged[:SHARD_TOKENS])
                                rem = merged[SHARD_TOKENS:]
                                buf = [rem] if len(rem) else []
                                buf_len = len(rem)
                            if shard_idx > want_train:
                                break

                    if chunks and shard_idx <= want_train:
                        for hs, toks, c_cnt, _ in pool.map(_clean_and_tok_chunk, chunks):
                            contam_tot += c_cnt
                            pieces = []
                            for h, arr in zip(hs, toks):
                                if h in seen:
                                    dup_tot += 1
                                    continue
                                seen.add(h)
                                docs_tot += 1
                                if len(arr):
                                    pieces.append(arr)
                            if pieces:
                                cat = np.concatenate(pieces)
                                buf.append(cat)
                                buf_len += len(cat)
                        while buf_len >= SHARD_TOKENS and shard_idx <= want_train:
                            merged = np.concatenate(buf)
                            _write_shard(merged[:SHARD_TOKENS])
                            rem = merged[SHARD_TOKENS:]
                            buf = [rem] if len(rem) else []
                            buf_len = len(rem)

                    try:
                        raw_p.unlink()
                    except OSError:
                        pass
                    if shard_idx % 5 == 0 or shard_idx > want_train:
                        log(
                            f"  {name}: {shard_idx - 1}/{want_train} train shards | "
                            f"docs={docs_tot:,} contam={contam_tot:,} dups={dup_tot:,} ({(time.time() - t_src)/60:.1f}m)"
                        )

            if pending_upload:
                _upload_batch(api, args.tokens_repo, args.prefix, pending_upload)
                pending_upload.clear()
            shutil.rmtree(raw_dir, ignore_errors=True)
            raw_dir.mkdir(parents=True, exist_ok=True)
            idx_p = stage_dir / "index.json"
            idx_p.write_text(json.dumps(index, indent=2))
            api.upload_file(
                path_or_fileobj=str(idx_p),
                path_in_repo=f"{args.prefix}/index.json",
                repo_id=args.tokens_repo,
                repo_type="dataset",
            )
            log(f"DONE {name}: {shard_idx - 1} train shards ({(shard_idx - 1) * 0.1:.2f}B tok) in {(time.time() - t_src)/60:.1f}m")

    tot_tok = sum(sum(v.values()) for v in index.values())
    log(f"ALL 20B SHARDS COMPLETE: {tot_tok / 1e9:.2f}B tok across {sum(len(v) for v in index.values())} shards in {(time.time() - t_all)/60:.1f}m")

    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if args.self_delete_pod and pod_id:
        rp_key = os.environ.get("RUNPOD_API_KEY", "").strip()
        if rp_key:
            import urllib.request

            q = "mutation($id: String!) { podTerminate(input: {podId: $id}) }"
            req = urllib.request.Request(
                "https://api.runpod.io/graphql",
                data=json.dumps({"query": q, "variables": {"id": pod_id}}).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {rp_key}", "User-Agent": "kestrel-145m"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                log(f"self-deleted prep pod {pod_id}: {resp.read().decode()[:160]}")


if __name__ == "__main__":
    main()
