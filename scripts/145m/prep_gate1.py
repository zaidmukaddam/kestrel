"""Build Kestrel v2 custom 32,768 tokenizer and 2.0B+ Gate 1 textbook-HQ shards locally on CPU.

Pipeline (resumable, bounded disk, zero GPU required):
  1. Load `evalgrams.npy` (36.4M 13-grams covering all 8 cloze tasks + MMLU-Pro + GPQA + GSM8K
     + MATH + HumanEval + MBPP + SWE-bench + vision/long-ctx benchmarks).
  2. Download minimal compressed parquet shards per source one at a time via `hf_hub_download`
     (with `HF_HUB_ENABLE_HF_TRANSFER=1`), filter (`int_score >= 4` for FineWeb-Edu, min 200 chars),
     run exact 13-gram decontamination + cross-source `blake2b` exact dedup, and save clean
     compact parquet files while deleting raw downloads immediately.
  3. Train the custom `32,768` Byte-Level BPE tokenizer (`prep.SPLIT` single-digit splitting +
     `prep.SPECIALS` single-token `<think>`, `</think>`, `<tool_call>`, `</tool_call>`) on a
     mix-proportional sample (`35/25/20/12/8`) of the cleaned corpus, verify all invariants,
     and upload `tokenizer.json` to `<model-repo>/tokenizer/tokenizer.json`.
  4. Tokenize into `40M`-token (`80 MB`) `uint16` `.bin` shards (using raw-safe `_TOK_RAW` so
     literal control strings in pretrain text never turn into control IDs), producing `>=2.04B`
     unique train tokens + `0.20B` held-out val tokens (`56` shards = `4.48 GB`), write
     `index.json`, and upload the shards + `index.json` to `<tokens-repo>`.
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
import pyarrow as pa
import pyarrow.parquet as pq

from kestrel.data import prep

# 5 textbook-quality / STEM / code / factual sources matching configs/145m_textbook_mix.json.
# Targets include 1 extra 40M-token held-out val shard per source so the train split alone has >= 2.00B unique tokens.
SHARD_TOKENS = 40_000_000  # 80 MB uint16 per shard
V2_SOURCES: dict[str, dict[str, Any]] = {
    "cosmopedia": dict(
        repo="HuggingFaceTB/smollm-corpus",
        glob="cosmopedia-v2/*.parquet",
        share=0.35,
        shards=19,  # 18 train (0.72B) + 1 val (0.04B)
        bpt=4.4,
        min_int_score=None,
    ),
    "fwedu4": dict(
        repo="Yxanul/fineweb-edu-highest-quality-2025",
        glob="data/*.parquet",
        share=0.25,
        shards=14,  # 13 train (0.52B) + 1 val (0.04B)
        bpt=4.4,
        min_int_score=4,
    ),
    "finemath4": dict(
        repo="HuggingFaceTB/finemath",
        glob="finemath-4plus/*.parquet",
        share=0.20,
        shards=11,  # 10 train (0.40B) + 1 val (0.04B)
        bpt=3.7,
        min_int_score=None,
    ),
    "code_edu": dict(
        repo="OpenCoder-LLM/opc-fineweb-code-corpus",
        glob="data/*.parquet",
        share=0.12,
        shards=7,  # 6 train (0.24B) + 1 val (0.04B)
        bpt=3.8,
        min_int_score=None,
    ),
    "wikipedia": dict(
        repo="wikimedia/wikipedia",
        glob="20231101.en/*.parquet",
        share=0.08,
        shards=5,  # 4 train (0.16B) + 1 val (0.04B)
        bpt=4.5,
        min_int_score=None,
    ),
}

_EG: np.ndarray | None = None


def _init_worker(eg_path: str) -> None:
    global _EG
    _EG = np.load(eg_path, mmap_mode="r")


def _clean_chunk(texts: list[str]) -> tuple[list[str], list[int], int, int]:
    """Filter short docs, 13-gram decontaminate against evalgrams, and compute blake2b hashes."""
    assert _EG is not None
    eg = _EG
    eg_max = len(eg) - 1
    out_t: list[str] = []
    out_h: list[int] = []
    contam = 0
    short = 0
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
        out_t.append(t)
        out_h.append(prep.doc_hash(t))
    return out_t, out_h, contam, short


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_and_clean_sources(work_dir: Path, workers: int) -> None:
    """Download minimal parquet files per source, filter, 13-gram decontaminate, and exact-dedup."""
    from huggingface_hub import HfApi, hf_hub_download

    eg_path = work_dir / "evalgrams.npy"
    assert eg_path.exists(), f"Missing {eg_path}"
    api = HfApi()
    raw_dir = work_dir / "raw_tmp"
    clean_root = work_dir / "clean"
    clean_root.mkdir(parents=True, exist_ok=True)

    # Cross-source exact dedup set (reload hashes from any already-completed source for resumability)
    seen: set[int] = set()
    schema = pa.schema([("text", pa.string()), ("h", pa.uint64())])

    for name, spec in V2_SOURCES.items():
        out_dir = clean_root / name
        done_file = out_dir / "done.json"
        if done_file.exists():
            info = json.loads(done_file.read_text())
            for pf in sorted(out_dir.glob("*.parquet")):
                seen.update(pq.read_table(pf, columns=["h"])["h"].to_pylist())
            log(f"clean/{name}: already complete ({info['bytes'] / 1e9:.2f} GB, {info['docs']:,} docs); loaded dedup hashes")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        # Overfetch ~12% in bytes so exact tokenized shard counts always hit the target
        target_toks = spec["shards"] * SHARD_TOKENS
        target_bytes = int(target_toks * spec["bpt"] * 1.12)
        all_files = sorted(
            f for f in api.list_repo_files(spec["repo"], repo_type="dataset")
            if fnmatch.fnmatch(f, spec["glob"])
        )
        random.Random(42).shuffle(all_files)
        log(f"fetch {name}: target {target_toks / 1e9:.2f}B tok (~{target_bytes / 1e9:.2f} GB text) from {len(all_files)} repo files")

        got_bytes = got_docs = contam_tot = dup_tot = filt_tot = part_idx = 0
        min_score = spec["min_int_score"]
        cols = ["text", "int_score"] if min_score is not None else ["text"]

        def _dl_one(fn_arg: str) -> tuple[str, Path, float]:
            t_dl = time.time()
            for attempt in range(5):
                try:
                    p = Path(hf_hub_download(spec["repo"], fn_arg, repo_type="dataset", local_dir=str(raw_dir)))
                    return fn_arg, p, time.time() - t_dl
                except Exception as exc:
                    log(f"  {name}: download attempt {attempt + 1} failed for {fn_arg} ({exc}); retrying...")
                    time.sleep(5 * (attempt + 1))
            raise RuntimeError(f"Failed downloading {fn_arg}")

        with Pool(workers, initializer=_init_worker, initargs=(str(eg_path),)) as pool, ThreadPoolExecutor(max_workers=3) as dl_pool:
            file_iter = iter(all_files)
            pending = []
            for _ in range(3):
                nxt = next(file_iter, None)
                if nxt is not None:
                    pending.append(dl_pool.submit(_dl_one, nxt))

            while pending and got_bytes < target_bytes:
                fn, raw_path, dl_dt = pending.pop(0).result()
                log(f"  {name}: downloaded {fn} ({raw_path.stat().st_size / 1e6:.1f} MB in {dl_dt:.1f}s)")
                # Keep 2-3 files downloading ahead only while remaining bytes likely need more files
                if got_bytes < target_bytes * 0.85:
                    while len(pending) < 3:
                        nxt = next(file_iter, None)
                        if nxt is None:
                            break
                        pending.append(dl_pool.submit(_dl_one, nxt))

                pf = pq.ParquetFile(raw_path)
                out_t: list[str] = []
                out_h: list[int] = []

                def _flush_part() -> None:
                    nonlocal part_idx
                    if not out_t:
                        return
                    p_out = out_dir / f"{part_idx:05d}.parquet"
                    pq.write_table(
                        pa.table({"text": out_t, "h": pa.array(out_h, pa.uint64())}, schema=schema),
                        str(p_out) + ".tmp",
                        compression="zstd",
                    )
                    os.replace(str(p_out) + ".tmp", p_out)
                    part_idx += 1
                    out_t.clear()
                    out_h.clear()

                batch_chunks: list[list[str]] = []
                for rb in pf.iter_batches(columns=cols, batch_size=2048):
                    texts = rb.column(0).to_pylist()
                    if min_score is not None:
                        scores = rb.column(1).to_pylist()
                        kept_raw = [t for t, sc in zip(texts, scores) if sc is not None and sc >= min_score]
                        filt_tot += len(texts) - len(kept_raw)
                    else:
                        kept_raw = texts
                    if kept_raw:
                        batch_chunks.append(kept_raw)

                    if len(batch_chunks) >= workers * 2:
                        for ct, ch, c_cnt, s_cnt in pool.map(_clean_chunk, batch_chunks):
                            contam_tot += c_cnt
                            filt_tot += s_cnt
                            for t, h in zip(ct, ch):
                                if h in seen:
                                    dup_tot += 1
                                    continue
                                seen.add(h)
                                out_t.append(t)
                                out_h.append(h)
                                got_bytes += len(t.encode("utf-8"))
                                got_docs += 1
                        batch_chunks.clear()
                        if len(out_t) >= 40_000:
                            _flush_part()
                        if got_bytes >= target_bytes:
                            break

                if batch_chunks and got_bytes < target_bytes:
                    for ct, ch, c_cnt, s_cnt in pool.map(_clean_chunk, batch_chunks):
                        contam_tot += c_cnt
                        filt_tot += s_cnt
                        for t, h in zip(ct, ch):
                            if h in seen:
                                dup_tot += 1
                                continue
                            seen.add(h)
                            out_t.append(t)
                            out_h.append(h)
                            got_bytes += len(t.encode("utf-8"))
                            got_docs += 1
                    batch_chunks.clear()

                _flush_part()
                try:
                    raw_path.unlink()
                except OSError:
                    pass
                log(
                    f"  {name}: progress {got_bytes / 1e9:.2f}/{target_bytes / 1e9:.2f} GB | "
                    f"docs={got_docs:,} contam={contam_tot:,} dup={dup_tot:,} filt={filt_tot:,}"
                )

        # Clean up raw_tmp subdirs to keep disk tight
        if raw_dir.exists():
            shutil.rmtree(raw_dir, ignore_errors=True)
        info = {
            "source": name,
            "bytes": got_bytes,
            "docs": got_docs,
            "contam_dropped": contam_tot,
            "exact_dups_dropped": dup_tot,
            "filtered": filt_tot,
            "parts": part_idx,
        }
        done_file.write_text(json.dumps(info, indent=2))
        log(f"clean/{name} DONE: {got_bytes / 1e9:.2f} GB, {got_docs:,} docs, contam={contam_tot:,}, dups={dup_tot:,}")


def train_tokenizer(work_dir: Path, sample_chars: int = 300_000_000) -> Path:
    """Train custom 32,768 Byte-Level BPE tokenizer on a mix-proportional sample of the cleaned corpus."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    tok_path = work_dir / "tokenizer.json"
    if tok_path.exists():
        log(f"tokenizer: already exists at {tok_path}, verifying...")
        tok = Tokenizer.from_file(str(tok_path))
    else:
        clean_root = work_dir / "clean"
        log(f"tokenizer: training 32,768 BPE on {sample_chars / 1e6:.0f}M mix-proportional chars...")

        def _iter_sample():
            for name, spec in V2_SOURCES.items():
                want = int(sample_chars * spec["share"])
                got = 0
                for pf in sorted((clean_root / name).glob("*.parquet")):
                    for rb in pq.ParquetFile(pf).iter_batches(columns=["text"], batch_size=2048):
                        for t in rb.column(0).to_pylist():
                            s = t[:16_000]
                            yield s
                            got += len(s)
                            if got >= want:
                                break
                        if got >= want:
                            break
                    if got >= want:
                        break
                log(f"  tokenizer sample {name}: {got / 1e6:.1f}M chars")

        tok = Tokenizer(models.BPE(byte_fallback=False))
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(prep.SPLIT), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        tok.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(
            vocab_size=prep.VOCAB,
            special_tokens=prep.SPECIALS,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        t0 = time.time()
        tok.train_from_iterator(_iter_sample(), tr)
        tok.save(str(tok_path))
        log(f"tokenizer: trained & saved {tok_path} in {time.time() - t0:.1f}s")

    # Verify all v2 tokenizer invariants strictly
    assert tok.get_vocab_size() == 32768, f"Expected vocab 32768, got {tok.get_vocab_size()}"
    for idx_i, sp in enumerate(prep.SPECIALS):
        assert tok.token_to_id(sp) == idx_i, f"Special {sp} expected ID {idx_i}, got {tok.token_to_id(sp)}"
        enc_sp = tok.encode(sp, add_special_tokens=False).ids
        assert enc_sp == [idx_i], f"Special {sp} fragmented into {enc_sp}"
    digits = tok.encode("247", add_special_tokens=False).ids
    assert len(digits) == 3, f"Single-digit split failed: '247' -> {digits}"
    probes = [
        "The derivative of x^2 is 2x, so f'(3) = 6.",
        "def is_palindrome(s: str) -> bool:\n    return s == s[::-1]\n",
        "<|im_start|>assistant\n<think>2 + 2 = 4</think>\n4<|im_end|>\n",
    ]
    for p in probes:
        ids = tok.encode(p, add_special_tokens=False).ids
        rt = tok.decode(ids, skip_special_tokens=False)
        assert rt == p, f"Round-trip mismatch: {rt!r} != {p!r}"
        log(f"  tok probe ({len(ids):2d} tok): {p!r}")
    return tok_path


def pack_shards(work_dir: Path, tok_path: Path) -> Path:
    """Tokenize cleaned parquet per source into fixed 40M-token (80 MB) uint16 `.bin` shards + index.json."""
    from tokenizers import Tokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    tok = Tokenizer.from_file(str(tok_path))
    eos = tok.token_to_id("<|endoftext|>")
    # Raw pretrain text should never turn literal "<|endoftext|>" or "<think>" strings into control IDs
    raw_cfg = json.loads(tok.to_str())
    raw_cfg["added_tokens"] = []
    tok_raw = Tokenizer.from_str(json.dumps(raw_cfg))

    clean_root = work_dir / "clean"
    tok_root = work_dir / "tokens"
    tok_root.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict[str, int]] = {}

    for name, spec in V2_SOURCES.items():
        s_dir = tok_root / name
        s_dir.mkdir(parents=True, exist_ok=True)
        want_shards = spec["shards"]
        existing = sorted(s_dir.glob("*.bin"))
        if len(existing) >= want_shards:
            index[name] = {p.name: p.stat().st_size // 2 for p in existing[:want_shards]}
            log(f"pack/{name}: already has {len(existing)} shards ({sum(index[name].values()) / 1e9:.2f}B tok)")
            continue

        t0 = time.time()
        buf: list[np.ndarray] = []
        buf_len = 0
        shard_idx = 0
        tot_toks = 0

        def _write_shard(arr_chunk: np.ndarray) -> None:
            nonlocal shard_idx
            out_p = s_dir / f"{shard_idx:05d}.bin"
            tmp_p = s_dir / f"{shard_idx:05d}.bin.tmp"
            arr_chunk.astype(np.uint16, copy=False).tofile(tmp_p)
            os.replace(tmp_p, out_p)
            index.setdefault(name, {})[out_p.name] = len(arr_chunk)
            shard_idx += 1

        for pf in sorted((clean_root / name).glob("*.parquet")):
            if shard_idx >= want_shards:
                break
            for rb in pq.ParquetFile(pf).iter_batches(columns=["text"], batch_size=1024):
                texts = rb.column(0).to_pylist()
                enc = tok_raw.encode_batch(texts, add_special_tokens=False)
                pieces = []
                for e in enc:
                    if e.ids:
                        pieces.append(np.asarray(e.ids + [eos], dtype=np.uint16))
                if not pieces:
                    continue
                cat = np.concatenate(pieces)
                buf.append(cat)
                buf_len += len(cat)
                tot_toks += len(cat)

                while buf_len >= SHARD_TOKENS and shard_idx < want_shards:
                    merged = np.concatenate(buf)
                    _write_shard(merged[:SHARD_TOKENS])
                    rem = merged[SHARD_TOKENS:]
                    buf = [rem] if len(rem) else []
                    buf_len = len(rem)
                if shard_idx >= want_shards:
                    break

        if shard_idx < want_shards and buf_len > 100_000:
            _write_shard(np.concatenate(buf))

        log(
            f"pack/{name}: wrote {shard_idx} shards ({sum(index[name].values()) / 1e9:.3f}B tok) "
            f"in {time.time() - t0:.1f}s ({tot_toks / max(time.time() - t0, 1e-6) / 1e6:.2f}M tok/s)"
        )

    index_path = tok_root / "index.json"
    index_path.write_text(json.dumps(index, indent=2))
    tot = sum(sum(v.values()) for v in index.values())
    log(f"pack DONE: {tot / 1e9:.3f}B tokens across {sum(len(v) for v in index.values())} shards -> {index_path}")
    return tok_root


def upload_to_hf(work_dir: Path, model_repo: str, tokens_repo: str) -> None:
    """Upload tokenizer to private model repo and Gate 1 shards + index.json to private dataset repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    tok_path = work_dir / "tokenizer.json"
    log(f"upload: tokenizer -> {model_repo}/tokenizer/tokenizer.json")
    api.upload_file(
        path_or_fileobj=str(tok_path),
        path_in_repo="tokenizer/tokenizer.json",
        repo_id=model_repo,
        repo_type="model",
    )

    tok_root = work_dir / "tokens"
    log(f"upload: Gate 1 shards ({tok_root}) -> {tokens_repo} (private dataset)")
    api.upload_folder(
        folder_path=str(tok_root),
        repo_id=tokens_repo,
        repo_type="dataset",
    )
    log("upload DONE!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Kestrel v2 32K tokenizer & 2.0B Gate 1 shards locally")
    ap.add_argument("--dir", default="data/v2_prep")
    ap.add_argument("--workers", type=int, default=max(2, min(10, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--tok-chars", type=int, default=300_000_000)
    ap.add_argument("--model-repo", default=os.environ.get("KESTREL_HF_REPO", ""), help="HF model repo for tokenizer upload")
    ap.add_argument("--tokens-repo", default=os.environ.get("KESTREL_HF_TOKENS_REPO", ""), help="HF dataset repo for packed token shards")
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()
    if not args.skip_upload and (not args.model_repo or not args.tokens_repo):
        ap.error("Pass --model-repo and --tokens-repo (or set KESTREL_HF_REPO / KESTREL_HF_TOKENS_REPO), or pass --skip-upload")

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    work_dir = Path(args.dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    fetch_and_clean_sources(work_dir, workers=args.workers)
    tok_path = train_tokenizer(work_dir, sample_chars=args.tok_chars)
    pack_shards(work_dir, tok_path)
    if not args.skip_upload:
        upload_to_hf(work_dir, args.model_repo, args.tokens_repo)
    log(f"ALL DONE in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
