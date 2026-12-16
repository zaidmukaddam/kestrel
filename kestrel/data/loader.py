"""Packed, mixture-weighted, exactly resumable data loaders for text, long-context, and vision."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _slice_spans(
    spans: list[tuple[Path, int, int]],
    lo: int,
    hi: int,
) -> list[tuple[Path, int, int]]:
    """Slice a list of `(path, start, end)` spans to the global half-open interval `[lo, hi)`."""
    out: list[tuple[Path, int, int]] = []
    pos = 0
    for path, start, end in spans:
        length = end - start
        a = max(lo, pos)
        b = min(hi, pos + length)
        if a < b:
            out.append((path, start + (a - pos), start + (b - pos)))
        pos += length
    return out


def source_shards(
    data_dir: Path,
    index: dict[str, dict[str, int]],
    name: str,
    rank: int,
    world: int,
    seed: int,
    split: str,
    holdout: int,
    min_chunk: int = 1,
) -> list[tuple[Path, int, int]]:
    """Compute disjoint `(path, start, end)` spans for a single rank and split (`train` or `val`)."""
    files = sorted(index[name])
    if len(files) >= 2:
        val_files = set(files[::holdout])
        chosen = [f for f in files if (f in val_files) == (split == "val")]
        np.random.default_rng([seed, zlib.crc32(name.encode())]).shuffle(chosen)
        spans = [(data_dir / name / f, 0, index[name][f]) for f in chosen]
    else:
        fname = files[0]
        size = index[name][fname]
        val_n = min(size // 2, max(min_chunk, size // holdout, 1)) if size > 1 else 0
        if split == "val":
            spans = [(data_dir / name / fname, size - val_n, size)] if val_n > 0 else [(data_dir / name / fname, 0, size)]
        else:
            spans = (
                [(data_dir / name / fname, 0, size - val_n)]
                if size - val_n > 0
                else [(data_dir / name / fname, 0, size)]
            )

    if world <= 1:
        return spans
    if len(spans) >= world:
        return spans[rank::world]
    total = sum(e - s for _, s, e in spans)
    if total >= world * max(min_chunk, 1):
        return _slice_spans(spans, rank * total // world, (rank + 1) * total // world)
    return spans


class Prefetch:
    """Background prefetch queue carrying exact loader state right after each batch."""

    def __init__(self, src: Any, depth: int = 3) -> None:
        self.src = src
        self.q: queue.Queue[tuple[Any, dict[str, Any]]] = queue.Queue(depth)
        self.state = src.state_dict()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            batch = self.src.next()
            self.q.put((batch, self.src.state_dict()))

    def next(self) -> Any:
        batch, self.state = self.q.get()
        return batch

    def state_dict(self) -> dict[str, Any]:
        return self.state


class HFShardCache:
    """Bounded LRU local disk cache that streams `.bin` token shards on demand from a private HF dataset repo."""

    def __init__(
        self,
        repo_id: str,
        cache_dir: str | Path,
        *,
        max_cache_bytes: int = 8 * 1024**3,
        prefetch_workers: int = 2,
        repo_type: str = "dataset",
        repo_prefix: str = "",
    ) -> None:
        self.repo_id = repo_id
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_bytes = max_cache_bytes
        self.repo_type = repo_type
        self.repo_prefix = repo_prefix.strip("/")
        self._lock = threading.Lock()
        self._lru: OrderedDict[str, int] = OrderedDict()
        self._pinned: set[str] = set()
        self._inflight: dict[str, Any] = {}
        self._pool = ThreadPoolExecutor(max_workers=prefetch_workers)

        # Register any pre-existing cached shards on disk
        for p in sorted(self.cache_dir.rglob("*.bin"), key=lambda x: x.stat().st_mtime):
            rel = p.relative_to(self.cache_dir).as_posix()
            self._lru[rel] = p.stat().st_size

    def ensure_index(self) -> Path:
        idx = self.cache_dir / "index.json"
        if not idx.exists():
            self._download("index.json")
        return idx

    def _download(self, rel_path: str) -> Path:
        import shutil
        from huggingface_hub import hf_hub_download

        local = self.cache_dir / rel_path
        if local.exists():
            return local
        local.parent.mkdir(parents=True, exist_ok=True)
        remote_fn = f"{self.repo_prefix}/{rel_path}" if self.repo_prefix else rel_path
        stage_dir = self.cache_dir / "_stage" if self.repo_prefix else self.cache_dir
        for attempt in range(6):
            try:
                dl = hf_hub_download(
                    repo_id=self.repo_id,
                    filename=remote_fn,
                    repo_type=self.repo_type,
                    local_dir=str(stage_dir),
                )
                if self.repo_prefix:
                    tmp = local.with_suffix(local.suffix + ".tmp")
                    shutil.move(str(dl), str(tmp))
                    os.replace(tmp, local)
                return local
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
        return local

    def prefetch(self, rel_path: str) -> None:
        with self._lock:
            local = self.cache_dir / rel_path
            if local.exists() or rel_path in self._inflight:
                return
            self._inflight[rel_path] = self._pool.submit(self._download, rel_path)

    def acquire(self, rel_path: str) -> Path:
        with self._lock:
            fut = self._inflight.get(rel_path)
        if fut is not None:
            path = fut.result()
            with self._lock:
                self._inflight.pop(rel_path, None)
        else:
            path = self._download(rel_path)
        size = path.stat().st_size
        with self._lock:
            self._pinned.add(rel_path)
            self._lru[rel_path] = size
            self._lru.move_to_end(rel_path)
            self._evict_locked()
        return path

    def release(self, rel_path: str) -> None:
        with self._lock:
            self._pinned.discard(rel_path)
            self._evict_locked()

    def _evict_locked(self) -> None:
        total = sum(self._lru.values())
        if total <= self.max_cache_bytes:
            return
        for rel in list(self._lru.keys()):
            if total <= self.max_cache_bytes:
                break
            if rel in self._pinned:
                continue
            size = self._lru.pop(rel)
            p = self.cache_dir / rel
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
            total -= size


class Mix:
    """Packed token stream across multiple weighted sources with exact checkpoint resume."""

    def __init__(
        self,
        tokens_dir: str | Path,
        weights: dict[str, float],
        seq_len: int,
        batch: int,
        rank: int = 0,
        world: int = 1,
        seed: int = 0,
        split: str = "train",
        holdout: int = 50,
        later: tuple[str, ...] | list[str] = (),
        hf_cache: HFShardCache | None = None,
        prefetch_shards: int = 2,
    ) -> None:
        self.dir = Path(tokens_dir)
        self.seq = seq_len
        self.batch = batch
        self.rank = rank
        self.seed = seed
        self.hf_cache = hf_cache
        self.prefetch_shards = prefetch_shards

        if self.hf_cache is not None:
            self.hf_cache.ensure_index()

        with open(self.dir / "index.json") as f:
            index = json.load(f)

        self.names = [n for n, w in weights.items() if w > 0] + [n for n in later if weights.get(n, 0) <= 0]
        missing = [n for n in self.names if n not in index]
        if missing:
            raise ValueError(f"no tokens for {missing}; have {sorted(index)}")

        self.set_weights(weights)
        self.shards = {
            n: source_shards(self.dir, index, n, rank, world, seed, split, holdout, seq_len + 1)
            for n in self.names
        }
        self.step = 0
        self.cur = {n: [0, 0] for n in self.names}
        self.epochs = {n: 0 for n in self.names}
        self._mm: dict[Path, np.memmap] = {}

    def set_weights(self, weights: dict[str, float]) -> None:
        extra = [n for n, w in weights.items() if w > 0 and n not in self.names]
        if extra:
            raise ValueError(f"set_weights: {extra} were not in the mix at construction")
        w = np.array([weights.get(n, 0.0) for n in self.names], dtype=float)
        self.p = w / w.sum()

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.dir).as_posix()

    def _open_shard(self, name: str, si: int) -> np.memmap:
        path, _, _ = self.shards[name][si]
        if path not in self._mm:
            if self.hf_cache is not None:
                self.hf_cache.acquire(self._rel(path))
                n_shards = len(self.shards[name])
                for lookahead in range(1, min(self.prefetch_shards + 1, n_shards)):
                    nxt_path = self.shards[name][(si + lookahead) % n_shards][0]
                    self.hf_cache.prefetch(self._rel(nxt_path))
            self._mm[path] = np.memmap(path, np.uint16, "r")
        return self._mm[path]

    def _close_shard(self, path: Path) -> None:
        if self.hf_cache is None:
            return
        mm = self._mm.pop(path, None)
        if mm is not None:
            del mm
        self.hf_cache.release(self._rel(path))

    def _take(self, name: str, count: int) -> np.ndarray:
        chunks: list[np.ndarray] = []
        need = count
        while need:
            si, off = self.cur[name]
            path, start, end = self.shards[name][si]
            size = end - start
            mm = self._open_shard(name, si)
            got = min(need, size - off)
            chunks.append(np.array(mm[start + off : start + off + got], copy=True))
            need -= got
            off += got
            if off == size:
                self._close_shard(path)
                si += 1
                off = 0
                if si == len(self.shards[name]):
                    si = 0
                    self.epochs[name] += 1
            self.cur[name] = [si, off]
        return np.concatenate(chunks)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.rank, self.step])
        src_indices = rng.choice(len(self.names), self.batch, p=self.p)
        arr = np.stack([self._take(self.names[s], self.seq + 1) for s in src_indices]).astype(np.int64)
        self.step += 1
        tokens = torch.from_numpy(arr)
        return tokens[:, :-1], tokens[:, 1:]

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "cur": {n: list(v) for n, v in self.cur.items()},
            "epochs": dict(self.epochs),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step = state["step"]
        self.cur = {n: list(v) for n, v in state["cur"].items()}
        self.epochs = dict(state["epochs"])


class DocMix:
    """Document-aware best-fit packed sequence loader returning `(x, y, seg)` for FlexAttention masking."""

    def __init__(
        self,
        tokens_dir: str | Path,
        weights: dict[str, float],
        seq_len: int,
        batch: int,
        rank: int = 0,
        world: int = 1,
        seed: int = 0,
        split: str = "train",
        holdout: int = 50,
        eos: int = 0,
        pool: int = 64,
        min_carry: int = 256,
    ) -> None:
        self.dir = Path(tokens_dir)
        self.seq = seq_len
        self.batch = batch
        self.rank = rank
        self.seed = seed
        self.eos = eos
        self.pool_size = pool
        self.min_carry = min_carry

        with open(self.dir / "index.json") as f:
            index = json.load(f)

        self.names = [n for n, w in weights.items() if w > 0]
        missing = [n for n in self.names if n not in index]
        if missing:
            raise ValueError(f"no tokens for {missing}; have {sorted(index)}")

        w = np.array([weights[n] for n in self.names], dtype=float)
        self.p = w / w.sum()
        self.shards = {
            n: source_shards(self.dir, index, n, rank, world, seed, split, holdout, seq_len + 1)
            for n in self.names
        }
        self.step = 0
        self.st: dict[str, dict[str, Any]] = {
            n: {"si": 0, "di": 0, "pool": [], "epochs": 0} for n in self.names
        }
        self._mm: dict[Path, np.memmap] = {}
        self._docs: dict[tuple[Path, int, int], np.ndarray] = {}

    def _doc_bounds(self, name: str, shard_idx: int) -> np.ndarray:
        key = self.shards[name][shard_idx]
        path, start, end = key
        if key not in self._docs:
            mm = self._mm.setdefault(path, np.memmap(path, np.uint16, "r"))
            view = mm[start:end]
            ends = np.flatnonzero(view == self.eos) + 1
            if not len(ends) or ends[-1] != len(view):
                ends = np.append(ends, len(view))
            self._docs[key] = np.stack([np.concatenate([[0], ends[:-1]]), ends], axis=1) + start
        return self._docs[key]

    def _read_doc(self, name: str) -> list[int]:
        s = self.st[name]
        while True:
            bounds = self._doc_bounds(name, s["si"])
            if s["di"] < len(bounds):
                start, end = bounds[s["di"]]
                s["di"] += 1
                return [s["si"], int(start), int(end)]
            s["si"] += 1
            s["di"] = 0
            if s["si"] == len(self.shards[name]):
                s["si"] = 0
                s["epochs"] += 1

    def _tokens(self, name: str, doc: list[int]) -> np.ndarray:
        path = self.shards[name][doc[0]][0]
        mm = self._mm.setdefault(path, np.memmap(path, np.uint16, "r"))
        return mm[doc[1] : doc[2]]

    def _sequence(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        pool = self.st[name]["pool"]
        need = self.seq + 1
        parts: list[tuple[str, list[int]]] = []

        while len(pool) < self.pool_size:
            pool.append(self._read_doc(name))

        while need:
            fit = [i for i, d in enumerate(pool) if d[2] - d[1] <= need]
            if not parts and pool[0][2] - pool[0][1] >= need:
                idx = 0
            elif fit:
                idx = max(fit, key=lambda i: pool[i][2] - pool[i][1])
            else:
                idx = 0

            doc = pool.pop(idx)
            take = min(need, doc[2] - doc[1])
            parts.append((name, [doc[0], doc[1], doc[1] + take]))
            if doc[2] - (doc[1] + take) >= self.min_carry:
                pool.insert(0, [doc[0], doc[1] + take, doc[2]])
            need -= take
            if len(pool) < self.pool_size:
                pool.append(self._read_doc(name))

        toks = np.concatenate([self._tokens(m, d) for m, d in parts])
        seg = np.concatenate([np.full(d[2] - d[1], j) for j, (_, d) in enumerate(parts)])
        return toks, seg

    def next(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.rank, self.step])
        src_indices = rng.choice(len(self.names), self.batch, p=self.p)
        seqs = [self._sequence(self.names[s]) for s in src_indices]
        tokens = torch.from_numpy(np.stack([a for a, _ in seqs]).astype(np.int64))
        seg = torch.from_numpy(np.stack([b for _, b in seqs]).astype(np.int64))
        self.step += 1
        x = tokens[:, :-1]
        y = tokens[:, 1:].clone()
        y[seg[:, :-1] != seg[:, 1:]] = -1
        return x, y, seg[:, :-1]

    def state_dict(self) -> dict[str, Any]:
        return {"step": self.step, "st": json.loads(json.dumps(self.st))}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step = state["step"]
        self.st = json.loads(json.dumps(state["st"]))


def assistant_loss_mask(
    ids: list[int],
    im_start: int | None,
    im_end: int | None,
    asst_hdr: list[int],
) -> list[bool]:
    """Return per-token boolean mask enabling loss only inside `<|im_start|>assistant\\n ... <|im_end|>`."""
    if im_start is None or im_start not in ids or not asst_hdr:
        return [True] * len(ids)
    n_hdr = len(asst_hdr)
    mask = [False] * len(ids)
    i = 0
    in_asst = False
    while i < len(ids):
        if not in_asst and ids[i : i + n_hdr] == asst_hdr:
            i += n_hdr
            in_asst = True
            continue
        if in_asst:
            mask[i] = True
            if ids[i] == im_end:
                in_asst = False
        i += 1
    return mask


_VISION_POOL: ThreadPoolExecutor | None = None


def _get_vision_pool(threads: int) -> ThreadPoolExecutor:
    global _VISION_POOL
    if _VISION_POOL is None:
        _VISION_POOL = ThreadPoolExecutor(max_workers=max(1, min(threads, 8)))
    return _VISION_POOL


class VisionMix:
    """Packed image-text sequence loader returning `(x, y, seg, images)` over `vclean` parquet shards."""

    def __init__(
        self,
        vclean_dir: str | Path,
        weights: dict[str, float],
        tokenizer: str | Path | Any,
        seq_len: int,
        batch: int,
        tokens_per_image: int = 64,
        rank: int = 0,
        world: int = 1,
        seed: int = 0,
        image_token_id: int = 4,
        pad_id: int = 1,
        threads: int = 16,
        split: str = "train",
        holdout: int = 50,
        assistant_only: bool = False,
        anyres_tiles: int = 1,
        image_size: int = 512,
    ) -> None:
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer

        self.dir = Path(vclean_dir)
        self.seq = seq_len
        self.batch = batch
        self.rank = rank
        self.seed = seed
        self.tok = Tokenizer.from_file(str(tokenizer)) if isinstance(tokenizer, (str, Path)) else tokenizer
        self.n_img = tokens_per_image
        self.img_id = image_token_id
        self.pad = pad_id
        self.assistant_only = assistant_only
        self.anyres_tiles = max(1, int(anyres_tiles))
        self.image_size = image_size

        self._im_start = self.tok.token_to_id("<|im_start|>")
        self._im_end = self.tok.token_to_id("<|im_end|>")
        tok_pad = self.tok.token_to_id("<|pad|>")
        if tok_pad is not None:
            self.pad = tok_pad
        elif self.pad in (self._im_start, self._im_end):
            self.pad = self.tok.token_to_id("<|endoftext|>") or 0
        self._asst_hdr = (
            [self._im_start] + self.tok.encode("assistant\n", add_special_tokens=False).ids
            if self._im_start is not None
            else []
        )

        def _nrows(source: str, fname: str) -> int:
            return pq.ParquetFile(self.dir / source / fname).metadata.num_rows

        def _read_files_json(source: str) -> list[str]:
            with open(self.dir / source / "files.json") as f:
                raw = json.load(f)
            return [x["file"] if isinstance(x, dict) else x for x in raw]

        candidates = [n for n, w in weights.items() if w > 0]
        self.names = [n for n in candidates if any(_nrows(n, fn) > 0 for fn in _read_files_json(n))]
        w = np.array([weights[n] for n in self.names], dtype=float)
        self.p = w / w.sum()

        self.files: dict[str, list[tuple[Path, int, int]]] = {}
        for name in self.names:
            fs = [(fn, _nrows(name, fn)) for fn in sorted(_read_files_json(name)) if _nrows(name, fn) > 0]
            if len(fs) >= 2:
                val_set = {fn for fn, _ in fs[::holdout]}
                chosen = [(fn, nr) for fn, nr in fs if (fn in val_set) == (split == "val")]
                np.random.default_rng([seed, zlib.crc32(name.encode())]).shuffle(chosen)
                spans = [(self.dir / name / fn, 0, nr) for fn, nr in chosen]
            else:
                fn, nr = fs[0]
                val_n = min(nr // 2, max(nr // holdout, 1)) if nr > 1 else 0
                if split == "val":
                    spans = [(self.dir / name / fn, nr - val_n, nr)] if val_n > 0 else [(self.dir / name / fn, 0, nr)]
                else:
                    spans = (
                        [(self.dir / name / fn, 0, nr - val_n)]
                        if nr - val_n > 0
                        else [(self.dir / name / fn, 0, nr)]
                    )

            if world > 1:
                if len(spans) >= world:
                    spans = spans[rank::world]
                else:
                    total = sum(e - s for _, s, e in spans)
                    if total >= world:
                        spans = _slice_spans(spans, rank * total // world, (rank + 1) * total // world)
            self.files[name] = spans

        self.step = 0
        self.cur = {n: [0, 0] for n in self.names}
        self.epochs = {n: 0 for n in self.names}
        self._tab: dict[str, tuple[Path, Any]] = {}
        self._keep: dict[str, np.ndarray | None] = {}
        self._pool: ThreadPoolExecutor | None = None
        self.threads = threads

    def _table(self, name: str, file_idx: int) -> tuple[Any, np.ndarray | None]:
        path = self.files[name][file_idx][0]
        if self._tab.get(name, (None,))[0] != path:
            import pyarrow.parquet as pq

            self._tab[name] = (path, pq.read_table(path, columns=["images", "text"]))
            keep_path = Path(f"{path}.keep.npy")
            self._keep[name] = np.load(keep_path) if keep_path.exists() else None
        return self._tab[name][1], self._keep[name]

    def _loss_mask(self, ids: list[int]) -> list[bool]:
        if not self.assistant_only:
            return [True] * len(ids)
        return assistant_loss_mask(ids, self._im_start, self._im_end, self._asst_hdr)

    def _peek(self, name: str) -> tuple[list[int], list[bool], list[bytes]]:
        while True:
            fi, off = self.cur[name]
            _, r0, r1 = self.files[name][fi]
            table, keep = self._table(name, fi)
            row_idx = r0 + off
            if row_idx < r1:
                if keep is not None and not keep[row_idx]:
                    self.cur[name] = [fi, off + 1]
                    continue
                imgs = table["images"][row_idx].as_py()
                raw_text = table["text"][row_idx].as_py()
                if (
                    self.assistant_only
                    and raw_text.startswith("<|im_start|>")
                    and not raw_text.startswith("<|im_start|>system\n")
                ):
                    raw_text = "<|im_start|>system\nReasoning: none<|im_end|>\n" + raw_text
                raw_ids = self.tok.encode(raw_text, add_special_tokens=False).ids
                if self.anyres_tiles > 1:
                    from kestrel.model.vision import expand_anyres_tokens

                    if raw_ids.count(self.img_id) != len(imgs):
                        self.cur[name] = [fi, off + 1]
                        continue
                    exp_ids, tiled_imgs = expand_anyres_tokens(
                        raw_ids,
                        imgs,
                        self.img_id,
                        self.n_img,
                        max_tiles=self.anyres_tiles,
                        size=self.image_size,
                    )
                    ids = exp_ids + [0]
                    imgs = tiled_imgs
                else:
                    ids = [tok_id for t_ in raw_ids for tok_id in ([t_] * self.n_img if t_ == self.img_id else [t_])] + [0]
                if ids.count(self.img_id) != len(imgs) * self.n_img:
                    self.cur[name] = [fi, off + 1]
                    continue
                return ids, self._loss_mask(ids), imgs
            fi += 1
            if fi == len(self.files[name]):
                fi = 0
                self.epochs[name] += 1
            self.cur[name] = [fi, 0]

    def _sequence(self, name: str) -> tuple[list[int], list[int], list[bool], list[bytes]]:
        target_len = self.seq + 1
        ids: list[int] = []
        segs: list[int] = []
        lmask: list[bool] = []
        imgs: list[bytes] = []
        doc_idx = 0

        while True:
            s_ids, s_mask, s_imgs = self._peek(name)
            if len(s_ids) > target_len:
                self.cur[name][1] += 1
                continue
            if len(ids) + len(s_ids) > target_len:
                break
            ids.extend(s_ids)
            segs.extend([doc_idx] * len(s_ids))
            lmask.extend(s_mask)
            imgs.extend(s_imgs)
            doc_idx += 1
            self.cur[name][1] += 1
            if len(ids) == target_len:
                break

        tail = target_len - len(ids)
        return (
            ids + [self.pad] * tail,
            segs + [doc_idx] * tail,
            lmask + [False] * tail,
            imgs,
        )

    def next(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        from kestrel.model.vision import image_patches

        rng = np.random.default_rng([self.seed, self.rank, self.step])
        src_indices = rng.choice(len(self.names), self.batch, p=self.p)
        rows = [self._sequence(self.names[s]) for s in src_indices]
        self.step += 1

        tokens = torch.tensor([r[0] for r in rows], dtype=torch.long)
        seg = torch.tensor([r[1] for r in rows], dtype=torch.long)
        lmask = torch.tensor([r[2] for r in rows], dtype=torch.bool)
        x = tokens[:, :-1]
        y = tokens[:, 1:].clone()
        y[(y == self.pad) | (x == self.pad) | (seg[:, :-1] != seg[:, 1:]) | (~lmask[:, 1:])] = -1

        all_imgs = [im for r in rows for im in r[3]]
        parsed = list(_get_vision_pool(self.threads).map(image_patches, all_imgs)) if all_imgs else []
        images: dict[str, torch.Tensor] | None = None
        if parsed:
            images = {
                "pixel_values": torch.stack([p for p, _ in parsed]),
                "spatial_shapes": torch.tensor([s for _, s in parsed], dtype=torch.long),
            }

        n_slots = int((x == self.img_id).sum())
        if images is not None and n_slots != images["pixel_values"].shape[0] * self.n_img:
            raise RuntimeError("image slots cut by the input shift")
        return x, y, seg[:, :-1], images

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "cur": {n: list(v) for n, v in self.cur.items()},
            "epochs": dict(self.epochs),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step = state["step"]
        self.cur = {n: list(v) for n, v in state["cur"].items()}
        self.epochs = dict(state["epochs"])


class ChatMix:
    """Packed chat/SFT sequence loader returning `(x, y, seg)` with assistant-only loss masking."""

    def __init__(
        self,
        clean_dir: str | Path,
        weights: dict[str, float],
        tokenizer: str | Path | Any,
        seq_len: int,
        batch: int,
        rank: int = 0,
        world: int = 1,
        seed: int = 0,
        pad_id: int = 1,
        eos_id: int = 0,
        split: str = "train",
        holdout: int = 50,
        assistant_only: bool = True,
    ) -> None:
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer

        self.dir = Path(clean_dir)
        self.seq = seq_len
        self.batch = batch
        self.rank = rank
        self.seed = seed
        self.tok = Tokenizer.from_file(str(tokenizer)) if isinstance(tokenizer, (str, Path)) else tokenizer
        self.pad = pad_id
        self.eos = eos_id
        self.assistant_only = assistant_only

        self._im_start = self.tok.token_to_id("<|im_start|>")
        self._im_end = self.tok.token_to_id("<|im_end|>")
        tok_pad = self.tok.token_to_id("<|pad|>")
        if tok_pad is not None:
            self.pad = tok_pad
        elif self.pad in (self._im_start, self._im_end):
            self.pad = self.tok.token_to_id("<|endoftext|>") or 0
        self._asst_hdr = (
            [self._im_start] + self.tok.encode("assistant\n", add_special_tokens=False).ids
            if self._im_start is not None
            else []
        )

        def _nrows(source: str, fname: str) -> int:
            return pq.ParquetFile(self.dir / source / fname).metadata.num_rows

        def _read_files_json(source: str) -> list[str]:
            with open(self.dir / source / "files.json") as f:
                raw = json.load(f)
            return [x["file"] if isinstance(x, dict) else x for x in raw]

        candidates = [n for n, w in weights.items() if w > 0]
        self.names = [n for n in candidates if any(_nrows(n, fn) > 0 for fn in _read_files_json(n))]
        if not self.names:
            raise ValueError(f"no non-empty chat SFT sources found in {self.dir} for {candidates}")
        w = np.array([weights[n] for n in self.names], dtype=float)
        self.p = w / w.sum()

        self.files: dict[str, list[tuple[Path, int, int]]] = {}
        for name in self.names:
            fs = [(fn, _nrows(name, fn)) for fn in sorted(_read_files_json(name)) if _nrows(name, fn) > 0]
            if len(fs) >= 2:
                val_set = {fn for fn, _ in fs[::holdout]}
                chosen = [(fn, nr) for fn, nr in fs if (fn in val_set) == (split == "val")]
                np.random.default_rng([seed, zlib.crc32(name.encode())]).shuffle(chosen)
                spans = [(self.dir / name / fn, 0, nr) for fn, nr in chosen]
            else:
                fn, nr = fs[0]
                val_n = min(nr // 2, max(nr // holdout, 1)) if nr > 1 else 0
                if split == "val":
                    spans = [(self.dir / name / fn, nr - val_n, nr)] if val_n > 0 else [(self.dir / name / fn, 0, nr)]
                else:
                    spans = (
                        [(self.dir / name / fn, 0, nr - val_n)]
                        if nr - val_n > 0
                        else [(self.dir / name / fn, 0, nr)]
                    )
            if world > 1:
                if len(spans) >= world:
                    spans = spans[rank::world]
                else:
                    total = sum(e - s for _, s, e in spans)
                    if total >= world:
                        spans = _slice_spans(spans, rank * total // world, (rank + 1) * total // world)
            self.files[name] = spans

        self.step = 0
        self.cur = {n: [0, 0] for n in self.names}
        self.epochs = {n: 0 for n in self.names}
        self._tab: dict[str, tuple[Path, Any]] = {}
        self._keep: dict[str, np.ndarray | None] = {}

    def _table(self, name: str, file_idx: int) -> tuple[Any, np.ndarray | None]:
        path = self.files[name][file_idx][0]
        if self._tab.get(name, (None,))[0] != path:
            import pyarrow.parquet as pq

            self._tab[name] = (path, pq.read_table(path, columns=["text"]))
            keep_path = Path(f"{path}.keep.npy")
            self._keep[name] = np.load(keep_path) if keep_path.exists() else None
        return self._tab[name][1], self._keep[name]

    def _loss_mask(self, ids: list[int], raw_text: str = "") -> list[bool]:
        if not self.assistant_only:
            return [True] * len(ids)
        mask = assistant_loss_mask(ids, self._im_start, self._im_end, self._asst_hdr)
        if not raw_text or self._im_start is None or self._im_end is None:
            return mask
        # LFM3 Sec. 7.1: mask loss on individual bad assistant turns (unknown/incomplete tools,
        # broken <think>/<tool_call> tags, empty content, or repetition loops) while preserving valid turns.
        from kestrel.data.prep import extract_tool_constraints, is_bad_assistant_turn

        known_tools, req_args = extract_tool_constraints(raw_text)
        asst_texts: list[str] = []
        for seg_part in raw_text.split("<|im_start|>"):
            if seg_part.startswith("assistant\n"):
                body = seg_part[len("assistant\n") :].split("<|im_end|>", 1)[0]
                asst_texts.append(body)
        if not asst_texts:
            return mask
        bad_flags = [
            is_bad_assistant_turn(t, known_tools or None, req_args or None) is not None
            for t in asst_texts
        ]
        if not any(bad_flags):
            return mask
        # Locate assistant spans in `ids` matching `assistant_loss_mask` and zero out bad turns
        hdr_len = len(self._asst_hdr)
        turn_idx = 0
        i = 0
        n = len(ids)
        while i < n:
            if hdr_len > 0 and ids[i : i + hdr_len] == self._asst_hdr:
                j = i + hdr_len
                while j < n and ids[j] != self._im_end:
                    j += 1
                end = min(j + 1, n)
                if turn_idx < len(bad_flags) and bad_flags[turn_idx]:
                    for p in range(i + hdr_len, end):
                        mask[p] = False
                turn_idx += 1
                i = end
            else:
                i += 1
        return mask

    def _peek(self, name: str) -> tuple[list[int], list[bool]]:
        while True:
            fi, off = self.cur[name]
            _, r0, r1 = self.files[name][fi]
            table, keep = self._table(name, fi)
            row_idx = r0 + off
            if row_idx < r1:
                if keep is not None and not keep[row_idx]:
                    self.cur[name] = [fi, off + 1]
                    continue
                raw_text = table["text"][row_idx].as_py()
                ids = self.tok.encode(raw_text, add_special_tokens=False).ids + [self.eos]
                return ids, self._loss_mask(ids, raw_text)
            fi += 1
            if fi == len(self.files[name]):
                fi = 0
                self.epochs[name] += 1
            self.cur[name] = [fi, 0]

    def _sequence(self, name: str) -> tuple[list[int], list[int], list[bool]]:
        target_len = self.seq + 1
        ids: list[int] = []
        segs: list[int] = []
        lmask: list[bool] = []
        doc_idx = 0
        skipped = 0

        while True:
            s_ids, s_mask = self._peek(name)
            if len(s_ids) > target_len:
                if ids:
                    break
                self.cur[name][1] += 1
                skipped += 1
                if skipped >= 16:
                    # Fallback: truncate overly long sample so high-effort val splits never spin
                    s_ids = s_ids[:target_len]
                    s_mask = s_mask[:target_len]
                else:
                    continue
            if len(ids) + len(s_ids) > target_len:
                break
            ids.extend(s_ids)
            segs.extend([doc_idx] * len(s_ids))
            lmask.extend(s_mask)
            doc_idx += 1
            self.cur[name][1] += 1
            skipped = 0
            if len(ids) == target_len:
                break

        tail = target_len - len(ids)
        return (
            ids + [self.pad] * tail,
            segs + [doc_idx] * tail,
            lmask + [False] * tail,
        )

    def next(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.rank, self.step])
        src_indices = rng.choice(len(self.names), self.batch, p=self.p)
        rows = [self._sequence(self.names[s]) for s in src_indices]
        self.step += 1

        tokens = torch.tensor([r[0] for r in rows], dtype=torch.long)
        seg = torch.tensor([r[1] for r in rows], dtype=torch.long)
        lmask = torch.tensor([r[2] for r in rows], dtype=torch.bool)
        x = tokens[:, :-1]
        y = tokens[:, 1:].clone()
        y[(y == self.pad) | (x == self.pad) | (seg[:, :-1] != seg[:, 1:]) | (~lmask[:, 1:])] = -1
        return x, y, seg[:, :-1]

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "cur": {n: list(v) for n, v in self.cur.items()},
            "epochs": dict(self.epochs),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step = state["step"]
        self.cur = {n: list(v) for n, v in state["cur"].items()}
        self.epochs = dict(state["epochs"])


if __name__ == "__main__":
    import tempfile

    tmp_dir = Path(tempfile.mkdtemp())
    idx_map: dict[str, dict[str, int]] = {}
    for name, lo in (("a", 0), ("b", 1000)):
        (tmp_dir / name).mkdir()
        for i in range(3):
            arr = np.arange(lo + i * 100, lo + i * 100 + 100, dtype=np.uint16)
            arr.tofile(tmp_dir / name / f"{i}.bin")
            idx_map.setdefault(name, {})[f"{i}.bin"] = 100
    with open(tmp_dir / "index.json", "w") as f:
        json.dump(idx_map, f)

    mix = Mix(tmp_dir, {"a": 0.7, "b": 0.3}, seq_len=15, batch=4, seed=1)
    for _ in range(3):
        mix.next()
    saved = mix.state_dict()
    ref = [mix.next() for _ in range(5)]
    mix2 = Mix(tmp_dir, {"a": 0.7, "b": 0.3}, seq_len=15, batch=4, seed=1)
    mix2.load_state_dict(saved)
    for (x1, y1), (x2, y2) in zip(ref, (mix2.next() for _ in range(5))):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
    print("loader self-check ok", mix.state_dict())
