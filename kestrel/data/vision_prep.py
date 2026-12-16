"""Vision corpus preparation: allowlisted fetch, 13-gram text decontamination, and exact image dedup.

Usage:
    python -m kestrel.data.vision_prep fetch --dir D [--only a,b] [--workers N] [--scale S]
    python -m kestrel.data.vision_prep dedup --dir D
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import random
import re
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from kestrel.data import prep

IMG = "<|image|>"

DCVLM_OK = {
    "datacomp_1b",
    "relaion-2b-en-vol-1-unpacked-TEST",
    "relaion-2b-en-vol-2-unpacked-TEST",
    "facecaption15m",
    "omnicc_matteo",
    "omnicc_mehdi",
    "omnicc_vishaal",
    "mint_html_matteo",
    "mint_html_mehdi",
    "mint_html_vishaal",
    "provision10m",
    "renderedtext",
    "fintabnet",
    "docstruct4m",
    "multiui",
    "unichart",
    "sbsfigures",
    "anyword3m",
    "websight",
    "casia",
    "synthdog",
    "synthtext",
    "lsvt",
    "parsynth_ocr_200k",
    "mathwriting",
    "simchart9k",
    "objects365",
    "pixmo_points",
    "docmatix",
}

FINEVISION_OK = [
    "SynthChartNet",
    "SynthCodeNet",
    "SynthFormulaNet",
    "DoclingMatix",
    "Unichart",
    "robut_sqa",
    "robut_wikisql",
    "robut_wtq",
    "hitab",
    "finqa",
    "tat_dqa",
    "tat_qa",
    "mathwriting-google",
    "iam",
    "funsd",
    "k12_printing",
    "tal_ocr_eng",
    "websight",
    "google_landmarks",
    "localized_narratives",
    "lnqa",
    "objects365_qa",
    "aguvis-stage-1",
    "groundui",
    "rendered_text",
    "synthdog",
    "latexformulas",
    "latex_handwritten",
    "handwriting_forms",
    "hme100k",
    "datikz",
    "blockdiagramcomputerized",
    "blockdiagramhandwritten",
    "maptext",
    "multihiertt",
    "invoices_receipts",
]

VSOURCES: dict[str, dict[str, Any]] = {
    "blip3o": {
        "repo": "BLIP3o/BLIP3o-Pretrain-Long-Caption",
        "glob": "*.tar",
        "gb": 150,
        "stage": "caption",
        "read": "wds_caption",
    },
    "dcvlm": {
        "repo": "mlfoundations/dcvlm-baseline-6_25b",
        "glob": "shards/*.tar",
        "gb": 250,
        "stage": "mixed",
        "read": "wds_dcvlm",
    },
    "docmatix": {
        "repo": "HuggingFaceM4/Docmatix",
        "glob": "data/*.parquet",
        "gb": 60,
        "stage": "doc",
        "read": "m4",
    },
    **{
        f"fv_{subset}": {
            "repo": "HuggingFaceM4/FineVision",
            "glob": f"{subset}/*.parquet",
            "gb": 20,
            "stage": "sft",
            "read": "m4",
        }
        for subset in FINEVISION_OK
    },
}


def chat(turns: list[tuple[str, str]]) -> str:
    return "".join(f"<|im_start|>{role}\n{text.strip()}<|im_end|>\n" for role, text in turns)


def m4_sample(row: dict[str, Any]) -> tuple[list[bytes], str, str]:
    imgs = [im["bytes"] if isinstance(im, dict) else im for im in (row.get("images") or [])]
    texts = row.get("texts") or []
    n_ph = sum((t.get("user") or "").count("<image>") for t in texts)
    turns: list[tuple[str, str]] = []
    for i, turn in enumerate(texts):
        user_text = turn.get("user") or ""
        if n_ph == len(imgs) and n_ph > 0:
            user_text = user_text.replace("<image>", IMG)
        else:
            user_text = user_text.replace("<image>", "")
            if i == 0:
                user_text = IMG * len(imgs) + "\n" + user_text
        turns.extend([("user", user_text), ("assistant", turn.get("assistant") or "")])
    return imgs, chat(turns), "sft"


def dcvlm_sample(files: dict[str, bytes]) -> tuple[list[bytes], str, str] | None:
    ds = files.get("ds_name.txt", b"").decode().strip()
    if ds not in DCVLM_OK:
        return None
    kind = files.get("data_type.txt", b"").decode().strip()
    img_keys = sorted(
        (k for k in files if re.fullmatch(r"\d+\.(jpg|jpeg|png|webp)", k)),
        key=lambda k: int(k.split(".")[0]),
    )
    imgs = [files[k] for k in img_keys]
    conv = files.get("conversations.txt", b"").decode("utf-8", "replace")
    parts = [p.strip() for p in conv.split("<EOCL>") if p.strip()]
    turns: list[tuple[str, str]] = []
    for part in parts:
        role = "user" if part.startswith("human:") else "assistant" if part.startswith("gpt:") else "user"
        body = part.split(":", 1)[1] if part.startswith(("human:", "gpt:")) else part
        turns.append((role, body))

    if kind == "captioning":
        text = IMG * len(imgs) + "\n" + " ".join(t for r, t in turns if r == "assistant").strip()
    elif kind == "mmdoc_mt":
        text = "\n".join(t for _, t in turns).replace("<image>", IMG)
    else:
        text = chat(turns).replace("<image>", IMG)
        if text.count(IMG) < len(imgs):
            text = IMG * (len(imgs) - text.count(IMG)) + text
    return imgs, text, f"{kind}:{ds}"


def wds_groups(path: str | Path) -> Iterator[dict[str, bytes]]:
    with tarfile.open(path, "r|*") as tar:
        key: str | None = None
        files: dict[str, bytes] = {}
        for member in tar:
            if not member.isfile():
                continue
            cur_key, rest = member.name.split("/")[-1].split(".", 1)
            if cur_key != key and files:
                yield files
                files = {}
            key = cur_key
            extracted = tar.extractfile(member)
            if extracted is not None:
                files[rest] = extracted.read()
        if files:
            yield files


def samples(path: str | Path, reader: str) -> Iterator[tuple[list[bytes], str, str] | None]:
    if reader == "m4":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield m4_sample(row)
        return

    for group in wds_groups(path):
        if reader == "wds_caption":
            img = next((v for k, v in group.items() if k in ("jpg", "jpeg", "png", "webp")), None)
            cap = group.get("txt", b"").decode("utf-8", "replace")
            yield ([img], IMG + "\n" + cap, "caption") if img else None
        else:
            yield dcvlm_sample(group)


def fetch_one(job: tuple[str, int, str, str]) -> tuple[str, int, int, int, int]:
    name, idx, fn, dirp = job
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    spec = VSOURCES[name]
    out = Path(dirp) / "vclean" / name / f"{idx:05d}.parquet"
    if out.exists():
        md = pq.read_metadata(out).metadata
        return name, int(md[b"n"]), int(md[b"bytes"]), 0, 0

    raw = ""
    for attempt in range(8):
        try:
            raw = hf_hub_download(
                spec["repo"],
                fn,
                repo_type="dataset",
                local_dir=Path(dirp) / "vraw" / name,
            )
            break
        except Exception:
            if attempt == 7:
                raise
            time.sleep(30 * (attempt + 1))

    schema = pa.schema(
        [
            ("images", pa.list_(pa.binary())),
            ("text", pa.string()),
            ("src", pa.string()),
            ("ih", pa.list_(pa.uint64())),
        ]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(f"{out}.tmp", schema)
    buf: list[dict[str, Any]] = []
    n = nbytes = contam = filt = 0

    def _flush() -> None:
        if buf:
            writer.write_table(pa.Table.from_pylist(buf, schema=schema))
            buf.clear()

    for smp in samples(raw, spec["read"]):
        if smp is None:
            filt += 1
            continue
        imgs, text, src = smp
        if not imgs or any(x is None for x in imgs) or len(text) < 10:
            filt += 1
            continue
        grams = prep.ngram_hashes(text)
        if len(grams) and (prep._EG[np.searchsorted(prep._EG, grams).clip(max=len(prep._EG) - 1)] == grams).any():
            contam += 1
            continue
        img_hashes = [int.from_bytes(hashlib.blake2b(x, digest_size=8).digest(), "little") for x in imgs]
        buf.append({"images": imgs, "text": text, "src": src, "ih": img_hashes})
        n += 1
        nbytes += sum(map(len, imgs)) + len(text)
        if len(buf) >= 512:
            _flush()

    _flush()
    writer.add_key_value_metadata({"n": str(n), "bytes": str(nbytes), "contam": str(contam), "filtered": str(filt)})
    writer.close()
    os.replace(f"{out}.tmp", out)
    os.remove(raw)
    return name, n, nbytes, contam, filt


def cmd_fetch(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    names = args.only.split(",") if args.only else list(VSOURCES)
    repo_cache: dict[str, list[str]] = {}

    for name in names:
        spec = VSOURCES[name]
        if spec["repo"] not in repo_cache:
            repo_cache[spec["repo"]] = api.list_repo_files(spec["repo"], repo_type="dataset")
        files = sorted(f for f in repo_cache[spec["repo"]] if fnmatch.fnmatch(f, spec["glob"]))
        if not files:
            prep.log(args.dir, f"vfetch {name}: NO FILES for {spec['glob']}")
            continue

        random.Random(0).shuffle(files)
        budget = spec["gb"] * 1e9 * args.scale
        got = n = contam = filt = done_n = 0
        jobs = iter([(name, i, fn, args.dir) for i, fn in enumerate(files)])

        with Pool(args.workers, initializer=prep._init, initargs=(args.dir,)) as pool:
            inflight: list[Any] = []
            exhausted = False
            while True:
                want = (
                    0
                    if got >= budget
                    else (
                        min(2, args.workers)
                        if not done_n
                        else min(args.workers, math.ceil((budget - got) / max(got / done_n, 1)) + 1)
                    )
                )
                while not exhausted and len(inflight) < want:
                    job = next(jobs, None)
                    if job is None:
                        exhausted = True
                        break
                    inflight.append(pool.apply_async(fetch_one, (job,)))
                if not inflight:
                    break
                while not any(r.ready() for r in inflight):
                    time.sleep(1)
                ready = next(r for r in inflight if r.ready())
                inflight.remove(ready)
                _, m, b, c, fl = ready.get()
                got += b
                n += m
                contam += c
                filt += fl
                done_n += 1

        suffix = "" if got >= budget else " (source exhausted)"
        prep.log(
            args.dir,
            f"vfetch {name} done: {got / 1e9:.1f} GB, {n} samples, contam {contam}, filtered {filt}{suffix}",
        )
        done = sorted(p.name for p in (Path(args.dir) / "vclean" / name).glob("*.parquet"))
        with open(Path(args.dir) / "vclean" / name / "files.json", "w") as f:
            json.dump(done, f)


def cmd_dedup(args: argparse.Namespace) -> None:
    """Exact blake2b image deduplication across all fetched vision sources."""
    import pyarrow.parquet as pq

    seen: set[tuple[int, ...]] = set()
    total = dup = 0
    for name in VSOURCES:
        src_dir = Path(args.dir) / "vclean" / name
        files_json = src_dir / "files.json"
        if not files_json.exists():
            continue
        with open(files_json) as f:
            file_list = json.load(f)
        for fn in file_list:
            shard = src_dir / fn
            ihs = pq.read_table(shard, columns=["ih"])["ih"].to_pylist()
            keep = np.ones(len(ihs), dtype=bool)
            for j, hashes in enumerate(ihs):
                key = tuple(hashes) if hashes else None
                if not key or key in seen:
                    keep[j] = False
                else:
                    seen.add(key)
            np.save(f"{shard}.keep.npy", keep)
            total += len(ihs)
            dup += int((~keep).sum())
        prep.log(args.dir, f"vdedup through {name}: {total} samples, {dup} exact image dups")


def main() -> None:
    ap = argparse.ArgumentParser(description="Kestrel vision corpus fetch & dedup")
    ap.add_argument("cmd", choices=["fetch", "dedup"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    {"fetch": cmd_fetch, "dedup": cmd_dedup}[args.cmd](args)


if __name__ == "__main__":
    main()
