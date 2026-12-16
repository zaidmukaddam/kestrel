"""Single-GPU pretraining, WSD annealing, long-context extension, and vision mid-training for Kestrel.

Usage:
    python -m kestrel.training.train --name kestrel_stage1 --tokens D/tokens --out runs/kestrel --mix configs/mix.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import random
import shutil
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kestrel.data.loader import ChatMix, DocMix, HFShardCache, Mix, Prefetch, VisionMix
from kestrel.data.prep import LONG, NOT_PRETRAIN, SFT, SOURCES
from kestrel.model.checkpoint import strip_orig_mod
from kestrel.model.lm import KestrelLM
from kestrel.training.common import (
    add_common_args,
    append_jsonl,
    build_model_config,
    compile_layers,
    eval_k_schedule,
    load_weights_into_model,
    move_batch_to_device,
    parameter_groups,
    parse_k_weights,
    pick_microstep_stream,
    wsd_lr,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Kestrel single-GPU trainer")
    add_common_args(ap)
    ap.add_argument(
        "--exclude",
        default=None,
        help="comma list of sources excluded when --mix is unset (default: prep.NOT_PRETRAIN)",
    )
    ap.add_argument("--ckpt-mins", type=float, default=0.0, help="wall-clock checkpoint interval in minutes (0=step only)")
    ap.add_argument("--hf-repo", default="", help="HF model repo for async checkpoint/log sync (e.g. your-user/kestrel-runs)")
    ap.add_argument("--hf-tokens-repo", default="", help="private HF dataset repo to stream token shards via HFShardCache")
    ap.add_argument("--hf-tokens-prefix", default="", help="optional subfolder prefix inside --hf-tokens-repo (e.g. v2_20b)")
    ap.add_argument("--max-cache-gb", type=float, default=8.0, help="max local LRU cache size in GB for --hf-tokens-repo")
    ap.add_argument("--holdout", type=int, default=50, help="shard val holdout stride (every Nth shard -> val; use 500 for 1 val shard)")
    ap.add_argument(
        "--resume-from",
        default="",
        help="path to a prior checkpoint (e.g. 1.6B pre-decay) to restore model+opt+step+RNG when out/ckpt.pt is absent",
    )
    ap.add_argument(
        "--reset-loader",
        action="store_true",
        help="when initializing from --resume-from, keep a fresh dataloader cursor (for new unseen continuation shards)",
    )
    ap.add_argument(
        "--milestone-tokens",
        default="",
        help="comma list of token milestones to snapshot immutably (e.g. 1.31e9,1.6e9,2.0e9)",
    )
    return ap.parse_args(argv)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _remote_path_info(api: Any, repo_id: str, remote_path: str) -> tuple[int | None, str | None, Any]:
    """Return `(size, lfs_sha256, last_commit_date)` for `remote_path`, or `(None, None, None)` if absent."""
    try:
        infos = api.get_paths_info(repo_id=repo_id, paths=[remote_path], repo_type="model", expand=True)
        if not infos:
            return None, None, None
        info = infos[0]
        size = getattr(info, "size", None)
        lfs = getattr(info, "lfs", None)
        lfs_sha = getattr(lfs, "sha256", None) if lfs is not None else None
        lc = getattr(info, "last_commit", None)
        commit_date = getattr(lc, "date", None) if lc is not None else None
        return size, lfs_sha, commit_date
    except Exception:
        return None, None, None


class _AsyncHFUploader:
    """Serialized non-blocking uploader with strict HF paths-info verification.

    For checkpoint uploads, `meta.json` and `log.jsonl` are NEVER uploaded unless `ckpt.pt`
    actually succeeds AND `HfApi.get_paths_info` confirms the remote commit advanced and its
    remote size + LFS sha256 match the local file byte-for-byte.
    """

    def __init__(
        self,
        repo_id: str,
        run_name: str,
        log_path: Path | None = None,
        api: Any | None = None,
        retry_base_s: float = 5.0,
    ) -> None:
        self.repo_id = repo_id
        self.run_name = run_name
        self.log_path = log_path
        self._api_override = api
        self._retry_base_s = retry_base_s
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.consecutive_failures = 0
        self.verified_uploads = 0
        self.failed_uploads = 0
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _get_api(self) -> Any:
        if self._api_override is not None:
            return self._api_override
        from huggingface_hub import HfApi

        return HfApi()

    def _upload_and_verify(
        self,
        api: Any,
        local_path: Path,
        remote_path: str,
        *,
        expected_size: int,
        expected_sha256: str,
        require_verify: bool,
        max_attempts: int = 5,
    ) -> tuple[bool, Any, str]:
        prev_size, prev_sha, prev_date = _remote_path_info(api, self.repo_id, remote_path) if require_verify else (None, None, None)
        last_err = ""
        for attempt in range(1, max_attempts + 1):
            try:
                api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=remote_path,
                    repo_id=self.repo_id,
                    repo_type="model",
                )
                if not require_verify:
                    return True, None, ""
                r_size, r_sha, r_date = _remote_path_info(api, self.repo_id, remote_path)
                size_ok = r_size == expected_size
                sha_ok = (r_sha == expected_sha256) if r_sha is not None else True
                commit_advanced = (
                    prev_date is None
                    or (r_date is not None and r_date > prev_date)
                    or (prev_sha is not None and prev_sha == expected_sha256 and prev_size == expected_size)
                )
                if size_ok and sha_ok and commit_advanced:
                    return True, r_date, ""
                last_err = (
                    f"verification mismatch on {remote_path}: "
                    f"remote_size={r_size} vs local={expected_size}, "
                    f"remote_sha={str(r_sha)[:16]} vs local={expected_sha256[:16]}, "
                    f"commit_date={r_date} vs prev={prev_date}"
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            print(
                f"[hf-upload] RETRY {attempt}/{max_attempts} FAILED for {remote_path}: {last_err}",
                flush=True,
            )
            if attempt < max_attempts:
                time.sleep(min(60.0, self._retry_base_s * (2 ** (attempt - 1))))
        return False, None, last_err

    def _worker(self) -> None:
        api = self._get_api()
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            snaps_to_unlink: list[Path] = list(item.get("unlink", []))
            try:
                kind = item["kind"]
                if kind == "ckpt":
                    local_path: Path = item["ckpt_path"]
                    remote_path: str = item["remote_path"]
                    expected_size: int = item["size"]
                    expected_sha: str = item["sha256"]
                    step: int = item["step"]
                    ok, commit_date, err = self._upload_and_verify(
                        api,
                        local_path,
                        remote_path,
                        expected_size=expected_size,
                        expected_sha256=expected_sha,
                        require_verify=True,
                    )
                    if not ok:
                        self.consecutive_failures += 1
                        self.failed_uploads += 1
                        print(
                            f"[hf-upload] CRITICAL FAILURE: {remote_path} (step {step}) NOT verified after retries "
                            f"({err}). Skipping meta.json upload so remote metadata stays truthful!",
                            flush=True,
                        )
                        if self.log_path is not None:
                            append_jsonl(
                                self.log_path,
                                {
                                    "name": self.run_name,
                                    "step": step,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "event": "hf_upload_failed",
                                    "remote_path": remote_path,
                                    "error": err,
                                    "consecutive_failures": self.consecutive_failures,
                                },
                            )
                        continue
                    self.consecutive_failures = 0
                    self.verified_uploads += 1
                    print(
                        f"[hf-upload] VERIFIED {remote_path} step={step} size={expected_size} "
                        f"sha256={expected_sha[:16]} commit={commit_date}",
                        flush=True,
                    )
                    meta_path: Path | None = item.get("meta_path")
                    meta_dict: dict[str, Any] | None = item.get("meta_dict")
                    if meta_path is not None and meta_dict is not None:
                        meta_dict = {**meta_dict, "verified_commit": str(commit_date) if commit_date else None}
                        meta_path.write_text(json.dumps(meta_dict, indent=2))
                        m_ok, _, m_err = self._upload_and_verify(
                            api,
                            meta_path,
                            f"{self.run_name}/meta.json",
                            expected_size=meta_path.stat().st_size,
                            expected_sha256=_sha256_file(meta_path),
                            require_verify=False,
                            max_attempts=4,
                        )
                        if not m_ok:
                            print(f"[hf-upload] WARNING: meta.json upload failed after ckpt verified: {m_err}", flush=True)
                    log_snap: Path | None = item.get("log_snap")
                    if log_snap is not None and log_snap.exists():
                        self._upload_and_verify(
                            api,
                            log_snap,
                            f"{self.run_name}/log.jsonl",
                            expected_size=log_snap.stat().st_size,
                            expected_sha256=_sha256_file(log_snap),
                            require_verify=False,
                            max_attempts=3,
                        )
                else:
                    local_path = item["local_path"]
                    remote_path = item["remote_path"]
                    ok, _, err = self._upload_and_verify(
                        api,
                        local_path,
                        remote_path,
                        expected_size=local_path.stat().st_size,
                        expected_sha256=_sha256_file(local_path),
                        require_verify=False,
                        max_attempts=3,
                    )
                    if not ok:
                        print(f"[hf-upload] failed {remote_path}: {err}", flush=True)
            finally:
                for sp in snaps_to_unlink:
                    if sp.exists():
                        try:
                            sp.unlink()
                        except OSError:
                            pass
                self._q.task_done()

    def _snapshot(self, local_path: Path, *, allow_hardlink: bool) -> Path:
        snap = local_path.with_suffix(local_path.suffix + f".upload_{uuid.uuid4().hex[:8]}")
        if allow_hardlink:
            try:
                os.link(local_path, snap)
                return snap
            except OSError:
                pass
        shutil.copy2(local_path, snap)
        return snap

    def enqueue_checkpoint(
        self,
        local_path: Path,
        remote_rel: str,
        *,
        step: int,
        size: int,
        sha256: str,
        meta_path: Path | None = None,
        meta_dict: dict[str, Any] | None = None,
        log_path: Path | None = None,
    ) -> None:
        if not local_path.exists():
            return
        ckpt_snap = self._snapshot(local_path, allow_hardlink=True)
        unlink = [ckpt_snap]
        meta_snap: Path | None = None
        if meta_path is not None and meta_dict is not None:
            meta_snap = meta_path.with_suffix(f".json.upload_{uuid.uuid4().hex[:8]}")
            unlink.append(meta_snap)
        log_snap: Path | None = None
        if log_path is not None and log_path.exists():
            log_snap = self._snapshot(log_path, allow_hardlink=False)
            unlink.append(log_snap)
        self._q.put(
            {
                "kind": "ckpt",
                "ckpt_path": ckpt_snap,
                "remote_path": f"{self.run_name}/{remote_rel}",
                "step": step,
                "size": size,
                "sha256": sha256,
                "meta_path": meta_snap,
                "meta_dict": meta_dict,
                "log_snap": log_snap,
                "unlink": unlink,
            }
        )

    def enqueue(self, local_path: Path, remote_rel: str, *, copy_snapshot: bool = False) -> None:
        if not local_path.exists():
            return
        if copy_snapshot:
            snap = self._snapshot(local_path, allow_hardlink=False)
            self._q.put({"kind": "file", "local_path": snap, "remote_path": f"{self.run_name}/{remote_rel}", "unlink": [snap]})
        else:
            self._q.put({"kind": "file", "local_path": local_path, "remote_path": f"{self.run_name}/{remote_rel}", "unlink": []})

    def flush(self, timeout: float = 180.0) -> None:
        deadline = time.time() + timeout
        while not self._q.empty() and time.time() < deadline:
            time.sleep(0.25)
        self._q.put(None)
        self._thread.join(timeout=max(1.0, deadline - time.time()))


def _maybe_pull_remote_ckpt(hf_repo: str, run_name: str, ckpt_path: Path) -> None:
    """Pull remote `ckpt.pt` from `hf_repo/<run_name>/` ONLY if its true internal step exceeds local `ckpt.pt`.

    Never trusts `meta.json` to overwrite a newer local checkpoint: inspects `st["step"]` inside the
    downloaded `ckpt.pt` itself before replacing `ckpt_path`.
    """
    if not hf_repo:
        return
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    remote_ckpt_rel = f"{run_name}/ckpt.pt"
    r_size, r_sha, r_date = _remote_path_info(api, hf_repo, remote_ckpt_rel)
    if r_size is None:
        return

    local_step = -1
    local_sha: str | None = None
    if ckpt_path.exists():
        try:
            local_step = int(torch.load(ckpt_path, map_location="cpu", weights_only=False).get("step", -1))
            local_sha = _sha256_file(ckpt_path)
        except Exception:
            local_step = -1
            local_sha = None

    if local_step >= 0 and r_sha is not None and local_sha == r_sha:
        print(f"[hf-resume] local ckpt.pt already matches HF ckpt.pt (step={local_step}, sha256={r_sha[:16]})", flush=True)
        return

    meta_step = -1
    try:
        meta_local = hf_hub_download(hf_repo, f"{run_name}/meta.json", repo_type="model")
        meta_step = int(json.loads(Path(meta_local).read_text()).get("step", -1))
    except Exception:
        pass

    if local_step >= 0 and meta_step >= 0 and meta_step <= local_step:
        return

    print(
        f"[hf-resume] downloading {hf_repo}/{remote_ckpt_rel} (commit={r_date}, size={r_size}) "
        f"to inspect true internal step vs local step={local_step}...",
        flush=True,
    )
    dl = hf_hub_download(hf_repo, remote_ckpt_rel, repo_type="model")
    tmp = ckpt_path.with_suffix(".pt.remote_tmp")
    shutil.copy2(dl, tmp)
    try:
        remote_true_step = int(torch.load(tmp, map_location="cpu", weights_only=False).get("step", -1))
    except Exception as exc:
        print(f"[hf-resume] WARNING: failed to read remote ckpt.pt ({exc}); keeping local checkpoint", flush=True)
        tmp.unlink(missing_ok=True)
        return

    if meta_step >= 0 and meta_step != remote_true_step:
        print(
            f"[hf-resume] WARNING: remote meta.json says step {meta_step}, but ckpt.pt true internal step is "
            f"{remote_true_step}! Using true step {remote_true_step} from ckpt.pt.",
            flush=True,
        )
    if remote_true_step > local_step:
        print(f"[hf-resume] adopting remote ckpt.pt (true step {remote_true_step} > local {local_step})", flush=True)
        os.replace(tmp, ckpt_path)
    else:
        print(f"[hf-resume] keeping local ckpt.pt (local step {local_step} >= remote true step {remote_true_step})", flush=True)
        tmp.unlink(missing_ok=True)


def _resolve_weights(
    args: argparse.Namespace,
    index: dict[str, dict[str, int]],
) -> tuple[dict[str, float], dict[str, float]]:
    if args.mix:
        with open(args.mix) as f:
            raw_mix = json.load(f)
        pre_w = {n: float(w) for n, w in raw_mix["pretrain"].items() if w > 0 and n in index}
        ann_w = {n: float(w) for n, w in (raw_mix.get("anneal") or {}).items() if w > 0 and n in index}
        miss_pre = [n for n in raw_mix["pretrain"] if n not in index]
        miss_ann = [n for n in (raw_mix.get("anneal") or {}) if n not in index]
        if miss_pre:
            print(f"mix warning: missing pretrain sources {miss_pre}", flush=True)
        if miss_ann:
            print(f"mix warning: missing anneal sources {miss_ann}", flush=True)
        return pre_w, ann_w

    skip = NOT_PRETRAIN if args.exclude is None else (set(args.exclude.split(",")) if args.exclude else set())
    kept = [n for n in index if n not in skip and n.removesuffix("-hq") not in skip]
    tok_counts = {n: sum(index[n].values()) for n in kept}
    base_tot: dict[str, int] = {}
    for n in kept:
        base = n.removesuffix("-hq")
        base_tot[base] = base_tot.get(base, 0) + tok_counts[n]
    weights = {
        n: (SOURCES[n.removesuffix("-hq")]["tokens"] * tok_counts[n] / max(base_tot[n.removesuffix("-hq")], 1))
        if n.removesuffix("-hq") in SOURCES
        else tok_counts[n]
        for n in kept
    }
    return weights, {}


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.jsonl"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        import pyarrow as pa
        pa.set_cpu_count(2)
        pa.set_io_thread_count(2)
    except Exception:
        pass

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    hf_cache: HFShardCache | None = None
    if a.hf_tokens_repo:
        hf_cache = HFShardCache(
            a.hf_tokens_repo,
            a.tokens,
            max_cache_bytes=int(a.max_cache_gb * (1024**3)),
            repo_prefix=a.hf_tokens_prefix,
        )
        hf_cache.ensure_index()

    with open(Path(a.tokens) / "index.json") as f:
        index = json.load(f)
    assert a.batch % a.micro == 0, f"--batch ({a.batch}) must be a multiple of --micro ({a.micro})"

    eval_micro = min(16, a.micro) if a.seq >= 4096 else 16
    eval_batches = 2 if a.seq >= 8192 else 4
    weights, anneal = _resolve_weights(a, index)

    if a.docs:
        longs = [n for n in (a.long_sources.split(",") if a.long_sources else sorted(LONG)) if n in index]
        lw = {n: sum(index[n].values()) for n in longs}
        sw = {n: w for n, w in (anneal or weights).items() if n not in lw and n in index}
        assert lw, "no long sources found in index.json for --docs"
        weights = {
            **{n: a.long_frac * w / sum(lw.values()) for n, w in lw.items()},
            **{n: (1.0 - a.long_frac) * w / max(sum(sw.values()), 1e-9) for n, w in sw.items()},
        }
        anneal = {}
        train_loader: Any = DocMix(a.tokens, weights, a.seq, a.micro, seed=a.seed)
        vals: dict[str, Any] = {
            n: DocMix(a.tokens, {n: 1}, a.seq, eval_micro, seed=1234, split="val") for n in weights
        }
    else:
        later = [n for n in anneal if weights.get(n, 0) <= 0]
        train_loader = Mix(a.tokens, weights, a.seq, a.micro, seed=a.seed, holdout=a.holdout, later=later, hf_cache=hf_cache)
        val_names = sorted(set(weights) | set(anneal))
        vals = {
            n: Mix(a.tokens, {n: 1}, a.seq, eval_micro, seed=1234, split="val", holdout=a.holdout, hf_cache=hf_cache)
            for n in val_names
            if n in index
        }

    kw = parse_k_weights(a.k_weights)
    cfg = build_model_config(a)
    model = KestrelLM(cfg).to(dev)
    model.act_ckpt = a.act_ckpt
    # Always checkpoint unfrozen SigLIP 2 so multi-image Docmatix sequences never spike VRAM,
    # allowing the 30-layer LM to run without --act-ckpt at higher micro-batch on 80-98GB GPUs.
    if a.vision == "siglip2" and not a.freeze_vision and hasattr(model.vision.enc, "gradient_checkpointing_enable"):
        model.vision.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if a.compile and dev == "cuda":
        compile_layers(model)
    if a.vision and a.freeze_vision:
        for param in model.vision.enc.parameters():
            param.requires_grad = False

    vtrain: VisionMix | None = None
    vvals: dict[str, VisionMix] = {}
    vfeed: Prefetch | None = None
    tok_path = a.tokenizer or str(Path(a.tokens).parent / "tokenizer.json")
    if a.vision:
        vdir = Path(a.vision_data)
        v_allow = {s.strip() for s in a.vision_sources.split(",") if s.strip()} if a.vision_sources else None
        vw: dict[str, float] = {}
        for _ in range(144):
            vw = (
                {
                    p.name: 1.0
                    for p in sorted(vdir.iterdir())
                    if (p / "files.json").exists() and (v_allow is None or p.name in v_allow)
                }
                if vdir.exists()
                else {}
            )
            if vw:
                break
            print(f"waiting for a finished vision source in {vdir}", flush=True)
            time.sleep(600)
        if not vw:
            raise SystemExit(f"no finished vision sources in {vdir}")
        tpi = model.vision.tokens_per_image
        vtrain = VisionMix(
            vdir, vw, tok_path, a.seq, a.micro,
            tokens_per_image=tpi, image_token_id=cfg.image_token_id, seed=a.seed,
            assistant_only=a.vision_assistant_only, anyres_tiles=a.anyres_tiles, image_size=cfg.image_size,
        )
        vvals = {
            f"img:{n}": VisionMix(
                vdir, {n: 1}, tok_path, a.seq, eval_micro,
                tokens_per_image=tpi, image_token_id=cfg.image_token_id, seed=1234, split="val",
                assistant_only=a.vision_assistant_only, anyres_tiles=a.anyres_tiles, image_size=cfg.image_size,
            )
            for n in vw
        }

    sft_train: ChatMix | None = None
    sft_vals: dict[str, ChatMix] = {}
    sft_feed: Prefetch | None = None
    if a.sft_data:
        sdir = Path(a.sft_data)
        s_allow = {s.strip() for s in a.sft_sources.split(",") if s.strip()} if a.sft_sources else SFT
        sw_sft = {
            p.name: 1.0
            for p in sorted(sdir.iterdir())
            if p.is_dir() and (p / "files.json").exists() and p.name in s_allow
        }
        if not sw_sft:
            raise SystemExit(f"no finished SFT sources in {sdir} matching {sorted(s_allow)}")
        sft_train = ChatMix(sdir, sw_sft, tok_path, a.seq, a.micro, seed=a.seed, assistant_only=True)
        sft_vals = {
            f"sft:{n}": ChatMix(sdir, {n: 1}, tok_path, a.seq, eval_micro, seed=1234, split="val", assistant_only=True)
            for n in sw_sft
        }

    def forward_loss(batch: tuple[Any, ...], k: int) -> torch.Tensor:
        moved = move_batch_to_device(batch, dev)
        x, y = moved[0], moved[1]
        seg = moved[2] if len(moved) > 2 else None
        images = moved[3] if len(moved) > 3 else None
        if dev == "cuda":
            with torch.autocast("cuda", torch.bfloat16):
                _, loss, _ = model(x, y, k=k, seg=seg, images=images)
        else:
            _, loss, _ = model(x, y, k=k, seg=seg, images=images)
        return loss

    opt = torch.optim.AdamW(
        parameter_groups(model, a.wd),
        lr=a.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(dev == "cuda"),
    )
    accum = a.batch // a.micro
    steps = int(a.total_tokens // (a.batch * a.seq))
    decay_start = int(steps * (1.0 - a.decay))

    def pick_k(s: int) -> int:
        if a.fixed_k:
            return a.fixed_k
        if a.staged and s < a.staged * steps:
            return 1
        if kw:
            return random.choices(range(1, len(kw) + 1), weights=kw)[0]
        return model.sample_k()

    uploader: _AsyncHFUploader | None = _AsyncHFUploader(a.hf_repo, a.name, log_path=log_path) if a.hf_repo else None

    def save_ckpt(path: Path, cur_step: int, *, sync_hf: bool = True, remote_rel: str = "ckpt.pt") -> None:
        payload = {
            "model": strip_orig_mod(model.state_dict()),
            "opt": opt.state_dict(),
            "loader": train_loader.state_dict(),
            "step": cur_step,
            "vloader": vfeed.state_dict() if vfeed else None,
            "sftloader": sft_feed.state_dict() if sft_feed else None,
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if dev == "cuda" else None,
            "config": vars(a),
        }
        tmp = Path(f"{path}.tmp")
        torch.save(payload, tmp)
        # Keep the latest checkpoint plus 2 prior local copies (ckpt.pt, ckpt_prev.pt, ckpt_prev2.pt)
        if path.name == "ckpt.pt" and path.exists():
            prev1 = path.with_name("ckpt_prev.pt")
            prev2 = path.with_name("ckpt_prev2.pt")
            if prev1.exists():
                try:
                    os.replace(prev1, prev2)
                except OSError:
                    shutil.copy2(prev1, prev2)
            try:
                if prev1.exists():
                    prev1.unlink()
                os.link(path, prev1)
            except OSError:
                shutil.copy2(path, prev1)
        os.replace(tmp, path)
        if uploader is not None and sync_hf:
            full_sha = _sha256_file(path)
            size_bytes = path.stat().st_size
            meta = {
                "run": a.name,
                "step": cur_step,
                "tokens_seen": int(cur_step * a.batch * a.seq),
                "size": size_bytes,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "sha256": full_sha[:16],
                "sha256_full": full_sha,
            }
            meta_path = out / "meta.json"
            if remote_rel == "ckpt.pt":
                meta_path.write_text(json.dumps(meta, indent=2))
                uploader.enqueue_checkpoint(
                    path,
                    remote_rel,
                    step=cur_step,
                    size=size_bytes,
                    sha256=full_sha,
                    meta_path=meta_path,
                    meta_dict=meta,
                    log_path=log_path,
                )
            else:
                uploader.enqueue_checkpoint(
                    path,
                    remote_rel,
                    step=cur_step,
                    size=size_bytes,
                    sha256=full_sha,
                )

    fresh_val_state = {n: v.state_dict() for n, v in {**vals, **vvals, **sft_vals}.items()}
    step = 0
    ckpt_path = out / "ckpt.pt"
    if a.hf_repo:
        _maybe_pull_remote_ckpt(a.hf_repo, a.name, ckpt_path)
    resume_src = ckpt_path if ckpt_path.exists() else (Path(a.resume_from) if a.resume_from and Path(a.resume_from).exists() else None)
    is_initial_jump = resume_src is not None and resume_src != ckpt_path
    if resume_src is not None:
        st = torch.load(resume_src, map_location="cpu", weights_only=False)
        load_weights_into_model(model, resume_src, dev)
        opt.load_state_dict(st["opt"])
        if not (is_initial_jump and a.reset_loader):
            train_loader.load_state_dict(st["loader"])
        random.setstate(st["py_rng"])
        if st.get("np_rng") is not None:
            np.random.set_state(st["np_rng"])
        torch.set_rng_state(st["torch_rng"].cpu())
        if dev == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        step = st["step"]
        if vtrain is not None and st.get("vloader") and not (is_initial_jump and a.reset_loader):
            vtrain.load_state_dict(st["vloader"])
        if sft_train is not None and st.get("sftloader") and not (is_initial_jump and a.reset_loader):
            sft_train.load_state_dict(st["sftloader"])
        del st
        if dev == "cuda":
            torch.cuda.empty_cache()

    if vtrain is not None:
        vfeed = Prefetch(vtrain)
    if sft_train is not None:
        sft_feed = Prefetch(sft_train)
    if anneal and step >= decay_start:
        train_loader.set_weights(anneal)

    def log(record: dict[str, Any]) -> None:
        append_jsonl(
            log_path,
            {"name": a.name, "step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **record},
        )

    ks = eval_k_schedule(a.fixed_k, a.eval_k)

    @torch.no_grad()
    def evaluate() -> dict[str, float]:
        model.eval()
        res: dict[str, float] = {}
        for name, loader_obj in vals.items():
            loader_obj.load_state_dict(fresh_val_state[name])
            batches = [loader_obj.next() for _ in range(eval_batches)]
            for k_val in ks:
                res[f"{name}@k{k_val}"] = round(sum(forward_loss(b, k_val).item() for b in batches) / len(batches), 4)
        for name, loader_obj in vvals.items():
            loader_obj.load_state_dict(fresh_val_state[name])
            batches = [loader_obj.next() for _ in range(2)]
            for k_val in ks:
                res[f"{name}@k{k_val}"] = round(sum(forward_loss(b, k_val).item() for b in batches) / len(batches), 4)
        for name, loader_obj in sft_vals.items():
            loader_obj.load_state_dict(fresh_val_state[name])
            batches = [loader_obj.next() for _ in range(2)]
            for k_val in ks:
                res[f"{name}@k{k_val}"] = round(sum(forward_loss(b, k_val).item() for b in batches) / len(batches), 4)
        for k_val in ks:
            res[f"all@k{k_val}"] = round(float(np.mean([res[f"{n}@k{k_val}"] for n in vals])), 4)
            if vvals:
                res[f"img@k{k_val}"] = round(float(np.mean([res[f"{n}@k{k_val}"] for n in vvals])), 4)
            if sft_vals:
                res[f"sft@k{k_val}"] = round(float(np.mean([res[f"{n}@k{k_val}"] for n in sft_vals])), 4)
        model.train()
        return res

    bench_items: dict[str, Any] = {}
    bench_tok = None
    if a.bench_every:
        from tokenizers import Tokenizer

        from kestrel.eval import benchmarks

        bench_items = benchmarks.load_bench(a.bench_dir, a.bench_tasks.split(","), a.bench_n)
        tp = a.tokenizer or str(Path(a.tokens).parent / "tokenizer.json")
        if bench_items and Path(tp).exists():
            bench_tok = Tokenizer.from_file(tp)
        else:
            print(f"bench off: no items in {a.bench_dir} or no tokenizer at {tp}", flush=True)

    def run_bench() -> None:
        from kestrel.eval import benchmarks

        t_start = time.time()
        res = benchmarks.bench(model, bench_tok, bench_items, ks, dev, max_len=min(a.seq, 4096))
        log({"bench": res, "bench_secs": round(time.time() - t_start)})

    if step == 0:
        init_src = load_weights_into_model(model, a.init_from, dev) if a.init_from else None
        log(
            {
                "event": "start",
                "params": model.num_params(),
                "steps": steps,
                "decay_start": decay_start,
                "tokens_per_step": a.batch * a.seq,
                "config": vars(a),
                "init_from": init_src,
                "weights": {n: round(w / sum(weights.values()), 4) for n, w in weights.items()},
                **(
                    {"anneal_weights": {n: round(w / sum(anneal.values()), 4) for n, w in anneal.items()}}
                    if anneal
                    else {}
                ),
            }
        )
    else:
        log({"event": "resume", "from_step": step, "anneal_active": bool(anneal and step >= decay_start)})

    milestone_steps: dict[int, str] = {}
    if a.milestone_tokens:
        tok_per_step = a.batch * a.seq
        for raw_m in a.milestone_tokens.split(","):
            raw_m = raw_m.strip()
            if not raw_m:
                continue
            m_tok = float(raw_m)
            m_step = max(1, int(round(m_tok / tok_per_step)))
            label = f"{m_tok / 1e9:.2f}".rstrip("0").rstrip(".") + "B" if m_tok >= 1e9 else f"{int(m_tok)}"
            milestone_steps[m_step] = f"ckpt_{label}.pt"

    stop_requested = {"flag": False}

    def _on_preempt(signum: int, _frame: Any) -> None:
        print(f"[signal] received signal {signum}; flushing checkpoint after current step...", flush=True)
        stop_requested["flag"] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_preempt)
        except Exception:
            pass

    model.train()
    t0 = time.time()
    last_ckpt_t = time.time()
    tok0 = 0
    while step < steps and not (a.max_steps and step >= a.max_steps) and not stop_requested["flag"]:
        if anneal and step == decay_start:
            pre_ck = out / "ckpt_pre_anneal.pt"
            if not pre_ck.exists():
                save_ckpt(pre_ck, step)
            train_loader.set_weights(anneal)
            log({"event": "anneal mix on"})

        k = pick_k(step)
        cur_lr = wsd_lr(step, a.lr, a.warmup, decay_start, steps, a.min_lr_frac)
        for group in opt.param_groups:
            group["lr"] = cur_lr

        tot_loss = 0.0
        for i in range(accum):
            stream = pick_microstep_stream(
                a.seed,
                step,
                i,
                vfeed is not None,
                a.vision_frac,
                sft_feed is not None,
                a.sft_replay_frac,
            )
            if stream == "vision":
                batch = vfeed.next()
            elif stream == "sft":
                batch = sft_feed.next()
            else:
                batch = train_loader.next()
            loss = forward_loss(batch, k)
            (loss / accum).backward()
            tot_loss += loss.item() / accum

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok0 += a.batch * a.seq

        if step % a.log_every == 0:
            dt = time.time() - t0
            log(
                {
                    "loss": round(tot_loss, 4),
                    "k": k,
                    "lr": round(wsd_lr(step, a.lr, a.warmup, decay_start, steps, a.min_lr_frac), 7),
                    "gnorm": round(grad_norm, 3),
                    "tok_s": int(tok0 / max(dt, 1e-6)),
                    "loop_norms": [round(float(x), 2) for x in model.loop_norms],
                }
            )
            t0 = time.time()
            tok0 = 0

        now = time.time()
        hit_wall_ckpt = a.ckpt_mins > 0 and (now - last_ckpt_t) >= (a.ckpt_mins * 60.0)
        if step % a.ckpt_every == 0 or hit_wall_ckpt or step == steps or (a.max_steps and step == a.max_steps) or stop_requested["flag"]:
            save_ckpt(ckpt_path, step)
            last_ckpt_t = now
        if step in milestone_steps:
            m_name = milestone_steps[step]
            m_path = out / "milestones" / m_name
            m_path.parent.mkdir(parents=True, exist_ok=True)
            save_ckpt(m_path, step, remote_rel=f"milestones/{m_name}")
        if step % a.eval_every == 0 or step == steps:
            log({"eval": evaluate()})
        if bench_tok is not None and (step % a.bench_every == 0 or step == steps):
            run_bench()

    if stop_requested["flag"]:
        log({"event": "preempted_clean_exit", "step": step})
    else:
        log({"event": "done" if step >= steps else "stopped", "step": step})
    if uploader is not None:
        if log_path.exists():
            uploader.enqueue(log_path, "log.jsonl", copy_snapshot=True)
        uploader.flush(timeout=180.0)
    if stop_requested["flag"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
