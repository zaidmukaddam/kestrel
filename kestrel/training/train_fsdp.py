"""Multi-GPU FSDP2 pretraining and mid-training for Kestrel (torchrun + root-level fully_shard).

Usage:
    torchrun --nproc-per-node 8 -m kestrel.training.train_fsdp --name kestrel --tokens D/tokens --out runs/kestrel
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from kestrel.data.loader import DocMix, Mix, Prefetch, VisionMix
from kestrel.data.prep import LONG, NOT_PRETRAIN
from kestrel.model.lm import KestrelLM
from kestrel.training.common import (
    add_common_args,
    append_jsonl,
    build_model_config,
    compile_layers,
    eval_k_schedule,
    is_vision_microstep,
    move_batch_to_device,
    parameter_groups,
    parse_k_weights,
    wsd_lr,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Kestrel multi-GPU FSDP2 trainer")
    add_common_args(
        ap,
        default_d_model=1024,
        default_heads=16,
        default_kv=4,
        default_prelude=4,
        default_recur=8,
        default_coda=4,
        default_bptt=0,
        default_k_weights="1,1,0,8",
        default_seq=8192,
        default_batch=128,
        default_micro=4,
        default_total_tokens=60e9,
        default_yarn_orig=8192,
        default_vision_frac=0.5,
        default_lr=1e-3,
        default_warmup=2000,
        default_log_every=10,
        default_eval_every=1000,
        default_ckpt_every=1000,
    )
    ap.add_argument("--vision-weights", default="", help="JSON {source: weight} for vision sources")
    ap.add_argument("--keep-ckpts", type=int, default=2)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out = Path(a.out)
    log_path = out / "log.jsonl"
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    # ---- Data ----
    with open(Path(a.tokens) / "index.json") as f:
        index = json.load(f)
    if a.mix:
        with open(a.mix) as f:
            mix = json.load(f)
    else:
        mix = {"pretrain": {n: sum(v.values()) for n, v in index.items() if n.removesuffix("-hq") not in NOT_PRETRAIN}}

    anneal = mix.get("anneal") or {}
    later = [n for n in anneal if mix["pretrain"].get(n, 0) <= 0]
    assert a.batch % (a.micro * world) == 0, "--batch must be a multiple of micro * world"
    accum = a.batch // (a.micro * world)

    if a.docs:
        longs = [n for n in (a.long_sources.split(",") if a.long_sources else sorted(LONG)) if n in index]
        lw = {n: sum(index[n].values()) for n in longs}
        sw = {n: w for n, w in (anneal or mix["pretrain"]).items() if n not in lw and n in index}
        weights = {
            **{n: a.long_frac * w / sum(lw.values()) for n, w in lw.items()},
            **{n: (1.0 - a.long_frac) * w / sum(sw.values()) for n, w in sw.items()},
        }
        mix, anneal, later = {"pretrain": weights}, {}, []
        train_loader: Any = DocMix(a.tokens, weights, a.seq, a.micro, rank=rank, world=world, seed=a.seed)
        vals: dict[str, Any] = {
            n: DocMix(a.tokens, {n: 1}, a.seq, a.micro, rank=rank, world=world, seed=1234, split="val")
            for n in weights
        }
    else:
        train_loader = Mix(
            a.tokens, mix["pretrain"], a.seq, a.micro, rank=rank, world=world, seed=a.seed, later=later
        )
        val_names = sorted(set(mix["pretrain"]) | set(anneal))
        vals = {
            n: Mix(a.tokens, {n: 1}, a.seq, a.micro, rank=rank, world=world, seed=1234, split="val")
            for n in val_names
            if n in index
        }

    # ---- Model ----
    kw = parse_k_weights(a.k_weights)
    cfg = build_model_config(a)
    torch.manual_seed(a.seed)
    model = KestrelLM(cfg).to(dev)
    n_params = model.num_params()
    model.act_ckpt = a.act_ckpt
    if a.vision and a.freeze_vision:
        for param in model.vision.enc.parameters():
            param.requires_grad = False

    vtrain: VisionMix | None = None
    vvals: dict[str, VisionMix] = {}
    vfeed: Prefetch | None = None
    if a.vision:
        tok_path = a.tokenizer or str(Path(a.tokens).parent / "tokenizer.json")
        vdir = Path(a.vision_data)
        if a.vision_weights:
            with open(a.vision_weights) as f:
                vw = json.load(f)
        else:
            vw = {p.name: 1.0 for p in sorted(vdir.iterdir()) if (p / "files.json").exists()}
        tpi = model.vision.tokens_per_image
        vtrain = VisionMix(
            vdir, vw, tok_path, a.seq, a.micro,
            tokens_per_image=tpi, rank=rank, world=world, seed=a.seed,
            assistant_only=a.vision_assistant_only,
        )
        vvals = {
            f"img:{n}": VisionMix(
                vdir, {n: 1}, tok_path, a.seq, a.micro,
                tokens_per_image=tpi, rank=rank, world=world, seed=1234,
                split="val", assistant_only=a.vision_assistant_only,
            )
            for n in vw
        }

    if a.compile:
        compile_layers(model)

    fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    opt = torch.optim.AdamW(
        parameter_groups(model, a.wd),
        lr=a.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )
    steps = int(a.total_tokens // (a.batch * a.seq))

    # Materialize optimizer state for every trainable param before any checkpoint can be saved
    for group in opt.param_groups:
        group["lr"] = 0.0
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.zeros_like(param)
    opt.step()
    opt.zero_grad(set_to_none=True)

    decay_start = int(steps * (1.0 - a.decay))

    def k_at(s: int) -> int:
        if a.fixed_k:
            return a.fixed_k
        if a.staged and s < a.staged * steps:
            return 1
        rng = random.Random(a.seed * 1_000_003 + s)
        if kw:
            return rng.choices(range(1, len(kw) + 1), weights=kw)[0]
        return 1 if rng.random() < cfg.p_one_loop else rng.randint(1, cfg.k_max)

    # ---- Checkpoint ----
    def save(cur_step: int) -> None:
        ckpt_dir = out / "ckpt" / f"step_{cur_step:07d}"
        tmp = Path(f"{ckpt_dir}.tmp")
        if rank == 0:
            tmp.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        msd, osd = get_state_dict(model, opt)
        dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(tmp))
        torch.save(
            {
                "loader": train_loader.state_dict(),
                "vloader": vfeed.state_dict() if vfeed else None,
                "py": random.getstate(),
                "np": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(),
            },
            tmp / f"extra_rank{rank}.pt",
        )
        dist.barrier()
        if rank == 0:
            with open(tmp / "meta.json", "w") as f:
                json.dump({"step": cur_step, "world": world, "args": vars(a)}, f)
            os.replace(tmp, ckpt_dir)
            (out / "latest.tmp").write_text(ckpt_dir.name)
            os.replace(out / "latest.tmp", out / "latest")
            for old in sorted((out / "ckpt").glob("step_???????"))[: -a.keep_ckpts]:
                shutil.rmtree(old, ignore_errors=True)
        dist.barrier()

    def load() -> int:
        if not (out / "latest").exists():
            return 0
        ckpt_dir = out / "ckpt" / (out / "latest").read_text().strip()
        with open(ckpt_dir / "meta.json") as f:
            meta = json.load(f)
        assert meta["world"] == world, f"checkpoint was written by {meta['world']} ranks, this run has {world}"
        msd, osd = get_state_dict(model, opt)
        st = {"model": msd, "optim": osd}
        dcp.load(st, checkpoint_id=str(ckpt_dir))
        set_state_dict(model, opt, model_state_dict=st["model"], optim_state_dict=st["optim"])
        ex = torch.load(ckpt_dir / f"extra_rank{rank}.pt", weights_only=False)
        train_loader.load_state_dict(ex["loader"])
        random.setstate(ex["py"])
        np.random.set_state(ex["np"])
        if vtrain is not None and ex.get("vloader"):
            vtrain.load_state_dict(ex["vloader"])
        torch.set_rng_state(ex["torch"])
        torch.cuda.set_rng_state(ex["cuda"])
        return meta["step"]

    def init_from(path: str) -> str:
        d = Path(path)
        if (d / "latest").exists():
            d = d / "ckpt" / (d / "latest").read_text().strip()
        msd = get_model_state_dict(model)
        st = {"model": msd}
        dcp.load(st, checkpoint_id=str(d), planner=DefaultLoadPlanner(allow_partial_load=True))
        set_model_state_dict(model, st["model"])
        return str(d)

    def forward_loss(batch: tuple[Any, ...], k: int) -> torch.Tensor:
        moved = move_batch_to_device(batch, dev)
        x, y = moved[0], moved[1]
        seg = moved[2] if len(moved) > 2 else None
        images = moved[3] if len(moved) > 3 else None
        with torch.autocast("cuda", torch.bfloat16):
            _, loss, _ = model(x, y, k=k, seg=seg, images=images)
        return loss

    ks = eval_k_schedule(a.fixed_k, a.eval_k)
    fresh_val_state = {n: v.state_dict() for n, v in {**vals, **vvals}.items()}
    step = load()

    def log(record: dict[str, Any]) -> None:
        if rank != 0:
            return
        append_jsonl(
            log_path,
            {"name": a.name, "step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **record},
        )

    @torch.no_grad()
    def evaluate() -> dict[str, float]:
        model.eval()
        res: dict[str, float] = {}
        n_batches = 2
        for name, loader_obj in {**vals, **vvals}.items():
            loader_obj.load_state_dict(fresh_val_state[name])
            batches = [loader_obj.next() for _ in range(n_batches)]
            for k_val in ks:
                tot = torch.zeros((), device=dev)
                for b in batches:
                    tot += forward_loss(b, k_val).float()
                dist.all_reduce(tot)
                res[f"{name}@k{k_val}"] = round(tot.item() / (n_batches * world), 4)
        for k_val in ks:
            res[f"all@k{k_val}"] = round(float(np.mean([res[f"{n}@k{k_val}"] for n in vals])), 4)
            if vvals:
                res[f"img@k{k_val}"] = round(float(np.mean([res[f"{n}@k{k_val}"] for n in vvals])), 4)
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
        elif rank == 0:
            print(f"bench off: no items in {a.bench_dir} or no tokenizer at {tp}", flush=True)

    def run_bench() -> None:
        from kestrel.eval import benchmarks

        t_start = time.time()
        res = benchmarks.bench(
            model, bench_tok, bench_items, ks, dev, rank=rank, world=world, max_len=min(a.seq, 4096)
        )
        log({"bench": res, "bench_secs": round(time.time() - t_start)})

    if vtrain is not None:
        vfeed = Prefetch(vtrain)
    if anneal and step >= decay_start:
        train_loader.set_weights(anneal)

    if step == 0:
        src = init_from(a.init_from) if a.init_from else None
        log(
            {
                "event": "start",
                "params": n_params,
                "world": world,
                "steps": steps,
                "accum": accum,
                "tokens_per_step": a.batch * a.seq,
                "config": vars(a),
                "mix": mix,
                "init_from": src,
            }
        )
    else:
        log({"event": "resume", "from_step": step})

    model.train()
    t0 = time.time()
    tok = 0
    while step < steps and not (a.max_steps and step >= a.max_steps):
        if anneal and step == decay_start:
            train_loader.set_weights(anneal)
            log({"event": "anneal mix on"})

        k = k_at(step)
        cur_lr = wsd_lr(step, a.lr, a.warmup, decay_start, steps, a.min_lr_frac)
        for group in opt.param_groups:
            group["lr"] = cur_lr

        loss_sum = torch.zeros((), device=dev)
        for i in range(accum):
            model.set_requires_gradient_sync(i == accum - 1)
            use_vis = vfeed is not None and is_vision_microstep(a.seed, step, i, bool(a.vision), a.vision_frac)
            batch = vfeed.next() if use_vis else train_loader.next()
            loss = forward_loss(batch, k)
            (loss / accum).backward()
            loss_sum += loss.detach().float() / accum

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        gn = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok += a.batch * a.seq

        if step % a.log_every == 0:
            dist.all_reduce(loss_sum)
            dt = time.time() - t0
            log(
                {
                    "loss": round(loss_sum.item() / world, 4),
                    "k": k,
                    "lr": round(wsd_lr(step, a.lr, a.warmup, decay_start, steps, a.min_lr_frac), 7),
                    "gnorm": round(gn.item(), 3),
                    "tok_s": int(tok / max(dt, 1e-6)),
                    "loop_norms": [round(float(x), 2) for x in model.loop_norms],
                }
            )
            t0 = time.time()
            tok = 0

        if step % a.eval_every == 0 or step == steps:
            log({"eval": evaluate()})
        if bench_tok is not None and (step % a.bench_every == 0 or step == steps):
            run_bench()
        if step % a.ckpt_every == 0 or step == steps or (a.max_steps and step == a.max_steps):
            save(step)

    log({"event": "done" if step >= steps else "stopped", "step": step})
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
