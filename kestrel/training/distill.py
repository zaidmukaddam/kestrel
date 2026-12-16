"""Live logit KL + CE distillation trainer for Kestrel Loop-Upcycling.

Distills a frozen HuggingFace CausalLM teacher (e.g. `HuggingFaceTB/SmolLM2-1.7B`, exact same
49,152 tokenizer) into a loop-upcycled `KestrelLM` student (`184.8M` unique LM params,
`4 + 6x4 + 4 = 32` effective layers) using memory-efficient chunked exact full-vocab Forward-KL:

    L = (1 - alpha) * CE(z_S, y) + alpha * T^2 * KL(softmax(z_T / T) || softmax(z_S / T))

Neither student nor teacher ever materializes full `(B*T, vocab)` float32 logits — both return
hidden states and compute exact full-vocab KL + CE inside checkpointed `chunk`-token slices.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kestrel.eval.benchmarks import MC_TASKS, bench, load_bench
from kestrel.model.checkpoint import load_checkpoint, strip_orig_mod
from kestrel.model.lm import KestrelLM
from kestrel.training.common import parameter_groups, wsd_lr


class ShardStream:
    """Fast memory-mapped uint16 token shard sampler across weighted domain directories."""

    def __init__(self, root: str | Path, weights: dict[str, float], split: str = "train", seed: int = 0) -> None:
        self.root = Path(root)
        self.rng = np.random.default_rng(seed)
        self.sources: list[str] = []
        self.probs: list[float] = []
        self.arrays: dict[str, list[np.memmap]] = {}

        for name, w in weights.items():
            if w <= 0:
                continue
            sdir = self.root / name
            files = sorted(sdir.glob("*.bin"))
            if not files:
                continue
            arrs = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
            # Reserve last 1% of last shard (min 200K tokens) for validation
            trimmed: list[np.memmap] = []
            for idx, a in enumerate(arrs):
                if idx == len(arrs) - 1:
                    val_n = min(max(200_000, len(a) // 100), len(a) // 5)
                    trimmed.append(a[-val_n:] if split == "val" else a[:-val_n])
                elif split == "train":
                    trimmed.append(a)
            trimmed = [a for a in trimmed if len(a) > 8192]
            if not trimmed:
                continue
            self.sources.append(name)
            self.probs.append(float(w))
            self.arrays[name] = trimmed

        assert self.sources, f"No valid token shards found under {self.root} for weights={weights}"
        total = sum(self.probs)
        self.probs = [p / total for p in self.probs]

    def sample_batch(self, batch_size: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        chosen = self.rng.choice(len(self.sources), size=batch_size, p=self.probs)
        for i, s_idx in enumerate(chosen):
            arrs = self.arrays[self.sources[int(s_idx)]]
            arr = arrs[int(self.rng.integers(0, len(arrs)))]
            pos = int(self.rng.integers(0, len(arr) - seq_len - 1))
            chunk = arr[pos : pos + seq_len + 1].astype(np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


def student_hidden(model: KestrelLM, idx: torch.Tensor, k: int) -> torch.Tensor:
    """Run KestrelLM forward up to `final_norm` (before LM head projection)."""
    x = model._run(model.prelude, model.embed_inputs(idx, None), 0, None, None)
    if model.c.inject != "residual":
        x = model.prelude_norm(x)
    s, _ = model._loop(x, k, pos0=0, caches=None, masks=None)
    return model.final_norm(model._run(model.coda, s, 0, None, None))


def chunked_kl_ce_loss_backward(
    h_s: torch.Tensor,
    h_t: torch.Tensor,
    targets: torch.Tensor,
    student_head: nn.Linear,
    teacher_head: nn.Linear,
    *,
    alpha: float = 0.7,
    temp: float = 1.5,
    chunk: int = 4096,
    scale: float = 1.0,
) -> tuple[float, float, float]:
    """Single-pass streaming chunked KL + CE backward (zero recomputation of 49K-vocab softmax/teacher head).

    Accumulates exact gradients into `student_head.weight` and `h_s` (calling `h_s.backward(grad_hs)` once),
    giving ~2x faster logit+KL backward than activation checkpointing with tiny peak VRAM.
    """
    hs_det = h_s.detach().flatten(0, 1)
    ht_flat = h_t.detach().flatten(0, 1)
    t_flat = targets.flatten()
    n_valid = float((t_flat != -1).sum().clamp(min=1).item())
    inv_t = 1.0 / temp
    t2 = temp * temp

    grad_hs = torch.empty_like(hs_det)
    tot_sum = 0.0
    ce_sum = 0.0
    kl_sum = 0.0

    for i in range(0, len(t_flat), chunk):
        hs_c = hs_det[i : i + chunk].requires_grad_(True)
        ht_c = ht_flat[i : i + chunk]
        tt_c = t_flat[i : i + chunk]
        with torch.no_grad():
            zt = teacher_head(ht_c).float()
            log_pt = F.log_softmax(zt * inv_t, dim=-1)
            pt = log_pt.exp()
        zs = student_head(hs_c).float()
        ce = F.cross_entropy(zs, tt_c, ignore_index=-1, reduction="sum")
        log_ps = F.log_softmax(zs * inv_t, dim=-1)
        valid = (tt_c != -1).float()
        kl = ((pt * (log_pt - log_ps)).sum(dim=-1) * valid).sum()
        tot = (1.0 - alpha) * ce + alpha * t2 * kl
        ((tot / n_valid) * scale).backward()
        grad_hs[i : i + chunk] = hs_c.grad
        tot_sum += float(tot.item())
        ce_sum += float(ce.item())
        kl_sum += float(kl.item())

    h_s.backward(grad_hs.view_as(h_s))
    return tot_sum / n_valid, ce_sum / n_valid, kl_sum / n_valid


def chunked_kl_ce_loss(
    h_s: torch.Tensor,
    h_t: torch.Tensor,
    targets: torch.Tensor,
    student_head: nn.Linear,
    teacher_head: nn.Linear,
    *,
    alpha: float = 0.7,
    temp: float = 1.5,
    chunk: int = 2048,
) -> tuple[torch.Tensor, float, float]:
    """Memory-efficient exact full-vocab Forward-KL + CE loss across checkpointed token slices."""
    hs_flat = h_s.flatten(0, 1)
    ht_flat = h_t.flatten(0, 1)
    t_flat = targets.flatten()
    n_valid = (t_flat != -1).sum().clamp(min=1)
    inv_t = 1.0 / temp
    t2 = temp * temp

    def _slice_loss(hs_c: torch.Tensor, ht_c: torch.Tensor, tt_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            zt = teacher_head(ht_c).float()
            log_pt = F.log_softmax(zt * inv_t, dim=-1)
            pt = log_pt.exp()
        zs = student_head(hs_c).float()
        ce = F.cross_entropy(zs, tt_c, ignore_index=-1, reduction="sum")
        log_ps = F.log_softmax(zs * inv_t, dim=-1)
        valid = (tt_c != -1).float()
        kl_tok = (pt * (log_pt - log_ps)).sum(dim=-1)
        kl = (kl_tok * valid).sum()
        tot = (1.0 - alpha) * ce + alpha * t2 * kl
        return tot, ce.detach(), kl.detach()

    tot_sum: torch.Tensor | None = None
    ce_sum = 0.0
    kl_sum = 0.0
    for i in range(0, len(t_flat), chunk):
        hs_c = hs_flat[i : i + chunk]
        ht_c = ht_flat[i : i + chunk]
        tt_c = t_flat[i : i + chunk]
        if torch.is_grad_enabled():
            tot_c, ce_c, kl_c = torch.utils.checkpoint.checkpoint(
                _slice_loss, hs_c, ht_c, tt_c, use_reentrant=False
            )
        else:
            tot_c, ce_c, kl_c = _slice_loss(hs_c, ht_c, tt_c)
        tot_sum = tot_c if tot_sum is None else (tot_sum + tot_c)
        ce_sum += float(ce_c.item())
        kl_sum += float(kl_c.item())

    denom = float(n_valid.item())
    assert tot_sum is not None
    return tot_sum / n_valid, ce_sum / denom, kl_sum / denom


@torch.no_grad()
def evaluate_val(
    student: KestrelLM,
    teacher: Any,
    val_stream: ShardStream,
    *,
    k: int,
    seq_len: int,
    micro: int,
    batches: int,
    alpha: float,
    temp: float,
    device: str,
) -> dict[str, float]:
    student.eval()
    ce_acc = 0.0
    kl_acc = 0.0
    for _ in range(batches):
        x, y = val_stream.sample_batch(micro, seq_len)
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", torch.bfloat16, enabled=device.startswith("cuda")):
            h_s = student_hidden(student, x, k)
            h_t = teacher.model(input_ids=x, use_cache=False).last_hidden_state
            _, ce_v, kl_v = chunked_kl_ce_loss(
                h_s, h_t, y, student.head, teacher.lm_head, alpha=alpha, temp=temp
            )
        ce_acc += ce_v
        kl_acc += kl_v
    student.train()
    return {"val_ce": round(ce_acc / batches, 4), "val_kl": round(kl_acc / batches, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Live KL + CE Distillation for Kestrel Loop-Upcycle")
    ap.add_argument("--init-ckpt", required=True, help="Upcycled Kestrel checkpoint (or resumed ckpt.pt)")
    ap.add_argument("--teacher", default="HuggingFaceTB/SmolLM2-1.7B")
    ap.add_argument("--tokens", required=True, help="Directory of domain/*.bin uint16 token shards")
    ap.add_argument("--mix", required=True, help="JSON file mapping domain -> weight")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=128, help="Global sequences per optimizer step")
    ap.add_argument("--micro", type=int, default=8, help="Micro-batch sequences")
    ap.add_argument("--total-tokens", type=float, default=2.0e9)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--decay", type=float, default=0.20)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.7, help="KL weight (1-alpha goes to hard CE)")
    ap.add_argument("--temp", type=float, default=1.5)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--act-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true", help="Compile teacher & student hidden path with torch.compile")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--bench-every", type=int, default=1000)
    ap.add_argument("--bench-dir", default="")
    ap.add_argument("--bench-n", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--hf-repo", default="", help="Optional HF repo for periodic checkpoint backup")
    ap.add_argument("--hf-prefix", default="looped-slm/kestrel-185m-upcycle/phase1_distill")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    ckpt_path = out_dir / "ckpt.pt"

    weights = json.loads(Path(args.mix).read_text())
    train_stream = ShardStream(args.tokens, weights, split="train", seed=args.seed)
    val_stream = ShardStream(args.tokens, weights, split="val", seed=args.seed + 999)

    resume_src = ckpt_path if ckpt_path.exists() else Path(args.init_ckpt)
    print(f"[distill] loading student from {resume_src}...", flush=True)
    student = load_checkpoint(resume_src, device=device)
    student.c.max_seq = max(student.c.max_seq, args.seq)
    student.act_ckpt = args.act_ckpt
    student.train()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[distill] loading frozen teacher {args.teacher} (BF16)...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    hf_tok = AutoTokenizer.from_pretrained(args.teacher)

    teacher_backbone = teacher.model
    student_hidden_fn = student_hidden
    if args.compile and device == "cuda":
        print("[distill] compiling frozen teacher.model + student transformer blocks...", flush=True)
        teacher_backbone = torch.compile(teacher.model, dynamic=False)
        for blk in (student.prelude, student.recur, student.coda):
            for bi in range(len(blk)):
                blk[bi] = torch.compile(blk[bi], dynamic=False)

    # Save tokenizer.json for downstream Kestrel evals & CLI
    tok_json = out_dir / "tokenizer.json"
    if not tok_json.exists():
        hf_tok.save_pretrained(str(out_dir / "_tok_tmp"))
        (out_dir / "_tok_tmp" / "tokenizer.json").rename(tok_json)
        import shutil
        shutil.rmtree(out_dir / "_tok_tmp", ignore_errors=True)

    opt = torch.optim.AdamW(parameter_groups(student, args.wd), lr=args.lr, betas=(0.9, 0.95), fused=(device == "cuda"))

    start_step = 0
    if ckpt_path.exists():
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "opt" in raw:
            opt.load_state_dict(raw["opt"])
        start_step = int(raw.get("step", 0))
        print(f"[distill] resumed optimizer state at step {start_step}", flush=True)

    tokens_per_step = args.batch * args.seq
    total_steps = max(1, int(args.total_tokens // tokens_per_step))
    decay_start = int(total_steps * (1.0 - args.decay))
    accum = max(1, args.batch // args.micro)
    assert args.batch % args.micro == 0, f"batch {args.batch} must be divisible by micro {args.micro}"

    bench_items = load_bench(args.bench_dir, tasks=MC_TASKS, n=args.bench_n) if args.bench_dir and Path(args.bench_dir).exists() else None
    from tokenizers import Tokenizer
    fast_tok = Tokenizer.from_file(str(tok_json))

    def _save(step: int, upload: bool = False) -> None:
        torch.save(
            {
                "model": {k_: v_.detach().cpu() for k_, v_ in strip_orig_mod(student.state_dict()).items()},
                "opt": opt.state_dict(),
                "config": asdict(student.c),
                "step": step,
                "distill": {"teacher": args.teacher, "alpha": args.alpha, "temp": args.temp},
            },
            ckpt_path,
        )
        if upload and args.hf_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"].strip())
            api.upload_folder(
                folder_path=str(out_dir),
                path_in_repo=args.hf_prefix,
                repo_id=args.hf_repo,
                repo_type="model",
                commit_message=f"Kestrel-185M Loop-Upcycle Distill step {step}/{total_steps}",
            )
            print(f"[distill] uploaded step {step} -> {args.hf_repo}/{args.hf_prefix}", flush=True)

    print(
        f"[distill] student={student.num_params()/1e6:.2f}M ({student.c.effective_layers} eff L) | "
        f"teacher={args.teacher} | steps={start_step}..{total_steps} ({tokens_per_step:,} tok/step, accum={accum})",
        flush=True,
    )

    if start_step == 0:
        ev0 = evaluate_val(
            student, teacher, val_stream, k=args.k, seq_len=args.seq, micro=args.micro,
            batches=8, alpha=args.alpha, temp=args.temp, device=device,
        )
        print(f"[distill] step 0 baseline: {ev0}", flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps({"step": 0, "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), **ev0}) + "\n")

    t_last = time.time()
    toks_since = 0
    for step in range(start_step + 1, total_steps + 1):
        lr = wsd_lr(step, args.lr, args.warmup, decay_start, total_steps, args.min_lr_frac)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        ce_acc = 0.0
        kl_acc = 0.0

        for _ in range(accum):
            x, y = train_stream.sample_batch(args.micro, args.seq)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=device.startswith("cuda")):
                with torch.no_grad():
                    h_t = teacher_backbone(input_ids=x, use_cache=False).last_hidden_state
                h_s = student_hidden_fn(student, x, args.k)
                loss_v, ce_v, kl_v = chunked_kl_ce_loss_backward(
                    h_s, h_t, y, student.head, teacher.lm_head,
                    alpha=args.alpha, temp=args.temp, chunk=args.chunk, scale=1.0 / accum,
                )
            loss_acc += loss_v / accum
            ce_acc += ce_v / accum
            kl_acc += kl_v / accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip).item())
        opt.step()
        toks_since += tokens_per_step

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            dt = max(1e-3, time.time() - t_last)
            tok_s = toks_since / dt
            t_last = time.time()
            toks_since = 0
            lnorms = [round(float(v.item()), 2) for v in student.loop_norms]
            lgates = [round(float(v.item()), 3) for v in getattr(student, "loop_gate", [])]
            rec = {
                "step": step,
                "tokens_b": round((step * tokens_per_step) / 1e9, 4),
                "loss": round(loss_acc, 4),
                "ce": round(ce_acc, 4),
                "kl": round(kl_acc, 4),
                "lr": round(lr, 7),
                "gnorm": round(gnorm, 3),
                "tok_s": round(tok_s, 0),
                "loop_norms": lnorms,
                "loop_gates": lgates,
                "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[distill] step {step}/{total_steps} ({rec['tokens_b']:.3f}B) | "
                f"loss={rec['loss']:.4f} ce={rec['ce']:.4f} kl={rec['kl']:.4f} "
                f"lr={lr:.2e} gnorm={gnorm:.2f} tok/s={tok_s:,.0f} gates={lgates}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
            ev = evaluate_val(
                student, teacher, val_stream, k=args.k, seq_len=args.seq, micro=args.micro,
                batches=8, alpha=args.alpha, temp=args.temp, device=device,
            )
            rec_ev: dict[str, Any] = {"step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), **ev}
            if bench_items is not None and (step % args.bench_every == 0 or step == total_steps):
                student.eval()
                b = bench(student, fast_tok, bench_items, ks=[args.k], dev=device, max_len=1024, batch=64)
                per_t = {t: round(b[f"{t}@k{args.k}"] * 100.0, 2) for t in MC_TASKS}
                rec_ev["bench_avg"] = round(sum(per_t.values()) / len(per_t), 2)
                rec_ev["bench_tasks"] = per_t
                student.train()
            with log_path.open("a") as f:
                f.write(json.dumps(rec_ev) + "\n")
            print(f"[distill] EVAL step {step}: {rec_ev}", flush=True)

        if step % args.ckpt_every == 0 or step == total_steps:
            _save(step, upload=True)

    with log_path.open("a") as f:
        f.write(json.dumps({"step": total_steps, "event": "done", "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}) + "\n")
    (out_dir / ".distill_done").write_text("done\n")
    print(f"[distill] DONE -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
