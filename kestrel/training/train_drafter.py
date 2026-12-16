"""Self-distill Kestrel's ~2.9M-param `k=1` LoRA drafter from frozen `k=4` teacher logits
and benchmark exact lossless self-speculative decoding (`k=1` LoRA + free n-gram lookup).

Usage:
    python3 -m kestrel.training.train_drafter \
        --ckpt /workspace/runs/M4_108M_stage4_sft/ckpt.pt \
        --tokenizer /workspace/data/tokenizer.json \
        --sft-data /workspace/data/clean \
        --tokens /workspace/data/tokens \
        --mix /workspace/kestrel_repo/configs/mix.json \
        --out-dir /workspace/runs/M4_108M_stage4_sft \
        --steps 400 --rank 16
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kestrel.data.loader import ChatMix, Mix
from kestrel.data.prep import SFT
from kestrel.model.checkpoint import load_checkpoint
from kestrel.model.drafter import (
    StaticSpeculativeRunner,
    attach_k1_drafter,
    draft_mode,
    save_drafter,
    speculative_generate,
)

BENCH_PROMPTS = [
    # Structured math reasoning (tests both LoRA drafting and repeated reasoning syntax)
    "<|im_start|>system\nReasoning: medium<|im_end|>\n<|im_start|>user\nA store sells notebooks for $4 each and pens for $2 each. Maya buys 7 notebooks and 9 pens. She pays with a $50 bill. How much change does she receive?<|im_end|>\n<|im_start|>assistant\n",
    # Code generation & refactoring (tests n-gram lookup + LoRA drafting)
    "<|im_start|>system\nReasoning: none<|im_end|>\n<|im_start|>user\nWrite a Python function `merge_intervals(intervals)` that merges overlapping intervals and includes a short docstring and example.<|im_end|>\n<|im_start|>assistant\n",
    # Tool calling JSON schema (tests structured JSON keys + n-gram copy from schema)
    '<|im_start|>system\nReasoning: none\n<tools>\n{"name": "get_weather", "parameters": {"city": "string", "unit": "celsius | fahrenheit"}}\n</tools><|im_end|>\n<|im_start|>user\nWhat is the weather in Tokyo in celsius right now?<|im_end|>\n<|im_start|>assistant\n',
    # Summarization / copying from context (high n-gram reuse)
    "<|im_start|>system\nReasoning: none<|im_end|>\n<|im_start|>user\nExtract the key specs as bullet points: Kestrel has 203.6M total parameters (107.8M looped LM core with 3 prelude, 6 recurrent, and 3 coda layers executed at fixed k=4 for 30 effective layers, plus 86.0M SigLIP 2 NaFlex and 9.8M pixel-shuffle projector) with 256K native context in 2.58 GiB BF16 KV cache.<|im_end|>\n<|im_start|>assistant\n",
]


@torch.no_grad()
def eval_k1_vs_k4(
    model: Any,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: str,
    use_draft_lora: bool,
) -> dict[str, float]:
    model.eval()
    ce_k1, ce_k4, kl_sum, top1_agree = 0.0, 0.0, 0.0, 0.0
    n_tok = 0
    amp = torch.autocast("cuda", torch.bfloat16) if device.startswith("cuda") else torch.autocast("cpu", enabled=False)

    for x, y in batches:
        x, y = x.to(device), y.to(device)
        valid = y != -1
        cnt = int(valid.sum().item())
        if cnt == 0:
            continue
        with amp:
            logits4, _, _ = model(x, k=4)
            if use_draft_lora:
                with draft_mode(model):
                    logits1, _, _ = model(x, k=1)
            else:
                logits1, _, _ = model(x, k=1)

        l4 = logits4.float()[valid]
        l1 = logits1.float()[valid]
        yv = y[valid]

        ce_k4 += float(F.cross_entropy(l4, yv, reduction="sum").item())
        ce_k1 += float(F.cross_entropy(l1, yv, reduction="sum").item())
        p4 = F.softmax(l4, dim=-1)
        log_p1 = F.log_softmax(l1, dim=-1)
        log_p4 = F.log_softmax(l4, dim=-1)
        kl_sum += float((p4 * (log_p4 - log_p1)).sum().item())
        top1_agree += float((l1.argmax(dim=-1) == l4.argmax(dim=-1)).sum().item())
        n_tok += cnt

    n_tok = max(n_tok, 1)
    return {
        "k4_ce": round(ce_k4 / n_tok, 4),
        "k1_ce": round(ce_k1 / n_tok, 4),
        "kl_k4_k1": round(kl_sum / n_tok, 4),
        "top1_agree_pct": round(100.0 * top1_agree / n_tok, 2),
    }


@torch.no_grad()
def benchmark_speculative(
    model: Any,
    tokenizer: Any,
    device: str,
    *,
    max_new: int = 96,
    gamma: int = 2,
    gamma_low: int = 1,
    ngram_gamma: int = 5,
    use_static_kv: bool = False,
    compile_graphs: bool = False,
    use_autocast: bool | None = None,
) -> dict[str, Any]:
    """Compare sequential `k=4` cached decoding vs `k=1` LoRA + n-gram self-speculative decoding."""
    model.eval()
    im_end = tokenizer.token_to_id("<|im_end|>")
    eos = tokenizer.token_to_id("<|endoftext|>")
    stop_ids = {i for i in (im_end, eos) if i is not None}
    use_amp = device.startswith("cuda") if use_autocast is None else bool(use_autocast and device.startswith("cuda"))

    runner: StaticSpeculativeRunner | None = None
    if use_static_kv or compile_graphs:
        max_prompt = max(len(tokenizer.encode(p, add_special_tokens=False).ids) for p in BENCH_PROMPTS)
        runner = StaticSpeculativeRunner(
            model,
            max_cache=max(512, max_prompt + max_new + 16),
            k_target=4,
            compile_graphs=compile_graphs,
            use_autocast=use_amp,
            device=device,
        )
        if compile_graphs:
            runner.warmup()

    def _baseline_k4(prompt_ids: list[int]) -> tuple[list[int], float]:
        if runner is not None:
            out, st = runner.baseline_generate(prompt_ids, max_new_tokens=max_new, stop_ids=stop_ids)
            return out, float(st["secs"])
        caches = model.new_caches()
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_amp:
            with torch.autocast("cuda", torch.bfloat16):
                logits, _, _ = model(idx, k=4, pos0=0, caches=caches)
        else:
            logits, _, _ = model(idx, k=4, pos0=0, caches=caches)
        pos = len(prompt_ids)
        out: list[int] = []
        for _ in range(max_new):
            nxt = int(logits[:, -1].argmax(dim=-1).item())
            if nxt in stop_ids:
                break
            out.append(nxt)
            t_in = torch.tensor([[nxt]], dtype=torch.long, device=device)
            if use_amp:
                with torch.autocast("cuda", torch.bfloat16):
                    logits, _, _ = model(t_in, k=4, pos0=pos, caches=caches)
            else:
                logits, _, _ = model(t_in, k=4, pos0=pos, caches=caches)
            pos += 1
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return out, max(time.perf_counter() - t0, 1e-6)

    # Warmup kernels / CUDA graphs before timing
    warm_ids = tokenizer.encode(BENCH_PROMPTS[0], add_special_tokens=False).ids
    _baseline_k4(warm_ids)
    if runner is not None:
        runner.speculative_generate(
            warm_ids,
            max_new_tokens=16,
            lora_gamma_hi=gamma,
            lora_gamma_lo=gamma_low,
            ngram_gamma=ngram_gamma,
            stop_ids=stop_ids,
        )
    else:
        speculative_generate(
            model,
            warm_ids,
            max_new_tokens=16,
            k_target=4,
            gamma=gamma,
            gamma_low=gamma_low,
            ngram_gamma=ngram_gamma,
            temp=0.0,
            stop_ids=stop_ids,
            use_autocast=use_amp,
            device=device,
        )

    per_prompt: list[dict[str, Any]] = []
    tot_base_tok, tot_base_s = 0, 0.0
    tot_spec_tok, tot_spec_s = 0, 0.0
    tot_steps, tot_ng, tot_lora = 0, 0, 0
    exact_matches = 0

    for i, prompt in enumerate(BENCH_PROMPTS):
        pids = tokenizer.encode(prompt, add_special_tokens=False).ids
        base_out, base_s = _baseline_k4(pids)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if runner is not None:
            spec_out, st = runner.speculative_generate(
                pids,
                max_new_tokens=max_new,
                lora_gamma_hi=gamma,
                lora_gamma_lo=gamma_low,
                ngram_gamma=ngram_gamma,
                stop_ids=stop_ids,
            )
        else:
            spec_out, st = speculative_generate(
                model,
                pids,
                max_new_tokens=max_new,
                k_target=4,
                gamma=gamma,
                gamma_low=gamma_low,
                ngram_gamma=ngram_gamma,
                temp=0.0,
                stop_ids=stop_ids,
                use_autocast=use_amp,
                device=device,
            )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        spec_s = max(time.perf_counter() - t0, 1e-6)

        exact = base_out == spec_out
        if exact:
            exact_matches += 1
        tot_base_tok += len(base_out)
        tot_base_s += base_s
        tot_spec_tok += len(spec_out)
        tot_spec_s += spec_s
        tot_steps += st["verify_steps"]
        tot_ng += st["ngram_accepted"]
        tot_lora += st["lora_accepted"]

        base_tps = len(base_out) / base_s
        spec_tps = len(spec_out) / spec_s
        per_prompt.append(
            {
                "prompt_idx": i,
                "tokens": len(base_out),
                "exact_match": exact,
                "baseline_tok_s": round(base_tps, 2),
                "spec_tok_s": round(spec_tps, 2),
                "speedup": round(spec_tps / max(base_tps, 1e-6), 3),
                "accepted_per_step": st["accepted_per_step"],
                "ngram_accepted": st["ngram_accepted"],
                "lora_accepted": st["lora_accepted"],
            }
        )

    base_avg_tps = tot_base_tok / max(tot_base_s, 1e-6)
    spec_avg_tps = tot_spec_tok / max(tot_spec_s, 1e-6)
    return {
        "gamma": gamma,
        "gamma_low": gamma_low,
        "ngram_gamma": ngram_gamma,
        "static_kv": bool(runner is not None),
        "compiled_cuda_graphs": bool(compile_graphs and device.startswith("cuda")),
        "autocast_bf16": use_amp,
        "max_new": max_new,
        "exact_match_prompts": f"{exact_matches}/{len(BENCH_PROMPTS)}",
        "all_exact_match": exact_matches == len(BENCH_PROMPTS),
        "baseline_k4_tok_s": round(base_avg_tps, 2),
        "speculative_tok_s": round(spec_avg_tps, 2),
        "speedup_x": round(spec_avg_tps / max(base_avg_tps, 1e-6), 3),
        "mean_tokens_per_verify": round((tot_spec_tok - len(BENCH_PROMPTS)) / max(tot_steps, 1), 3),
        "total_ngram_accepted": tot_ng,
        "total_lora_accepted": tot_lora,
        "per_prompt": per_prompt,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Distill Kestrel k=1 self-speculative LoRA drafter from frozen k=4")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sft-data", default="", help="Optional SFT clean dir for ChatMix batches")
    ap.add_argument("--tokens", required=True, help="Pretrain tokens dir for Mix batches")
    ap.add_argument("--mix", required=True, help="configs/mix.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32, help="Global sequences per step")
    ap.add_argument("--micro", type=int, default=4, help="Sequences per micro-step")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=2.0, help="Distillation softmax temperature")
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    from tokenizers import Tokenizer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[drafter] loading base checkpoint {args.ckpt} on {device}...", flush=True)
    model = load_checkpoint(args.ckpt, device=device)
    for p in model.parameters():
        p.requires_grad = False

    lora_params = attach_k1_drafter(model, rank=args.rank, alpha=args.alpha)
    n_lora = sum(p.numel() for p in lora_params)
    print(f"[drafter] attached k=1 LoRA drafter: {n_lora:,} trainable params ({n_lora / 1e6:.2f}M, rank={args.rank})", flush=True)

    # Data loaders: 70% ChatMix SFT (if provided) + 30% base text Mix
    mix_cfg = json.loads(Path(args.mix).read_text())
    text_train = Mix(args.tokens, mix_cfg.get("anneal", mix_cfg["pretrain"]), args.seq, args.micro, seed=args.seed)
    text_val = Mix(args.tokens, mix_cfg.get("anneal", mix_cfg["pretrain"]), args.seq, args.micro, seed=999, split="val")

    sft_train: ChatMix | None = None
    sft_val: ChatMix | None = None
    if args.sft_data and Path(args.sft_data).exists():
        sdir = Path(args.sft_data)
        sw = {p.name: 1.0 for p in sorted(sdir.iterdir()) if p.is_dir() and (p / "files.json").exists()}
        if sw:
            sft_train = ChatMix(sdir, sw, args.tokenizer, args.seq, args.micro, seed=args.seed, assistant_only=True)
            sft_val = ChatMix(sdir, sw, args.tokenizer, args.seq, args.micro, seed=999, split="val", assistant_only=True)
            print(f"[drafter] using {len(sw)} ChatMix SFT sources + base text replay", flush=True)

    # Fixed validation batches for apples-to-apples before vs after comparison
    val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(6):
        if sft_val is not None and i < 4:
            x, y, _ = sft_val.next()
        else:
            x, y = text_val.next()
        val_batches.append((x, y))

    before = eval_k1_vs_k4(model, val_batches, device, use_draft_lora=False)
    print(f"[drafter] BEFORE distillation: {before}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    accum = max(1, args.batch // args.micro)
    T = args.temp
    t_start = time.time()

    for step in range(args.steps):
        # 20-step warmup + cosine decay to 5% lr
        if step < 20:
            lr_now = args.lr * (step + 1) / 20.0
        else:
            prog = (step - 20) / max(1, args.steps - 20)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        model.train()
        step_loss = 0.0
        step_kl = 0.0

        for m in range(accum):
            if sft_train is not None and (m % 10) < 7:
                x, y, seg = sft_train.next()
                seg = seg.to(device)
            else:
                x, y = text_train.next()
                seg = None
            x, y = x.to(device), y.to(device)
            valid = y != -1
            if not valid.any():
                continue

            # Frozen k=4 teacher logits (draft_mode OFF — base weights only)
            with torch.no_grad():
                if device.startswith("cuda"):
                    with torch.autocast("cuda", torch.bfloat16):
                        logits4, _, _ = model(x, k=4, seg=seg)
                else:
                    logits4, _, _ = model(x, k=4, seg=seg)

            # Trainable k=1 LoRA student logits
            with draft_mode(model):
                if device.startswith("cuda"):
                    with torch.autocast("cuda", torch.bfloat16):
                        logits1, _, _ = model(x, k=1, seg=seg)
                else:
                    logits1, _, _ = model(x, k=1, seg=seg)

            l4 = logits4.float()[valid]
            l1 = logits1.float()[valid]
            yv = y[valid]

            log_p1_T = F.log_softmax(l1 / T, dim=-1)
            p4_T = F.softmax(l4 / T, dim=-1)
            kl = F.kl_div(log_p1_T, p4_T, reduction="batchmean") * (T * T)
            ce = F.cross_entropy(l1, yv)
            loss = (kl + args.ce_weight * ce) / accum
            loss.backward()
            step_loss += float(loss.item())
            step_kl += float(kl.item()) / accum

        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()

        if (step + 1) % 50 == 0 or step == 0 or (step + 1) == args.steps:
            elapsed = time.time() - t_start
            print(
                f"[drafter] step {step + 1}/{args.steps} | loss={step_loss:.4f} kl={step_kl:.4f} "
                f"lr={lr_now:.2e} ({elapsed:.0f}s)",
                flush=True,
            )

    after = eval_k1_vs_k4(model, val_batches, device, use_draft_lora=True)
    print(f"[drafter] AFTER distillation: {after}", flush=True)

    drafter_path = save_drafter(model, out_dir / "drafter_k1_lora.pt")
    print(f"[drafter] saved {drafter_path} ({drafter_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    bench = benchmark_speculative(model, tokenizer, device, max_new=96, gamma=4)
    print(f"[drafter] SPECULATIVE BENCHMARK: {json.dumps(bench, indent=2)}", flush=True)

    report = {
        "ckpt": args.ckpt,
        "drafter_path": str(drafter_path),
        "rank": args.rank,
        "alpha": args.alpha,
        "lora_params": n_lora,
        "drafter_mb": round(drafter_path.stat().st_size / 1e6, 2),
        "steps": args.steps,
        "train_secs": round(time.time() - t_start, 1),
        "before": before,
        "after": after,
        "speculative_bench": bench,
    }
    bench_out = out_dir / "drafter_bench.json"
    bench_out.write_text(json.dumps(report, indent=2))
    print(f"[drafter] wrote {bench_out}", flush=True)


if __name__ == "__main__":
    main()
