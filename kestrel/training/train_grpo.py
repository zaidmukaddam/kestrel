"""From-scratch Group Relative Policy Optimization (GRPO / RLVR) trainer for Kestrel.

Zero external RL frameworks: pure PyTorch batched KV-cache rollouts with exact left-padding,
verifiable GSM8K numeric + format + anti-repetition rewards, group-relative advantages,
clipped surrogate objective, and Schulman k3 KL regularization against the frozen reference
policy.

Usage:
    python -m kestrel.training.train_grpo \
      --ckpt runs/soup/ckpt.pt \
      --tokenizer data/tokenizer.json \
      --out runs/stage5_grpo \
      --steps 150 --prompts-per-step 16 --group-size 8 --max-new 384 --lr 5e-6
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kestrel.cli.chat import format_chat_prompt, parse_response
from kestrel.eval.post_sft_eval import extract_last_number
from kestrel.model.checkpoint import load_checkpoint


def ngram_uniqueness(tokens: list[int], n: int = 4) -> float:
    """Fraction of unique n-grams in `tokens` (1.0 = no repetition, <0.6 = degeneration loop)."""
    if len(tokens) < n:
        return 1.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def compute_gsm8k_reward(
    raw_text: str,
    gen_ids: list[int],
    gold_num: str | None,
    stopped_eos: bool,
) -> tuple[float, dict[str, Any]]:
    """Verifiable reward for GSM8K math reasoning: correctness + clean termination + anti-loop."""
    parsed = parse_response(raw_text)
    pred = extract_last_number(parsed["answer"] or raw_text)
    correct = bool(gold_num is not None and pred == gold_num)

    uniq4 = ngram_uniqueness(gen_ids, n=4)
    has_think_pair = "<think>" in raw_text and "</think>" in raw_text
    has_answer = bool((parsed["answer"] or "").strip())

    reward = 0.0
    if correct:
        reward += 1.0
    if stopped_eos:
        reward += 0.15
    if has_think_pair and has_answer:
        reward += 0.10
    if len(gen_ids) >= 24 and uniq4 < 0.65:
        # Penalize repetitive token loops proportionally to loop severity
        reward -= 0.35 * (0.65 - uniq4) / 0.65
    if not stopped_eos and len(gen_ids) >= 64:
        reward -= 0.10

    return float(reward), {
        "correct": correct,
        "stopped_eos": stopped_eos,
        "has_think_pair": has_think_pair,
        "uniq4": round(uniq4, 3),
        "n_toks": len(gen_ids),
    }


def group_advantages(rewards: list[float], group_size: int) -> list[float]:
    """Compute per-group normalized advantages `(r - mean) / (std + 1e-4)`."""
    out: list[float] = []
    for i in range(0, len(rewards), group_size):
        grp = rewards[i : i + group_size]
        t = torch.tensor(grp, dtype=torch.float32)
        std = float(t.std(unbiased=False).item())
        if std < 1e-5:
            out.extend([0.0] * len(grp))
        else:
            mean = float(t.mean().item())
            out.extend([(r - mean) / (std + 1e-4) for r in grp])
    return out


@torch.no_grad()
def sample_rollouts_batch(
    model: Any,
    tokenizer: Any,
    prompt_ids_list: list[list[int]],
    *,
    k: int = 4,
    max_new_tokens: int = 384,
    temp: float = 0.85,
    top_p: float = 0.95,
    repetition_penalty: float = 1.05,
    device: str = "cuda",
) -> tuple[list[list[int]], list[bool]]:
    """Fast exact left-padded batched sampling with KV cache for GRPO rollouts."""
    bsz = len(prompt_ids_list)
    im_end_id = tokenizer.token_to_id("<|im_end|>")
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    stop_ids = {i for i in (im_end_id, eos_id) if i is not None}
    pad_id = eos_id if eos_id is not None else 0

    max_plen = max(len(ids) for ids in prompt_ids_list)
    pad_lens_list = [max_plen - len(ids) for ids in prompt_ids_list]
    padded = [[pad_id] * pl + ids for pl, ids in zip(pad_lens_list, prompt_ids_list)]

    idx = torch.tensor(padded, dtype=torch.long, device=device)
    pad_lens = torch.tensor(pad_lens_list, dtype=torch.long, device=device)
    caches = model.new_caches()
    use_amp = device.startswith("cuda")

    def _step(tokens: torch.Tensor, pos0: int) -> torch.Tensor:
        if use_amp:
            with torch.autocast("cuda", torch.bfloat16):
                logits, _, _ = model(tokens, k=k, pos0=pos0, caches=caches, pad_lens=pad_lens)
                return logits
        logits, _, _ = model(tokens, k=k, pos0=pos0, caches=caches, pad_lens=pad_lens)
        return logits

    logits = _step(idx, pos0=0)
    pos = max_plen

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    stopped_eos = [False] * bsz

    for _ in range(max_new_tokens):
        step_logits = logits[:, -1, :].float()
        if repetition_penalty > 1.0:
            for b in range(bsz):
                if not finished[b] and generated[b]:
                    seen = set(generated[b][-64:])
                    if seen:
                        idx_seen = torch.tensor(list(seen), dtype=torch.long, device=device)
                        vals = step_logits[b, idx_seen]
                        step_logits[b, idx_seen] = torch.where(
                            vals > 0, vals / repetition_penalty, vals * repetition_penalty
                        )

        if temp <= 0.0:
            next_ids = step_logits.argmax(dim=-1).tolist()
        else:
            scaled = step_logits / temp
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                probs = torch.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(probs, dim=-1)
                cutoff = cumprobs > top_p
                cutoff[..., 1:] = cutoff[..., :-1].clone()
                cutoff[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
                probs = torch.softmax(sorted_logits, dim=-1)
                sampled_local = torch.multinomial(probs, num_samples=1)
                next_ids = sorted_idx.gather(-1, sampled_local).squeeze(-1).tolist()
            else:
                probs = torch.softmax(scaled, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()

        step_toks = [pad_id] * bsz
        active = 0
        for b in range(bsz):
            if finished[b]:
                continue
            tid = int(next_ids[b])
            if tid in stop_ids:
                finished[b] = True
                stopped_eos[b] = True
                generated[b].append(tid)
                continue
            generated[b].append(tid)
            step_toks[b] = tid
            active += 1

        if active == 0:
            break
        nxt = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
        logits = _step(nxt, pos0=pos)
        pos += 1

    return generated, stopped_eos


def sequence_token_logprobs(
    model: Any,
    full_ids: list[list[int]],
    prompt_lens: list[int],
    *,
    k: int = 4,
    pad_id: int = 0,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities `(B, max_gen)` and valid mask `(B, max_gen)` over completions."""
    bsz = len(full_ids)
    max_seq = max(len(s) for s in full_ids)
    max_gen = max(len(s) - pl for s, pl in zip(full_ids, prompt_lens))
    max_gen = max(1, max_gen)

    x = torch.full((bsz, max_seq - 1), pad_id, dtype=torch.long, device=device)
    for b, seq in enumerate(full_ids):
        x[b, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long, device=device)

    use_amp = device.startswith("cuda")
    if use_amp:
        with torch.autocast("cuda", torch.bfloat16):
            logits, _, _ = model(x, k=k)
    else:
        logits, _, _ = model(x, k=k)

    log_probs = F.log_softmax(logits.float(), dim=-1)

    out_lp = torch.zeros((bsz, max_gen), dtype=torch.float32, device=device)
    out_mask = torch.zeros((bsz, max_gen), dtype=torch.float32, device=device)
    for b, (seq, pl) in enumerate(zip(full_ids, prompt_lens)):
        gen_len = len(seq) - pl
        if gen_len <= 0:
            continue
        pos = torch.arange(pl - 1, pl - 1 + gen_len, device=device)
        tgt = torch.tensor(seq[pl:], dtype=torch.long, device=device)
        out_lp[b, :gen_len] = log_probs[b, pos, tgt]
        out_mask[b, :gen_len] = 1.0
    return out_lp, out_mask


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Stage 5 GRPO RLVR trainer for Kestrel (verifiable GSM8K)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--reasoning", default="low", choices=["none", "low", "medium"])
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--micro", type=int, default=8, help="Micro-batch size for GRPO backward pass")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--temp", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rep-penalty", type=float, default=1.05)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    from datasets import load_dataset
    from tokenizers import Tokenizer

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"

    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id("<|endoftext|>") or 0

    print(f"[grpo] loading policy & frozen reference from {args.ckpt} on {device}...", flush=True)
    raw_ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    policy = load_checkpoint(args.ckpt, device=device)
    policy.act_ckpt = True
    # Freeze vision tower during text math RLVR to preserve visual weights bit-exact
    if getattr(policy, "vision", None) is not None:
        for p in policy.vision.parameters():
            p.requires_grad = False

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    n_train = len(ds)
    rng = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n_train, generator=rng).tolist()
    cursor = 0

    def _save(step: int) -> None:
        torch.save(
            {
                "model": policy.state_dict(),
                "config": raw_ckpt.get("config"),
                "step": step,
                "grpo": vars(args),
            },
            out_dir / "ckpt.pt",
        )

    t0 = time.time()
    for step in range(1, args.steps + 1):
        # 1. Sample `prompts_per_step` GSM8K train problems and replicate `group_size` times
        batch_prompts: list[list[int]] = []
        batch_golds: list[str | None] = []
        for _ in range(args.prompts_per_step):
            if cursor >= n_train:
                perm = torch.randperm(n_train, generator=rng).tolist()
                cursor = 0
            row = ds[perm[cursor]]
            cursor += 1
            gold = extract_last_number(row["answer"].split("####")[-1].strip())
            q_text = (
                f"{row['question']}\n"
                "Solve step by step inside <think>...</think>, then write only the final numeric answer."
            )
            prompt_str = format_chat_prompt(
                [{"role": "user", "content": q_text}],
                reasoning=args.reasoning,
            )
            pids = tok.encode(prompt_str, add_special_tokens=False).ids
            for _ in range(args.group_size):
                batch_prompts.append(pids)
                batch_golds.append(gold)

        # 2. Batched KV-cached rollout sampling
        policy.eval()
        gen_list, eos_list = sample_rollouts_batch(
            policy,
            tok,
            batch_prompts,
            k=args.k,
            max_new_tokens=args.max_new,
            temp=args.temp,
            top_p=args.top_p,
            repetition_penalty=args.rep_penalty,
            device=device,
        )

        # 3. Compute verifiable rewards + group-relative advantages
        rewards: list[float] = []
        n_correct = 0
        n_eos = 0
        uniq4_sum = 0.0
        len_sum = 0
        for gen_ids, gold, ended in zip(gen_list, batch_golds, eos_list):
            raw_text = tok.decode(gen_ids, skip_special_tokens=False)
            r, info = compute_gsm8k_reward(raw_text, gen_ids, gold, ended)
            rewards.append(r)
            n_correct += int(info["correct"])
            n_eos += int(info["stopped_eos"])
            uniq4_sum += float(info["uniq4"])
            len_sum += int(info["n_toks"])

        advs = group_advantages(rewards, args.group_size)
        n_rollouts = len(gen_list)
        active_indices = [i for i in range(n_rollouts) if len(gen_list[i]) > 0 and abs(advs[i]) > 1e-6]

        # 4. GRPO policy update (micro-batched for low VRAM)
        policy.train()
        opt.zero_grad(set_to_none=True)
        total_pg = 0.0
        total_kl = 0.0
        n_chunks = 0

        if active_indices:
            full_seqs = [batch_prompts[i] + gen_list[i] for i in active_indices]
            p_lens = [len(batch_prompts[i]) for i in active_indices]
            adv_vals = [advs[i] for i in active_indices]
            n_active = len(active_indices)
            n_micro_steps = (n_active + args.micro - 1) // args.micro

            for start in range(0, n_active, args.micro):
                end = min(n_active, start + args.micro)
                c_seqs = full_seqs[start:end]
                c_plens = p_lens[start:end]
                c_adv = torch.tensor(adv_vals[start:end], dtype=torch.float32, device=device).unsqueeze(1)

                with torch.no_grad():
                    ref_lp, mask = sequence_token_logprobs(
                        ref_model, c_seqs, c_plens, k=args.k, pad_id=eos_id, device=device
                    )
                    old_lp, _ = sequence_token_logprobs(
                        policy, c_seqs, c_plens, k=args.k, pad_id=eos_id, device=device
                    )

                new_lp, _ = sequence_token_logprobs(
                    policy, c_seqs, c_plens, k=args.k, pad_id=eos_id, device=device
                )

                ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                surr1 = ratio * c_adv
                surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * c_adv
                pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / mask.sum().clamp(min=1.0)

                # Schulman k3 unbiased KL(pi || ref) >= 0
                delta = (ref_lp - new_lp).clamp(-10.0, 10.0)
                kl = ((torch.exp(delta) - delta - 1.0) * mask).sum() / mask.sum().clamp(min=1.0)

                loss = (pg_loss + args.kl_beta * kl) / n_micro_steps
                loss.backward()
                total_pg += float(pg_loss.item())
                total_kl += float(kl.item())
                n_chunks += 1

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            opt.step()
        else:
            gnorm = 0.0

        rec = {
            "step": step,
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "reward_mean": round(sum(rewards) / max(1, n_rollouts), 4),
            "acc_pct": round(100.0 * n_correct / max(1, n_rollouts), 2),
            "eos_pct": round(100.0 * n_eos / max(1, n_rollouts), 1),
            "uniq4": round(uniq4_sum / max(1, n_rollouts), 3),
            "avg_toks": round(len_sum / max(1, n_rollouts), 1),
            "active_rollouts": len(active_indices),
            "pg_loss": round(total_pg / max(1, n_chunks), 4),
            "kl": round(total_kl / max(1, n_chunks), 4),
            "gnorm": round(gnorm, 3),
            "elapsed_s": round(time.time() - t0, 1),
        }
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if step == 1 or step % 5 == 0 or step == args.steps:
            print(
                f"[grpo] step {step}/{args.steps} | acc={rec['acc_pct']:.2f}% rew={rec['reward_mean']:.3f} "
                f"eos={rec['eos_pct']:.1f}% uniq4={rec['uniq4']:.3f} toks={rec['avg_toks']:.0f} "
                f"kl={rec['kl']:.4f} active={rec['active_rollouts']}/{n_rollouts} ({rec['elapsed_s']:.0f}s)",
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            _save(step)

    with log_path.open("a") as f:
        f.write(json.dumps({"step": args.steps, "event": "done", "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}) + "\n")
    print(f"[grpo] DONE -> {out_dir / 'ckpt.pt'}", flush=True)


if __name__ == "__main__":
    main()
