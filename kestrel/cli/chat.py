"""Interactive & one-shot Kestrel chat CLI with reasoning / non-reasoning and effort control.

Supports:
  - Reasoning efforts: `none` (non-reasoning), `low`, `medium`, `high`
  - Elastic loop depth: `--k 1..4` and optional LoopCD (`--loopcd`)
  - Multimodal image input: `--image path/to/image.png`
  - Agentic tool schemas: `--tools tools.json`

Usage:
    python -m kestrel.cli.chat --ckpt runs/stage4/ckpt.pt --tokenizer data/tokenizer.json \\
        --reasoning medium --k 4 --prompt "Solve 17 * 23 step by step."
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch

from kestrel.model.checkpoint import load_checkpoint

EFFORT_BUDGETS: dict[str, int] = {
    "none": 0,
    "low": 256,
    "medium": 1024,
    "high": 3072,
}

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def build_system_prompt(
    reasoning: str = "none",
    system_prompt: str = "",
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Build Kestrel's unified system message with `Reasoning: <effort>` and optional `<tools>`."""
    if reasoning not in EFFORT_BUDGETS:
        raise ValueError(f"reasoning must be one of {list(EFFORT_BUDGETS)}, got {reasoning!r}")
    parts = [f"Reasoning: {reasoning}"]
    if system_prompt.strip():
        parts.append(system_prompt.strip())
    if tools:
        tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        parts.append(f"<tools>\n{tool_lines}\n</tools>")
    return "\n".join(parts)


def format_deferred_tool_response(
    result_text: str,
    additional_tools: list[dict[str, Any]] | None = None,
) -> str:
    """Format a tool response with optional LFM3-style deferred `<additional_tools>` schema injection."""
    body = result_text.strip()
    if not additional_tools:
        return body
    schemas = "\n".join(json.dumps(t, ensure_ascii=False) for t in additional_tools)
    return f"{body}\n<additional_tools>\n{schemas}\n</additional_tools>"


def format_chat_prompt(
    messages: list[dict[str, str]],
    *,
    reasoning: str = "none",
    system_prompt: str = "",
    tools: list[dict[str, Any]] | None = None,
    strip_prior_think: bool = True,
) -> str:
    """Render conversation history into Kestrel's `<|im_start|>role\\n...<|im_end|>\\n` prompt.

    By default (`strip_prior_think=True`, LFM3 Sec. 6), `<think>...</think>` blocks from prior
    assistant turns are stripped so earlier reasoning traces do not pollute multi-turn KV context.
    """
    sys_text = build_system_prompt(reasoning=reasoning, system_prompt=system_prompt, tools=tools)
    chunks = [f"<|im_start|>system\n{sys_text}<|im_end|>\n"]
    for m in messages:
        role = m["role"]
        content = m["content"].strip()
        if strip_prior_think and role == "assistant":
            content = _THINK_BLOCK_RE.sub("", content).strip()
        chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def parse_response(text: str) -> dict[str, Any]:
    """Split raw assistant output into `thinking`, `answer`, and parsed `tool_calls`."""
    thinking_parts = [m.strip() for m in _THINK_BLOCK_RE.findall(text) if m.strip()]
    body = _THINK_BLOCK_RE.sub("", text).strip()
    tool_calls: list[Any] = []
    for raw_tc in _TOOL_CALL_RE.findall(body):
        try:
            tool_calls.append(json.loads(raw_tc))
        except json.JSONDecodeError:
            tool_calls.append({"raw": raw_tc})
    answer = _TOOL_CALL_RE.sub("", body).strip()
    return {
        "thinking": "\n\n".join(thinking_parts),
        "answer": answer,
        "tool_calls": tool_calls,
    }


def _apply_repetition_penalty(
    logits: torch.Tensor,
    generated: list[int],
    rep_penalty: float = 1.12,
    window: int = 128,
) -> torch.Tensor:
    """Apply standard Keskar et al. repetition penalty over the recent `window` generated tokens."""
    if rep_penalty <= 1.0 or not generated:
        return logits
    recent = set(generated[-window:])
    idx = torch.tensor(sorted(recent), dtype=torch.long, device=logits.device)
    vals = logits[..., idx]
    penalized = torch.where(vals < 0, vals * rep_penalty, vals / rep_penalty)
    logits[..., idx] = penalized
    return logits


def _apply_no_repeat_ngram(
    logits: torch.Tensor,
    generated: list[int],
    n: int = 6,
) -> torch.Tensor:
    """Mask any token that would create a repeated `n`-gram in `generated`."""
    if n <= 1 or len(generated) < n - 1:
        return logits
    prefix = tuple(generated[-(n - 1) :])
    banned: set[int] = set()
    limit = len(generated) - n + 1
    for i in range(limit):
        if tuple(generated[i : i + n - 1]) == prefix:
            banned.add(generated[i + n - 1])
    if banned:
        idx = torch.tensor(sorted(banned), dtype=torch.long, device=logits.device)
        logits[..., idx] = float("-inf")
    return logits


def _forbidden_think_sequences(tokenizer: Any) -> list[list[int]]:
    """Return all token-ID sequences that spell `<think>` (handles both single-token and multi-token vocabs)."""
    seqs: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for variant in ("<think>", " <think>", "\n<think>"):
        ids = tokenizer.encode(variant, add_special_tokens=False).ids
        if ids and tuple(ids) not in seen:
            seen.add(tuple(ids))
            seqs.append(list(ids))
    direct_id = tokenizer.token_to_id("<think>")
    if direct_id is not None and (direct_id,) not in seen:
        seqs.append([int(direct_id)])
    return seqs


def _suppress_sequences(
    logits: torch.Tensor,
    generated: list[int],
    forbidden_seqs: list[list[int]],
) -> torch.Tensor:
    """Prevent completing any sequence in `forbidden_seqs` (works for single-token and multi-token tags)."""
    for seq in forbidden_seqs:
        if len(seq) == 1:
            logits[..., seq[0]] = float("-inf")
        elif len(generated) >= len(seq) - 1 and generated[-(len(seq) - 1) :] == seq[:-1]:
            logits[..., seq[-1]] = float("-inf")
    return logits


def _sample_next(logits: torch.Tensor, temp: float, top_p: float) -> torch.Tensor:
    if temp <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits / temp
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        cutoff = cumprobs > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
        scaled = torch.zeros_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    reasoning: str = "none",
    system_prompt: str = "",
    tools: list[dict[str, Any]] | None = None,
    images: list[Any] | None = None,
    anyres_tiles: int = 4,
    k: int = 4,
    loopcd: bool = False,
    speculative: bool = False,
    spec_gamma: int = 4,
    max_new_tokens: int = 1024,
    think_budget: int | None = None,
    temp: float = 0.4,
    top_p: float = 0.95,
    rep_penalty: float | None = None,
    no_repeat_ngram: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Generate a single Kestrel assistant turn with effort-aware thinking budget control."""
    eff_rep_penalty = (1.12 if temp > 0.0 else 1.0) if rep_penalty is None else rep_penalty
    eff_no_repeat = (6 if temp > 0.0 else 0) if no_repeat_ngram is None else no_repeat_ngram
    prompt_str = format_chat_prompt(
        messages,
        reasoning=reasoning,
        system_prompt=system_prompt,
        tools=tools,
    )
    img_batch = None
    raw_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
    if images and getattr(model, "vision", None) is not None:
        from kestrel.model.vision import batch_images, expand_anyres_tokens, expand_image_tokens

        img_id = tokenizer.token_to_id("<|image|>")
        if anyres_tiles > 1:
            raw_ids, tiled_images = expand_anyres_tokens(
                raw_ids,
                images,
                img_id,
                model.vision.tokens_per_image,
                max_tiles=anyres_tiles,
                size=model.c.image_size,
            )
            img_batch = {
                key: val.to(device)
                for key, val in batch_images(tiled_images, model.c.image_size, model.c.patch_size).items()
            }
        else:
            raw_ids = expand_image_tokens(raw_ids, img_id, model.vision.tokens_per_image)
            img_batch = {
                key: val.to(device)
                for key, val in batch_images(images, model.c.image_size, model.c.patch_size).items()
            }

    im_end_id = tokenizer.token_to_id("<|im_end|>")
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    stop_ids = {i for i in (im_end_id, eos_id) if i is not None}

    open_think_ids = tokenizer.encode("<think>", add_special_tokens=False).ids
    forbidden_think = _forbidden_think_sequences(tokenizer) if reasoning == "none" else []
    close_think_ids = tokenizer.encode("\n</think>\n", add_special_tokens=False).ids
    budget = EFFORT_BUDGETS[reasoning] if think_budget is None else think_budget

    # Fast exact self-speculative path (k=1 LoRA + free n-gram lookup, verified at k=k)
    if speculative and not loopcd and k > 1:
        from kestrel.model.drafter import speculative_generate

        suppress = open_think_ids[0] if (reasoning == "none" and len(open_think_ids) == 1) else None
        generated, spec_stats = speculative_generate(
            model,
            raw_ids,
            max_new_tokens=max_new_tokens,
            k_target=k,
            gamma=spec_gamma,
            temp=temp,
            top_p=top_p,
            stop_ids=stop_ids,
            images=img_batch,
            suppress_first_id=suppress,
            device=device,
        )
        raw_text = tokenizer.decode(generated, skip_special_tokens=False)
        parsed = parse_response(raw_text)
        parsed["raw"] = raw_text
        parsed["reasoning"] = reasoning
        parsed["k"] = k
        parsed["n_tokens"] = len(generated)
        parsed["speculative"] = spec_stats
        return parsed

    idx = torch.tensor([raw_ids], dtype=torch.long, device=device)
    caches = model.new_caches()
    use_autocast = device.startswith("cuda")

    def _step(tokens: torch.Tensor, pos0: int, imgs: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        if use_autocast:
            with torch.autocast("cuda", torch.bfloat16):
                if loopcd and k > 1:
                    return model.loopcd_logits(tokens, k=k, pos0=pos0, caches=caches)
                logits, _, _ = model(tokens, k=k, pos0=pos0, caches=caches, images=imgs)
                return logits
        if loopcd and k > 1:
            return model.loopcd_logits(tokens, k=k, pos0=pos0, caches=caches)
        logits, _, _ = model(tokens, k=k, pos0=pos0, caches=caches, images=imgs)
        return logits

    logits = _step(idx, pos0=0, imgs=img_batch)
    pos = idx.shape[1]

    generated: list[int] = []
    in_think = False
    think_tokens = 0
    closed_think = False

    # In reasoning modes, let the model open <think> naturally; in `none` mode, block single- and multi-token `<think>`.
    for step_idx in range(max_new_tokens):
        step_logits = logits[:, -1, :].clone()
        if forbidden_think:
            _suppress_sequences(step_logits, generated, forbidden_think)
        if eff_rep_penalty > 1.0:
            _apply_repetition_penalty(step_logits, generated, rep_penalty=eff_rep_penalty)
        if eff_no_repeat > 1:
            _apply_no_repeat_ngram(step_logits, generated, n=eff_no_repeat)

        next_tok = _sample_next(step_logits, temp=temp, top_p=top_p)
        tok_id = int(next_tok.item())
        if tok_id in stop_ids:
            break
        generated.append(tok_id)
        logits = _step(next_tok, pos0=pos)
        pos += 1

        decoded_tail = tokenizer.decode(generated[-16:], skip_special_tokens=False)
        if not in_think and not closed_think and "<think>" in decoded_tail:
            in_think = True
        if in_think:
            think_tokens += 1
            if "</think>" in decoded_tail:
                in_think = False
                closed_think = True
            elif budget > 0 and think_tokens >= budget:
                # Effort cap reached: softly close the thinking trace so the model finishes cleanly.
                for cid in close_think_ids:
                    generated.append(cid)
                    c_tensor = torch.tensor([[cid]], dtype=torch.long, device=device)
                    logits = _step(c_tensor, pos0=pos)
                    pos += 1
                in_think = False
                closed_think = True

    raw_text = tokenizer.decode(generated, skip_special_tokens=False)
    parsed = parse_response(raw_text)
    parsed["raw"] = raw_text
    parsed["reasoning"] = reasoning
    parsed["k"] = k
    parsed["n_tokens"] = len(generated)
    return parsed


@torch.no_grad()
def generate_replies_batch(
    model: Any,
    tokenizer: Any,
    message_batches: list[list[dict[str, str]]],
    *,
    reasoning: str = "none",
    system_prompt: str = "",
    tools_batches: list[list[dict[str, Any]] | None] | None = None,
    k: int = 4,
    max_new_tokens: int = 1024,
    think_budget: int | None = None,
    rep_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Exact left-padded batched greedy decode with per-row effort-budget `<think>` control."""
    bsz = len(message_batches)
    if bsz == 0:
        return []
    if bsz == 1:
        t0 = None if tools_batches is None else tools_batches[0]
        return [
            generate_reply(
                model,
                tokenizer,
                message_batches[0],
                reasoning=reasoning,
                system_prompt=system_prompt,
                tools=t0,
                k=k,
                max_new_tokens=max_new_tokens,
                think_budget=think_budget,
                temp=0.0,
                rep_penalty=rep_penalty,
                no_repeat_ngram=no_repeat_ngram,
                device=device,
            )
        ]

    prompts = [
        format_chat_prompt(
            msgs,
            reasoning=reasoning,
            system_prompt=system_prompt,
            tools=(None if tools_batches is None else tools_batches[i]),
        )
        for i, msgs in enumerate(message_batches)
    ]
    encoded = [tokenizer.encode(p, add_special_tokens=False).ids for p in prompts]

    im_end_id = tokenizer.token_to_id("<|im_end|>")
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    stop_ids = {i for i in (im_end_id, eos_id) if i is not None}
    pad_id = eos_id if eos_id is not None else 0

    open_think_ids = tokenizer.encode("<think>", add_special_tokens=False).ids
    forbidden_think = _forbidden_think_sequences(tokenizer) if reasoning == "none" else []
    close_think_ids = tokenizer.encode("\n</think>\n", add_special_tokens=False).ids
    budget = EFFORT_BUDGETS[reasoning] if think_budget is None else think_budget

    max_plen = max(len(ids) for ids in encoded)
    pad_lens_list = [max_plen - len(ids) for ids in encoded]
    padded = [[pad_id] * pl + ids for pl, ids in zip(pad_lens_list, encoded)]

    idx = torch.tensor(padded, dtype=torch.long, device=device)
    pad_lens = torch.tensor(pad_lens_list, dtype=torch.long, device=device)
    caches = model.new_caches()
    use_autocast = device.startswith("cuda")

    def _step(tokens: torch.Tensor, pos0: int) -> torch.Tensor:
        if use_autocast:
            with torch.autocast("cuda", torch.bfloat16):
                logits, _, _ = model(tokens, k=k, pos0=pos0, caches=caches, pad_lens=pad_lens)
                return logits
        logits, _, _ = model(tokens, k=k, pos0=pos0, caches=caches, pad_lens=pad_lens)
        return logits

    logits = _step(idx, pos0=0)
    pos = max_plen

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    in_think = [False] * bsz
    closed_think = [False] * bsz
    think_tokens = [0] * bsz
    pending_close: list[list[int]] = [[] for _ in range(bsz)]

    for step_idx in range(max_new_tokens):
        step_logits = logits[:, -1, :]
        if forbidden_think or rep_penalty > 1.0 or no_repeat_ngram > 1:
            step_logits = step_logits.clone()
            for b in range(bsz):
                if finished[b]:
                    continue
                if forbidden_think:
                    _suppress_sequences(step_logits[b], generated[b], forbidden_think)
                if rep_penalty > 1.0:
                    _apply_repetition_penalty(step_logits[b], generated[b], rep_penalty=rep_penalty)
                if no_repeat_ngram > 1:
                    _apply_no_repeat_ngram(step_logits[b], generated[b], n=no_repeat_ngram)

        next_ids = step_logits.argmax(dim=-1).tolist()
        step_toks = [pad_id] * bsz
        active = 0

        for b in range(bsz):
            if finished[b]:
                continue
            if pending_close[b]:
                tok_id = pending_close[b].pop(0)
                generated[b].append(tok_id)
                step_toks[b] = tok_id
                active += 1
                continue

            tok_id = int(next_ids[b])
            if tok_id in stop_ids:
                finished[b] = True
                continue

            generated[b].append(tok_id)
            step_toks[b] = tok_id
            active += 1

            if budget > 0 or not closed_think[b]:
                decoded_tail = tokenizer.decode(generated[b][-16:], skip_special_tokens=False)
                if not in_think[b] and not closed_think[b] and "<think>" in decoded_tail:
                    in_think[b] = True
                if in_think[b]:
                    think_tokens[b] += 1
                    if "</think>" in decoded_tail:
                        in_think[b] = False
                        closed_think[b] = True
                    elif budget > 0 and think_tokens[b] >= budget:
                        pending_close[b] = list(close_think_ids)
                        in_think[b] = False
                        closed_think[b] = True

        if active == 0:
            break
        next_tensor = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
        logits = _step(next_tensor, pos0=pos)
        pos += 1

    results: list[dict[str, Any]] = []
    for gen in generated:
        raw_text = tokenizer.decode(gen, skip_special_tokens=False)
        parsed = parse_response(raw_text)
        parsed["raw"] = raw_text
        parsed["reasoning"] = reasoning
        parsed["k"] = k
        parsed["n_tokens"] = len(gen)
        results.append(parsed)
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chat with Kestrel (reasoning / non-reasoning + vision + tools)")
    ap.add_argument("--ckpt", required=True, help="Path to Kestrel ckpt.pt")
    ap.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    ap.add_argument("--reasoning", default="none", choices=list(EFFORT_BUDGETS))
    ap.add_argument("--k", type=int, default=4, help="Recurrent loop depth (1..4)")
    ap.add_argument("--loopcd", action="store_true", help="Enable LoopCD contrastive decoding")
    ap.add_argument("--drafter", default="", help="Optional path to drafter_k1_lora.pt")
    ap.add_argument("--speculative", action="store_true", help="Enable exact k=1 LoRA + n-gram self-speculative decoding")
    ap.add_argument("--spec-gamma", type=int, default=4, help="Draft horizon per verification step")
    ap.add_argument("--anyres-tiles", type=int, default=4, help="AnyRes dynamic multi-tile max crops (1=off, 4=default)")
    ap.add_argument("--system", default="", help="Optional system prompt")
    ap.add_argument("--tools", default="", help="Optional JSON file with list of OpenAI-style tool schemas")
    ap.add_argument("--image", action="append", default=[], help="Optional image path(s) for multimodal prompts")
    ap.add_argument("--prompt", default="", help="One-shot prompt (omit for interactive REPL)")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--think-budget", type=int, default=None, help="Override effort-level thinking token cap")
    ap.add_argument("--temp", type=float, default=0.4)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rep-penalty", type=float, default=1.12, help="Repetition penalty (>1.0 discourages loops)")
    ap.add_argument("--no-repeat-ngram", type=int, default=6, help="Block repeated n-grams of this length (0=off)")
    args = ap.parse_args(argv)

    from tokenizers import Tokenizer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_checkpoint(args.ckpt, device=device)
    drafter_path = Path(args.drafter) if args.drafter else (Path(args.ckpt).parent / "drafter_k1_lora.pt")
    if drafter_path.exists():
        from kestrel.model.drafter import load_drafter

        n_lora = load_drafter(model, drafter_path)
        print(f"[kestrel] loaded k=1 LoRA drafter ({n_lora / 1e6:.2f}M params) from {drafter_path}", flush=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    tools = json.loads(Path(args.tools).read_text()) if args.tools else None
    images = [Path(p).read_bytes() for p in args.image] if args.image else None

    if args.prompt:
        user_msg = ("<|image|>" * len(images) + "\n" + args.prompt) if images else args.prompt
        res = generate_reply(
            model,
            tokenizer,
            [{"role": "user", "content": user_msg}],
            reasoning=args.reasoning,
            system_prompt=args.system,
            tools=tools,
            images=images,
            anyres_tiles=args.anyres_tiles,
            k=args.k,
            loopcd=args.loopcd,
            speculative=args.speculative,
            spec_gamma=args.spec_gamma,
            max_new_tokens=args.max_new_tokens,
            think_budget=args.think_budget,
            temp=args.temp,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            no_repeat_ngram=args.no_repeat_ngram,
            device=device,
        )
        if res["thinking"]:
            print(f"\n[think ({res['reasoning']}, k={res['k']})]\n{res['thinking']}\n[/think]\n")
        print(res["answer"])
        if res["tool_calls"]:
            print("\n[tool_calls]", json.dumps(res["tool_calls"], indent=2))
        return

    reasoning = args.reasoning
    k = args.k
    loopcd = args.loopcd
    history: list[dict[str, str]] = []
    print(f"Kestrel ready on {device} | reasoning={reasoning} | k={k} | loopcd={loopcd}")
    print("Commands: /reasoning none|low|medium|high | /k 1..4 | /loopcd | /clear | /quit")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/clear":
            history.clear()
            print("[cleared]")
            continue
        if line.startswith("/reasoning "):
            val = line.split(None, 1)[1].strip()
            if val in EFFORT_BUDGETS:
                reasoning = val
                print(f"[reasoning={reasoning} (budget={EFFORT_BUDGETS[reasoning]})]")
            else:
                print(f"[valid efforts: {', '.join(EFFORT_BUDGETS)}]")
            continue
        if line.startswith("/k "):
            k = max(1, min(4, int(line.split(None, 1)[1].strip())))
            print(f"[k={k}]")
            continue
        if line == "/loopcd":
            loopcd = not loopcd
            print(f"[loopcd={loopcd}]")
            continue

        history.append({"role": "user", "content": line})
        res = generate_reply(
            model,
            tokenizer,
            history,
            reasoning=reasoning,
            system_prompt=args.system,
            tools=tools,
            k=k,
            loopcd=loopcd,
            max_new_tokens=args.max_new_tokens,
            think_budget=args.think_budget,
            temp=args.temp,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            no_repeat_ngram=args.no_repeat_ngram,
            device=device,
        )
        if res["thinking"]:
            print(f"\n[think ({reasoning}, k={k})]\n{res['thinking']}\n[/think]")
        print(f"\nkestrel> {res['answer']}")
        if res["tool_calls"]:
            print("[tool_calls]", json.dumps(res["tool_calls"], indent=2))
        history.append({"role": "assistant", "content": res["raw"]})


if __name__ == "__main__":
    main()
