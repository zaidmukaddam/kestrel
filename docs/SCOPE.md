# Looped SLM — Scope

**Owner:** Zaid · **Working name:** looped-slm (final name TBD) · **Issue prefix:** LOOP

## Summary

A small language model with a looped (recurrent-depth) transformer, trained from scratch on our own tokenizer and data. One shared block runs k times at inference, so a ~230M-parameter model can spend more compute on harder tokens without adding weights. No starting from anyone else's checkpoint.

The core bet: at small scale, a looped model at k=4 beats a regular model with the same parameter count, and gets close to one with the same compute.

## Goals

- Pretrain a looped decoder LM from random init: prelude → shared recurrent block × k → coda.
- One checkpoint, elastic depth: k = 1–4 picked at inference, with quality rising with k.
- KV memory at any k no larger than a regular model of the same size (last-loop cache).
- Publish honest ablations against unshared baselines at equal params and equal compute.
- Weights, training code and eval results released openly.
- Vision (added 11-23): images in, text out, on top of the looped LM. The text LM is still pretrained from scratch;
  vision joins after the text pretrain (milestone MV).
- Long context (added 11-23): 128K, extended in stages after the 8K pretrain (milestone ML). Only the full-attention
  layers' cache grows with length (~4 KB/token at the 228M config), the same at every k.
- Agent skills: agent-session data (tool calls, terminal, SWE loops) in the anneal, windowed to 8K (see DATA.md).

## Non-goals

- Fine-tuning or retrofitting someone else's pretrained model (GLM-5.4 style). Post-training our own base is in scope.
- MoE in v1.
- Linear / fast-weight attention inside the loop in v1 (kept as a v2 idea).
- Models over 1B params in v1.
- Beating frontier models. The comparison is against same-size models.

## Success metrics

| Metric | Target |
|---|---|
| k=4 vs k=1 (same checkpoint) | Clear gain on reasoning/code evals, not just loss |
| Looped vs unshared, same unique params | Looped wins at k≥2 |
| Looped vs unshared, same training FLOPs | Within a small margin, or ahead |
| KV cache at k=4 | Same size as k=1 |
| Last-loop cache vs per-loop cache | Small eval drop (Dory saw −2.1 to +0.4 pts) |
| LoopCD decoding | Gain at full depth; half depth with LoopCD ≥ full depth without |

## Research basis

| Source | What we take |
|---|---|
| Dory1.0-4B (arXiv 2611.03998) | Main recipe: prelude/recurrent/coda, additive input injection with L2 norm, k sampled from {1..4} + ~10% forced k=1, depth-1 truncated backprop, final-loop-only loss, last-loop KV cache, SWA:full 3:1, gated attention, difficulty-aware loop curriculum in RL. Gains saturate after 4 loops. |
| LoopCD (arXiv 2610.02185) | Training-free contrastive decoding, last loop vs loop 1, adaptive ω. No intermediate-loop loss needed. Avoid noisy initial states. |
| Fan et al. (arXiv 2409.15647) | Input injection every loop helps; adaptive step counts generalize. Toy scale only. |
| Schmidhuber 1991 fast weights | Linear attention = fast-weight programmer. Needs delta rule / gating to forget. v2 idea. |
| GLM-5.4 (Z.ai) | Looped models from scratch still trail unshared at equal compute, so they retrofitted. Our main risk. |
| ARLoop (arXiv 2611.05234) | Attention residuals over depth: softmax over [embedding, last 3 blocks], zero-init per-layer queries. Beats PreNorm / Parcae / Sandwich at 140M-370M; 1.2B on 0.5T tokens ≈ Qwen3.5-2B. Fixed R beat sampled R. Ported as M3 arms N_depth and P_fixed4. |
| TML-d24-varloop (Thinking Machines, 11-20) | 26B MoE looped VLM, 1-5 loops at inference, k sampled 1:2:6:2:1. Loops lift long context most (MRCR 8-needle 27 → 89% from 1 to 3 passes). M3 arm O_kpeak; MRCR and GraphWalks are in longeval. |

## Architecture (v1 default)

| Part | Choice |
|---|---|
| Layout | 4 prelude + 8 shared recurrent + 4 coda layers; 40 effective layers at k=4 |
| Size | d_model 1024, ~228M unique params |
| Attention | GQA 16 query / 4 KV heads, QK-norm, sigmoid output gate, 3 SWA (window 1024) : 1 full |
| Position | RoPE, base 1e4 for SWA, 5e5 for full layers |
| MLP | SwiGLU |
| Loop | s₀ = x, uₜ = norm(sₜ₋₁ + x), sₜ = norm(R(uₜ)) |
| Training loops | fixed k=4 every step, full backprop through every loop. M3 (final val loss): fixed k=4 2.579 vs sampled k + full backprop 2.644 vs sampled k + last-loop backprop 2.657 vs unshared same params 2.663. Eval still reports k=1/2/4 |
| Norm | RMSNorm in v1; nGPT hypersphere norm if loops go unstable |
| Vocab | Own BPE, 32K, tied embeddings |

Reference implementation: `looped_slm.py` (exists, smoke-tested).

## Stack

| Area | Choice |
|---|---|
| Framework | PyTorch, torchrun + FSDP |
| Precision | BF16 with FP32 master weights |
| Kernels | SDPA / FlashAttention; Triton for fused norms later |
| Tokenizer | Own BPE (HF `tokenizers`) |
| Data | Open pretraining corpora (web, code, math), deduped and filtered |
| Evals | lm-eval-harness + own runner that sweeps k = 1..4 |
| Tracking | W&B or similar |
| Inference | Own decode loop first; GGUF / llama.cpp port later |

---

## Milestones

Priority: Urgent, High, Medium, Low.

### M0 · Research and reference model

**Status:** Done

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-1 | Read Dory, LoopCD, Fan et al., fast weights, GLM-5.4 coverage | High | Done |
| LOOP-2 | Reference looped model: prelude / shared block / coda, input injection | Urgent | Done |
| LOOP-3 | Sampled k, truncated backprop through loops | High | Done |
| LOOP-4 | Last-loop KV cache + LoopCD-Logits decoding | Medium | Done |
| LOOP-5 | Toy smoke test (trains, cache matches recompute at k=1) | Medium | Done |

**Done when:** reference model trains on a toy task at all k.

### M1 · Data and tokenizer

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-6 | Pick corpora and target mix (web / code / math / multilingual share) | Urgent | Todo |
| LOOP-7 | Download, dedupe, quality filter, decontaminate against evals | High | Todo |
| LOOP-8 | Train 32K BPE tokenizer on a sample of the mix | High | Todo |
| LOOP-9 | Tokenize to packed shards with a resumable loader | High | Todo |
| LOOP-10 | Two-phase mix: diversity first, high quality at the end | Medium | Todo |

**Done when:** sharded, tokenized dataset of the full token budget is on disk and streams at training speed.

### M2 · Training infra

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-11 | torchrun + FSDP training script around the reference model (`train_fsdp.py`, FSDP2 root unit) | Urgent | Done |
| LOOP-12 | Sync sampled k across ranks per step: k from RNG(seed, step), identical on every rank | High | Done |
| LOOP-13 | Checkpointing and exact resume: DCP model + optimizer, per-rank loader position and RNG; tested kill/resume on 4 GPUs | High | Done |
| LOOP-14 | Throughput tuning: SDPA flash path; `--compile` (per layer, recompile limit 64) measured on RTX PRO 6000: 42M single GPU 240K → 387K tok/s (+60%), 228M FSDP ×2 at seq 4096 88-97K → 125-137K (+42%); compiled = eager to bf16 noise on all M3 variants. On for all M3 arms. Fused norms not done (not needed) | Medium | Done |
| LOOP-15 | Eval runner sweeping k = 1..4 on every checkpoint: `evals.py` (cloze MC: HellaSwag, ARC-E/C, WinoGrande partial scoring, OBQA, BoolQ, CSQA, MMLU; GSM8K 5-shot EM), `--bench-every N` in train.py / train_fsdp.py (FSDP: every rank scores the full set), `evals.py run` for full sets on any checkpoint. On in all M3 arms (every 2500 steps + end) | High | Done |
| LOOP-16 | Logging: loss, k, grad norm, tokens/s, per-loop state change, val loss per k | Medium | Done |

**Done when:** a 50M run trains end to end, resumes after a kill, and reports evals at every k.

### M3 · Small-scale ablations (~50M)

The go / no-go milestone. Everything here runs at equal token budgets.

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-17 | Unshared baseline, same unique params | Urgent | Todo |
| LOOP-18 | Unshared baseline, same training FLOPs | Urgent | Todo |
| LOOP-19 | Looped from step 0 vs k=1 first, loops switched on for last ~25% | Urgent | Todo |
| LOOP-20 | Backprop depth 1 vs 2 vs full | High | Todo |
| LOOP-21 | Injection: add + norm vs concat + adapter | Medium | Todo |
| LOOP-22 | RMSNorm vs nGPT normalization | Medium | Todo |
| LOOP-23 | k distribution: uniform 1–4 vs 1–8 vs heavier k=1 | Medium | Todo |
| LOOP-24 | Prelude / recurrent / coda split (e.g. 4/8/4 vs 2/12/2) | Low | Todo |
| LOOP-58 | ARLoop-style depth attention as the loop input (N_depth) | High | Queued |
| LOOP-59 | Peaked k distribution 1:2:6:2 (O_kpeak, TML-style) | Medium | Queued |
| LOOP-60 | Fixed k=4 with full backprop (P_fixed4): what elastic depth costs | High | Queued |

**Done when:** a written result says which recipe wins, and whether looping beats the param-matched baseline. If it doesn't, stop and rethink before M4.

### M4 · Main pretrain (~230M)

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-25 | Lock config from M3. Locked so far: fixed k=4 with full backprop through the loops (`train_fsdp` defaults `--fixed-k 4`, `--bptt` all loops) | Urgent | In progress |
| LOOP-26 | Pretrain on full budget (50–100B tokens) | Urgent | Todo |
| LOOP-27 | Matching unshared baseline run for the headline comparison | High | Todo |
| LOOP-28 | LR decay + high-quality data anneal at the end (fwedu-hq, math QA, agent sessions) | High | Todo |
| LOOP-29 | Pretrain at 8K (extension is milestone ML) | Medium | Todo |

### ML · Long context

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-51 | Long data: long docs (PDFs, books, arXiv), repo-level code, unwindowed agent sessions, synthetic retrieval / multi-hop | Urgent | In progress |
| LOOP-52 | RoPE for the full layers (base raise vs YaRN); SWA layers unchanged. Both are in: `--rope-full` (base raise) and `--yarn S --yarn-orig L` (YaRN, beta 32/1, temperature 0.1 ln s + 1). The 1–2B-token pilot that picks one is still to run | High | In progress |
| LOOP-53 | Doc-aware loader: `loader.DocMix` (long docs chunked in order, best-fit packing, `--long-frac` short replay) + document masking via FlexAttention (`seg`), chunked loss, `--act-ckpt`, `--init-from`. Tested on 4 L40S at 32K and 128K (228M, k=4: ~87K tok/s at 128K) | High | Done |
| LOOP-54 | Extend 8K → 32K → 128K with short-data replay | High | Todo |
| LOOP-55 | Long evals swept over k (`longeval.py`): RULER (13 tasks, built with our tokenizer to exact length), HELMET (JSON-KV, RAG on NQ / TriviaQA / HotpotQA / PopQA, MS MARCO re-rank NDCG@10, many-shot ICL), MRCR 2/4/8-needle, GraphWalks; 4K-128K. LongBench v2 skipped (chance-level at 230M) | High | In progress |
| LOOP-56 | Long-context decode: chunked prefill, last-loop cache at 128K | Medium | Todo |

| LOOP-57 | Long-context probe at M3 scale: extend A_loop / L_noqk / M_mha to 16K and compare NIAH and variable tracking (OlmPool: QK-norm and SWA+GQA cost long context, unrecovered by extension) | Urgent | Todo |

Recipe (from the 11-23 survey):
- **Tokens:** 32K stage ~6B tokens, 128K stage ~3–4B. Each stage is 35–40% long documents and 60–65% short replay (ProLong, OLMo 3, Qwen2.5-Turbo).
- **RoPE:** the SWA layers stay at base 1e4. The full layers go from base 5e5 to ~4e6 at 32K and ~3.2e7 at 128K, with a 1–2B-token pilot against YaRN s=4 on the full layers only (OLMo 3's best).
- **Masking:** attention is masked within each document, with best-fit packing.
- **Learning rate:** branch the extension from the stable phase and run the decay at long length.
- **Gates:** each stage passes on RULER and HELMET Recall/RAG plus recovered short evals, not on perplexity.

**Done when:** RULER at 32K and 128K holds up, short-context evals don't drop, and k > 1 still helps.

**Done when:** base model shows a clear k=4 > k=1 gain on evals and beats the same-size unshared baseline.

### MV · Vision

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-45 | Pick vision data per stage: captions, interleaved, OCR/doc/chart, SFT; decontaminate against VQA test sets | Urgent | In progress |
| LOOP-46 | Encoder ablation at M3 scale: small open pretrained encoder (SigLIP2-base class) vs from-scratch patch projection. Both encoders are in `vision.py` (`vision="siglip2"` / `"patch"`). Queued in M3 as V_siglip (frozen SigLIP2) and V_patch (from scratch): 42M looped LM, 1B tokens, 30% image-text micro-batches; compared on image val loss per source per k and text val loss | Urgent | Queued |
| LOOP-47 | Projector + pixel-shuffle token compression; image tokens through prelude, loop and coda. Done in `vision.py`: 512px → 32×32 patches (SigLIP2 NaFlex order) → shuffle r=4 → 64 tokens → 2-layer MLP; `<|image|>` slots via `expand_image_tokens`; image positions never predicted. Real SigLIP2 + 228M LM: 334M total (vision 107M), 8 images fwd+bwd 3.0s / 7.3 GB on an L40S | High | Done |
| LOOP-48 | Vision mid-training on the M4 base (captions → interleaved → OCR/docs), text replay to keep text skills. Loader done: `loader.VisionMix` (vprep shards → `<|image|>` expanded to 64 slots, greedy packing with document ids, samples never cut, pad never a target, exact resume, val holdout) + `train_fsdp --vision siglip2 --vision-data D --vision-frac F [--vision-weights J] [--freeze-vision]` with a prefetch thread, image/text choice identical across ranks, per-source image val loss, partial `--init-from` of text checkpoints. Tested on 2 RTX PRO 6000 (train, resume, init-from). The stage runs (captions → interleaved → OCR/docs) wait for an M4 base | High | In progress |
| LOOP-49 | Does k help vision? Sweep k = 1..4 on VQA / OCR / chart evals | High | Todo |
| LOOP-50 | Vision SFT (merged into M6) | Medium | Todo |

**Done when:** one checkpoint answers image questions, holds its text evals, and shows a k=4 > k=1 gain on visual reasoning.

### M5 · Inference

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-30 | Batched decode with last-loop KV cache | High | Todo |
| LOOP-31 | Measure last-loop vs per-loop cache quality | High | Todo |
| LOOP-32 | LoopCD-Logits and LoopCD-Hidden; tune ω and cap | Medium | Todo |
| LOOP-33 | Adaptive k per token (stop when loops stop changing the output) | Medium | Todo |
| LOOP-34 | GGUF / llama.cpp port with a loop-count flag | Low | Todo |
| LOOP-35 | Quantized checkpoints (INT8 / 4-bit) and quality at each k | Low | Todo |

**Done when:** one checkpoint serves k = 1..4 from a single cache, with LoopCD as an option.

### M6 · Post-training

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-36 | SFT data mix (instruction, reasoning, code) | High | Todo |
| LOOP-37 | SFT with uniform k and ~10% forced k=1 | High | Todo |
| LOOP-38 | Small RLVR run on math / code with verifiable rewards | Medium | Todo |
| LOOP-39 | Difficulty-aware loop curriculum (hard prompts to deeper k) | Medium | Todo |

**Done when:** instruct model improves with k on reasoning evals and holds up at k=1.

### M7 · Release

| ID | Issue | Priority | Status |
|---|---|---|---|
| LOOP-40 | Final name | High | Todo |
| LOOP-41 | Hugging Face release: base, instruct, quantized | High | Todo |
| LOOP-42 | Open training + inference code | High | Todo |
| LOOP-43 | Write-up: looped vs unshared, loops vs evals, cache and LoopCD results | Medium | Todo |
| LOOP-44 | Demo that lets people slide k and watch output change | Low | Todo |

**Done when:** weights, code and write-up are public.

---

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Looped from scratch trails unshared at equal compute (GLM-5.4's finding) | Core bet fails | M3 is a go / no-go gate; try staged k=1-then-loop (LOOP-19) |
| Residual norms grow across loops | Instability at k>1 | Norm after every loop, QK-norm, nGPT fallback |
| Depth-1 backprop under-trains the shared block | Small k gains | Confirmed in M3 (k1→k4 −0.01). M4 uses full backprop; ~1.6× slower per token at 42M, so size M4 compute for it |
| Gains saturate after ~4 loops | Elastic depth story is thin | Cap k at 4, sell it as compute-for-quality |
| Small models show little k gain on knowledge tasks | Weak headline numbers | Lead with reasoning / code evals, where Dory saw biggest gains |
| Compute budget too small for 50–100B tokens | M4 slips or shrinks | Size the model to compute after M3 |
| Eval contamination | Misleading results | Decontaminate in LOOP-7 |

## Open questions

1. Compute: which GPUs, how many hours? This sets model size and token budget.
2. Data: which open corpora, and how much code / math / Hindi or other languages?
3. Final name.
4. Train with loops from step 0, or k=1 first and loops for the last ~25%? (M3 decides.)
5. Is this a research release, or does it feed into Scira later (e.g. a small on-device model)?
6. Open source from the start, or at release?
