# Introducing Kestrel

*How I built my own looped SLM, and how you can too.*

A kestrel is one of the smallest falcons in the world. It hunts by hovering in the wind, looping in place until it spots a mouse from fifty feet up.

That turned out to fit the model I built.

**Kestrel** is an open-weights looped vision-language **research artifact** built from an empty folder without external training frameworks — meant for studying looped depth, long context, and single-GPU training, not for production deployment. Instead of stacking dozens of tiny layers or settling for a shallow decoder, it runs a shared 6-layer recurrent core four times in a loop. You pay the weight cost of a small model, get the compute depth of 30 to 32 layers, stretch context to 256K tokens inside a few gigabytes of KV cache, and fit the whole thing in pocket-sized weights.

This post is the full build log. I started by training a 203.6M vision-language model (107.8M unique LM) from random weights on 24.3B tokens to prove every piece of the looped design, from early ablations where boring math beat clever ideas to a 766 GB TorchDynamo OOM bug and the moment I took the handcuffs off SigLIP 2.

Once that scratch run hit its data ceiling, I pushed the same codebase in two opposite directions: first folding SmolLM2-360M in half into Kestrel-185M and distilling it live from SmolLM2-1.7B, then throwing donors and teachers away altogether to train Kestrel-145M from scratch on 20B tokens of clean textbook data for about \$157. Every win, every bug, and the honest verdict from actually trying to chat with them are below.

---

## Why loop a tiny transformer?

Small language models hit a tight geometry problem. Say you have a budget of about 100M unique language parameters. If you build a standard 30-layer transformer, `d_model` shrinks so much that each attention head and MLP is starved. If you keep `d_model = 768` so hidden states stay wide, you only get 12 layers. That limits how many steps of reasoning the model can do before picking the next token.

Looped transformers (like Dory, Huginn, and Parcae) separate **parameter count** from **compute depth**. You keep a small set of unique layers, then run the middle block several times to refine the hidden state before predicting the next token.

Here is the whole Kestrel forward pass in one picture:

```mermaid
flowchart TD
    IMG["Input Image"] --> TILE["AnyRes Tiler (1 tile or global + up to 4 x 512x512 crops)"]
    TILE --> SIG["SigLIP 2 NaFlex (86.0M, 32x32 patches/tile)"]
    SIG --> SHUF["4x4 Pixel Shuffle (1024 -> 64 tokens/tile)"]
    SHUF --> PROJ["2-Layer GELU MLP Projector (9.8M -> 64..320 x 768)"]

    TXT["Input Tokens (vocab 32768)"] --> EMB["Token Embeddings (d = 768)"]
    PROJ -->|"scatter into image slots"| EMB

    EMB --> PRE["Prelude: 3 unique layers (2 SWA + 1 Full)"]
    PRE --> PNORM["prelude_norm (RMSNorm) -> x"]
    PNORM -->|"s_0 = x"| INJ["Additive Injection: u_t = inj_norm(s_{t-1} + x)"]

    INJ --> REC["Shared Recurrent Core: 6 layers (4 SWA + 2 Full) + k=1 LoRA Drafter (3.94 MB)"]
    REC --> ONORM["out_norm (RMSNorm) -> s_t"]
    ONORM -->|"loop k = 4 (or k = 1 draft)"| INJ

    ONORM -->|"after loop k"| CODA["Coda: 3 unique layers (2 SWA + 1 Full) + k=1 LoRA"]
    CODA --> FNORM["final_norm (RMSNorm)"]
    FNORM --> HEAD["Tied LM Head (logits over 32768 tokens)"]
```

Twelve unique layers in weights. Thirty layers of compute per forward pass:

$$\begin{aligned} L_{\text{eff}} &= N_{\text{pre}} + k \cdot N_{\text{rec}} + N_{\text{coda}} \\ &= 3 + 4 \times 6 + 3 = 30 \end{aligned}$$

The core uses $d_{\text{model}} = 768$, $n_{\text{heads}} = 12$, and $n_{\text{kv}} = 4$ (3:1 GQA, head size $d_h = 64$). Input and output embeddings are tied over a custom 32,768-token byte BPE tokenizer. SwiGLU MLPs round their hidden size up to a multiple of 64:

$$h = 64 \cdot \left\lceil \frac{\frac{8}{3}\,d_{\text{model}}}{64} \right\rceil = 2048$$

---

## The math (and the bugs hiding inside it)

### The loop recurrence and why `prelude_norm` saved the model

On each loop step $t \in \{1, \dots, k\}$, Kestrel adds the prelude output $x$ back into the loop state $s_{t-1}$. That way the shared block never forgets the raw input tokens after four passes:

$$\begin{aligned} x &= \mathrm{RMSNorm}_{\text{pre}}\!\bigl(P(E(\text{tokens}, \text{images}))\bigr) \\ s_0 &= x \end{aligned}$$

$$\begin{aligned} u_t &= \mathrm{RMSNorm}_{\text{inj}}(s_{t-1} + x) \\ s_t &= \mathrm{RMSNorm}_{\text{out}}\!\bigl(R(u_t)\bigr) \end{aligned}$$

$$\hat{y} = W_{\text{head}}\,\mathrm{RMSNorm}_{\text{final}}\!\bigl(C(s_k)\bigr)$$

That $\mathrm{RMSNorm}_{\text{pre}}$ looks like boilerplate until you remove it and check the norms.

In a pre-norm transformer, the residual stream grows with depth. Coming out of the 3-layer prelude $P$, $x$ sits well above RMS 1. Meanwhile, $s_{t-1}$ just left $\mathrm{RMSNorm}_{\text{out}}$ and sits at RMS $\approx 1$. If you add $s_{t-1} + x$ without normalizing $x$, the raw prelude drowns out the refined loop state. Every pass starts over from $x$ instead of building on $s_{t-1}$. Adding $\mathrm{RMSNorm}_{\text{pre}}$ puts both terms on the same scale.

To check that the shared block does real work on every pass instead of stalling out, the trainer logs `loop_norms` at every step: the mean L2 change $\|s_t - s_{t-1}\|_2$ for $t = 1, 2, 3, 4$. In Stage 3b, those values sit around `[38.7, 25.8, 59.7, 37.8]`. Every pass moves the hidden state by a clear margin. Loop 3 makes the biggest jump right before loop 4 polishes the state for the coda.

We initialize residual output projections ($W_O$ and $W_{\text{down}}$) using the **effective** depth $L_{\text{eff}} = 30$, not the unique layer count:

$$\sigma_{\text{resid}} = \frac{0.02}{\sqrt{2 L_{\text{eff}}}}$$

### Inside each layer: GQA, QK-Norm, and a sigmoid output gate

Running the same weights four times in a row makes attention logits drift more easily than in a standard transformer. Kestrel applies RMSNorm to queries and keys before RoPE, and gates the attention output with a learned sigmoid:

$$\begin{aligned} Q' &= \mathrm{RoPE}\!\bigl(\mathrm{RMSNorm}_Q(W_Q x)\bigr) \\ K' &= \mathrm{RoPE}\!\bigl(\mathrm{RMSNorm}_K(W_K x)\bigr) \\ V &= W_V x \end{aligned}$$

$$\mathrm{Attn}(x) = W_O \!\left(\mathrm{SDPA}(Q', K', V) \odot \sigma(W_g x)\right)$$

$$\mathrm{SwiGLU}(x) = W_{\text{down}}\!\bigl(\mathrm{SiLU}(W_a x) \odot W_b x\bigr)$$

### Hybrid attention and why 256K context costs only 2.6 GB of KV cache

In every block (prelude, recurrent core, coda), every 3rd layer uses full causal attention and the other two use sliding-window attention (SWA) with window $W = 1024$. Unrolled at $k = 4$, Kestrel's 30 effective layers follow a clean `SWA, SWA, Full` rhythm:

```mermaid
flowchart LR
    subgraph P["Prelude (3L)"]
        P1["L1: SWA 1024"] --> P2["L2: SWA 1024"] --> P3["L3: Full + YaRN"]
    end
    subgraph R["Recurrent Core x4 (24 eff. L)"]
        R1["R1-R2: SWA"] --> R3["R3: Full + YaRN"] --> R4["R4-R5: SWA"] --> R6["R6: Full + YaRN"]
    end
    subgraph C["Coda (3L)"]
        C1["C1: SWA 1024"] --> C2["C2: SWA 1024"] --> C3["C3: Full + YaRN"]
    end
    P --> R --> C
```

That gives **10 full-attention layers** and **20 sliding-window layers**. Now do the KV-cache arithmetic in BF16 (2 bytes per element, storing both $K$ and $V$):

$$\begin{aligned} \mathrm{KV}_{\text{bf16}}(L) &= 2 \cdot 2 \cdot n_{\text{kv}} \cdot d_h \\ &\quad \cdot \Bigl(N_{\text{full}} \cdot L + N_{\text{SWA}} \cdot \min(L, W)\Bigr) \end{aligned}$$

With $n_{\text{kv}} = 4$ and $d_h = 64$, one token in one layer costs $4 \times 4 \times 64 = 1{,}024$ bytes (1 KiB). Plug in $L = 262{,}144$ (full 256K context):

- 10 full-attention layers: $10 \times 262{,}144 \times 1\,\text{KiB} = 2.56\,\text{GiB}$
- 20 SWA layers (capped at $W = 1024$): $20 \times 1{,}024 \times 1\,\text{KiB} = 0.02\,\text{GiB}$
- **Total KV cache at 256K:** **2.58 GiB** (or **~1.3 GiB** in FP8 / Q8)

```chart-spec
id: kv-cache-256k
type: horizontal-bar
title: "KV Cache Size at Full 256K Context (30 Effective Layers)"
subtitle: "Why 2:1 sliding-window + GQA keeps 256K practical on a laptop"
x_axis: { label: "KV Cache Size (GiB)", min: 0, max: 25 }
y_axis: { label: "Attention Architecture" }
data:
  - label: "Standard 30L Full MHA (12 KV heads, BF16)"
    value: 23.04
    note: "Baseline without GQA or SWA"
  - label: "30L Full GQA (4 KV heads, BF16)"
    value: 7.68
    note: "GQA only (3x smaller)"
  - label: "Kestrel 2:1 Hybrid (10 Full + 20 SWA-1024, BF16)"
    value: 2.58
    highlight: true
    note: "2.56 GiB full + 0.02 GiB SWA"
  - label: "Kestrel 2:1 Hybrid (FP8 / Q8 KV)"
    value: 1.29
    highlight: true
    note: "Fits easily on phone or edge GPU"
```

That fits easily in laptop memory or on one consumer GPU with no SSD offloading.

For looped generation, Kestrel keeps **exact per-loop KV caches**. Each pass $t$ through the shared block writes the new token's $(K, V)$ into its own cache (`rec_0..rec_3`), so loop $t$ always attends over loop $t$'s own history. Cached decoding is bit-exact against full recomputation at every $k$ (verified in our unit tests across SWA boundaries), and the 2.58 GiB figure above already counts all 30 effective layers. An earlier version shared one cache across all four loops; that bug, and how we caught it, is further down.

### YaRN on full-attention layers only

SWA layers never look past 1,024 tokens, so their RoPE base stays at $\theta_{\text{swa}} = 10{,}000$ forever. Full-attention layers start at $\theta_{\text{full}} = 500{,}000$, and during Stage 2 apply YaRN with scale $s = L / L_0$ ($L_0 = 4096$).

For rotary pair $i \in \{0, \dots, d_h/2 - 1\}$ with base frequency $\omega_i = \theta_{\text{full}}^{-2i/d_h}$, we find the pair indices for $\beta_{\text{fast}} = 32$ and $\beta_{\text{slow}} = 1$ full rotations over $L_0$:

$$r(\beta) = \frac{d_h \ln\!\bigl(L_0 / (2\pi \beta)\bigr)}{2 \ln \theta_{\text{full}}}$$

$$\gamma_i = \mathrm{clip}\!\left(\frac{i - \lfloor r(\beta_{\text{fast}}) \rfloor}{\lceil r(\beta_{\text{slow}}) \rceil - \lfloor r(\beta_{\text{fast}}) \rfloor},\; 0,\; 1\right)$$

$$\begin{aligned} \omega_i^{\text{YaRN}} &= \gamma_i \frac{\omega_i}{s} + (1 - \gamma_i)\,\omega_i \\ m &= 0.1 \ln(s) + 1 \end{aligned}$$

High-frequency pairs (short local distances) stay unchanged so local grammar stays sharp. Low-frequency pairs stretch smoothly by $s$, and middle pairs ramp linearly. Folding the YaRN temperature $m$ into the cached $\cos$ and $\sin$ tables scales dot products by $m^2$ at zero extra cost.

*(A unit test caught a small bug early: clamp $\lceil r(\beta_{\text{slow}}) \rceil$ to $d_h/2 - 1$, not $d_h - 1$, because there are $d_h/2$ rotary pairs. Fixing that before Stage 2 kept the low-frequency tail exact.)*

### Vision tokenization: 1,024 patches down to 64 tokens per tile

SigLIP 2 NaFlex (`google/siglip2-base-patch16-naflex`, ~86.0M params with its unused pooling head removed) takes each $512 \times 512$ RGB tile normalized to $[-1, 1]$ and outputs $32 \times 32 = 1{,}024$ patch vectors of width 768.

Feeding 1,024 tokens per image into a 108M language model is slow and wastes context. Instead, Kestrel groups each $4 \times 4$ block of patches via pixel shuffle and passes it through a 2-layer GELU MLP:

$$\begin{aligned} (N, 32, 32, 768) &\xrightarrow{\text{pixel shuffle } r=4} (N, 64, 12{,}288) \\ &\xrightarrow{W_1 \in \mathbb{R}^{12288 \times 768}} \mathrm{GELU} \\ &\xrightarrow{W_2 \in \mathbb{R}^{768 \times 768}} (N, 64, 768) \end{aligned}$$

Normal images use one 64-token crop. High-res documents and charts use AnyRes tiling: a global view plus up to 4 detail tiles (`64` to `320` `<|image|>` slots, always masked out of the target loss with `ignore_index = -1`).

### WSD schedule and chunked cross-entropy

Every stage trains with a Warmup-Stable-Decay (WSD) schedule:

$$\eta(t) = \begin{cases} \eta_{\max} \cdot \dfrac{t + 1}{W_s} \\ \quad t < W_s \\[8pt] \eta_{\max} \\ \quad W_s \le t < T_{\text{dec}} \\[8pt] \eta_{\max} \left(f_{\min} + (1 - f_{\min}) \cdot \dfrac{T - t}{T - T_{\text{dec}}}\right) \\ \quad T_{\text{dec}} \le t \le T \end{cases}$$

Whenever $B \cdot T > 8{,}192$ tokens (every step in Stage 2 from 16K to 256K), Kestrel never allocates the full $(B \cdot T \times 32{,}768)$ float32 logit matrix. `_chunked_loss` computes cross-entropy in checkpointed 4,096-token chunks, saving over 32 GB of peak VRAM at 256K.

---

## Early ablations: making loops earn their keep

Before spending 18B tokens on a hunch, I ran a 6-arm ablation (`M3d`) at **41.4M unique parameters**. Every arm trained on the exact same 2B tokens (`seq=2048`, `window=512`, 7,629 steps, 16 decontaminated domains) and ran on an 8-task cloze suite (HellaSwag, ARC-Easy, ARC-Challenge, WinoGrande, OpenBookQA, BoolQ, CommonsenseQA, MMLU; 500 items per task).

Two baselines framed the test:
- **Floor:** `B_unsh8` — an unshared 8-layer model with the **same parameter count** (41.4M).
- **Ceiling:** `D_unsh18` — an unshared 18-layer model with about the **same FLOPs** (72.2M, 74% more parameters).

| Arm | Unique params | Eff. layers | Recipe | Val@k1 | Val@k2 | Val@k4 | Delta vs `B_unsh8` | Gap to `D_unsh18` closed | Bench@k4 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `B_unsh8` | 41.4M | 8 | Unshared 8L (param-matched) | 2.7614 | — | — | 0.0000 | 0% | 34.33% |
| `Q_k4mix` | 41.4M | 18 | `add`, $k \sim [1,1,0,8]$, lr `1.5e-3` | 2.8235 | 2.7323 | 2.7003 | -0.0611 | 42.5% | 33.35% |
| `N_depth_k4mix` | 41.4M | 18 | `depth`, $k \sim [1,1,0,8]$, lr `1.5e-3` | 2.8178 | 2.7357 | 2.6942 | -0.0672 | 46.8% | 33.98% |
| `Q_k4mix_lr3e3` | 41.4M | 18 | `add`, $k \sim [1,1,0,8]$, lr `3e-3` | 2.8185 | 2.7246 | 2.6930 | -0.0684 | 47.6% | 34.55% |
| **`P_fixed4`** | **41.4M** | **20** | **`add`, fixed $k=4$, lr `1.5e-3`** | 3.7463 | 3.7289 | **2.6718** | **-0.0896** | **62.4%** | **35.58%** |
| `D_unsh18` | 72.2M | 18 | Unshared 18L (FLOP-matched) | 2.6177 | — | — | -0.1437 | 100% | 35.73% |

```chart-spec
id: m3d-ablation-scatter
type: scatter
title: "M3d Ablation: Validation Loss vs Unique Parameters (2B Tokens)"
subtitle: "41.4M looped P_fixed4 closes 62.4% of the loss gap to 72.2M unshared D_unsh18"
x_axis: { label: "Unique Parameters (M)", min: 35, max: 78 }
y_axis: { label: "Validation Loss at k=4 (lower is better)", min: 2.60, max: 2.78, invert: true }
reference_lines:
  - axis: y
    value: 2.7614
    label: "41.4M unshared floor (B_unsh8)"
    style: dashed
  - axis: y
    value: 2.6177
    label: "72.2M unshared ceiling (D_unsh18)"
    style: dashed
points:
  - { label: "B_unsh8 (8L unshared)", x: 41.4, y: 2.7614, bench: 34.33, group: "Unshared Baseline" }
  - { label: "Q_k4mix (add, lr 1.5e-3)", x: 41.4, y: 2.7003, bench: 33.35, group: "Looped Elastic" }
  - { label: "N_depth_k4mix (depth attn)", x: 41.4, y: 2.6942, bench: 33.98, group: "Looped Elastic" }
  - { label: "Q_k4mix_lr3e3 (add, lr 3e-3)", x: 41.4, y: 2.6930, bench: 34.55, group: "Looped Elastic" }
  - { label: "P_fixed4 (add, fixed k=4)", x: 41.4, y: 2.6718, bench: 35.58, group: "Looped Fixed (Winner)", highlight: true }
  - { label: "D_unsh18 (18L unshared)", x: 72.2, y: 2.6177, bench: 35.73, group: "Unshared Ceiling" }
annotations:
  - target: "P_fixed4 (add, fixed k=4)"
    text: "62.4% of gap closed | 35.58% vs 35.73% bench"
```

A few results surprised me:

1. **Looping beat the parameter-matched baseline everywhere.** Every looped 41.4M arm beat `B_unsh8` on all 16/16 domains, by 0.061 to 0.090 nats.
2. **`P_fixed4` almost caught a model 74% larger.** With the same 41.4M weights as `B_unsh8`, fixed $k=4$ closed **62.4%** of the loss gap to 72.2M `D_unsh18` and landed within **0.15 points** on the 8-task benchmark (`35.58%` vs `35.73%`). It even beat `D_unsh18` on HellaSwag (`30.2` vs `29.0`), WinoGrande (`51.4` vs `51.0`), OpenBookQA (`28.8` vs `27.8`), and MMLU (`28.0` vs `26.8`).
3. **Boring beat clever.** I was rooting for `N_depth_k4mix` (learned softmax attention over past loop states, inspired by ARLoop). It beat `Q_k4mix` by 0.0061 nats at the same LR, but it ran ~10% slower. Turning the LR up to `3e-3` on plain additive injection (`Q_k4mix_lr3e3`) beat it outright (`2.6930` vs `2.6942`, +0.57 bench points, 10% faster). The simpler equation won.
4. **The trade-off of fixed $k=4$.** Look at `P_fixed4` at $k=1$ (`3.7463`) and $k=2$ (`3.7289`). Training only at $k=4$ specializes the model for a 4-loop path. You give up zero-shot early exit (and LoopCD contrastive decoding, $z' = z_k + w(z_k - z_1)$, which needs a clean $k=1$ output). For Kestrel, I chose peak $k=4$ quality: `fixed-k 4`, `bptt 4` (full gradients through all 4 loops), and `add` + `prelude_norm`.

---

## The four-stage training pipeline

With the loop recipe picked, Kestrel trained in four stages. Each stage loads the previous checkpoint with a fresh optimizer and schedule:

```mermaid
flowchart LR
    S0["M3d Ablation (41.4M, 2B x 6 arms)"] --> S1["Stage 1: 4K Pretrain + WSD Anneal (18.0B tok, 107.8M)"]
    S1 --> S2["Stage 2a-2d: Long Context 16K -> 256K (2.9B tok, YaRN s=64)"]
    S2 --> S3["Stage 3a-3b: SigLIP 2 Align + Joint Unfrozen (2.5B tok, 203.6M)"]
    S3 --> S4["Stage 4a-4b: Hybrid Reasoning, Tool & AnyRes SFT (0.56B tok)"]
    S4 --> S4cd["Stage 4c-4d: High-Res OCR/Chart + 16K SWE Traces (0.35B tok) & 50/50 Soup"]
    S4cd --> S5["Stage 5: Verifiable GRPO RLVR + k=1 LoRA Drafter (3.94 MB)"]
```

### Data hygiene before token #1

Small models memorize garbage fast, so the data pipeline (`kestrel/data/prep.py` and `vision_prep.py`) enforces three guardrails:
- **13-gram decontamination** against every evaluation benchmark (`evalgrams.npy`) on both text and vision captions/QAs.
- **Special-token sanitization** during raw-text tokenization so literal strings like `<|endoftext|>` or `<|image|>` inside scraped web pages or code files never turn into real control tokens.
- **Exact deduplication** across text shards and across all 11 vision sources via 64-bit blake2b image hashes.

---

## Stage 1: 18B tokens at 4K context

Stage 1 scaled the model to **107,764,224 unique parameters** (`d_model=768`, 3+6+3, `full_attn_every=3`) and ran 34,332 steps at 524,288 tokens/step (`seq=4096`, `lr=2e-3`, 300-step warmup, 20% linear WSD decay starting at step 27,465).

The pretrain mix spanned 26 text sources: web (FineWeb-Edu, DCLM, Ultra-FineWeb, FinePDFs-Edu), code (Stack v2 / StarCoder), math (FineMath, MegaMath, SmolTalk/OpenWebMath), Wikipedia, Cosmopedia, Hindi/Sangraha, and agentic tool/terminal/SWE traces.

### Watching the WSD cliff happen in real time

| Step | Tokens | Phase | `all@k4` | `fwedu-hq` | `code` | `finemath` | 8-task bench |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1,000 | 0.52B | Pretrain | 2.8541 | 3.6226 | 2.7759 | 2.6640 | — |
| 5,000 | 2.62B | Pretrain | 2.3042 | 2.9968 | 2.1399 | 2.0784 | 35.08% |
| 10,000 | 5.24B | Pretrain | 2.2084 | 2.9321 | 1.9069 | 1.9305 | 36.77% |
| 20,000 | 10.49B | Pretrain | 2.1660 | 2.8887 | 1.9775 | 1.8828 | 37.92% |
| 27,000 | 14.16B | End plateau | 2.1429 | 2.8550 | 1.9622 | 1.8836 | 38.15% |
| 28,000 | 14.68B | Anneal | 1.8362 | 2.8798 | 1.9161 | 1.8495 | — |
| **34,332** | **18.00B** | **Final** | **1.6510** | **2.6462** | **1.6373** | **1.7342** | **38.45%** |

```chart-spec
id: stage1-wsd-curve
type: dual-axis-line
title: "Stage 1 (18B Tokens @ 4K): Validation Loss & 8-Task Benchmark"
subtitle: "Plateau stability followed by the sharp WSD decay + anneal-mix cliff at 14.4B tokens"
x_axis: { label: "Tokens Seen (Billions)", min: 0, max: 18.2 }
y_axis_left: { label: "Validation Loss (all@k4, lower is better)", min: 1.55, max: 2.95 }
y_axis_right: { label: "8-Task Bench avg@k4 (%)", min: 33.5, max: 39.5 }
annotations:
  - axis: x
    value: 14.40
    label: "Step 27,465: WSD Decay + Anneal Mix ON"
    style: dashed
series:
  - name: "Val Loss (all@k4)"
    axis: left
    points:
      - [0.52, 2.8541]
      - [1.05, 2.5226]
      - [1.57, 2.3940]
      - [2.10, 2.3372]
      - [2.62, 2.3042]
      - [3.67, 2.2641]
      - [5.24, 2.2084]
      - [7.86, 2.1850]
      - [10.49, 2.1660]
      - [13.11, 2.1630]
      - [14.16, 2.1429]
      - [14.68, 1.8362]
      - [15.20, 1.8023]
      - [15.73, 1.7688]
      - [16.25, 1.7365]
      - [16.78, 1.7100]
      - [17.30, 1.6814]
      - [17.83, 1.6571]
      - [18.00, 1.6510]
  - name: "8-Task Bench (avg@k4 %)"
    axis: right
    points:
      - [1.31, 34.27]
      - [2.62, 35.08]
      - [3.93, 36.08]
      - [5.24, 36.77]
      - [6.55, 37.17]
      - [7.86, 37.02]
      - [9.18, 37.55]
      - [10.49, 37.92]
      - [11.80, 37.98]
      - [13.11, 38.05]
      - [14.42, 38.15]
      - [15.73, 37.73]
      - [17.04, 37.50]
      - [18.00, 38.45]
```

Watching a WSD plateau up close is tense. Between step 15,000 (`2.1850`) and step 27,000 (`2.1429`), twelve thousand steps pass and the loss moves by only 0.04 nats while the learning rate stays pinned at `2e-3`. Then step 27,465 hits. The learning rate starts dropping to zero, the anneal mix turns on, and the loss falls off a cliff: **2.1429 -> 1.8362 -> 1.7100 -> 1.6510**.

Final Stage 1 scores (500 items/task, `k=4`): BoolQ 56.0%, WinoGrande 52.4%, ARC-Easy 49.4%, HellaSwag 35.8%, CommonsenseQA 31.6%, OpenBookQA 30.0%, MMLU 27.8%, ARC-Challenge 24.6% (**38.45%** average).

---

## Stage 2: stretching 4K out to 256K (64x)

Jumping a 4K model straight to 256K breaks attention. Instead, Stage 2 stepped through four lengths (`16K -> 64K -> 128K -> 256K`) over 2.9B tokens, raising YaRN scale at each hop.

Every stage used `DocMix` and FlexAttention document masking:
- Long documents (books, arXiv papers, long PDFs, SWE traces, 16K–128K web/code splits) stream in order across windows so a 128K book is read front to back instead of chopped up.
- Short documents pack into the leftover space. Segment IDs block cross-document attention and mask boundary targets (`y[seg_i != seg_{i+1}] = -1`).
- Every stage kept a **40% long / 60% short anneal replay** mix.

| Stage | Context | YaRN $s$ | Tokens | LR schedule | Final `all@k4` | `books@k4` | `lm128k@k4` | 8-task bench (peak / final) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Stage 1 | 4,096 | 1 | 18.0B | `2e-3 -> 0` | 1.6510 | — | — | 38.45% / 38.45% |
| Stage 2a | 16,384 | 4 | 1.0B | `3e-4 -> 9e-5` | 1.7753 | 3.1117 | 2.7596 | 38.92% / 38.40% |
| Stage 2b | 65,536 | 16 | 0.8B | `1.5e-4 -> 4.5e-5` | 1.7202 | 2.8911 | 2.6188 | **39.25%** / **39.25%** |
| Stage 2c | 131,072 | 32 | 0.7B | `8e-5 -> 0` | **1.6766** | 3.1559 | **2.5828** | 39.05% / 38.75% |
| Stage 2d | 262,144 | 64 | 0.4B | `5e-5 -> 0` | 1.6948 | **2.7293** | 2.6172 | 39.20% / 38.83% |

```chart-spec
id: stage2-context-scaling
type: combo-bar-line
title: "64x Context Extension (4K -> 256K): Short-Context Bench & Long-Doc Loss"
subtitle: "60% anneal replay kept 8-task reasoning above Stage 1 while books@k4 fell to 2.729 at 256K"
x_axis: { label: "Training Stage (Context Length)", categories: ["4K (S1)", "16K (2a)", "64K (2b)", "128K (2c)", "256K (2d)"] }
y_axis_left: { label: "8-Task Bench avg@k4 (%)", min: 37.5, max: 40.0 }
y_axis_right: { label: "Long-Doc Val Loss (lower is better)", min: 2.4, max: 3.3 }
reference_lines:
  - axis: left
    value: 38.45
    label: "Stage 1 baseline (38.45%)"
    style: dashed
series:
  - name: "8-Task Bench Final (%)"
    kind: line
    axis: left
    values: [38.45, 38.40, 39.25, 38.75, 38.83]
  - name: "8-Task Bench Peak (%)"
    kind: scatter
    axis: left
    values: [38.45, 38.92, 39.25, 39.05, 39.20]
  - name: "books@k4 val loss"
    kind: bar
    axis: right
    values: [null, 3.1117, 2.8911, 3.1559, 2.7293]
  - name: "lm128k@k4 val loss"
    kind: bar
    axis: right
    values: [null, 2.7596, 2.6188, 2.5828, 2.6172]
```

*(Note: Stage 2's `all@k4` averages all 36 splits including the 10 long-context splits evaluated at each stage's native sequence length, whereas Stage 1's `1.6510` is over the 26 short-context splits at 4K.)*

Two things stood out here. First, stretching to 256K did not hurt short-context scores — it pushed the 8-task benchmark *above* Stage 1, peaking at **39.25%** at 64K and ending at **38.83%** at 256K (+0.38 points). Second, long-book loss dropped at 256K (`books@k4`: `3.1559` at 128K down to `2.7293` at 256K). The 10 full-attention layers were using the extra context.

### Pre-SFT needle-in-a-haystack scores

Testing a raw base model on RULER NIAH and HELMET JSON-KV is blunt: base models want to keep writing instead of outputting a bare 7-digit key. Even so, it is a good sanity check before SFT:

- `ruler_niah_single_1`: **65.0%** at 64K (Stage 2c, $n=20$) and **66.7%** at 64K (Stage 2d, $n=15$); **20.0%** at 128K on both checkpoints; **0.0%** at 256K pre-SFT.
- `ruler_niah_single_2`: **15.0%–20.0%** at 4K, **20.0%** at 16K (2c), **10.0%** at 128K (2c).

Perplexity at 256K is already low (`1.6948`). The model reads across 256K tokens, but exact-key extraction needs instruction formatting from Stage 4 SFT.

### The 766.71 GiB OOM detective story

My favorite systems bug of the project hit the first time I ran 128K inference on Stage 2c. A 108M model (215 MB in BF16) tried to allocate **766.71 GiB of VRAM** for one prompt. That is ten H100s' worth of memory for a model small enough for a watch.

Tracing found three bugs piled on top of each other:

1. **`generate()` was missing `@torch.no_grad()`.** Prefill kept autograd graphs alive and clashed with inner helpers that did use `@torch.no_grad()`.
2. **TorchDynamo fell back silently.** Our FlexAttention wrapper compiled `torch.compile(flex_attention, dynamic=False)` once. During training every batch has exact length `T = 131072`, so one kernel handles everything. During eval, every prompt has a slightly different length (`130842`, `130911`, `131004`...). After prompt #8, TorchDynamo hit `recompile_limit = 8` and fell back to eager attention, allocating a dense $131{,}072 \times 131{,}072$ attention matrix.
3. **Unneeded prefill masks.** `generate()` passed an all-zero `seg` tensor into prefill. That forced full-attention layers through FlexAttention instead of FlashAttention2 SDPA.

```mermaid
flowchart LR
    A["Variable prompt length T (up to 256K)"] --> B{"Layer type?"}
    B -->|"Full attention (10L)"| C["FlashAttention2 SDPA (is_causal=True, zero recompile)"]
    B -->|"SWA 1024 (20L)"| D["Right-pad T to power-of-2 P = 2^ceil(log2 T)"]
    D --> E["Compiled FlexAttention eval cache (<=8 kernels total)"]
    E --> F["Slice [:, :, :T] -> 256K prefill in ~9s @ 21.4 GB"]
```

Splitting the FlexAttention compile cache into `"train"` and `"eval"`, decorating `generate()` with `@torch.no_grad()`, letting full-attention prefill take the FlashAttention SDPA fast path, and power-of-2 bucketing SWA prefill lengths fixed all three in ~20 lines of code:

- **4K prompt:** `0.15 s` at `0.86 GB` VRAM
- **128K prompt:** `4.69 s` at `8.45 GB` VRAM
- **256K prompt:** `~9 s` at `21.4 GB` VRAM (down from 766.71 GiB OOM)

```chart-spec
id: inference-oom-fix
type: bar
title: "Long-Context Inference Peak VRAM: Before vs After Fix (Log Scale)"
subtitle: "Fixing no_grad + power-of-2 SWA bucketing cut 128K memory by ~90x and unlocked 256K"
x_axis: { label: "Prompt Length / Configuration" }
y_axis: { label: "Peak VRAM (GB, log scale)", scale: log, min: 0.5, max: 1000 }
data:
  - { label: "128K Before Fix (eager OOM)", value: 766.71, color: danger, note: "OOM crash (recompiles > 8)" }
  - { label: "4K After Fix", value: 0.86, note: "0.15 s / prompt" }
  - { label: "128K After Fix", value: 8.45, highlight: true, note: "4.69 s / prompt (~90x lower VRAM)" }
  - { label: "256K After Fix", value: 21.40, highlight: true, note: "~9 s / prompt" }
```

---

## Stage 3: giving Kestrel eyes with SigLIP 2

Stage 3 starts directly from the Stage 2d 256K checkpoint (keeping `--rope-full 500000 --yarn 64 --yarn-orig 4096` so the 256K RoPE geometry stays intact) and bolts on `google/siglip2-base-patch16-naflex` plus the pixel-shuffle MLP projector (`107.8M -> 203.6M` params).

### Curating 1,016,089 deduplicated vision samples

Every vision shard was filtered to allowlisted subsets, 13-gram decontaminated against all text benchmarks, and deduplicated across sources by exact blake2b image hash (removing 8,455 exact duplicate image rows):

- **Natural captions & mixed multimodal web/docs:** `blip3o` (280K), `dcvlm` (55K, allowlisted subsets), `docmatix` (18K).
- **Dense OCR, math formulas, charts, code, documents, and UI grounding (FineVision):** `SynthFormulaNet` (333K), `latexformulas` (184K), `Unichart` (65K), `SynthChartNet` (56K), `SynthCodeNet` (16K), `aguvis-stage-1` (3.9K), `DoclingMatix` (2.6K), `rendered_text` (1.7K).

### Stage 3a: frozen SigLIP 2 projector alignment (0.5B tokens)

First, SigLIP 2 stays frozen so random projector gradients do not scramble pretrained visual features. The projector and looped LM train on a 50% vision / 50% text replay mix for 0.5B tokens (953 steps, `lr=2e-4 -> 6e-5`, 25% cooldown).

| Step | `all@k4` (text) | `img@k4` (vision) | `SynthFormula` | `latexformulas` | `SynthChart` | `Unichart` | `blip3o` | `dcvlm` | `rendered_text` | 8-task bench |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 1.8712 | 1.5061 | 0.6056 | 1.2951 | 0.7501 | 1.1478 | 1.6606 | 2.6723 | 3.2899 | — |
| 500 | — | — | — | — | — | — | — | — | — | 38.45% |
| 600 | 1.8755 | 1.4538 | 0.4882 | 1.1494 | 0.6717 | 0.9822 | 1.5662 | 2.6357 | 3.4104 | — |
| 900 | 1.8683 | 1.4474 | 0.4374 | 1.0624 | 0.6222 | 0.8781 | 1.5966 | 2.6159 | 3.5677 | — |
| **953** | **1.8680** | **1.4419** | **0.4315** | **1.0547** | **0.6170** | **0.9109** | **1.5061** | **2.6135** | **3.5669** | **38.45%** |

Stage 3a did exactly what an alignment warmup is supposed to do: `img@k4` dropped steadily from `1.5061` to `1.4419`, and the 8-task text benchmark finished at **38.45%** (matching Stage 1 down to the second decimal place).

Look closely at the rightmost vision column, though: `rendered_text` (dense OCR) actually drifted *up* from `3.29` to `3.57`. A frozen contrastive ViT is great at recognizing "this is a bar chart" or "this is a cat", but it discards fine-grained character geometry that OCR needs.

### Stage 3b: taking the handcuffs off (unfrozen SigLIP 2, 2.0B tokens)

Stage 3b unfreezes all 86M parameters of SigLIP 2 and trains the entire 203.6M VLM end-to-end on a 30% vision / 70% text replay mix for 2.0B tokens (3,814 steps, `lr=1e-4 -> 0`, 100-step warmup, 25% linear decay).

Here is what happened the instant SigLIP 2 was allowed to learn all the way through the final cooldown at step 3,814:

| Step | `all@k4` (text) | `img@k4` (vision) | SynthFormula | LaTeXFormulas | SynthChart | Dense OCR | 8-task bench |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3a final | 1.8680 | 1.4419 | 0.4315 | 1.0547 | 0.6170 | 3.5669 | 38.45% |
| 500 | 1.8722 | 1.3637 | 0.2733 | 0.6429 | 0.5419 | 3.4479 | — |
| 2,000 | 1.8571 | 1.3322 | 0.1366 | 0.3674 | 0.4193 | 3.4479 | **38.88%** |
| 3,500 | **1.8475** | 1.2912 | 0.0920 | 0.2848 | 0.3424 | 3.3958 | — |
| **3,814**\* | 1.8653 | **1.1775** | **0.0830** | **0.2700** | **0.2630** | 3.4136 | **38.67%** |

*\*Note: steps 500–3,500 evaluated validation splits at `eval_micro=4` (8 sequences/split), while the final 214 steps resumed at `eval_micro=1` (2 sequences/split), which adds small-sample variance to the step-3,814 val splits (`dcvlm`, `all@k4`). The 8-task downstream benchmark (`38.67%`) is evaluated on the full fixed 500-item-per-task suite and is unaffected.*

```chart-spec
id: stage3-vision-unfreeze
type: multi-line
title: "Stage 3a (Frozen SigLIP 2) vs Stage 3b (Unfrozen End-to-End)"
subtitle: "Unfreezing SigLIP 2 broke the OCR/formula ceiling while text bench peaked at 38.88% and closed at 38.67%"
x_axis: { label: "Cumulative Stage 3 Steps", categories: ["3a:300", "3a:600", "3a:900", "3a:953", "3b:500", "3b:1000", "3b:1500", "3b:2000", "3b:2500", "3b:3000", "3b:3500", "3b:3814"] }
y_axis: { label: "Validation Cross-Entropy Loss (lower is better)", min: 0.0, max: 3.7 }
annotations:
  - axis: x
    category: "3a:953"
    label: "Unfreeze SigLIP 2 (Stage 3b start)"
    style: dashed
  - axis: x
    category: "3b:3000"
    label: "WSD Cooldown (step 2,860 -> 3,814)"
    style: dashed
series:
  - { name: "img@k4 (11-source mean)", values: [1.5061, 1.4538, 1.4474, 1.4419, 1.3637, 1.3320, 1.3137, 1.3322, 1.2968, 1.2966, 1.2912, 1.1775], stroke: bold }
  - { name: "latexformulas", values: [1.2951, 1.1494, 1.0624, 1.0547, 0.6429, 0.4613, 0.3965, 0.3674, 0.3321, 0.3158, 0.2848, 0.2700] }
  - { name: "SynthFormulaNet", values: [0.6056, 0.4882, 0.4374, 0.4315, 0.2733, 0.1824, 0.1521, 0.1366, 0.1221, 0.1133, 0.0920, 0.0830] }
  - { name: "SynthChartNet", values: [0.7501, 0.6717, 0.6222, 0.6170, 0.5419, 0.4911, 0.4546, 0.4193, 0.4032, 0.3741, 0.3424, 0.2630] }
  - { name: "docmatix", values: [1.9199, 1.7975, 1.7669, 1.7476, 1.7096, 1.6962, 1.6839, 1.6724, 1.6601, 1.6569, 1.6358, 1.6044] }
  - { name: "rendered_text (dense OCR)", values: [3.2899, 3.4104, 3.5677, 3.5669, 3.4479, 3.4335, 3.4077, 3.4479, 3.3668, 3.3839, 3.3958, 3.4136], style: dotted }
```

That drop at step 500 was immediate and kept going through WSD cooldown (`step 2,860 -> 3,814`):
- Once SigLIP 2 could adapt its patch features, structured visual domains plunged. `SynthFormulaNet` fell **81%** from Stage 3a (`0.4315 -> 0.0830`), `latexformulas` fell **74%** (`1.0547 -> 0.2700`), and `SynthChartNet` fell **57%** (`0.6170 -> 0.2630`). `blip3o` fell to `1.1984` (step 3,500) / `1.2184` (final), and `docmatix` dropped on every eval (`1.7476 -> 1.6044`).
- Dense OCR (`rendered_text`) broke out of its frozen stall right away, hitting `3.3668` at step 2,500 (`-0.20` nats below Stage 3a).
- With 70% text replay on every step, text loss hit `1.8475` at step 3,500. The 8-task benchmark peaked at **38.88%** (step 2,000) and closed at **38.67%** (step 3,814, with `mmlu` reaching a new high of **29.0%**, `arc_easy 51.4%`, `winogrande 51.0%`, `boolq 56.4%`, `hellaswag 35.2%`, `commonsense_qa 32.6%`, `openbookqa 29.4%`, `arc_challenge 24.4%`). Zero text forgetting after 2.5B multimodal tokens.

---

## Stage 4: teaching Kestrel to chat, reason on demand, and use tools

Stage 3b gave Kestrel 256K context and unfrozen SigLIP 2 eyes, but it was still a completion model. Stage 4 turns it into an assistant with **controllable reasoning effort (`none`, `low`, `medium`, `high`)**, direct replies, VQA, and OpenAI-style tool calling.

### Four reasoning efforts with zero tokenizer surgery

Instead of resizing embeddings or adding new tokens after pretraining, Kestrel puts one control line at the top of `<|im_start|>system`:

```text
<|im_start|>system
Reasoning: medium
<tools>
{"name": "calculator", "parameters": {"expression": "string"}}
</tools><|im_end|>
<|im_start|>user
What is 17 * 23?<|im_end|>
<|im_start|>assistant
<think>
17 * 20 = 340, and 17 * 3 = 51. 340 + 51 = 391.
</think>
391<|im_end|>
```

Every SFT conversation in `kestrel/data/prep.py` is automatically classified into one of four effort buckets based on the real character length of its `<think>...</think>` blocks (and any sample with an unclosed or malformed `<think>` tag is dropped before training):

| Effort level | System tag | Calibration rule (training) | Default inference think budget | Target behavior |
|---|---|---|---:|---|
| **Non-reasoning** | `Reasoning: none` | No `<think>` block (direct replies + all Vision SFT) | 0 tok | Immediate answer, zero thinking overhead |
| **Low** | `Reasoning: low` | `<think>` $\le 1{,}000$ chars ($\approx \le 250$ tok) | 256 tok | Short sanity-check trace then answer |
| **Medium** | `Reasoning: medium` | `<think>` $1{,}001\text{–}3{,}500$ chars ($\approx 250\text{–}900$ tok) | 1,024 tok | Multi-step math, code, and tool planning |
| **High** | `Reasoning: high` | `<think>` $> 3{,}500$ chars ($\approx > 900$ tok) | 3,072 tok | Deep chain-of-thought on hard problems |

At inference time (`kestrel/cli/chat.py`), `--reasoning none` skips `<think>`, while `low`, `medium`, and `high` inject `\n</think>\n` if the model runs past its budget. Because Kestrel is looped, you get two separate knobs: **explicit thinking tokens** (`--reasoning`) and **latent depth** (`--k 1..4`).

### Assistant-only masking across a 4-pillar SFT mix

Stage 4 trained for **0.5B tokens** (953 steps, `batch=128`, `seq=4096`, `lr=5e-5 -> 0`, 50-step warmup, 50% linear decay, `wd=0.05`) from the Stage 3b checkpoint. Both `ChatMix` (20 open-licensed text and tool sets) and `VisionMix` (`--vision-assistant-only`, 9 OCR, chart, UI, and VQA sets — raw `blip3o` captions dropped) pack whole conversations per 4K sequence with FlexAttention masks. Loss is masked to `y = -1` everywhere outside `<|im_start|>assistant\n ... <|im_end|>`:

```mermaid
flowchart LR
    P1["Hybrid Chat, Math & Code (35%) — SmolTalk2 think + no_think, Nemotron-v1"] --> MIX["Deterministic Micro-Step Router (batch=128, seq=4096, FlexAttention seg)"]
    P2["Agentic Tool-Use & Terminal (30%) — Nemotron-Agentic-v2, When2Call, SmolAgents, Hermes"] --> MIX
    P3["Multimodal Vision SFT (30%) — Docmatix + 8 FineVision OCR/Chart/UI sets (Reasoning: none)"] --> MIX
    P4["Base Text Anchor (5%) — Stage 1+2 replay"] --> MIX
    MIX --> MASK["Assistant-Only Loss Mask (system, user, image, tool outputs -> y = -1)"]
    MASK --> K["Kestrel 203.6M (unfrozen SigLIP 2, k=4)"]
```

```chart-spec
id: stage4-sft-mix
type: horizontal-stacked-bar
title: "Stage 4a SFT Token Mix (0.5B Tokens, 953 Steps)"
subtitle: "65% hybrid reasoning/chat/tool text (ChatMix) + 30% multimodal instruction SFT (VisionMix) + 5% base anchor"
x_axis: { label: "Share of Training Micro-Steps (%)", min: 0, max: 100 }
bars:
  - label: "Stage 4 Mix"
    segments:
      - { name: "Hybrid Chat / Math / Code (think + no_think)", value: 35 }
      - { name: "Agentic Tool-Use & Terminal (incl. When2Call)", value: 30 }
      - { name: "Multimodal VQA / OCR / Chart / UI (assistant-only)", value: 30 }
      - { name: "Base Text Replay Anchor", value: 5 }
```

### Stage 4 results: sharper reasoning and zero forgetting

Across all 65 Stage 4 validation splits, hybrid reasoning and tool-use loss fell cleanly from step 0 through final cooldown at step 953 — and instead of dragging down general knowledge, the 8-task benchmark *rose* past both Stage 1 (`38.45%`) and Stage 3b (`38.67%`):

| Step | `sft@k4` (20-src) | `When2Call` | `Nemotron math` | `SmolTalk think` | `SmolAgents think` | `img@k4` (9-src) | `all@k4` (base) | 8-task bench |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (3b init) | 1.6136 | 2.4760 | 1.2745 | 2.0614 | 1.7490 | 1.3552 | 1.8473 | 38.67% |
| 250 | 1.3369 | 0.7453 | 1.1377 | 1.5993 | 1.2009 | 1.4662 | 1.8646 | — |
| 500 | 1.3124 | 0.6693 | 1.1145 | 1.5435 | 1.1997 | 1.4822 | 1.8706 | **38.92%** |
| 750 | 1.3062 | 0.6386 | 1.0991 | 1.5188 | 1.1843 | 1.4765 | 1.8723 | — |
| **953 (final)** | **1.3058** | **0.6294** | **1.0971** | **1.5136** | **1.1796** | **1.4740** | 1.8728 | **38.82%** |

```chart-spec
id: stage4-sft-curve
type: multi-line
title: "Stage 4a + 4b AnyRes SFT Progression (0.56B Tokens Total)"
subtitle: "sft@k4 fell to 1.2708 and img@k4 dropped to 1.3916 under AnyRes 4-tile while 8-task bench closed at 38.88%"
x_axis: { label: "Stage 4 Checkpoint", categories: ["0 (3b)", "250", "500", "750", "953 (4a)", "+60 (4b)", "+114 (4b)"] }
y_axis: { label: "Validation Loss (nats, lower is better)", min: 0.5, max: 2.6 }
annotations:
  - axis: x
    category: "953 (4a)"
    label: "Stage 4b AnyRes (--anyres-tiles 4)"
    style: dashed
series:
  - { name: "sft@k4 (20-source mean)", values: [1.6136, 1.3369, 1.3124, 1.3062, 1.3058, 1.2710, 1.2708], stroke: bold }
  - { name: "img@k4 (9-source vision SFT)", values: [1.3552, 1.4662, 1.4822, 1.4765, 1.4740, 1.3889, 1.3916], stroke: bold }
  - { name: "When2Call (tool vs abstain)", values: [2.4760, 0.7453, 0.6693, 0.6386, 0.6294, 0.6442, 0.6447] }
  - { name: "all@k4 (36-source base anchor)", values: [1.8473, 1.8646, 1.8706, 1.8723, 1.8728, 1.8708, 1.8705], style: dotted }
```

Three downstream tasks hit new all-time highs at step 953: **ARC-Easy 51.8%**, **ARC-Challenge 26.8%**, and **HellaSwag 36.8%** (plus BoolQ **58.6%** at step 500 / **57.8%** final).

### High-resolution multi-tile vision (Stage 4b AnyRes)

One `512 x 512` crop works fine for natural photos and simple diagrams. Dense multi-column documents and tiny chart labels blur when shrunk into a single square. Stage 4b adds dynamic multi-tile resolution (`AnyRes`) without changing the model architecture.

`tile_image()` in `kestrel/model/vision.py` keeps normal images at 1 tile (64 visual tokens). High-res documents and charts split into `[global_512, tile_1..N]` (up to 5 tiles / 320 tokens, matching aspect ratio) using Kestrel's existing multi-image `<|image|>` scatter. A short 114-step pass (0.06B tokens, `--anyres-tiles 4`, 65% AnyRes vision + 35% text replay) improved every split at once: `img@k4` fell from 1.4740 to **1.3916** (with dense OCR dropping from 5.738 to 5.327), `sft@k4` reached a new low of **1.2708**, and the 8-task benchmark edged up to **38.88%**.

---

## Fast inference: 1-loop self-speculative decoding

Because Kestrel trains at `fixed-k 4`, every token runs 30 effective layers (`3 + 6 x 4 + 3`). Instead of shipping a second draft model or editing `k=4` weights, `kestrel/model/drafter.py` adds rank-16 LoRA adapters (`1.95M` params, **3.94 MB** in BF16) to the recurrent and coda blocks. At `k=4`, the LoRA branch turns off completely (`k4_ce` stays `1.8345`). During drafting, it runs at `k=1` (12 layers instead of 30) paired with free CPU n-gram lookup, then verifies drafts in one `k=4` pass with exact KV rollback.

Distilling from frozen `k=4` logits for 400 steps (`11.9 min`) cut `k=1` validation loss by **2.85 nats** and delivered a **1.97x** measured CUDA speedup (up to **2.75x** on context extraction):

| Metric | Raw `k=1` (before) | **`k=1` LoRA Drafter (3.94 MB)** | Delta |
|---|---:|---:|---:|
| **`k=4` target validation CE** | 1.8345 | **1.8345** | **0.0000** (100% frozen) |
| **`k=1` validation CE** | 5.2090 | **2.3609** | **-2.8481 nats** |
| **KL(`k=4` \|\| `k=1`)** | 3.4922 | **0.6079** | **-82.6%** |
| **Top-1 agreement with `k=4`** | 25.68% | **66.47%** | **+40.8 pts (2.6x)** |
| **CUDA decode speed (4-prompt bench)** | 59.10 tok/s (`k=4`) | **116.26 tok/s** (speculative) | **1.97x** (`3.33` tok/verify) |

```chart-spec
id: k1-speculative-speedup
type: bar
title: "Self-Speculative Decode Speedup on CUDA (3.94 MB k=1 LoRA + Free N-Gram)"
subtitle: "1.97x average speedup across 4 prompts (up to 2.75x / 155.4 tok/s on extraction) with frozen k=4 base weights"
x_axis: { label: "Workload" }
y_axis: { label: "Tokens / Second (BF16 CUDA)", min: 0, max: 175 }
series:
  - { name: "Baseline k=4 (30 eff. layers)", values: [60.62, 59.31, 60.06, 56.57, 59.10] }
  - { name: "Self-Speculative (k=1 LoRA + N-Gram)", values: [84.08, 117.25, 132.44, 155.43, 116.26], highlight: true }
categories: ["Math CoT (1.39x)", "Python Code (1.98x)", "Tool JSON (2.21x)", "Context Extract (2.75x)", "Overall Mean (1.97x)"]
```

### Full-split evaluation (zero subsets, 45,827 official items)

Every final score below ran on **100% of its official test or validation split** under the exact same prompt and scoring code. No subsets, no cherry-picking.

#### 1. Full 33,890-item 8-task cloze comparison

```chart-spec
id: peer-8task-full
type: bar
title: "Full 33,890-Item 8-Task Cloze Comparison (100% Official Splits)"
subtitle: "Scratch Kestrel beats GPT-2 Small and Pythia-160M on 12.5x less data; Loop-Upcycled Kestrel-185M climbs to 40.28% in 1.5B tokens"
x_axis: { label: "Model (Unique LM Params / Train Tokens)" }
y_axis: { label: "8-Task Cloze Average (%)", min: 30, max: 48 }
categories: ["Pythia-160M (300B)", "GPT-2 Small (40B)", "Kestrel 108M (24B)", "Kestrel 185M (1.5B*)", "SmolLM2-135M (2T)", "Qwen3-0.6B (36T)"]
series:
  - { name: "8-Task Avg (%)", values: [33.19, 35.20, 39.23, 40.28, 43.11, 45.22], highlight_indices: [2, 3] }
```

| Model | LM Params | Train Tokens | Native Ctx | HellaSwag | ARC-E | ARC-C | WinoG | OBQA | BoolQ | CSQA | MMLU | **Avg (33,890)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kestrel (scratch)** | **107.8M** | **23.9B** | **256K** | 36.16 | 50.76 | 27.99 | 51.22 | 29.00 | 58.93 | 31.94 | 27.87 | **39.23%** |
| GPT-2 Small | 124M | 40B | 1K | 31.50 | 40.11 | 22.78 | 53.99 | 25.60 | 49.94 | 31.12 | 26.56 | 35.20% |
| Pythia-160M | 160M | 300B | 2K | 30.39 | 37.67 | 22.78 | 50.04 | 24.20 | 44.13 | 29.81 | 26.46 | 33.19% |
| SmolLM2-135M | 135M | 2,000B | 8K | 43.20 | 59.68 | 29.18 | 52.09 | 32.40 | 60.18 | 36.94 | 31.24 | 43.11% |
| SmolLM2-360M | 360M | 4,000B | 8K | 56.32 | 69.28 | 38.40 | 58.09 | 35.60 | 61.38 | 45.05 | 34.90 | 49.88% |
| Qwen3-0.6B | 600M | 36,000B | 32K | 47.25 | 56.78 | 34.56 | 55.49 | 32.80 | 63.21 | 40.54 | 31.16 | 45.22% |
| SmolLM3-3B | 3,000M | 11,000B | 128K | 75.83 | 77.99 | 54.18 | 66.77 | 47.20 | 82.69 | 58.07 | 41.43 | 63.02% |

From random weights alone, Kestrel beats **GPT-2 Small by +4.03 points** (on 40% less data) and **Pythia-160M by +6.04 points** (on 33% fewer LM params and 12.5x less data). It also held its own on full zero-shot GPQA Diamond (25.25% vs LiquidAI's LFM2.5-230M at 27.27%) and MMLU-Pro (11.35% vs 11.88%) despite training on **792x less data**.

#### 2. Pushing OCR, charts, and 16K SWE traces on 11,937 VQA items

Right after Stage 4b, Kestrel beat **SmolVLM-256M by +3.82 points on full AI2D (51.55% vs 47.73%)**, but trailed badly on dense OCR splits (ChartQA 15.92%, OCRBench 6.30%, DocVQA 5.31%).

The bottleneck was resolution and training format. In Stage 4c (0.25B tokens), I bumped AnyRes from 4 crops to 6 crops (up to 7 tiles / 448 visual tokens) and trained on 11 short-answer OCR, chart, and document splits from `the_cauldron`. OCR loss plunged from 5.33 to **0.89**, and every OCR and chart score jumped **2.3x to 3.0x**. Next, Stage 4d (0.10B tokens at 16K context) mixed in resolved coding trajectories across all five harnesses of `nvidia/Open-SWE-Traces` v2.0 alongside vision replay; SWE loss hit 1.09 and DocVQA climbed to **15.74%** with zero vision drift.

The catch was a classic specialization tradeoff: sharpening short OCR answers pulled multiple-choice AI2D down from 51.55% to 30.18%. Simply averaging the weights of Stage 4b and Stage 4d (**50/50 Model Soup**) recovered +6.51 points on AI2D (36.69%) with zero extra training while keeping most of the OCR gains.

```chart-spec
id: vqa-4c-4d-soup
type: bar
title: "Full 11,937-Item VQA: Stage 4b vs 6-Tile OCR (4c/4d) vs 50/50 Soup vs SmolVLM-256M"
subtitle: "6-tile OCR polish lifted ChartQA, OCRBench, and DocVQA 2.3x-3.0x; weight soup recovered AI2D without extra training"
x_axis: { label: "VQA Benchmark (100% Official Split)" }
y_axis: { label: "Accuracy / ANLS (%)", min: 0, max: 70 }
categories: ["AI2D (3,088)", "ChartQA (2,500)", "OCRBench (1,000)", "DocVQA (5,349)"]
series:
  - { name: "Stage 4b (4-tile)", values: [51.55, 15.92, 6.30, 5.31] }
  - { name: "Stage 4d (6-tile + 16K SWE)", values: [30.18, 36.56, 18.80, 15.74] }
  - { name: "50/50 Model Soup", values: [36.69, 33.60, 15.60, 14.21], highlight: true }
  - { name: "SmolVLM-256M (peer)", values: [47.73, 42.72, 59.00, 64.61] }
```

| VQA Benchmark | Items | 4b (`tiles=4`) | **4c (`tiles=6`)** | **4d (16K SWE)** | **50/50 Soup** | SmolVLM-256M |
|---|---:|---:|---:|---:|---:|---:|
| **AI2D** (`test`) | 3,088 | **51.55%** | 30.12% | 30.18% | **36.69%** | 47.73% |
| **ChartQA** (`test`) | 2,500 | 15.92% | **37.08%** | 36.56% | 33.60% | **42.72%** |
| **OCRBench** (`test`) | 1,000 | 6.30% | **18.80%** | **18.80%** | 15.60% | **59.00%** |
| **DocVQA** (`val`) | 5,349 | 5.31% | 15.50% | **15.74%** | 14.21% | **64.61%** |
| **4-Dataset Mean** | 11,937 | 19.77% | **25.38%** | 25.32% | 25.02% | 53.52% |

#### 3. Stage 5 GRPO: killing repetition loops and hitting the 108M floor

Testing all 1,319 GSM8K problems across all four reasoning efforts (5,276 greedy runs) showed that the `Reasoning: <effort>` tag worked as designed: output length scaled cleanly from 192 tokens (`none`) up to 1,278 tokens (`high`). But long greedy chains at 108M scale kept falling into repetition loops, holding math exact-match under 1%.

To fix that, I wrote a pure-PyTorch **GRPO** trainer (`kestrel/training/train_grpo.py`) with verifiable numeric reward, clean-EOS and 4-gram diversity rewards, and Schulman `k3` KL (`beta = 0.02`), and ran 19,200 rollouts (150 steps, 22 minutes on one GPU). Repetition loops vanished almost completely: clean termination jumped from 13.3% to **99.2%**, 4-gram diversity rose from 69.7% to **97.3%**, and re-syncing the 3.94 MB `k=1` LoRA drafter pushed CUDA speculative decode to **2.73x mean (181.0 tok/s, peak 3.47x)**.

```chart-spec
id: stage5-grpo-loops
type: bar
title: "Stage 5 Verifiable GRPO Impact (19,200 GSM8K Rollouts, 22 Minutes)"
subtitle: "GRPO eliminated greedy repetition loops and lifted self-speculative decode speedup to 2.73x"
x_axis: { label: "Metric" }
y_axis: { label: "Score (%)", min: 0, max: 105 }
categories: ["Clean EOS Rate (%)", "4-Gram Diversity (%)", "Speculative Top-1 Match (%)"]
series:
  - { name: "Before GRPO (Step 1)", values: [13.3, 69.7, 25.7] }
  - { name: "After GRPO (Step 150)", values: [99.2, 97.3, 56.7], highlight: true }
```

GRPO also taught me an honest lesson about scale. A 107.8M model pretrained on 24B tokens only solves about 1–3% of GSM8K problems in `pass@8`. When most rollout groups contain zero correct traces, RL cleans up formatting and stops loops, but it cannot invent multi-step arithmetic that the base model never learned.

---

## Loop-upcycling: breaking the 24B-token ceiling

The 107.8M scratch run proved the architecture works. Looping closed 62.4% of the gap to a 74% larger model, 256K context fit in 2.58 GiB, unfreezing SigLIP 2 cut formula loss by 81%, and the 3.94 MB drafter ran 2.73x faster on CUDA.

It also hit one plain wall: 24B tokens from random noise cannot match models trained on 2T to 36T tokens. Rather than renting a cluster to pretrain trillions of tokens from scratch, I asked a simpler question: **can I fold an open dense model into Kestrel's loop and distill it live from a 10x larger teacher?**

I took SmolLM2-360M (32 layers, 361.8M params, 4T tokens), folded its 24 middle layers into 6 shared recurrent layers (`4 + 6×4 + 4 = 32` effective layers in only **184.8M unique LM params**, 49% smaller weights), and distilled it live against a frozen SmolLM2-1.7B teacher (11T tokens, exact same 49,152 vocabulary).

```mermaid
flowchart LR
    D["SmolLM2-360M Donor<br/>32 unique layers (361.8M, 4T tok)"] -->|"fold L0..3, L10..15, L28..31<br/>bit-exact RoPE permute"| K["Kestrel-185M Core<br/>4 prelude + 6 recur x4 + 4 coda<br/>14 unique layers = 32 eff. (184.8M, -49% weights)"]
    T["Frozen SmolLM2-1.7B Teacher<br/>11T tokens, same 49,152 vocab"] -->|"exact full-vocab KL + CE<br/>alpha=0.7, T=1.5"| K
    K --> NEXT["256K YaRN (3.2 GiB KV) -> 2x2 SigLIP 2 (256 tok/tile) -> SFT + GRPO"]
```

Three small choices made folding work on the first try. Hugging Face Llama uses rotate-half RoPE while Kestrel interleaves even and odd indices, so `kestrel/training/upcycle.py` permutes Q and K weight rows once at load time (verified to `9.1e-5` max logit diff). Instead of normalizing the residual stream and shocking donor weights, `inject="residual"` adds two tiny zero-initialized parameters per loop ($u_t = s_{t-1} + g_t \cdot \mathrm{RMSNorm}_{\text{pre}}(x) + e_t$, under 4K params total) so the shared block starts smoothly and learns which pass it is on. And copying one middle block (`L10..L15`) beat averaging all four middle blocks by **2.85 nats** before step 1: averaging orthogonal attention heads cancels them out (8.21), while copying `L10..L15` starts at **5.37** and already beats `k=1` (6.23) at step 0.

```chart-spec
id: upcycle-fold-init
type: bar
title: "Step-0 Folding Init Ablation (SmolLM2-360M -> Kestrel-185M, 0 Gradient Steps)"
subtitle: "Copying middle block L10..L15 beats 4-block weight averaging by 2.85 nats before training even starts"
x_axis: { label: "Middle-Layer Folding Strategy" }
y_axis: { label: "Step-0 Validation Loss at k=4 (lower is better)", min: 4.5, max: 9.8 }
categories: ["second (L10..15)", "stride (every 4th)", "first (L4..9)", "last (L22..27)", "avg (mean 4 blocks)", "weighted avg", "third (L16..21)"]
series:
  - { name: "Step-0 Loss (k=4)", values: [5.3673, 6.0896, 6.2994, 7.9611, 8.2146, 8.4581, 9.3168], highlight_indices: [0] }
```

### Live full-vocab distillation in 9 hours

Because student and teacher share the exact same 49,152-token vocabulary, `kestrel/training/distill.py` trains with live full-vocab Forward-KL (`0.3 CE + 0.7 T² KL`, `T = 1.5`). Streaming 4,096-token chunks inside `chunked_kl_ce_loss_backward` keeps peak memory tiny without recomputing teacher logits during backward (`1.86e-9` max grad diff). With `torch.compile` on both models, a single H100 sustained **47.1K tok/s** and finished 1.50B tokens in **9 hours (about \$39.50)**.

```chart-spec
id: upcycle-distill-curve
type: dual-axis-line
title: "Kestrel-185M Live SmolLM2-1.7B Distillation (1.50B Tokens, 1x H100)"
subtitle: "KL fell 87.6% (4.27 -> 0.53) and beat 24B-token scratch Kestrel by step 1,000 (0.26B tokens)"
x_axis: { label: "Distillation Steps (262K tok/step)", min: 0, max: 5800 }
y_axis_left: { label: "Validation KL vs 1.7B Teacher (lower is better)", min: 0.3, max: 4.5 }
y_axis_right: { label: "Live 8-Task Cloze Avg (%, n=500)", min: 36.5, max: 42.0 }
annotations:
  - axis: x
    value: 4577
    label: "Step 4,577: WSD LR Cooldown ON"
    style: dashed
series:
  - name: "Val KL vs 1.7B"
    axis: left
    points:
      - [0, 4.2662]
      - [500, 0.7922]
      - [1000, 0.7364]
      - [1500, 0.6528]
      - [2000, 0.6166]
      - [2500, 0.6194]
      - [3000, 0.5967]
      - [3500, 0.5791]
      - [4000, 0.5477]
      - [4500, 0.5392]
      - [5000, 0.5333]
      - [5500, 0.5162]
      - [5722, 0.5308]
  - name: "Live 8-Task Avg (%)"
    axis: right
    points:
      - [1000, 37.60]
      - [2000, 39.08]
      - [3000, 39.73]
      - [4000, 39.95]
      - [5000, 40.78]
      - [5722, 41.13]
```

By step 1,000 (0.26B tokens), the folded 185M core had already passed my 24B-token scratch model using **93x fewer tokens**. Over the full run, KL fell **87.6%** (4.27 down to 0.53), and those zero-initialized loop gates arranged themselves into a clean ramp (`[0.058, 0.500, 0.673, 0.729]`): pass 1 stays light while passes 2 through 4 do progressively heavier work.

Scored on **100% of every official split** (46,120 items total, zero subsetting), keeping the Phase 1 distilled base and the final Phase 5 multimodal checkpoint in separate columns:

| Benchmark (Full Split) | Scratch 108M (23.9B) | **185M Base (Phase 1, 1.5B KL)** | **185M Final (Phase 5)** | SmolLM2-135M (2T) | LFM2.5-230M (19T) | Olmicro-275M-Base (623B)\* | Qwen3-0.6B (36T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **8-Task Cloze (33,890)** | 39.23% | 40.28% | **41.17%** | 43.11% | — | *(10L DeltaNet+Attn)* | 45.22% |
| **GPQA Diamond (198)** | 25.25% | **30.81%** (61/198) | 24.75% (49/198) | — | 27.27% | — | — |
| **MMLU-Pro (12,032)** | 11.35% | 11.44% | **11.59%** | — | 11.88% | — | — |

*\*`allenai/olmicro-275m-base` (275.5M params, 10-layer 4:1 Gated DeltaNet + Full Attention hybrid trained on 623B Dolma 3 tokens at 64K context) is included as an open sub-300M architectural peer; cells are blank where not run under this harness.*

On full **GPQA Diamond**, the Phase 1 distilled base beat LiquidAI's LFM2.5-230M (trained on 19T tokens) by **+3.54 points**. After 256K YaRN, vision, SFT, and GRPO, Phase 5 Final rose to **41.17%** on 8-task cloze (beating SmolLM2-135M on ARC-Challenge, OpenBookQA, and CommonsenseQA) and **11.59%** on MMLU-Pro. Cloze GPQA Diamond dipped after post-training (30.81% to 24.75%, 12 items on a 198-question test). I tried a 50/50 weight soup of Phase 1 and Phase 5 to get those items back, but it only recovered 2 questions while breaking chat stopping into repetition loops, so Phase 5 Final stayed untouched.

### The second detective story: why my local chat UI spoke gibberish

While Kestrel-185M was still distilling, I spun up a local chat UI on my Mac to talk to it live. The very first answer came back as broken loops: *"A falcon is a falcon, a fal, a fal..."* — even though perplexity was 1.27 and benchmarks were healthy.

Ten minutes of tracing caught two bugs that teacher-forced evaluation completely hides. First, `kestrel/model/lm.py` had been sharing one KV cache per recurrent layer across all four loops and saving only loop 4's keys. Because Kestrel's four loops self-organize into distinct subspaces (`loop_norms = [38.8, 24.9, 53.0, 42.3]`), forcing pass 1 to attend over pass 4's cached keys scrambled the hidden state. Switching to **exact per-loop KV caches (`rec_0..rec_3`)** made decoding bit-exact with full recomputation while staying inside the same 2.58 GiB (108M) and 3.20 GiB (185M) 256K KV budget. Second, BF16-trained residual norms (40 to 60, climbing past 130 at long context) overflow FP16 when squared inside `RMSNorm` ($x^2 > 65{,}504 \to \text{NaN}$); running local Apple Silicon inference in FP32 fixed it immediately.

```mermaid
flowchart LR
    subgraph OLD["Broken: Last-Loop Shared KV Cache"]
        O1["Pass 1..3 Queries"] -->|"attend to wrong subspace!"| OKV["Cached (K_4, V_4) only"] --> OBAD["Repetition loops"]
    end
    subgraph NEW["Fixed: Exact Per-Loop KV Cache (same 2.58-3.20 GiB budget)"]
        N1["Pass t Queries (t=1..4)"] -->|"exact match"| NKV["Per-Loop Cache (K_t, V_t)"] --> NGOOD["100% bit-exact decode"]
    end
```

The moment both fixes landed, the exact same checkpoint stopped looping and wrote clean explanations and working Python on the first try.

### Giving Kestrel-185M 256K context, denser eyes, and controllable thinking

Next I ran Kestrel-185M through the full multimodal stack with two upgrades over the scratch model. Staged YaRN (`8K -> 64K -> 256K`) stretched context to 256K inside a 3.20 GiB KV cache with zero vocab resize (mapping `<|image|>` onto unused token ID 16). And I swapped the 4x4 projector for a **2x2 pixel-shuffle SigLIP 2 projector** (256 tokens per tile, 4x higher OCR density, 274.6M total VLM params), trained across 21 open vision corpora including `the_cauldron` and Ai2's PixMo and Molmo sets, followed by 160M tokens of reasoning and tool SFT plus 6,400 GSM8K GRPO rollouts (clean EOS 98.4% to 100%).

On full generative splits from the single shipped `phase5_final` checkpoint, turning up the thinking effort actually paid off: **GPQA Diamond** climbed from 19.70% (`none`) to **22.22%** (`high`), and **MATH-500** rose from 14.00% (`none`) to **16.20%** (`medium`), while GSM8K held around 2.1%–2.4%. On full 4-dataset VQA (11,937 items, 4 tiles), it beat SmolVLM-256M on **AI2D** (48.09% vs 47.73%), while OCR-heavy splits stayed modest (ChartQA 10.80%, DocVQA 9.38%, OCRBench 8.20%, mean 19.12%). A quick 6-tile OCR follow-up nudged AI2D to 49.84% and cloze to 41.52%, but left the 4-split VQA average flat (19.05%), so `phase5_final` stayed the release checkpoint.

```chart-spec
id: kestrel185m-effort-scaling
type: grouped-bar
title: "Kestrel-185M (Phase 5 Final): Full-Split Generative Reasoning Across Effort Levels"
subtitle: "Single shipped checkpoint, zero subsets — test-time thinking lifts GPQA Diamond (+2.52 pts) and MATH-500 (+2.20 pts)"
x_axis: { label: "Reasoning Effort" }
y_axis: { label: "Exact Accuracy (%)", min: 0, max: 28 }
categories: ["none", "low", "medium", "high"]
series:
  - { name: "GPQA Diamond (n=198)", values: [19.70, 12.12, 18.69, 22.22], highlight: true }
  - { name: "MATH-500 (n=500)", values: [14.00, 13.20, 16.20, 16.00] }
  - { name: "GSM8K (n=1,319)", values: [2.20, 2.05, 2.35, 2.20] }
```

### Fixing speculative decoding: 37 tok/s to 306 tok/s

My first speculative decoding run on Kestrel-185M was a letdown: 1.10x speedup (37.3 to 41.0 tok/s) and only 2 of 4 prompts matching greedy BF16 exactly. Two quick checks cleared the whole mystery. Rerunning in FP32 (`autocast` off) matched **4/4 prompts bit-exact**, proving there was no cache or mask bug; the two BF16 diffs happened on exact logit near-ties flipped by different GEMM shapes between 1-token decode and multi-token verify. And because `k=1` on a 32-layer model still runs 14 of 32 layers, drafting 4 tokens at once spent more time drafting than verifying, buried under eager Python overhead, per-draft `.item()` syncs, and double cache clones.

Writing `StaticSpeculativeRunner` in `kestrel/model/drafter.py` (pre-allocated static KV buffers, free 5-token n-gram lookup before drafting 1–2 LoRA tokens, zero per-draft host syncs, and `torch.compile(fullgraph=True)` on both baseline and speculative) unlocked the real speedup on an idle H100:

| Decoding Path (Idle H100, Identical Compile Settings) | Baseline `k=4` | Speculative | Speedup | Tok/Verify | Exact Match |
|---|---:|---:|---:|---:|---:|
| Original eager dynamic-KV (`gamma=4`) | 37.3 tok/s | 41.0 tok/s | 1.10x | 2.95 | 2/4 (BF16) |
| FP32 exactness check (`autocast` off) | 47.1 tok/s | 55.0 tok/s | 1.17x | 1.98 | **4/4 (FP32 exact)** |
| Eager static-KV (no cache clones) | 39.0 tok/s | 84.2 tok/s | **2.16x** | 2.44 | 3/4 |
| **`torch.compile(fullgraph=True)` static-KV** | **143.7 tok/s** | **306.5 tok/s** | **2.13x** | 2.39 | **4/4 (BF16 exact)** |

### Actually trying to chat with it (and getting humbled)

Benchmarks are easy to get hypnotized by, so before moving on from Kestrel-185M I sat down with an uncherry-picked **18-prompt + two 6-turn conversation test** (33 assistant turns, including live tool execution) under default chat decoding.

The honest verdict: **at 185M unique parameters, Kestrel-185M is a great architectural proof-of-concept, not yet a model you want to chat with every day.** It told me with complete confidence that GPS works using Earth's magnetic field and that ice is made of carbon and oxygen, missed every simple Python and grade-school math prompt, and never once fired a valid multi-turn tool call.

Opening the training shards and CLI code turned up three painfully fixable bugs right away. In `sft_dolci_tools` (20% of Phase 4 SFT), **8,939 out of 10,000** assistant turns were completely empty because its non-OpenAI function-call field got dropped silently during prep. Meanwhile `kestrel/cli/chat.py` skipped `<think>` suppression in `none` mode because `<think>` splits into multiple tokens in SmolLM2's BPE, and default decoding had zero repetition penalty, letting 5 turns run straight into the 1,024-token wall.

Fixing those bugs cost nothing. The deeper question was what actually drives small-model knowledge: instead of leaning on a donor or teacher, how far can a pure from-scratch looped model get from **better data alone**?

---

## Kestrel-145M: pure from-scratch pretraining on clean data (20B tokens)

To test that cleanly, I threw out donor weights, teacher models, and KL distillation completely. **Kestrel-145M** starts from random weights and trains with plain next-token cross-entropy. It keeps the 32-effective-layer loop (`4 prelude + 6 shared recur × 4 + 4 coda`, **146.6M unique LM params**, $d_{\text{model}} = 896$, 14 query / 2 KV heads, fixed `k=4`, 3:1 SWA-1024 + Full attention, 4K context) with a fresh 32,768-vocab BPE tokenizer.

Instead of the noisy 26-source web scrape from my first run, every single token came from five deduplicated, benchmark-decontaminated educational sources:

| Source | Weight | What it brings |
|---|---:|---|
| **Cosmopedia** | 35% | Textbook explanations and structured world knowledge |
| **FineWeb-Edu-4** | 30% | High-scoring educational web prose (score $\ge 4$) |
| **FineMath-4** | 15% | Step-by-step math exposition and derivations |
| **Code-Edu** | 12% | Clean educational code and walkthroughs |
| **Wikipedia** | 8% | Dense encyclopedic facts and entities |

Before burning a full budget, I ran a 2B-token gate directly against Kestrel-108M's own scratch curve on the full 33,890-item cloze suite. At 1.31B tokens, Kestrel-145M hit **36.13%** vs Kestrel-108M's 34.27% (+1.86 points). After a short gate cooldown at 2.0B tokens it hit **37.00%**, beating Kestrel-108M at 2.62B tokens (35.08%) with fewer tokens. That cleared the gate to resume from the 1.6B pre-decay checkpoint and run all the way to **20.0B tokens** (76,293 steps) with a 20% linear WSD cooldown starting at 16.0B.

```chart-spec
id: kestrel145m-wsd-curve
type: dual-axis-line
title: "Kestrel-145M (146.6M Pure-CE, 20B Curated Tokens): Validation Loss & 8-Task Cloze"
subtitle: "WSD cooldown at 16.0B drops val loss -0.236 nats (2.487 -> 2.251, ppl 9.50) and lifts 8-task cloze +1.53 pts to 39.93%"
x_axis: { label: "Tokens Seen (Billions)", min: 0, max: 20.5 }
y_axis_left: { label: "Validation Loss (all@k4, lower is better)", min: 2.15, max: 2.95 }
y_axis_right: { label: "8-Task Cloze Avg (%, full 33,890 items)", min: 34.0, max: 40.6 }
annotations:
  - axis: x
    value: 16.0
    label: "16.0B: WSD Cooldown ON"
    style: dashed
series:
  - name: "Kestrel-145M Val Loss (all@k4)"
    axis: left
    points:
      - [1.31, 2.8128]
      - [4.19, 2.6072]
      - [6.03, 2.5586]
      - [8.13, 2.5509]
      - [9.96, 2.5157]
      - [12.06, 2.4937]
      - [13.89, 2.4970]
      - [14.94, 2.4920]
      - [15.99, 2.4869]
      - [16.78, 2.4397]
      - [17.56, 2.4088]
      - [18.35, 2.3670]
      - [19.14, 2.3079]
      - [19.92, 2.2532]
      - [20.00, 2.2511]
  - name: "Kestrel-145M 8-Task Cloze (%)"
    axis: right
    points:
      - [1.31, 36.13]
      - [2.00, 37.00]
      - [10.00, 39.00]
      - [15.00, 38.40]
      - [20.00, 39.93]
  - name: "Kestrel-108M Scratch Curve (%)"
    axis: right
    points:
      - [1.31, 34.27]
      - [2.62, 35.08]
      - [5.24, 36.77]
      - [10.49, 37.92]
      - [14.42, 38.15]
      - [18.00, 38.45]
```

Here is the full 100%-split progression (33,890 8-task cloze items + 12,032 MMLU-Pro items, identical harness):

| Checkpoint | Tokens | State | HellaSwag | ARC-E | ARC-C | WinoG | OBQA | BoolQ | CSQA | MMLU | **8-Task Avg** | **MMLU-Pro** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kestrel-145M (Gate) | 1.31B | plateau | 29.31 | 41.37 | 23.63 | 50.75 | 28.00 | 61.41 | 28.34 | 26.21 | 36.13% | — |
| Kestrel-145M (Gate) | 2.00B | cooled | 31.06 | 41.41 | 24.23 | 50.99 | 30.40 | 61.59 | 29.07 | 27.28 | 37.00% | 11.66% |
| Kestrel-145M | 10.0B | uncooled | 34.24 | 46.80 | 26.71 | 51.30 | 31.40 | 61.68 | 32.60 | 27.28 | 39.00% | 11.14% |
| Kestrel-145M | 15.0B | uncooled | 35.43 | 48.15 | 27.22 | 51.07 | 31.00 | 55.11 | 31.61 | 27.61 | 38.40% | 11.25% |
| **Kestrel-145M (Final)** | **20.0B** | **cooled** | **40.29** | **51.18** | **28.33** | **51.62** | 30.60 | 56.51 | 32.35 | **28.58** | **39.93%** | **11.45%** |
| Kestrel-108M (Scratch) | 23.9B | final | 36.16 | 50.76 | 27.99 | 51.22 | 29.00 | 58.93 | 31.94 | 27.87 | 39.23% | 11.35% |
| Kestrel-185M (Phase 1 Base) | 1.5B KL | distilled | 38.68 | 53.28 | 28.16 | 51.30 | 31.20 | 57.58 | 33.25 | 28.83 | 40.28% | 11.44% |
| Kestrel-185M (Phase 5 Final) | 2.17B | final VLM | 39.05 | 55.05 | 30.72 | 50.91 | 33.60 | 54.01 | 37.02 | 28.98 | 41.17% | 11.59% |

Data quality alone closed almost the entire gap to a folded 4T-token donor and 11T-token teacher. At 20B tokens, Kestrel-145M finished at **39.93%** on 8-task cloze — beating Kestrel-108M (39.23%) by +0.70 points using 16% fewer tokens, landing within 0.35 points of Kestrel-185M Phase 1 Base (40.28%), matching it on MMLU-Pro (11.45% vs 11.44%), and **beating both Kestrel-185M checkpoints on HellaSwag (40.29% vs 38.68% / 39.05%)**.

The final 4B-token WSD cooldown did the heavy lifting. Once the learning rate started decaying at 16.0B, `all@k4` validation loss fell **-0.236 nats** (2.487 to 2.251, perplexity 12.02 down to 9.50) and 8-task accuracy jumped **+1.53 points** (38.40% to 39.93%), led by a +4.86 point surge on HellaSwag and +3.03 points on ARC-Easy. Training at a fixed `k = 4` also made the weights lean completely on all four passes: over the same cooldown its single-pass loss `all@k1` degraded from 4.06 to 5.91, so this checkpoint should only be served at `k = 4`.

And if you noticed the weird dip at 15B (39.00% down to 38.40%), blame BoolQ. BoolQ's majority-class ("yes") baseline sits around 62% (62.17%), so tiny calibration swings under a high plateau learning rate move it wildly (61.68% at 10B, 55.11% at 15B, 56.51% at 20B). Every core reasoning benchmark (HellaSwag, ARC-Easy, ARC-Challenge, MMLU, and MMLU-Pro) climbed steadily from 10B to 15B; BoolQ alone pulled the average down.

### Four GPUs, \$157 total, and a silent checkpoint bug

Training Kestrel-145M cost **about \$157** end to end: \$15.91 for the 2B gate (under its \$30 cap) plus ~\$141 for data prep and the 20B run (under a \$150 cap; \$139.52 on the run itself). I chased measured tokens-per-dollar across whatever single GPU was in stock: an H200 SXM for the 2B gate (~129K tok/s, 4.3 hours), a power-capped H100 NVL (~69K tok/s) to start the 20B run, a brief RTX 5090 hop (~53K tok/s), and finally an RTX PRO 6000 (~72K tok/s at \$1.69/hr) that beat the throttled H100 on cost per token and carried the run through cooldown.

Hopping machines caught one nasty operational bug: halfway through the run, a full remote storage quota silently rejected `ckpt.pt` uploads while `meta.json` kept advancing. Two fixes made it impossible to happen again. Every remote checkpoint upload is now verified against file size and SHA-256 *before* `meta.json` updates (alongside a rotating local copy on disk), and restarts read `step` and `tokens_seen` strictly from inside `ckpt.pt` itself so the data stream and LR schedule can never drift away from the weights.

---

## How fast is Kestrel on a laptop?

Token generation is memory-bandwidth bound, and Kestrel's looped core gets a free hardware boost from it. The shared 6-layer block is only ~85 MB in BF16 (~25 MB in 4-bit). Loops 2, 3, and 4 read hot weights from GPU cache instead of streaming fresh layers from RAM like a dense 30-layer model.

Measured locally on Apple Silicon (`MPS`, eager PyTorch FP16 — before MLX, `llama.cpp`, or 4-bit quantization):

| Benchmark | Configuration | Measured |
|---|---|---:|
| **TTFT** (`k = 4`, 30 eff. layers) | 128-token prompt | **27.4 ms** |
| **TTFT** (`k = 4`, 30 eff. layers) | 512-token prompt | **98.9 ms** |
| **TTFT** (`k = 4`, 30 eff. layers) | 2,048-token prompt | **311.0 ms** |
| **Decode speed** (`k = 4`, full depth) | Sequential eager PyTorch | **87.5 tok/s** (`11.43 ms/tok`) |
| **Decode speed** (`k = 1`, drafter depth) | Sequential (`12` eff. layers) | **220.6 tok/s** (`4.53 ms/tok`, **2.52x faster**) |

On a single CUDA GPU in BF16, full long-context prefill clocks **150 ms at 4K** (`0.86 GB` VRAM), **4.69 s at 128K** (`8.45 GB`), and **~9 s at 256K** (`21.40 GB`).

---

## Wait, why is `ckpt.pt` 2.3 GB for a 200M model?

A quick sanity check in case you look at the training logs and do a double-take at `2.3G ckpt.pt`.

Training checkpoints store **three FP32 copies** of every trainable parameter so training can resume bit-exact:

$$\begin{aligned} \text{Checkpoint size} &\approx 3 \times 4\,\text{B} \times 203.6\text{M} \\ &\approx 2.44\,\text{GB}\;(\approx 2.3\,\text{GiB}) \end{aligned}$$

One copy is the FP32 master weights, one is AdamW's first moment $m$, and one is the second moment $v$. Once you strip the optimizer states for inference, Kestrel shrinks down to pocket size:

| Export format | Bytes / param | Model size |
|---|---:|---:|
| BF16 / FP16 (full precision) | 2.0 B | **~407 MB** |
| 8-bit (`Q8_0`) | ~1.05 B | **~215 MB** |
| 4-bit (`Q4_K_M`) | ~0.6 B | **~120 MB** |

```chart-spec
id: model-footprint-breakdown
type: horizontal-stacked-bar
title: "Training Checkpoint vs Shipped Kestrel Size (203.6M Params)"
subtitle: "AdamW stores 2 extra FP32 copies during training; shipped weights are ~407 MB (BF16) or ~120 MB (Q4)"
x_axis: { label: "Size (MB)", min: 0, max: 2600 }
bars:
  - label: "Training ckpt.pt (resumable)"
    segments:
      - { name: "FP32 Weights", value: 815 }
      - { name: "AdamW m (FP32)", value: 815 }
      - { name: "AdamW v (FP32)", value: 815 }
  - label: "Kestrel BF16 (full precision)"
    segments:
      - { name: "LM Core (107.8M)", value: 216 }
      - { name: "SigLIP 2 + Proj (95.8M)", value: 191 }
  - label: "Kestrel Q8_0 (8-bit)"
    segments:
      - { name: "Quantized VLM", value: 215 }
  - label: "Kestrel Q4_K_M (4-bit)"
    segments:
      - { name: "Quantized VLM", value: 120 }
```

Text-only weights (without SigLIP 2 and the projector) are half that: ~216 MB in BF16 and ~65 MB in 4-bit.

---

## How you can build your own

Everything in this post lives in the Kestrel repo with zero hidden training frameworks or custom CUDA builds. If you want to replicate Kestrel (or train your own smaller looped SLM from scratch), the whole loop fits in a few commands:

```bash
# 1. Install and run the tiny looped smoke test + unit suite
uv sync
uv run python -m kestrel.model.lm
uv run python tests/test_kestrel.py

# 2. Prepare a decontaminated text corpus + 32K BPE tokenizer
uv run python -m kestrel.data.prep evalgrams --dir data
uv run python -m kestrel.data.prep fetch --dir data --scale 0.1
uv run python -m kestrel.data.prep dedup --dir data
uv run python -m kestrel.data.prep tokenizer --dir data --chars 1e9
uv run python -m kestrel.data.prep tokenize --dir data --scale 0.1

# 3. Train a looped model (swap --d-model 512 --prelude 2 --recur 4 --coda 2 for a fast 41M run)
uv run python -m kestrel.training.train \
  --name my_kestrel \
  --tokens data/tokens \
  --out runs/my_kestrel \
  --mix configs/mix.json \
  --d-model 768 --heads 12 --kv 4 \
  --prelude 3 --recur 6 --coda 3 --full-attn-every 3 \
  --fixed-k 4 --bptt 4 --inject add \
  --seq 4096 --window 1024 --rope-full 500000 \
  --batch 128 --micro 8 --total-tokens 18e9 --lr 2e-3
```

From there, the numbered scripts in `scripts/108m/` walk through every stage in order: long-context extension (`02a_longctx_128k.sh`, `02b_longctx_256k.sh`), SigLIP 2 vision mid-training (`03_vision.sh`), hybrid reasoning + multimodal SFT (`04_sft.sh`), and AnyRes multi-tile + `k=1` LoRA drafter + full-split evals (`05_anyres_drafter_eval.sh`). You can chat with Kestrel directly from the terminal with any reasoning effort, AnyRes image tiling, speculative decoding, or tool schema:

```bash
uv run python -m kestrel.cli.chat \
  --ckpt runs/M4_108M_stage4b_anyres/ckpt.pt \
  --tokenizer data/tokenizer.json \
  --reasoning medium --k 4 --speculative --anyres-tiles 4 \
  --image chart.png \
  --prompt "What is the YoY growth rate shown in this chart?"
```

If you try this yourself, start with the 41M `P_fixed4` config on 2B tokens. You will see the loop gain over an 8-layer unshared baseline in a few hours. From there, you can test your own changes — like elastic `k` weights or a different vision encoder — before scaling up.

---

## Wrapping up

Starting from an empty folder was the slow way to do this, and easily the best part of the project. Without a framework hiding the training loop, every bug landed right in my lap: a missing normalization layer that let the prelude drown out the loop, a 766 GB TorchDynamo allocation that only appeared at 128K context, a shared KV cache that made a healthy checkpoint speak gibberish, and a full storage quota that dropped weights while metadata kept advancing. Tracing each of those to a ten-line fix taught me more about how transformers behave than reading papers ever did.

Across three models on single GPUs, the picture is clear. Repeating a 6-layer core four times buys real depth without the weight bill. Folding a dense donor and distilling live from a larger teacher closes the knowledge gap in hours, and switching to a clean curated mix gets a pure from-scratch 145M model almost all the way there for about \$157. The chat audit kept me honest about the other side of that equation: sub-200M weights still hit a hard floor on everyday recall and multi-step coding, no matter how neat the loop is.

Everything from this build is open. Grab the code at `github.com/zaidmukaddam/kestrel`, pull the weights from `huggingface.co/mukaddamzaid/kestrel`, or rebuild the full technical report with `./paper/build.sh`. If you train a looped model of your own from it, break something interesting and write up what you found.
