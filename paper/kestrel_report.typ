// Kestrel Technical Report — Faithful Apple Machine Learning Research (applemlr.cls + SimpleFold tables)
// Compile via: ./paper/build.sh

#let bscolor = rgb("#1F4FD8")     // Kestrel Cobalt accent (links, citations)
#let fgcolor = rgb("#333333")     // hero body ink
#let bgcolor = rgb("#F2F2F4")     // soft neutral mist hero card
#let textgray = rgb("#5C5C60")    // Kestrel Graphite secondary text
#let ink = rgb("#0B0B0C")         // Kestrel Ink
#let midrulecol = rgb("#E6E6E8")  // Kestrel Mist rule
#let ourrow = rgb("#EEF3FD")      // soft Kestrel Cobalt highlight row

#set document(
  title: "Kestrel: A 204M Looped Vision-Language Model with 256K Native Context and Controllable Reasoning Effort",
  author: "Zaid Mukaddam",
  date: datetime(year: 2026, month: 12, day: 14),
)

// Exact applemlr.cls geometry
#set page(
  paper: "a4",
  margin: (top: 2.25cm, bottom: 2.5cm, left: 2.5cm, right: 2.5cm),
  footer: context {
    set text(font: "SF Pro", size: 9pt, fill: textgray)
    align(center)[#counter(page).display("1")]
  },
)

// Comfortable academic typography (New Computer Modern body + SF Pro headings/hero/captions)
#set text(
  font: "New Computer Modern",
  size: 10.2pt,
  fill: ink,
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.72em,
  spacing: 1.15em,
)

#set list(spacing: 0.75em, indent: 0.5em)
#set enum(spacing: 0.75em, indent: 0.5em)

#set heading(numbering: "1.1")

// Links & citations in Apple blue (#007AFF)
#show link: set text(fill: bscolor)
#show ref: set text(fill: bscolor)
#show cite: set text(fill: bscolor)

// Clean monospace matching LaTeX \texttt (no gray pill boxes)
#show raw: set text(font: "Source Code Pro", size: 8.8pt)

// SF Pro Display headings with real breathing room
#show heading.where(level: 1): it => {
  block(above: 2.0em, below: 0.8em, sticky: true)[
    #set text(font: "SF Pro Display", size: 13.8pt, weight: "bold", fill: ink, hyphenate: false)
    #if it.numbering != none [#counter(heading).display() #h(0.45em)]#it.body
  ]
}

#show heading.where(level: 2): it => {
  block(above: 1.5em, below: 0.65em, sticky: true)[
    #set text(font: "SF Pro Display", size: 11.2pt, weight: "bold", fill: ink, hyphenate: false)
    #if it.numbering != none [#counter(heading).display() #h(0.4em)]#it.body
  ]
}

#show heading.where(level: 3): it => {
  block(above: 1.15em, below: 0.45em, sticky: true)[
    #set text(font: "SF Pro", size: 10pt, weight: "bold", fill: ink, hyphenate: false)
    #it.body
  ]
}

// Display equations with clean vertical breathing room
#show math.equation: set text(font: "New Computer Modern Math", size: 10.2pt)
#show math.equation.where(block: true): it => {
  block(above: 0.9em, below: 0.9em, width: 100%, align(center, it))
}

// Figures & Tables: real spacing above/below, Table captions ABOVE, Figure captions BELOW!
#show figure: set block(above: 1.45em, below: 1.45em, breakable: false)
#show figure: set figure(gap: 0.75em)
#show figure.where(kind: table): set figure.caption(position: top)

// Exact applemlr.cls caption format: bold SF Pro label + readable caption body
#show figure.caption: it => {
  set text(font: "New Computer Modern", size: 9.2pt, fill: fgcolor)
  set par(justify: true, leading: 0.6em)
  align(left)[
    #text(font: "SF Pro", weight: "bold", fill: ink)[#it.supplement #context it.counter.display(it.numbering)]#h(0.55em)#it.body
  ]
}

// Authentic Apple SimpleFold booktabs table:
// - Caption on TOP (automatic via show rule above)
// - Full text width, zero vertical gridlines, zero lines between normal rows
// - 1.5pt top rule, 0.9pt header midrule, optional thin group dividers, 1.5pt bottom rule
// - Optional highlighted row index (1-based data row) in Apple soft cyan (#EAF4FF)
#let apple-table(
  columns: auto,
  align: auto,
  caption: none,
  highlight-row: -1,
  dividers: (),
  inset: (x: 6pt, y: 6pt),
  lbl: none,
  ..cells
) = {
  let fig = figure(
    kind: table,
    caption: caption,
    {
      set text(font: "SF Pro", size: 8.6pt, fill: ink, number-width: "tabular")
      set par(justify: false, leading: 0.45em)
      table(
        columns: columns,
        align: align,
        inset: inset,
        stroke: (x, y) => (
          top: if y == 0 { 1.4pt + ink }
               else if y == 1 { 0.85pt + ink }
               else if dividers.contains(y) { 0.5pt + midrulecol }
               else { 0pt },
          bottom: 0pt,
        ),
        fill: (x, y) => if y == highlight-row { ourrow } else { none },
        ..cells,
        table.hline(stroke: 1.4pt + ink),
      )
    },
  )
  if lbl != none [#fig #label(lbl)] else [#fig]
}

#let apple-fig(path, caption, width: 100%, lbl: none) = {
  let fig = figure(
    caption: caption,
    image(path, width: width),
  )
  if lbl != none [#fig #label(lbl)] else [#fig]
}

// =========================================================================
// APPLE MLR HERO CARD (\mymaketitle — #EEEEEE rounded 16pt box)
// =========================================================================
#block(
  width: 100%,
  fill: bgcolor,
  radius: 16pt,
  inset: (x: 22pt, y: 22pt),
  below: 1.8em,
)[
  // Official Kestrel cobalt bird mark from Paper ("White page, one blue bird.")
  #image("figures/kestrel_mark_cobalt.svg", width: 40pt)
  #v(14pt)

  // Title: \Huge\sffamily\bfseries, ragged right, \nohyphens
  #set par(justify: false, leading: 0.55em)
  #text(font: "SF Pro Display", size: 22pt, weight: "bold", fill: ink, hyphenate: false)[
    Kestrel: A 204M Looped Vision-Language Model with 256K Native Context and Controllable Reasoning Effort
  ]
  #v(10pt)

  // Author & affiliation
  #text(font: "SF Pro", size: 10.8pt, weight: "bold", fill: ink)[Zaid Mukaddam]
  #v(3pt)
  #text(font: "SF Pro", size: 9.8pt, fill: textgray)[Independent Research]
  #v(14pt)

  // Abstract inside hero card in SF Pro (#333333)
  #set text(font: "SF Pro", size: 9.5pt, fill: fgcolor)
  #set par(justify: true, leading: 0.64em, spacing: 0.8em)
  Small language models face a tight trade-off between width and depth. At about 108M unique parameters, stacking 30 standard layers makes each layer too narrow. Keeping a wide hidden size ($d_"model" = 768$) limits the network to 12 layers. We present *Kestrel*, a 203.6M-parameter open-weights vision-language research artifact trained from scratch on a single GPU (released for study and reproduction, not production deployment). Kestrel separates parameter count from compute depth by running a shared 6-layer block four times ($3 + 6 times 4 + 3 = 30$ effective layers, 107.8M unique language parameters). It pairs this core with an unfrozen SigLIP 2 vision encoder (86.0M) and a 4×4 pixel-shuffle projector (9.8M, 64 tokens per image).

  In controlled 41.4M ablations, fixed $k = 4$ looping closes 62.4% of the validation-loss gap to a 74% larger unshared model and lands within 0.15 points on 8-task accuracy. Combining 2:1 sliding-window ($W = 1024$) and full-attention layers with 3:1 GQA and last-loop KV caching fits 256K native context into 2.58 GiB of BF16 KV memory. Kestrel trains over 24.31B tokens across five stages: 4K pretraining, 64× YaRN extension, unfrozen vision alignment, hybrid reasoning/tool SFT (`none`, `low`, `medium`, `high`) with 4–6 tile AnyRes OCR/chart polish, 16K 5-harness SWE traces, a 50/50 Model Soup, and Stage 5 verifiable GRPO RLVR (`19,200` rollouts), paired with a 3.94 MB $k = 1$ LoRA drafter (`1.97×`–`2.73×` CUDA speedup). On full official splits (zero subsets), Kestrel scores *39.23%* on the 33,890-item 8-task cloze suite (+4.03 pts over GPT-2 Small; +6.04 pts over Pythia-160M on 12.5× less data), lands within 0.53 pts of `LFM2.5-230M` on full `MMLU-Pro` (12,032 items) on 792× less data, beats `SmolVLM-256M-Instruct` on full AI2D (*51.55%* vs 47.73%), and lifts ChartQA/OCRBench/DocVQA 2.3×–3.0× under 6-tile polish (*37.08%* / *18.80%* / *15.74%*). Shipped weights take 407 MB in BF16 or \~120 MB in 4-bit.

  #v(14pt)
  // Metadata footer inside hero card
  #set text(font: "SF Pro", size: 9pt, fill: fgcolor)
  #set par(justify: false, leading: 0.55em, spacing: 0.4em)
  *Date:* December 14, 2026 \
  *Code:* #link("https://github.com/zaidmukaddam/kestrel")[github.com/zaidmukaddam/kestrel] \
  *Weights:* #link("https://huggingface.co/mukaddamzaid/kestrel")[huggingface.co/mukaddamzaid/kestrel] \
  *Status:* Open Research Artifact (not for production deployment) — `Kestrel-108M` (Stages 1–5 + 6-tile OCR + 16K SWE + GRPO), `Kestrel-185M` (Loop-Upcycling + live 1.7B KL + 2×2 vision + static-KV drafter), and `Kestrel-145M` (20B-token pure from-scratch curated pretraining), all evaluated on 100% full official splits (zero subsets).
]

// =========================================================================
// 1. INTRODUCTION
// =========================================================================
= Introduction

Standard transformers tie parameter count to depth. Under a 100M-parameter language budget, you must pick either a wide shallow network (12 layers at $d_"model" = 768$) or a deep narrow one with starved attention heads and MLPs. Yet multi-step tasks—math, code, chart reading, and tool planning—need many passes over the hidden state before choosing the next token.

Looped (recurrent-depth) transformers @geiping2025huginn @dory2025 @parcae2025 break this tie by running a shared middle block several times per forward pass. Instead of storing 30 separate layers, a looped model pays the weight cost of 12 layers while running 30 layers of compute.

This report covers the design, training, and systems work behind *Kestrel*, a 203.6M-parameter multimodal model trained from scratch in four stages on a single GPU. We make five practical contributions:

- *Validated looped depth at small scale:* In a 6-arm ablation (M3d), fixed $k = 4$ looping with additive injection and prelude normalization closes 62.4% of the loss gap to a 74% larger unshared model. It also matches that model's 8-task accuracy within 0.15 points.
- *Edge-friendly 256K native context:* A 2:1 mix of sliding-window ($W = 1024$) and YaRN full-attention layers, paired with 3:1 GQA and last-loop KV caching, holds 256K KV memory to 2.58 GiB in BF16 (8.9× smaller than full MHA).
- *Unfrozen OCR-ready vision:* Unfreezing SigLIP 2 NaFlex (compressed 16× into 64 tokens per tile) breaks the frozen-encoder OCR ceiling. It cuts formula loss by up to 81% while lifting text MMLU to 29.0%.
- *Controllable reasoning with zero tokenizer changes:* Stage 4 SFT adds four effort modes (`Reasoning: none | low | medium | high`), tool calling, and VQA without touching the pretrained tokenizer.
- *Open systems post-mortems and full-split evals:* We trace a 766.71 GiB TorchDynamo inference OOM and a container thread crash to their root causes. Every final benchmark runs on 100% of its official split with zero subsets.

// =========================================================================
// 2. ARCHITECTURE
// =========================================================================
= Architecture

Kestrel pairs a 107.8M-parameter looped language core with an 86.0M-parameter SigLIP 2 NaFlex vision encoder (pooling head removed) and a 9.8M-parameter pixel-shuffle MLP projector. Total size is 203,635,968 parameters (@tab-arch).

#apple-table(
  columns: (1.05fr, 1.55fr, 1.0fr, 1.55fr),
  align: (left, left, left, left),
  lbl: "tab-arch",
  caption: [Kestrel architectural configuration across language core, attention geometry, vision tower, and deployment footprint.],
  [*Language Core*], [*Specification*], [*Vision & System*], [*Specification*],
  [Unique LM params], [107.8M (tied embeddings)], [Vision encoder], [SigLIP 2 NaFlex (86.0M)],
  [Block layout], [3 prelude + 6 recur + 3 coda], [Visual tokens], [AnyRes 1–5 tiles (64–320 tok)],
  [Effective depth], [30 layers (fixed $k = 4$)], [Projector / Drafter], [9.8M MLP + 1.95M $k=1$ LoRA],
  [Width / SwiGLU], [$d_"model" = 768$, $h = 2048$], [Total VLM params], [203.6M (\~407 MB BF16)],
  [Attention heads], [12 Q / 4 KV (GQA, $d_h = 64$)], [Tokenizer], [32,768-vocab byte BPE],
  [Hybrid pattern], [20 SWA-1024 + 10 Full], [Native context], [256K (YaRN $s = 64$, Full)],
)

== Looped Recurrence and Prelude Normalization

Kestrel embeds text tokens and scatters projected image tokens into image slots. It then runs a 3-layer prelude $P$, loops a shared 6-layer core $R$ four times, and finishes with a 3-layer coda $C$ and tied output head $W_"head"$:

$ x = op("RMSNorm")_"pre" (P(E("tokens", "images"))), quad s_0 = x $
$ u_t = op("RMSNorm")_"inj" (s_(t-1) + x), quad s_t = op("RMSNorm")_"out" (R(u_t)), quad t in {1, dots, k} $
$ hat(y) = W_"head" dot op("RMSNorm")_"final" (C(s_k)) $

This gives an effective depth of $L_"eff" = 3 + 4 times 6 + 3 = 30$ layers. We initialize residual output projections ($W_O$ and $W_"down"$) using effective depth rather than unique layer count: $sigma_"resid" = 0.02 / sqrt(2 L_"eff") approx 0.00258$.

*Why prelude normalization matters.* In a pre-norm transformer, residual norms grow with depth. Coming out of the 3-layer prelude, $x$ sits well above unit RMS. Meanwhile, $s_(t-1)$ exits $op("RMSNorm")_"out"$ at unit RMS. Without $op("RMSNorm")_"pre"$, adding $s_(t-1) + x$ lets the raw prelude drown out the refined loop state on every pass. Normalizing $x$ puts both terms on equal footing.

== Attention Stabilization and Hybrid 256K KV Cache

Running shared weights four times makes attention logits prone to drift. Every layer applies QK-RMSNorm @dehghani2023scaling before RoPE, gates attention outputs with a learned sigmoid projection, and uses SwiGLU @shazeer2020glu ($h = 2048$):

$ Q' = op("RoPE")(op("RMSNorm")_Q (W_Q x)), quad K' = op("RoPE")(op("RMSNorm")_K (W_K x)), quad V = W_V x $
$ op("Attn")(x) = W_O ( op("SDPA")(Q', K', V) dot.o sigma(W_g x) ), quad op("SwiGLU")(x) = W_"down" (op("SiLU")(W_a x) dot.o W_b x). $

In PyTorch 2.9.1 FlexAttention, FP32 RMSNorm can cast $Q'$ and $K'$ to float32 while $V$ stays in bfloat16. Casting $Q'$ and $K'$ back to `v.dtype` right after RoPE avoids compiled kernel dtype errors.

In every block, every third layer uses full causal attention and the other two use sliding-window attention ($W = 1024$). Unrolled at $k = 4$, this gives 20 SWA layers and 10 full-attention layers. With 4 KV heads of size 64 in BF16 (1 KiB per token per layer), total KV memory at $L = 262,144$ is:

$ op("KV")_"bf16" (L) = 4 n_"kv" d_h ( N_"full" dot L + N_"SWA" dot min(L, W) ) = 2.56 + 0.02 = 2.58 "GiB". $

During generation, Kestrel uses *last-loop KV caching*. Passes $0, dots, k - 2$ read the cached history without changing it. Only the final pass ($t = k - 1$) writes new $(K, V)$ entries to the cache. As @fig-kv shows, this cuts 256K KV memory by 8.9× compared with standard 30-layer MHA (23.04 GiB), and drops to 1.29 GiB with 8-bit KV quantization.

#apple-fig("figures/fig2_kv_cache.svg", width: 88%, lbl: "fig-kv", [
  KV-cache footprint at full 256K context across 30 effective layers. Combining 2:1 SWA ($W = 1024$), 3:1 GQA, and last-loop caching keeps 256K memory to 2.58 GiB in BF16 (1.29 GiB in FP8/Q8).
])

== Selective YaRN Scaling and Vision Compression

Sliding-window layers never attend past 1,024 tokens, so they keep $theta_"swa" = 10,000$ forever. Full-attention layers start at $theta_"full" = 500,000$ and apply YaRN @peng2023yarn with scale $s = L / L_0$ ($L_0 = 4096$, $beta_"fast" = 32$, $beta_"slow" = 1$) during Stage 2:

$ r(beta) = frac(d_h ln(L_0 / (2 pi beta)), 2 ln theta_"full"), quad gamma_i = op("clip")(frac(i - floor(r(beta_"fast")), ceil(r(beta_"slow")) - floor(r(beta_"fast"))), 0, 1) $
$ omega_i^"YaRN" = gamma_i frac(omega_i, s) + (1 - gamma_i) omega_i, quad m = 0.1 ln(s) + 1. $

Folding the temperature $m$ into the cached cosine and sine tables scales dot products by $m^2$ at zero runtime cost.

For vision, SigLIP 2 NaFlex @tschannen2025siglip2 turns a 512×512 image into 32×32 = 1,024 patch vectors of width 768. Kestrel groups each 4×4 patch block via pixel shuffle into 64 vectors of size 12,288, then projects them through a two-layer GELU MLP to 64 visual tokens of width 768. Image slots are always masked (`ignore_index = -1`) out of the cross-entropy loss.

// =========================================================================
// 3. ABLATIONS
// =========================================================================
= Controlled Loop Ablations (M3d)

Before scaling to 18B tokens, we ran a 6-arm ablation at 41.4M unique parameters on one A100-40GB (22h 48m total). Every arm trained on the exact same 2.0B tokens across 16 decontaminated domains (`seq = 2048`, `W = 512`, WSD schedule). Two unshared models framed the test: a parameter-matched 8-layer floor (`B_unsh8`, 41.4M) and a FLOP-matched 18-layer ceiling (`D_unsh18`, 72.2M). Results appear in @tab-m3d and @fig-m3d.

#apple-table(
  columns: (0.95fr, 0.72fr, 0.58fr, 2.05fr, 0.88fr, 0.88fr, 0.78fr, 0.96fr),
  align: (left, right, right, left, right, right, right, right),
  highlight-row: 5,
  dividers: (2, 6),
  lbl: "tab-m3d",
  caption: [Controlled 6-arm loop ablation at 2.0B tokens (8-task cloze benchmark at 500 items/task). Highlighted row marks our selected recipe (`P_fixed4`), which closes 62.4% of the validation-loss gap to 72.2M `D_unsh18` and lands within 0.15 points on downstream accuracy.],
  [*Arm*], [*Params*], [*Eff. L*], [*Recipe*], [*Val\@k1 ↓*], [*Val\@k4 ↓*], [*Gap*], [*Bench ↑*],
  [B\_unsh8], [41.4M], [8], [Unshared 8L (floor)], [2.7614], [—], [0.0%], [34.33%],
  [Q\_k4mix], [41.4M], [18], [add, $k tilde [1,1,0,8]$, 1.5e-3], [2.8235], [2.7003], [42.5%], [33.35%],
  [N\_depth], [41.4M], [18], [depth, $k tilde [1,1,0,8]$, 1.5e-3], [2.8178], [2.6942], [46.8%], [33.98%],
  [Q\_lr3e3], [41.4M], [18], [add, $k tilde [1,1,0,8]$, 3e-3], [2.8185], [2.6930], [47.6%], [34.55%],
  [*P\_fixed4*], [*41.4M*], [*20*], [*add, fixed $k = 4$, 1.5e-3*], [3.7463], [*2.6718*], [*62.4%*], [*35.58%*],
  [D\_unsh18], [72.2M], [18], [Unshared 18L (ceiling)], [2.6177], [—], [100.0%], [35.73%],
)

#apple-fig("figures/fig1_m3d_ablation.svg", lbl: "fig-m3d", [
  M3d 6-arm ablation at 2.0B tokens. (A) Every 41.4M looped arm beats the parameter-matched floor across all 16 domains, with `P_fixed4` closing 62.4% of the gap to the 72.2M ceiling. (B) Downstream 8-task accuracy lands within 0.15 points of the 74% larger model.
])

Four lessons shaped Kestrel:
1. *Looping wins across every domain:* All four looped 41.4M arms beat `B_unsh8` on 16/16 domains by 0.061 to 0.090 nats.
2. *Fixed $k = 4$ gives peak accuracy:* `P_fixed4` beat elastic `Q_k4mix` by 0.0285 nats at the same learning rate. It even beat 72.2M `D_unsh18` outright on HellaSwag, WinoGrande, OpenBookQA, and MMLU.
3. *Simple injection beats learned depth attention:* Softmax attention over loop states (`N_depth`) cost 10% speed and lost on both loss and accuracy to raising the learning rate to 3e-3 on plain additive injection (`Q_lr3e3`).
4. *Clear early-exit trade-off:* Training only at $k = 4$ hurts $k = 1$ loss (3.7463). We trade zero-shot early exit for peak 4-loop quality.

// =========================================================================
// 4. TRAINING CURRICULUM
// =========================================================================
= Four-Stage Training Curriculum (23.96B Tokens)

Kestrel trains in four stages. Each stage loads the previous checkpoint with a fresh AdamW optimizer and a Warmup-Stable-Decay (WSD) schedule @hu2024minicpm. Whenever $B dot T > 8192$ tokens, cross-entropy runs in checkpointed 4,096-token chunks (`_chunked_loss`). This saves over 32 GB of peak VRAM at 256K context.

Every dataset passes three checks before tokenization: 13-gram decontamination against all evaluation benchmarks, special-token sanitization so raw web or code text never turns into control tokens, and exact deduplication (including 64-bit blake2b image hashing across all 11 vision sources, removing 8,455 duplicates).

== Stage 1: 4K Pretraining and WSD Annealing (18.0B Tokens)

Stage 1 scaled the `P_fixed4` recipe to 107.8M unique parameters and ran for 34,332 steps (524K tokens/step, `seq = 4096`, `lr = 2e-3 -> 0`) across 26 web, code, math, multilingual, and agentic domains. At step 27,465 (14.4B tokens), linear decay and the high-quality anneal mix turned on (@fig-s1).

#apple-fig("figures/fig3_stage1_wsd.svg", lbl: "fig-s1", [
  Stage 1 pretraining trajectory parsed directly from training logs (18.0B tokens at 4K). (A) Validation loss stays flat on a healthy plateau before dropping 0.49 nats during the 20% WSD cooldown (2.1429 → 1.6510). (B) Eight-task accuracy rises steadily from 34.27% to 38.45%.
])

Final Stage 1 per-task scores (500-item tracking slice, $k = 4$): BoolQ 56.0%, WinoGrande 52.4%, ARC-Easy 49.4%, HellaSwag 35.8%, CommonsenseQA 31.6%, OpenBookQA 30.0%, MMLU 27.8%, and ARC-Challenge 24.6% (38.45% average).

=== Mechanistic Evidence: Self-Organization of Loop Dynamics

To check that the shared 6-layer block does not collapse into an identity map on later passes, our trainer logs the mean $L_2$ hidden-state change $norm(s_t - s_(t-1))_2$ on each loop $t in {1, 2, 3, 4}$. @fig-loops shows a clear pattern across the 18B run. At step 20, each pass shrinks the change (`[4.92, 1.92, 0.74, 0.29]`). Over training, the block splits on its own into a 4-stage pipeline (`[38.83, 24.88, 52.99, 42.30]`). Loop 3 makes the biggest move right before Loop 4 polishes the state for the coda.

#apple-fig("figures/fig4_loop_norms.svg", width: 92%, lbl: "fig-loops", [
  Per-loop hidden-state displacement $norm(s_t - s_(t-1))_2$ across all 34,332 Stage 1 steps. Rather than collapsing, the shared block differentiates into four distinct functional passes that remain stable through Stage 3b (`[38.86, 24.66, 61.96, 37.18]`).
])

== Stage 2: 64× Context Extension (4K → 256K, 2.9B Tokens)

Stage 2 stretches context in four steps: 16K, 64K, 128K, and 256K (YaRN $s = 4, 16, 32, 64$). We use FlexAttention document masking with a 40% long-document / 60% short-anneal replay mix. Long documents (books, arXiv papers, long PDFs, SWE traces) stream in order across windows. Short documents pack into the leftover space with masked boundaries (@tab-s2 and @fig-s2).

#apple-table(
  columns: (0.9fr, 0.85fr, 0.72fr, 0.72fr, 0.88fr, 0.92fr, 0.95fr, 1.65fr),
  align: (left, right, right, right, right, right, right, right),
  highlight-row: 5,
  dividers: (2,),
  lbl: "tab-s2",
  caption: [Stage 2 progressive YaRN context extension (2.9B tokens). Stage 2 `all@k4` averages all 36 splits (26 short + 10 long evaluated at native length), whereas Stage 1 averages the 26 short splits at 4K.],
  [*Stage*], [*Context*], [*YaRN $s$*], [*Tokens*], [*all ↓*], [*books ↓*], [*lm128k ↓*], [*8-Task (Peak / Final) ↑*],
  [Stage 1], [4,096], [1], [18.0B], [1.6510], [—], [—], [38.45% / 38.45%],
  [Stage 2a], [16,384], [4], [1.0B], [1.7753], [3.1117], [2.7596], [38.92% / 38.40%],
  [Stage 2b], [65,536], [16], [0.8B], [1.7202], [2.8911], [2.6188], [*39.25%* / *39.25%*],
  [Stage 2c], [131,072], [32], [0.7B], [*1.6766*], [3.1559], [*2.5828*], [39.05% / 38.75%],
  [*Stage 2d*], [*262,144*], [*64*], [*0.4B*], [1.6948], [*2.7293*], [2.6172], [39.20% / 38.83%],
)

#apple-fig("figures/fig5_stage2_longctx.svg", lbl: "fig-s2", [
  64× context extension parsed from Stage 2 logs. (A) Short-context 8-task accuracy shows positive transfer, peaking at 39.25% and closing at 38.83% at 256K (+0.38 points over Stage 1). (B) Long-book validation loss drops sharply to 2.73 at 256K.
])

On pre-SFT RULER needle-in-a-haystack tests @hsieh2024ruler, raw base checkpoints score 65.0%–66.7% at 64K and 20.0% at 128K on `niah_single_1`. Exact-key extraction at 256K sits at 0.0% before SFT even though 256K perplexity is low (1.6948). Base models can read across 256K tokens, but they need Stage 4 instruction tuning to output bare extracted keys.

== Stage 3: Vision Alignment and Unfrozen Joint Training (2.5B Tokens)

Stage 3 starts from the 256K checkpoint (keeping YaRN $s = 64$), attaches SigLIP 2 NaFlex, and trains on 1,016,089 deduplicated multimodal examples across 11 caption, document, formula, chart, code, UI, and OCR sources.

- *Stage 3a (Frozen SigLIP 2, 0.5B tokens, 953 steps):* Aligns the random projector on a 50/50 vision-text mix. Vision loss dropped from 1.5061 to 1.4419 and 8-task text accuracy held at 38.45%. Dense OCR (`rendered_text`) crept up from 3.29 to 3.57, showing that a frozen contrastive ViT drops fine character detail.
- *Stage 3b (Unfrozen SigLIP 2, 2.0B tokens, 3,814 steps):* Unfreezing all 86M vision weights end-to-end (with SigLIP 2 gradient checkpointing holding L4 VRAM to 8.1 / 23 GB) broke the OCR and formula ceiling right away (@tab-s3 and @fig-s3).

#apple-table(
  columns: (1.35fr, 0.76fr, 0.76fr, 0.78fr, 0.76fr, 0.76fr, 0.8fr, 0.76fr, 0.92fr),
  align: (left, right, right, right, right, right, right, right, right),
  highlight-row: 7,
  dividers: (2,),
  lbl: "tab-s3",
  caption: [Stage 3a (frozen SigLIP 2) vs Stage 3b (unfrozen end-to-end) validation loss across vision domains and text retention (all evaluated at $k = 4$). \*Steps 500–3,500 used `eval_micro = 4`; the final resumed 214 steps used `eval_micro = 1` (8-task bench is fixed and unaffected).],
  [*Checkpoint*], [*all ↓*], [*img ↓*], [*Formula*], [*LaTeX*], [*Chart*], [*Docling*], [*OCR*], [*8-Task ↑*],
  [3a final (953)], [1.8680], [1.4419], [0.4315], [1.0547], [0.6170], [1.2594], [3.5669], [38.45%],
  [3b step 500], [1.8722], [1.3637], [0.2733], [0.6429], [0.5419], [1.2148], [3.4479], [—],
  [3b step 1,000], [1.8627], [1.3320], [0.1824], [0.4613], [0.4911], [1.2091], [3.4335], [38.62%],
  [3b step 2,000], [1.8571], [1.3322], [0.1366], [0.3674], [0.4193], [1.2058], [3.4479], [*38.88%*],
  [3b step 2,500], [1.8550], [1.2968], [0.1221], [0.3321], [0.4032], [1.1967], [*3.3668*], [—],
  [3b step 3,500], [*1.8475*], [1.2912], [0.0920], [0.2848], [0.3424], [1.2217], [3.3958], [—],
  [*3b final* (3,814)\*], [1.8653], [*1.1775*], [*0.0830*], [*0.2700*], [*0.2630*], [*1.1613*], [3.4136], [*38.67%*],
)

#apple-fig("figures/fig7_stage3_vision.svg", width: 94%, lbl: "fig-s3", [
  Stage 3a (frozen) vs Stage 3b (unfrozen end-to-end). Unfreezing SigLIP 2 cut SynthFormulaNet by 81%, latexformulas by 74%, SynthChartNet by 57%, and snapped OCR out of its frozen stall while lifting text MMLU to 29.0%.
])

== Stage 4: Controllable Reasoning, Tool Use, and Multimodal SFT (0.5B Tokens)

Stage 4 turns the Stage 3b checkpoint into an assistant over 953 steps (`batch = 128`, `seq = 4096`, `lr = 5e-5 -> 0`) with assistant-only loss masking. Instead of editing the tokenizer, we put a single control line at the top of each system prompt (`Reasoning: none | low | medium | high`). Training tags are bucketed by `<think>` length (@tab-effort), and `kestrel.cli.chat` adds a soft-close budget guard at inference.

#apple-table(
  columns: (0.75fr, 1.35fr, 1.45fr, 0.78fr, 1.45fr),
  align: (left, left, left, right, left),
  lbl: "tab-effort",
  caption: [Four-level controllable reasoning effort calibration (training bucketing and default inference think budgets).],
  [*Effort*], [*System Directive*], [*Training Calibration*], [*Budget*], [*Target Behavior*],
  [None], [`Reasoning: none`], [No `<think>` (+ Vision SFT)], [0 tok], [Immediate direct answer],
  [Low], [`Reasoning: low`], [`<think>` $<= 1000$ chars], [256 tok], [Short sanity-check trace],
  [Medium], [`Reasoning: medium`], [`<think>` 1,001–3,500 chars], [1,024 tok], [Multi-step math, code, tools],
  [High], [`Reasoning: high`], [`<think>` $> 3500$ chars], [3,072 tok], [Extended chain-of-thought],
)

A deterministic router balances four sources: 35% paired `think`/`no_think` chat, math, and code (SmolTalk2 @allal2025smollm2, Nemotron-v1), 30% tool use and abstention (Nemotron-Agentic-v2, When2Call, SmolAgents, Hermes), 30% assistant-only VQA, OCR, chart, and UI data (Docmatix + 8 FineVision sets, raw captions dropped), and 5% base text replay.

*Stage 4a (953 steps) and Stage 4b AnyRes Multi-Tile Vision (114 steps).* Stage 4a cut 20-source `sft@k4` from 1.6136 to 1.3058 (`When2Call` 2.4760 → 0.6294) and raised the 8-task benchmark to 38.82% (38.92% peak at step 500). Next, Stage 4b (`--anyres-tiles 4`, 0.06B tokens, 65% AnyRes vision + 35% ChatMix/text replay) kept small text sharp on dense documents and charts. It splits high-res images into `[global_512, tile_1..N]` (up to 1+4 = 5 tiles, 320 tokens) using Kestrel's existing multi-image scatter. Stage 4b cut `img@k4` from 1.4740 to 1.3916 (`Docmatix` 1.7765, `DoclingMatix` 1.1735, `SynthChartNet` 0.3019, `SynthFormulaNet` 0.0826) and lowered `sft@k4` to 1.2708. It closed at 38.88% on the 8-task benchmark, hitting a new high of 27.0% on ARC-Challenge (@fig-s4).

#apple-fig("figures/fig9_stage4_sft.svg", width: 92%, lbl: "fig-s4", [
  Stage 4a (0.50B tokens) and Stage 4b AnyRes multi-tile vision (0.06B tokens). Hybrid SFT cut `When2Call` by 1.85 nats, and 4-tile AnyRes dropped 9-source `img@k4` from 1.474 to 1.392 while pushing `sft@k4` to 1.271.
])

== Self-Speculative Decoding (`k = 1` LoRA Drafter + Free N-Gram Lookup)

Instead of shipping a second draft model or changing $k = 4$ weights, we add rank-16 LoRA adapters (`1.95M` params, 3.94 MB in BF16) to the recurrent and coda layers (`kestrel/model/drafter.py`). During $k = 4$ verification, the LoRA branch turns off completely, so `k4_ce` stays bit-identical at 1.8345. During drafting, it runs at $k = 1$ (12 effective layers instead of 30) alongside free CPU n-gram lookup, then verifies drafts in one $k = 4$ pass with exact KV rollback.

Distilling from frozen $k = 4$ logits for 400 steps (11.9 minutes on an RTX PRO 6000 Blackwell) cut $k = 1$ validation loss from 5.2090 to 2.3609 (-2.85 nats). It also cut $op("KL")(k=4 || k=1)$ by 82.6% (3.4922 → 0.6079) and lifted top-1 agreement with $k = 4$ from 25.68% to 66.47%. Across four 96-token prompts in BF16 CUDA, self-speculative decoding averaged 3.33 tokens per verification step. Mean decode speed jumped *1.97×* (59.10 → 116.26 tok/s), peaking at 2.75× (155.43 tok/s) on context extraction (@fig-spec).

#apple-fig("figures/fig10_speculative.svg", width: 92%, lbl: "fig-spec", [
  Measured CUDA BF16 decode speed comparing sequential $k = 4$ (30 effective layers) with self-speculative decoding (3.94 MB $k = 1$ LoRA drafter + free n-gram lookup, verified at frozen $k = 4$).
])

On Apple Silicon (`MPS`, eager PyTorch FP16), Kestrel's 107.8M LM core gets 27.4 ms TTFT at 128 tokens (98.9 ms at 512; 311.0 ms at 2,048). It decodes at 87.5 tok/s at $k = 4$ and 220.6 tok/s at $k = 1$ (2.52× faster) before any quantization or MLX kernels.

// =========================================================================
// 5. SYSTEMS ENGINEERING
// =========================================================================
= Systems Engineering Post-Mortems

*The 766.71 GiB inference OOM.* On our first 128K test, a 107.8M model (215 MB weights) tried to allocate 766.71 GiB of VRAM for a single prompt. Tracing found three bugs stacked together. First, `generate()` was missing `@torch.no_grad()`. Second, changing prompt lengths hit TorchDynamo's `recompile_limit = 8` on prompt 9 and fell back silently to eager $O(L^2)$ attention. Third, an all-zero segment mask blocked the FlashAttention2 SDPA path on full-attention layers. We split the train and eval compile caches, added `@torch.no_grad()`, routed full-attention prefill to FlashAttention2 SDPA, and right-padded SWA prefill lengths to powers of 2. That cut 128K VRAM by \~90× (to 8.45 GB, 4.69 s/prompt) and enabled 256K prefill at 21.40 GB (\~9 s/prompt, @fig-oom).

#apple-fig("figures/fig6_inference_oom.svg", width: 88%, lbl: "fig-oom", [
  Long-context prefill peak VRAM before and after fixing `@torch.no_grad()`, FlashAttention dispatch, and power-of-2 SWA bucketing (log scale; bars start at 0.5 GB).
])

*Container thread crash and packing guards.* In early Stage 4 tests on a `pids.max`-limited container, step-250 eval crashed with `libgomp: Thread creation failed`. Nine validation `VisionMix` iterators each spawned 16 worker threads alongside uncapped PyArrow and OpenMP pools. Sharing one 8-worker `_VISION_POOL`, capping PyArrow and OpenMP threads, saving checkpoints before eval, and bounding skipped long rows in `ChatMix` held live threads to 53–56 with zero growth across evals.

*Checkpoint vs shipped size.* Training checkpoints (`ckpt.pt`, 2.44 GB) keep three FP32 copies of each weight: master weights plus AdamW moments $m$ and $v$. Dropping optimizer states brings shipped weights down to 407 MB in BF16, \~215 MB in 8-bit, and \~120 MB in 4-bit (@fig-foot).

#apple-fig("figures/fig8_footprint.svg", width: 88%, lbl: "fig-foot", [
  Resumable FP32+AdamW training checkpoint (2,445 MB) compared with shipped Kestrel deployment weights (407 MB BF16, 215 MB `Q8_0`, 120 MB `Q4_K_M`).
])

// =========================================================================
// 6. EVALUATION & PEER COMPARISON
// =========================================================================
= Evaluation Protocol and Peer Comparison

During training (Stages 1–3b), we tracked progress on a fixed 500-item-per-task slice of our 8-task cloze suite (@tab-prog). For final release and peer comparison, we use a strict *zero-subset rule*: every model runs on 100% of every official split with the exact same prompt format and scoring code.

#apple-table(
  columns: (1.55fr, 0.72fr, 0.78fr, 0.78fr, 0.72fr, 0.74fr, 0.76fr, 0.74fr, 0.76fr, 0.88fr),
  align: (left, right, right, right, right, right, right, right, right, right),
  highlight-row: 5,
  lbl: "tab-prog",
  caption: [Kestrel 8-task cloze progression across all training stages (500-item tracking slice, $k = 4$, accuracy \% ↑). Long-context extension, unfrozen vision, hybrid SFT, and AnyRes multi-tile all produced net gains over Stage 1.],
  [*Checkpoint*], [*Hella*], [*ARC-E*], [*ARC-C*], [*Wino*], [*OBQA*], [*BoolQ*], [*CSQA*], [*MMLU*], [*Avg ↑*],
  [Stage 1 (4K)], [35.8], [49.4], [24.6], [52.4], [30.0], [56.0], [31.6], [27.8], [38.45%],
  [Stage 2b (64K)], [35.8], [51.2], [25.0], [*54.4*], [29.8], [56.6], [*33.0*], [28.2], [*39.25%*],
  [Stage 2d (256K)], [35.6], [51.0], [24.8], [53.6], [29.6], [56.4], [32.2], [27.4], [38.83%],
  [Stage 3b (VLM)], [35.2], [51.4], [24.4], [51.0], [29.4], [56.4], [32.6], [*29.0*], [38.67%],
  [*Stage 4b (AnyRes)*], [*36.8*], [*51.0*], [*27.0*], [50.2], [29.2], [*57.8*], [31.0], [28.0], [38.88%],
)

For final release, every model ran on *100% of every official benchmark split* with zero subsets and identical scoring: 33,890 multiple-choice items across 8 tasks (HellaSwag 10,042; ARC-Easy 2,376; ARC-Challenge 1,172; WinoGrande 1,267; OpenBookQA 500; BoolQ 3,270; CommonsenseQA 1,221; MMLU 14,042), 11,937 VQA items across 4 datasets (DocVQA 5,349; ChartQA 2,500; OCRBench 1,000; AI2D 3,088), and 5,276 GSM8K generations across all four reasoning modes ($1,319 times 4$).

*Full 33,890-Item Text Cloze Comparison.* Under this shared harness (@tab-peer, @fig-peer), Kestrel (107.8M unique LM params, 23.9B tokens, 256K context) scores *39.23%*. It beats *GPT-2 Small* (124M, 40B tokens, 35.20%) by *+4.03 points* and *Pythia-160M* (160M, 300B tokens, 33.19%) by *+6.04 points* using 33% fewer LM parameters and 12.5× less data. Against heavily trained dense models, Kestrel lands within *3.88 points* of *SmolLM2-135M* (43.11%) on *83× fewer tokens* (23.9B vs 2,000B). It also sits within *5.99 points* of *Qwen3-0.6B* (45.22%) on *5.6× fewer LM parameters* and *1,500× fewer tokens* (23.9B vs 36,000B), while adding 256K context, vision, and controllable reasoning.

#[
#set text(size: 7.3pt)
#apple-table(
  columns: (1.58fr, 0.64fr, 0.64fr, 0.58fr, 0.62fr, 0.72fr, 0.72fr, 0.62fr, 0.64fr, 0.64fr, 0.62fr, 0.66fr, 0.84fr),
  align: (left, right, right, right, right, right, right, right, right, right, right, right, right),
  highlight-row: 1,
  dividers: (2, 4, 6),
  lbl: "tab-peer",
  caption: [100% full-split 8-task cloze comparison across 33,890 official items (zero subsets, identical length-normalized log-likelihood harness, accuracy \% ↑). Kestrel is evaluated at $k = 4$ (30 effective layers, 107.8M unique LM params inside 203.6M VLM).],
  [*Model*], [*LM*], [*Tok*], [*Ctx*], [*Hella*], [*ARC-E*], [*ARC-C*], [*Wino*], [*OBQA*], [*BoolQ*], [*CSQA*], [*MMLU*], [*Avg ↑*],
  [*Kestrel (Ours)*], [*108M*], [*23.9B*], [*256K*], [36.16], [50.76], [27.99], [51.22], [29.00], [58.93], [31.94], [27.87], [*39.23%*],
  [GPT-2 Small], [124M], [40B], [1K], [31.50], [40.11], [22.78], [53.99], [25.60], [49.94], [31.12], [26.56], [35.20%],
  [Pythia-160M], [160M], [300B], [2K], [30.39], [37.67], [22.78], [50.04], [24.20], [44.13], [29.81], [26.46], [33.19%],
  [SmolLM2-135M], [135M], [2.0T], [8K], [43.20], [59.68], [29.18], [52.09], [32.40], [60.18], [36.94], [31.24], [43.11%],
  [SmolLM2-360M], [360M], [4.0T], [8K], [56.32], [69.28], [38.40], [58.09], [35.60], [61.38], [45.05], [34.90], [49.88%],
  [Qwen3-0.6B], [600M], [36T], [32K], [47.25], [56.78], [34.56], [55.49], [32.80], [63.21], [40.54], [31.16], [45.22%],
  [SmolLM3-3B], [3.0B], [11T], [128K], [75.83], [77.99], [54.18], [66.77], [47.20], [82.69], [58.07], [41.43], [63.02%],
)
]

#apple-fig("figures/fig11_peer_comparison.svg", width: 96%, lbl: "fig-peer", [
  100% full-split 8-task cloze comparison (33,890 items, zero subsets). (A) Average accuracy across all seven models under the identical evaluation harness; (B) Data-efficiency frontier plotting training tokens (log scale) against 8-task accuracy.
])

*Full 11,937-Item Multimodal VQA, Stage 4c–4d Polish, and 50/50 Model Soup.* We scored Kestrel head-to-head against *SmolVLM-256M-Instruct* (256M params) using identical prompts and answer matching across all 11,937 official VQA items (@tab-vqa, @fig-vqa). Stage 4b (`--anyres-tiles 4`) *beats SmolVLM-256M-Instruct on full AI2D (3,088 science diagrams) by +3.82 points* (*51.55%* vs 47.73%), while trailing on OCR-heavy splits. To test whether resolution and crisp OCR data were the bottleneck, we ran three targeted follow-ups on the exact same 203.6M weights: (i) *Stage 4c* (`--anyres-tiles 6`, 0.25B tokens across 11 `the_cauldron` OCR/chart/doc splits + 15% FineWeb-Edu replay) dropped OCR val loss from 5.327 to 0.887 and jumped ChartQA (`15.92% → 37.08%`, 2.33×), OCRBench (`6.30% → 18.80%`, 2.98×), and DocVQA (`5.31% → 15.50%`, 2.92×) while keeping text loss flat (`2.945 → 2.940`); (ii) *Stage 4d* (0.10B tokens of resolved 16K 5-harness `nvidia/Open-SWE-Traces` v2.0 + 25% AnyRes replay) reached 1.0915 5-harness SWE loss and a new high of *15.74%* on DocVQA with zero vision drift; and (iii) a *50/50 Model Soup* (`0.5 * Stage 4b + 0.5 * Stage 4d`) pulled AI2D back up by +6.51 points (`30.18% → 36.69%`) while keeping 2.1×–2.7× of the OCR/chart gains.

#apple-table(
  columns: (1.25fr, 0.72fr, 0.95fr, 0.95fr, 0.98fr, 0.98fr, 1.15fr),
  align: (left, right, right, right, right, right, right),
  highlight-row: 5,
  dividers: (5,),
  lbl: "tab-vqa",
  caption: [100% full-split multimodal VQA comparison (11,937 items, zero subsets, identical answer matching) across Kestrel 4b (`tiles=4`), 4c (`tiles=6` OCR polish), 4d (`16K` SWE + VLM), 50/50 Model Soup, and `SmolVLM-256M-Instruct`.],
  [*Benchmark*], [*Items*], [*4b (`t=4`)*], [*4c (`t=6`)*], [*4d (SWE)*], [*50/50 Soup*], [*SmolVLM-256M*],
  [AI2D (`test`)], [3,088], [*51.55%*], [30.12%], [30.18%], [*36.69%*], [47.73%],
  [ChartQA (`test`)], [2,500], [15.92%], [*37.08%*], [36.56%], [33.60%], [*42.72%*],
  [OCRBench (`test`)], [1,000], [6.30%], [*18.80%*], [*18.80%*], [15.60%], [*59.00%*],
  [DocVQA (`val`)], [5,349], [5.31%], [15.50%], [*15.74%*], [14.21%], [*64.61%*],
  [*4-Dataset Mean*], [11,937], [19.77%], [*25.38%*], [25.32%], [25.02%], [53.52%],
)

#apple-fig("figures/fig12_vqa_comparison.svg", width: 88%, lbl: "fig-vqa", [
  100% full-split VQA comparison (11,937 official items) across Kestrel 4b, 4d (`tiles=6`, 16K SWE), 50/50 Model Soup, and SmolVLM-256M-Instruct.
])

*Zero-Subset Hard Reasoning vs `LiquidAI/LFM2.5-230M` (12,230 Items).* Under the identical single-pass cloze harness, Kestrel (`107.8M` LM, `23.9B` tokens) scores *25.25%* (`50/198`, random `25.0%`) on full *GPQA Diamond* vs *27.27%* (`54/198`, 4 items apart) for `LFM2.5-230M` (`230M` params, `19T` tokens). On full *MMLU-Pro* (`12,032` items, random `10.0%`), Kestrel scores *11.35%* (`1,366/12,032`) vs `LFM2.5-230M`'s *11.88%* (`1,429/12,032`)—within *0.53 points* on *792× less training data*.

*Controllable Reasoning Effort and Stage 5 GRPO RLVR (Full 1,319-Item GSM8K).* Sweeping all four `Reasoning: <effort>` tags across the full 1,319-item GSM8K test split (5,276 greedy runs via exact left-padded batched decode) confirms monotonic length control from one system line: `none` emits 0.0% `<think>` blocks (192.0 total tokens), `low` triggers `<think>` on 84.7% of items (215.7 think / 427.0 total), `medium` reaches 94.0% closed `<think>` traces (961.0 think / 1,216.0 total), and `high` runs to the 1,280-token cap (1,278.1 total). Because greedy decoding at 107.8M scale stays below 1% exact match (`0.68% / 0.61% / 0.30% / 0.53%`) due to repetition loops, we ran *Stage 5 GRPO RLVR* from scratch (`kestrel/training/train_grpo.py`, 150 steps × 128 rollouts = 19,200 verifiable GSM8K rollouts, frozen SigLIP 2, Schulman `k3` KL $beta = 0.02$). Clean EOS stopping jumped from 13.3% to *99.2%*, 4-gram diversity rose from 0.697 to *0.973*, and greedy output lengths tightened cleanly (`low` 294, `medium` 722, `high` 742). Direct `none` GSM8K edged up (`0.68% → 0.76%`), while overall greedy math accuracy remained under 1% (`0.76% / 0.15% / 0.45% / 0.15%`) because 108M base `pass@8` is only 1–3%—confirming that RLVR kills loops and amplifies existing `pass@k` but needs larger pretraining budgets to unlock multi-step arithmetic. Re-distilling the 3.94 MB $k = 1$ LoRA drafter on Stage 5 cut $op("KL")(k=4 || k=1)$ by 72.2% (`2.963 → 0.825`) and delivered a *2.73× mean CUDA speedup* (`66.25 → 181.02` tok/s, peaking at *3.47×* / `213.36` tok/s).

// =========================================================================
// 7. LOOP-UPCYCLING + LIVE 1.7B KL DISTILLATION
// =========================================================================
= Scaling Beyond 24B Tokens: Loop-Upcycling and Live Distillation

The from-scratch 107.8M Kestrel model validates every piece of our architecture—looped depth, 2:1 SWA + YaRN 256K context, unfrozen SigLIP 2, controllable reasoning, and `k = 1` self-speculative LoRA decoding—yet 24B scratch tokens hit a clear data wall against 2T–36T lab models on broad knowledge and multi-step math.

To close that gap on a solo budget, we introduce *Loop-Upcycling + Live Logit Distillation* (`kestrel/training/upcycle.py`, `kestrel/training/distill.py`). We fold a 32-layer dense donor (`SmolLM2-360M`, 361.8M params, 4T tokens) into Kestrel's looped layout—`4 prelude + 6 shared recur × 4 + 4 coda = 32` effective layers (*184.8M unique LM params*, 49% smaller weights, 2:1 SWA-1024 + Full YaRN)—and distill it live against a frozen 11T-token same-tokenizer teacher (`SmolLM2-1.7B`, identical 49,152 vocab). Three design choices make conversion clean:

1. *Bit-exact RoPE permutation (`9.1e-5` max error):* Permuting `Q` and `K` weight rows once from Hugging Face rotate-half pairs to Kestrel interleaved pairs matches unlooped `SmolLM2-360M` logits to `9.1e-5`.
2. *Zero-shock residual loop conditioning (`inject="residual"`):* Replacing `inj_norm`/`out_norm` with zero-initialized per-loop gates $g_t$ and embeddings $e_t$ ($u_t = s_(t-1) + g_t dot op("RMSNorm")_"pre" (x) + e_t$) avoids activation scale shock at step 0 while letting the shared 6-layer block distinguish loops 1–4.
3. *Block selection over weight averaging:* Across six ways to initialize the 6 shared layers from `L4..L27` (@tab-upcycle), averaging across depths cancels orthogonal heads (step-0 loss 8.21), whereas copying block 2 (`L10..L15`) drops step-0 loss to *5.37* and beats `k = 1` (6.23) before step 1.

#apple-table(
  columns: (1.5fr, 1.8fr, 1.0fr, 1.0fr),
  align: (left, left, right, right),
  highlight-row: 1,
  lbl: "tab-upcycle",
  caption: [Step-0 folding ablation for Loop-Upcycling `SmolLM2-360M` (32L, 361.8M) into `Kestrel-185M` (`4 + 6×4 + 4 = 32` eff. layers, 184.8M unique params, zero gradient steps).],
  [*Init Mode*], [*Source Middle Layers*], [*Step-0 Loss ($k = 4$) ↓*], [*Step-0 Loss ($k = 1$)*],
  [*`second` (selected)*], [*`L10..L15`*], [*5.3673*], [6.2293],
  [`stride`], [`L4, 8, 12, 16, 20, 24`], [6.0896], [6.0177],
  [`first`], [`L4..L9`], [6.2994], [6.5450],
  [`last`], [`L22..L27`], [7.9611], [5.2834],
  [`avg`], [Mean of 4 blocks (`L4..L27`)], [8.2146], [—],
  [`weighted`], [`[0.15, 0.35, 0.35, 0.15]`], [8.4581], [—],
  [`third`], [`L16..L21`], [9.3168], [7.7064],
)

Distillation minimizes $cal(L) = 0.3 op("CE")(z_S, y) + 0.7 T^2 op("KL")(op("softmax")(z_T / T) || op("softmax")(z_S / T))$ ($T = 1.5$) via single-pass streaming 4,096-token chunks (`chunked_kl_ce_loss_backward`, verified bit-exact to `1.86e-9` grad diff with zero 49K-vocab softmax recomputation). Compiled on a single H100 80GB (`47.1K` tok/s at `688 W`) across FineWeb-Edu (45%), FineMath-4plus (25%), Cosmopedia-v2 (20%), and SmolTalk (10%), Phase 1 ran `1.50B` tokens (`5,722` steps, `9.0` hours, `~\$39.50`), cutting validation KL by *87.6%* (`4.2662 → 0.5308`) and organizing the zero-initialized loop gates into a progressive ramp `[0.058, 0.500, 0.673, 0.729]`.

From that Phase 1 base, we ran staged YaRN context extension (`8K → 64K → 256K`, `s = 32`, `3.20 GiB` BF16 KV cache, `all@k4 = 1.9685`), attached an unfrozen *`2×2` pixel-shuffle SigLIP 2 NaFlex projector* (`256` visual tokens/tile, `274.56M` total VLM params) trained across 21 open vision corpora (12 `the_cauldron` OCR/chart/doc splits plus Ai2 `pixmo-docs`, `MolmoWebMix2-VQA`, and `Molmo2-SynMultiImageQA`), followed by balanced SFT (`160M` tokens), verifiable GSM8K GRPO (`50` steps, `6,400` rollouts, clean EOS `98.4%–100%`), and a synced `4.84 MB` `k = 1` LoRA drafter (`KL(k=4||k=1)` cut `72.1%`, top-1 agreement `66.18%`). Critically, we also upgraded recurrent KV caching (`kestrel/model/lm.py`) from last-loop sharing to *exact per-loop KV caches (`rec_0..rec_3`)* inside the same `2.58–3.20 GiB` budget, eliminating cached-decode subspace drift.

*Zero-Subset Single-Checkpoint Results (Phase 1 Base vs Phase 5 Final).* @tab-k185 separates the Phase 1 distilled base from the final shipped Phase 5 multimodal checkpoint so every claim maps cleanly to its exact weights. Phase 1 Base hits *30.81%* (`61/198`) on full GPQA Diamond—*+3.54 points* over `LiquidAI/LFM2.5-230M` (`27.27%`, `19T` tokens)—and *40.28%* on 8-task cloze. Phase 5 Final climbs to *41.17%* on 8-task cloze (beating `SmolLM2-135M` on ARC-C `30.72%`, OBQA `33.60%`, and CSQA `37.02%`) and *11.59%* on MMLU-Pro (`1,395/12,032`), while cloze GPQA Diamond dips to `24.75%` (`-12/198`, ~`1.9σ` post-training distribution shift). A 50/50 LM weight soup of Phase 1 Base and Phase 5 Final recovered only `+2` GPQA items (`25.76%`, cloze `41.19%`) while breaking chat and EOS stopping, so Phase 5 Final remains the shipped checkpoint. For sub-300M architectural context, Ai2's `Olmicro-275M-Base` (`275.5M` params, 10L 4:1 Gated DeltaNet + Full Attention, `64K` context, `623B` Dolma 3 tokens) sits in the same parameter class without vision or 256K context.

#apple-table(
  columns: (1.55fr, 0.72fr, 0.78fr, 0.72fr, 0.78fr, 0.78fr, 0.78fr),
  align: (left, right, right, right, right, right, right),
  highlight-row: 2,
  dividers: (2, 4),
  lbl: "tab-k185",
  caption: [100% zero-subset comparison of `Kestrel-185M` (Phase 1 Base vs Phase 5 Final reported separately) against `Kestrel-108M` (scratch) and open sub-300M peers. `Olmicro-275M-Base` (`275.5M`, 10L 4:1 Gated DeltaNet+Attn, `623B` Dolma 3 tok, `64K` ctx) is shown for architectural budget reference.],
  [*Model*], [*LM*], [*Tokens*], [*Ctx*], [*8-Task (33.9K)*], [*GPQA-D (198)*], [*MMLU-Pro (12K)*],
  [*Kestrel-185M (Phase 1 Base)*], [*185M*], [*1.5B KL*], [8K], [40.28%], [*30.81%*], [11.44%],
  [*Kestrel-185M (Phase 5 Final)*], [*185M*], [*2.17B*], [*256K*], [*41.17%*], [24.75%], [*11.59%*],
  [Kestrel-108M (Scratch, 4b)], [108M], [23.9B], [256K], [39.23%], [25.25%], [11.35%],
  [`LiquidAI/LFM2.5-230M`], [230M], [19.0T], [32K], [—], [27.27%], [11.88%],
  [`allenai/olmicro-275m-base`], [276M], [623B], [64K], [—], [—], [—],
  [`SmolLM2-135M`], [135M], [2.0T], [8K], [43.11%], [—], [—],
)

On 100% generative reasoning splits from `phase5_final`, test-time effort scales accuracy on both graduate science and competition math: *GPQA Diamond* rises from `19.70%` (`none`) to *22.22%* (`high`, `44/198`), *MATH-500* rises from `14.00%` (`none`) to *16.20%* (`medium`, `81/500`) and `16.00%` (`high`), and *GSM8K* (`1,319`) holds `2.20% / 2.05% / 2.35% / 2.20%` while scaling length from `116` to `499` tokens. On full 4-dataset VQA (`11,937` items, `tiles=4`), `phase5_final` reaches *48.09%* on *AI2D* (beating `SmolVLM-256M`'s `47.73%`), `10.80%` ChartQA, `9.38%` DocVQA, and `8.20%` OCRBench (`19.12%` mean). A guarded `0.15B`-token 6-tile OCR polish raised AI2D to `49.84%` and 8-task cloze to `41.52%`, but left 4-split VQA mean unchanged (`19.05%` vs `19.12%`) and GSM8K flat, so `phase5_final` stays the shipped release.

*Idle-GPU Speculative Decode and Exactness Audit.* Initial eager dynamic-KV benchmarking (`gamma=4`) on `Kestrel-185M` returned `1.10×` (`37.3 → 41.0` tok/s) and `2/4` BF16 exact matches. Diagnostic verification confirmed *4/4 bit-exact matches in FP32* (`autocast` off)—the two BF16 divergences occurred at logit near-ties (`top2_margin = 0.000` and `0.125`, one BF16 ULP) with zero cache or mask defects. Replacing dynamic `torch.cat` / double `clone_caches()` with `StaticSpeculativeRunner` (pre-allocated static KV buffers, adaptive `gamma` `1–2` after 5-token n-gram lookup, zero per-draft `.item()` syncs, and `torch.compile(fullgraph=True)` on both baseline and speculative) lifted idle H100 throughput from `143.71` tok/s (compiled `k=4` baseline, 3-run median) to *306.51 tok/s* (*2.13×* apples-to-apples, `2.39` tok/verify, *8.2×* over eager, and *4/4 BF16 exact match*).

*Verbatim Chat and Tool-Use Audit.* To test real conversational utility beyond cloze metrics, we ran an uncherry-picked 18-prompt + two 6-turn conversation sample sheet (`33` assistant turns total, including live `get_weather`/`search_web`/`calculator` tool execution) under default `chat.py` decoding (`temp=0.6`, `top_p=0.95`, `rep_penalty=1.0`). Across all 33 turns, factual hallucinations appeared in `18/20` cases (`0/3` Python, `0/3` grade-school math), `5/33` turns hit the 1,024-token loop wall, and `0/6` tool turns executed cleanly. Auditing the training shards and CLI code pinpointed three concrete bugs alongside the `185M` / `1.5B`-token parametric floor: `sft_dolci_tools` (`20%` of Phase 4 SFT) had `8,939/10,000` empty assistant turns from a dropped non-OpenAI function-call field; `chat.py` skipped `<think>` suppression in `none` mode because `<think>` is multi-token in SmolLM2's BPE; and `chat.py` defaulted to `rep_penalty=1.0`. After fixing those CLI and parser bugs (`$0`), we turned to a cleaner from-scratch experiment to test how far curated pretraining data alone can push a looped core without any donor weights or teacher model.

// =========================================================================
// 8. KESTREL-145M: PURE FROM-SCRATCH PRETRAINING ON CURATED DATA (20B)
// =========================================================================
= Kestrel-145M: Pure From-Scratch Pretraining on Curated Data (20B Tokens)

While `Kestrel-185M` relies on a 4T-token dense donor and an 11T-token distillation teacher, *Kestrel-145M* isolates data quality under pure from-scratch pretraining: random initialization, plain next-token cross-entropy, zero teacher logits, and zero donor weights. It uses *146.6M unique LM parameters* (`4 prelude + 6 shared recur × 4 + 4 coda = 32` effective layers, $d_"model" = 896$, 14 Q / 2 KV GQA heads, fixed $k = 4$, `bptt = 4`, additive injection, 3:1 SWA-1024 + Full attention, `4K` context, and a fresh custom `32,768`-vocab byte BPE tokenizer).

*Curated Educational Data Mix.* Replacing the broad 26-source web corpus of `Kestrel-108M`, all `20.0B` tokens (`76,293` updates at `262K` tok/step) come from a compact, deduplicated, benchmark-decontaminated five-source textbook mix: *Cosmopedia (35%)*, *FineWeb-Edu-4 (30%)*, *FineMath-4 (15%)*, *Code-Edu (12%)*, and *Wikipedia (8%)*. A `2.0B`-token gate run verified the data-quality hypothesis before scaling: on the identical `33,890`-item 8-task cloze suite, `Kestrel-145M` scored *36.13%* at `1.31B` tokens (+1.86 pts over `Kestrel-108M`'s `34.27%` at `1.31B`) and *37.00%* at `2.00B` tokens (+1.92 pts over `Kestrel-108M` at `2.62B` using fewer tokens). We then resumed from the `1.6B` pre-decay checkpoint to `20.0B` tokens with a `20%` linear WSD cooldown starting at `16.0B`.

#[
#show table.cell: set text(size: 7.5pt)
#apple-table(
  columns: (1.68fr, 0.56fr, 0.56fr, 0.64fr, 0.64fr, 0.56fr, 0.58fr, 0.58fr, 0.56fr, 0.60fr, 0.68fr, 0.74fr),
  align: (left, right, right, right, right, right, right, right, right, right, right, right),
  highlight-row: 5,
  dividers: (5,),
  inset: (x: 3.5pt, y: 5.5pt),
  lbl: "tab-k145",
  caption: [100% full-split 8-task cloze (`33,890` items) and `MMLU-Pro` (`12,032` items) trajectory for `Kestrel-145M` (`146.6M` unique LM, pure next-token CE, no teacher), alongside `Kestrel-108M` (scratch) and `Kestrel-185M` (folded + live KL) under the identical harness.],
  [*Model / Milestone*], [*Tok*], [*Hella*], [*ARC-E*], [*ARC-C*], [*Wino*], [*OBQA*], [*BoolQ*], [*CSQA*], [*MMLU*], [*Avg ↑*], [*MMLU-P*],
  [`Kestrel-145M` (Gate)], [1.31B], [29.31], [41.37], [23.63], [50.75], [28.00], [61.41], [28.34], [26.21], [36.13%], [—],
  [`Kestrel-145M` (Gate, cooled)], [2.00B], [31.06], [41.41], [24.23], [50.99], [30.40], [61.59], [29.07], [27.28], [37.00%], [11.66%],
  [`Kestrel-145M` (uncooled)], [10.0B], [34.24], [46.80], [26.71], [51.30], [31.40], [61.68], [32.60], [27.28], [39.00%], [11.14%],
  [`Kestrel-145M` (uncooled)], [15.0B], [35.43], [48.15], [27.22], [51.07], [31.00], [55.11], [31.61], [27.61], [38.40%], [11.25%],
  [*`Kestrel-145M` (Final, cooled)*], [*20.0B*], [*40.29*], [*51.18*], [*28.33*], [*51.62*], [30.60], [56.51], [32.35], [*28.58*], [*39.93%*], [*11.45%*],
  [`Kestrel-108M` (Scratch)], [23.9B], [36.16], [50.76], [27.99], [51.22], [29.00], [58.93], [31.94], [27.87], [39.23%], [11.35%],
  [`Kestrel-185M` (Phase 1 Base)], [1.5B KL], [38.68], [53.28], [28.16], [51.30], [31.20], [57.58], [33.25], [28.83], [40.28%], [11.44%],
  [`Kestrel-185M` (Phase 5 Final)], [2.17B], [39.05], [55.05], [30.72], [50.91], [33.60], [54.01], [37.02], [28.98], [41.17%], [11.59%],
)
]

#apple-fig("figures/fig13_kestrel145m_scaling.svg", width: 96%, lbl: "fig-k145", [
  `Kestrel-145M` pure from-scratch pretraining on `20B` curated tokens. (A) Full 8-task cloze scaling curve against `Kestrel-108M`'s web-heavy scratch curve, with `Kestrel-185M` Phase 1 Base (`40.28%`) shown as reference; (B) Validation cross-entropy across all five curated domains showing the sharp `-0.236` nat WSD cooldown drop (`16.0B → 20.0B`).
])

*Comparison with `Kestrel-108M` and `Kestrel-185M`.* At `20.0B` tokens (@tab-k145, @fig-k145), `Kestrel-145M` reaches *39.93%* on 8-task cloze—*+0.70 points* above `Kestrel-108M` (`39.23%`) with *16% fewer tokens* (`20.0B` vs `23.9B`), winning seven of eight tasks and edging ahead on `MMLU-Pro` (`11.45%` vs `11.35%`). Without any donor or teacher, it lands within *0.35 points* of `Kestrel-185M` Phase 1 Base (`40.28%`), matches its `MMLU-Pro` (`11.45%` vs `11.44%`), and *outperforms both `Kestrel-185M` Phase 1 Base (`38.68%`) and Phase 5 Final (`39.05%`) on HellaSwag (`40.29%`)*.

*WSD Cooldown Gain and BoolQ Calibration Swing.* Cooling the learning rate linearly over the final `4.0B` tokens (`16.0B → 20.0B`) dropped `all@k4` validation loss by *-0.2358 nats* (`2.4869 → 2.2511`, perplexity `12.02 → 9.50`; per-domain finals: `finemath4` `1.6181`, `cosmopedia` `1.6641`, `wikipedia` `2.4204`, `fwedu4` `2.6793`, `code_edu` `2.8737`). Training at a fixed $k = 4$ also made the model depend on all four passes: over the same cooldown its single-pass loss `all@k1` degraded from `4.06` to `5.91`, so this checkpoint should only be served at $k = 4$. Downstream 8-task accuracy jumped *+1.53 points* from `15.0B` (`38.40%`) to `20.0B` (`39.93%`), driven by HellaSwag (*+4.86 pts*, `35.43% → 40.29%`), ARC-Easy (*+3.03 pts*, `48.15% → 51.18%`), ARC-Challenge (+1.11 pts), and MMLU (+0.97 pts). The apparent aggregate dip between `10.0B` (`39.00%`) and `15.0B` (`38.40%`) is explained by *BoolQ*: because BoolQ has a `~62%` (`62.17%`) majority-class ("yes") baseline, high-LR plateau training swings binary yes/no calibration sharply (`61.68%` at `10B` → `55.11%` at `15B` → `56.51%` at `20B`) even while HellaSwag, ARC-E, ARC-C, MMLU, and MMLU-Pro all improve monotonically.

*Compute, Cost, and Verified Checkpointing (`~$157`).* `Kestrel-145M` cost *`~$157`* end to end: `$15.91` for the `2B` gate (under its own `$30` cap) plus `~$141` for data preparation and the `20B` run (under a `$150` cap; `$139.52` on the run itself), across single-GPU cloud instances selected by measured tokens per dollar: `H200 SXM` (`~129K` tok/s, `4.3` h) for the `2B` gate, followed by a power-capped `H100 NVL` (`~69K` tok/s), a brief `RTX 5090` hop (`~53K` tok/s), and completion on an `RTX PRO 6000` (`~72K` tok/s at `$1.69/hr`). After a full private storage quota silently rejected checkpoint pushes while metadata still advanced, we hardened training with two safeguards: (i) every remote checkpoint upload is verified against remote file size and SHA-256 *before* metadata updates, alongside rotating local disk copies; and (ii) restarts resume data streams and WSD schedules strictly from the `step` and `tokens_seen` stored inside `ckpt.pt` itself.

// =========================================================================
// 9. CONCLUSION
// =========================================================================
= Conclusion

Kestrel shows that looped depth, hybrid SWA + YaRN 256K attention, exact per-loop KV caching, unfrozen multi-tile vision, controllable reasoning effort, pure-PyTorch GRPO RLVR, and static-KV `k = 1` self-speculative LoRA decoding (`306.5 tok/s`, `2.13×` compiled on H100, `4/4` FP32 bit-exact) all fit cleanly into a solo-GPU codebase across three complementary regimes: from-scratch multimodal (`Kestrel-108M` / `203.6M` VLM, `24.3B` tokens, `39.23%` cloze, `51.55%` AI2D), Loop-Upcycling + live distillation (`Kestrel-185M` / `274.6M` VLM, `41.17%` cloze, `30.81%` Phase 1 Base GPQA Diamond, `48.09%` AI2D), and pure from-scratch pretraining on curated educational data (`Kestrel-145M`, `20.0B` tokens, no teacher or donor, `39.93%` cloze, `40.29%` HellaSwag, `~$157` end to end). Kestrel is released strictly as an open research artifact—not a production model—with all training code, eval harnesses, and figure scripts open-sourced so anyone can reproduce and build on these results.

// =========================================================================
// REFERENCES
// =========================================================================
#v(0.2em)
#set heading(numbering: none)
#set text(size: 8.0pt)
#set par(leading: 0.48em, spacing: 0.42em)
#bibliography("references.bib", style: "ieee", title: "References")
