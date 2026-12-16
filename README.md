![Kestrel: a looped vision-language model with 256K native context](docs/assets/banner.png)

<p align="center">
  <strong>Kestrel-108M (203.6M VLM, scratch) · Kestrel-185M (274.6M VLM, Loop-Upcycled) · Kestrel-145M (146.6M LM, 20B curated pure-CE) · Looped depth (<code>k=4</code>) · 256K native context in 2.58–3.20 GiB KV · AnyRes vision · 4-level controllable reasoning · 306.5 tok/s self-speculative decode on H100</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/mukaddamzaid/kestrel"><strong>Model Weights (HF)</strong></a> ·
  <a href="paper/kestrel_technical_report.pdf"><strong>Technical Report (PDF)</strong></a> ·
  <a href="docs/kestrel_blog.md"><strong>Full Build Log</strong></a> ·
  <a href="docs/m3d_summary.md"><strong>M3d Ablations</strong></a> ·
  <a href="#try-kestrel"><strong>Quickstart</strong></a> ·
  <a href="#results--benchmarks"><strong>Benchmarks</strong></a>
</p>

---

**Kestrel** is an open-weights **research artifact** exploring recurrent-depth (looped) language and vision-language models built from scratch without external training frameworks on single-GPU budgets. Instead of paying the weight bill of a 30–32 layer decoder or crushing `d_model` to stay small, Kestrel loops a shared 6-layer recurrent core four times — giving you **30 to 32 layers of iterative computation inside 12 to 14 unique layers of weights**.

> **Research artifact, not for production:** These sub-200M checkpoints are released for open study, ablation, and reproduction — not as production models or daily-driver assistants (see the honest chat audit below).

## Why Kestrel

| Capability | Design | Verified Result |
|---|---|---|
| **Looped Depth Efficiency** | `Kestrel-108M` (`3+6×4+3=30L`), `Kestrel-145M` (`4+6×4+4=32L`, curated pure-CE), & `Kestrel-185M` (Loop-Upcycled) | **`41.17%`** (`185M Final`), **`39.93%`** (`145M`, pure-CE, `40.29%` HellaSwag), **`39.23%`** (`108M`) on full `33,890`-item 8-task cloze; `185M Phase 1 Base` hits **`30.81%`** on full GPQA Diamond (**`+3.54`** vs `LFM2.5-230M`) |
| **Pure-CE Curated Scaling** | `Kestrel-145M` (`146.6M` LM, `20B` tokens of Cosmopedia / FineWeb-Edu-4 / FineMath-4 / Code-Edu / Wiki, no teacher) | Beats `108M` (`23.9B` web) by **`+0.70` pts** with 16% fewer tokens, beats both `185M` checkpoints on HellaSwag (**`40.29%`**), total cost **`~$157`** (`$15.91` gate + `~$141` prep & 20B) |
| **256K Native Context** | Hybrid SWA + Full YaRN (`s=64` on `108M`, `s=32` on `185M`) + GQA + exact per-loop KV (`rec_0..rec_3`) | **`2.58 GiB`** (`108M`) / **`3.20 GiB`** (`185M`) BF16 KV cache at full `262,144` tokens (**8.9×** smaller than MHA) |
| **High-Res AnyRes Vision** | Unfrozen `SigLIP 2 NaFlex` (`86.0M`) + `4×4` (`64` tok/tile) or `2×2` (`256` tok/tile) pixel shuffle + AnyRes | **`51.55%`** (`108M 4b`) / **`48.09%`** (`185M Final`) on full `AI2D` (`+3.82` / `+0.36` over `SmolVLM-256M`); `108M 4c` hits `ChartQA 37.08%`, `OCRBench 18.80%` |
| **Controllable Reasoning, SWE & GRPO** | Zero-surgery `Reasoning: none \| low \| medium \| high` + `<tools>` + 16K SWE + GRPO RLVR | `185M Final` scales generative `GPQA Diamond` (`19.7% → 22.2%`) & `MATH-500` (`14.0% → 16.2%`); GRPO lifts clean EOS `13.3% → 99.2%` |
| **Self-Speculative Decode** | Conditional `k=1` LoRA drafter (`3.94–4.84 MB`) + n-gram lookup + `StaticSpeculativeRunner` | **`306.5 tok/s`** (**`2.13×`** over compiled `143.7 tok/s` baseline on idle H100; **`4/4` bit-exact in FP32** & static-KV BF16); `2.73×` on `108M` Stage 5 |
| **Pocket Footprint & Speed** | `293 MB` (`145M` LM) / `407 MB` (`108M` VLM) / `549 MB` (`185M` VLM) BF16 (`~90–165 MB` Q4) | **`27.4 ms`** TTFT and **`87.5 tok/s`** (`k=4`) / **`220.6 tok/s`** (`k=1`) on Apple Silicon MPS (`108M`, eager FP16) |

---

## Try Kestrel

```bash
git clone https://github.com/zaidmukaddam/kestrel && cd kestrel
uv sync
uv run python -m kestrel.model.lm        # tiny config smoke test
uv run python tests/test_kestrel.py      # full 15-test unit, batched, AnyRes, static-KV & speculative suite
```

Chat with any **reasoning effort** (`none`, `low`, `medium`, `high`), **AnyRes high-res image**, **OpenAI-style tools**, and **`1.97×` self-speculative decoding**:

```bash
# Multimodal reasoning + self-speculative decoding
uv run python -m kestrel.cli.chat \
  --ckpt path/to/ckpt.pt \
  --tokenizer path/to/tokenizer.json \
  --reasoning medium --k 4 --speculative --anyres-tiles 4 \
  --image chart.png \
  --prompt "What is the YoY growth rate shown in this chart?"

# Direct non-reasoning reply with tool schemas
uv run python -m kestrel.cli.chat \
  --ckpt path/to/ckpt.pt \
  --tokenizer path/to/tokenizer.json \
  --reasoning none --tools tools.json \
  --prompt "Check the weather in Tokyo in celsius."
```

---

## Architecture

```mermaid
flowchart LR
    VIS["Image → AnyRes (1–5 tiles)<br/>SigLIP 2 (86M) → 4×4 Shuffle + MLP (9.8M)<br/>64–320 visual tokens"] -->|"scatter"| PRE
    TXT["Text (32K BPE)<br/>d = 768"] --> PRE["Prelude<br/>3 layers<br/>(2 SWA + 1 YaRN)"]
    PRE -->|"x, s₀ = x"| CORE["Recurrent Core ×4<br/>6 shared layers<br/>uₜ = RMSNorm(sₜ₋₁ + x)<br/>+ k=1 LoRA (3.94 MB)"]
    CORE -->|"loop k=4 (or k=1 draft)"| CORE
    CORE --> CODA["Coda + Head<br/>3 layers + k=1 LoRA<br/>32K tied logits"]
```

---

## Results & Benchmarks

### 1. Loops Earn Their Keep (`M3d` 6-Arm Ablation)

Every looped `41.4M` arm beat the parameter-matched 8-layer baseline across **16/16 domains**. Fixed `k = 4` (`P_fixed4`) closed **62.4%** of the loss gap to a `72.2M` (74% larger) unshared ceiling and matched its 8-task accuracy within `0.15` points (`35.58%` vs `35.73%`). During 18B pretraining, the shared block never collapses — it spontaneously self-organizes from a contractive init `[4.9, 1.9, 0.7, 0.3]` into a specialized 4-phase latent pipeline `[38.8, 24.9, 53.0, 42.3]`:

<p align="center">
  <img src="paper/figures/fig1_m3d_ablation.png" alt="M3d Looped-Depth Ablation" width="100%" />
</p>
<p align="center">
  <img src="paper/figures/fig4_loop_norms.png" alt="Self-Organization of Latent Loop Trajectories" width="100%" />
</p>

### 2. Full Five-Stage Curriculum (`24.31B` Tokens + `19,200` GRPO Rollouts)

| Stage | Scope | Tokens | Val Loss (`k = 4`) | Key Result |
|---|---|---:|---:|---:|
| **Stage 1** | 4K pretrain + WSD anneal (26 domains) | 18.00B | `1.6510` | `38.45%` 8-task bench |
| **Stage 2a–2d** | Staged YaRN (`16K → 64K → 128K → 256K`, `s = 64`) | 2.90B | `1.6948` (`books 2.729`) | `38.83%` (peak **`39.25%`**) |
| **Stage 3a** | Vision projector alignment (frozen SigLIP 2) | 0.50B | `1.8680` text / `1.4419` img | `38.45%` 8-task bench |
| **Stage 3b** | Joint end-to-end VLM (unfrozen SigLIP 2) | 2.00B | `1.8653` text / **`1.1775`** img | `38.67%` (`MMLU 29.0%`) |
| **Stage 4a** | Hybrid reasoning (`none/low/medium/high`) + tool + VQA SFT | 0.50B | `1.3058` sft / `1.4740` img | `38.82%` (peak `38.92%`) |
| **Stage 4b** | Dynamic AnyRes multi-tile (`--anyres-tiles 4`) + replay | 0.06B | **`1.2708`** sft / `1.3916` img | **`38.88%`**, `AI2D 51.55%` |
| **Stage 4c** | 6-tile AnyRes OCR/Doc/Chart polish (`11` `the_cauldron` sets) | 0.25B | OCR `5.33 → 0.89`, `fwedu 2.94` | `ChartQA 37.08%`, `OCRBench 18.80%` |
| **Stage 4d** | 16K 5-harness SWE traces (`Open-SWE-Traces` v2.0) + VLM replay | 0.10B | 5-harness SWE **`1.0915`**, `img 1.14` | `DocVQA 15.74%` (new high), zero vision drift |
| **50/50 Soup** | Weight-space merge (`0.5 * Stage 4b + 0.5 * Stage 4d`) | — | Zero extra training | `AI2D 36.69%` (`+6.51` pts vs 4d), `ChartQA 33.60%` |
| **Stage 5 GRPO** | Pure-PyTorch verifiable GSM8K RLVR (`150` steps, KL `0.02`) | 19.2K rollouts | `eos 13.3% → 99.2%`, `uniq4 → 0.973` | Kills greedy loops; confirms 108M `pass@8` floor |
| **Self-Spec** | `k = 1` LoRA drafter (`1.95M` / `3.94 MB`) + n-gram lookup | 400 steps | `KL` `-82.6%` (4b) / `-72.2%` (5) | **`1.97×`** (4b) / **`2.73×`** (5, peak **`3.47×`**) |

<p align="center">
  <img src="paper/figures/fig7_stage3_vision.png" alt="Stage 3a Frozen vs Stage 3b Unfrozen SigLIP 2" width="100%" />
</p>

### 3. Speed: Self-Speculative CUDA & Local Apple Silicon

Because Kestrel's shared 6-layer block is only `~85 MB` in BF16 (`~25 MB` in Q4), loops 2–4 stay hot in GPU cache. Pairing a frozen `k = 4` target with our `3.94 MB` `k = 1` LoRA drafter + zero-cost n-gram lookup nearly doubles CUDA decode speed while keeping `k = 4` weights 100% untouched:

<p align="center">
  <img src="paper/figures/fig10_speculative.png" alt="Self-Speculative Decode Speedup on CUDA" width="100%" />
</p>

| Hardware / Precision | Metric | Measured |
|---|---|---:|
| **Apple Silicon MPS** (eager PyTorch FP16) | TTFT (`128` / `512` / `2,048` tok, `k = 4`) | **`27.4 ms`** / **`98.9 ms`** / **`311.0 ms`** |
| **Apple Silicon MPS** (eager PyTorch FP16) | Decode (`k = 4` 30L vs `k = 1` 12L) | **`87.5 tok/s`** / **`220.6 tok/s`** (`2.52×`) |
| **Single CUDA GPU** (BF16) | Long-context prefill (`4K` / `128K` / `256K`) | **`150 ms`** (`0.86 GB`) / **`4.69 s`** (`8.45 GB`) / **`~9 s`** (`21.4 GB`) |
| **RTX PRO 6000 Blackwell** (BF16, `108M`) | Self-speculative decode (`3.94 MB` LoRA + n-gram) | **`116.3 tok/s`** (4b, **`1.97×`**) / **`181.0 tok/s`** (Stage 5, **`2.73×`**) |
| **NVIDIA H100 80GB** (BF16, `185M`, idle GPU) | `StaticSpeculativeRunner` (`torch.compile(fullgraph=True)`, `g=(1,1), ng=5`) | **`143.7 → 306.5 tok/s`** (**`2.13×`** apples-to-apples, `2.39` tok/verify, **`4/4` bit-exact in FP32 & static-KV BF16**) |

### 4. Zero-Subset Full-Split Peer Benchmarks (`58,057` Official Items)

Every model below was scored on **100% of every official split** (zero subsetting, identical harness):

<p align="center">
  <img src="paper/figures/fig11_peer_comparison.png" alt="Full 33,890-Item 8-Task Peer Comparison" width="100%" />
</p>

| Model | LM Params | Train Tokens | Native Ctx | HellaSwag | ARC-E | ARC-C | WinoG | OBQA | BoolQ | CSQA | MMLU | **8-Task Avg (33,890)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kestrel-185M (Final, Phase 5)** | **184.8M** | **1.5B KL + 0.67B** | **256K** | `39.05` | `55.05` | **`30.72`** | `50.91` | **`33.60`** | `54.01` | **`37.02`** | `28.98` | **`41.17%`** |
| **Kestrel-185M (Base, Phase 1)** | **184.8M** | **1.5B KL** | **8K** | `38.68` | `53.28` | `28.16` | `51.30` | `31.20` | `57.58` | `33.25` | `28.83` | **`40.28%`** |
| **Kestrel-145M (Scratch, Pure CE)** | **146.6M** | **20.0B** | **4K** | **`40.29`** | `51.18` | `28.33` | **`51.62`** | `30.60` | `56.51` | `32.35` | `28.58` | **`39.93%`** |
| **Kestrel-108M (Scratch, Stage 4b)** | **107.8M** | **23.9B** | **256K** | `36.16` | `50.76` | `27.99` | `51.22` | `29.00` | `58.93` | `31.94` | `27.87` | **`39.23%`** |
| GPT-2 Small | 124M | 40B | 1K | `31.50` | `40.11` | `22.78` | `53.99` | `25.60` | `49.94` | `31.12` | `26.56` | `35.20%` |
| Pythia-160M | 160M | 300B | 2K | `30.39` | `37.67` | `22.78` | `50.04` | `24.20` | `44.13` | `29.81` | `26.46` | `33.19%` |
| SmolLM2-135M | 135M | 2,000B | 8K | `43.20` | `59.68` | `29.18` | `52.09` | `32.40` | `60.18` | `36.94` | `31.24` | `43.11%` |
| Olmicro-275M-Base *(Ai2, 10L DeltaNet+Attn)* | 275.5M | 623B | 64K | — | — | — | — | — | — | — | — | *(arch peer)* |
| SmolLM2-360M *(donor)* | 360M | 4,000B | 8K | `56.32` | `69.28` | `38.40` | `58.09` | `35.60` | `61.38` | `45.05` | `34.90` | `49.88%` |
| Qwen3-0.6B | 600M | 36,000B | 32K | `47.25` | `56.78` | `34.56` | `55.49` | `32.80` | `63.21` | `40.54` | `31.16` | `45.22%` |
| SmolLM3-3B | 3,000M | 11,000B | 128K | `75.83` | `77.99` | `54.18` | `66.77` | `47.20` | `82.69` | `58.07` | `41.43` | `63.02%` |

<p align="center">
  <img src="paper/figures/fig13_kestrel145m_scaling.png" alt="Kestrel-145M 20B Curated From-Scratch Scaling and WSD Cooldown" width="100%" />
</p>

**Hard Reasoning Zero-Shot vs `LiquidAI/LFM2.5-230M` (`12,230` official items, identical cloze harness — Base vs Final reported separately):**

| Benchmark (Full Split) | Random | **Kestrel-185M (Base, Phase 1)** | **Kestrel-185M (Final, Phase 5)** | **Kestrel-145M (20B Pure CE)** | **Kestrel-108M (Scratch)** | `LFM2.5-230M` (`230M`, `19T` tok) |
|---|---:|---:|---:|---:|---:|---:|
| **GPQA Diamond** (`198`, cloze) | `25.00%` | **`30.81%`** (`61/198`, **`+3.54` vs LFM2.5**) | `24.75%` (`49/198`) | — | `25.25%` (`50/198`) | `27.27%` (`54/198`) |
| **MMLU-Pro** (`12,032`, cloze) | `10.00%` | `11.44%` (`1,376/12,032`) | **`11.59%`** (`1,395/12,032`) | `11.45%` (`1,378/12,032`) | `11.35%` (`1,366/12,032`) | `11.88%` (`1,429/12,032`) |

**Kestrel-185M (`Phase 5 Final`) 4-Effort Generative Reasoning & 4× VQA (100% Official Splits):**

- **Generative GPQA Diamond (`198`):** `none 19.70%` → `low 12.12%` → `medium 18.69%` → **`high 22.22%`** (`44/198`).
- **Generative MATH-500 (`500`):** `none 14.00%` → `low 13.20%` → **`medium 16.20%`** (`81/500`) → **`high 16.00%`** (`80/500`).
- **Generative GSM8K (`1,319`):** `none 2.20%` (`116` tok) → `low 2.05%` (`191` tok) → `medium 2.35%` (`499` tok) → `high 2.20%` (`476` tok).
- **Full 4× VQA (`11,937`, `tiles=4`, `2×2` SigLIP 2):** **AI2D `48.09%`** (`1,485/3,088`, beats `SmolVLM-256M`'s `47.73%`), ChartQA `10.80%`, DocVQA `9.38%`, OCRBench `8.20%` (`19.12%` 4-dataset mean).
- **Honest Chat Audit:** On an uncherry-picked 18-prompt + 2×6-turn chat/tool sample sheet (`artifacts/kestrel_185m/chat_sample_sheet_phase5_final.md`), `Kestrel-185M` is **not yet a reliable daily-driver chat or tool assistant** — `185M` unique params + `1.5B` KL tokens + a Phase 4 `sft_dolci_tools` schema bug (89.4% empty assistant turns) cap real-world factual, coding, and multi-turn quality. That audit directly motivated fixing the CLI/parser bugs and running the pure from-scratch `Kestrel-145M` curated-data experiment (`20B` tokens, no donor or teacher, `39.93%` cloze, `40.29%` HellaSwag, `~$157` end to end; serve at `k=4` only since fixed-`k=4` training degrades `all@k1`).

<p align="center">
  <img src="paper/figures/fig12_vqa_comparison.png" alt="Full 11,937-Item VQA Comparison vs SmolVLM-256M" width="100%" />
</p>

| VQA Benchmark (Full Split) | Items | 4b (`tiles=4`) | **4c (`tiles=6`)** | **4d (`16K` SWE)** | **50/50 Soup** | SmolVLM-256M (`256M`) |
|---|---:|---:|---:|---:|---:|---:|
| **AI2D** (`test`) | 3,088 | **`51.55%`** | `30.12%` | `30.18%` | **`36.69%`** | `47.73%` |
| **ChartQA** (`test`) | 2,500 | `15.92%` | **`37.08%`** | `36.56%` | `33.60%` | **`42.72%`** |
| **OCRBench** (`test`) | 1,000 | `6.30%` | **`18.80%`** | **`18.80%`** | `15.60%` | **`59.00%`** |
| **DocVQA** (`val`) | 5,349 | `5.31%` | `15.50%` | **`15.74%`** | `14.21%` | **`64.61%`** |
| **4-Dataset Mean** | 11,937 | `19.77%` | **`25.38%`** | `25.32%` | `25.02%` | `53.52%` |

---

## Repository Layout

Every model track is scripted end-to-end with zero external training frameworks:

```text
kestrel/
├── model/      # config.py, attention.py (FlexAttention/YaRN/SWA), lm.py, drafter.py, vision.py, checkpoint.py
├── data/       # prep.py, vision_prep.py (13-gram decontam + blake2b dedup), loader.py (Mix/DocMix/ChatMix/VisionMix)
├── training/   # common.py, train.py, train_fsdp.py, distill.py, upcycle.py, train_grpo.py, train_drafter.py
├── eval/       # benchmarks.py, longeval.py, post_sft_eval.py, compare_baselines.py, lfm_suite.py
└── cli/        # chat.py (reasoning effort, k, AnyRes vision, tools, speculative decoding)

scripts/
├── 108m/       # 01_pretrain.sh .. 05_anyres_drafter_eval.sh, stage4c/4d/soup/stage5 GRPO
├── 185m/       # phase1_upcycle_distill.py, phases_2_to_5_runpod.py, eval_local.py
└── 145m/       # prep_gate1.py, run_gate1.py, prep_20b_shards.py, run_20b.py

configs/        # mix.json (108M 26-source), 145m_textbook_mix.json, 145m_textbook_mix_20b.json
paper/          # Typst technical report + vector figure pipeline (./paper/build.sh)
docs/           # Full build log (kestrel_blog.md), M3d ablation report, DATA.md, SCOPE.md
artifacts/      # Verified training logs & full-split eval JSONs (*.pt gitignored)
tests/          # test_kestrel.py (unit, masking, SWA, AnyRes, batched, static-KV & speculative suite)
```

---

## Technical Report & Citation

Rebuild the full technical report PDF in one command:

```bash
./paper/build.sh   # outputs paper/kestrel_technical_report.pdf
```

```bibtex
@misc{mukaddam2026kestrel,
  title  = {Kestrel: A 204M Looped Vision-Language Model with 256K Native Context and Controllable Reasoning Effort},
  author = {Zaid Mukaddam},
  year   = {2026},
  url    = {https://github.com/zaidmukaddam/kestrel}
}
```

## License

Released under the [Apache 2.0 License](LICENSE).
