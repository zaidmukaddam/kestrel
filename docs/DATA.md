# Data

Everything below was checked on 2026-11-23: ungated on the HF API, with a licence that allows training and an open
weights release, and a real text field. The pretraining sources and token budgets are in `SOURCES` in
[prep.py](prep.py). Decontamination drops a document if it shares any 13-word sequence with about 20 eval test sets
(`prep.py evalgrams`).

## Pretraining mix (in prep.py, about 64B tokens)

| Source | HF id | Tokens | Notes |
|---|---|---|---|
| fwedu | HuggingFaceFW/fineweb-edu sample-100BT | 14B | `int_score >= 4` goes to `fwedu-hq` for the anneal |
| dclm | mlfoundations/dclm-baseline-1.0-parquet | 12B | used by SmolLM3 in every stage |
| ultrafw | openbmb/Ultra-FineWeb en | 6B | field `content`; ablations beat FineWeb-Edu (2505.05427) |
| pdfedu | HuggingFaceFW/finepdfs-edu eng_Latn | 2B | long documents, useful for 8K context |
| code | common-pile/stackv2 | 7B | openly licensed files; language allowlist, no vendor or generated files |
| swcode | tokyotech-llm/swallow-code-v2 | 3B | Python rewritten by Qwen3-235B (Apache-2.0) |
| codeweb | OpenCoder-LLM/opc-fineweb-code-corpus | 3B | code-related web pages |
| finemath | HuggingFaceTB/finemath finemath-4plus | 3B | contains real exam problems, so decontamination matters |
| megamath | IFM/MegaMath megamath-web-pro | 3B | +15-20% on 1B/3B models (2504.02807) |
| swmath | tokyotech-llm/swallow-math-v2 textbook | 2B | |
| swmathqa | tokyotech-llm/swallow-math-v2 qa | 1B | anneal only |
| stackex | common-pile comma_v0.1 stackexchange | 1.5B | CC-BY-SA |
| wiki | common-pile comma_v0.1 wikimedia | 1.5B | CC-BY-SA |
| cosmo | HuggingFaceTB/smollm-corpus cosmopedia-v2 | 2B | synthetic textbooks |
| hindi | HuggingFaceFW/fineweb-2 hin_Deva | 2B | |
| sangraha | ai4bharat/sangraha verified/hin | 1B | curated Hindi, CC-BY-4.0 |

## Candidates not in the mix yet

- **`nvidia/Nemotron-Pretraining-Specialized-v1`:** Math-Textbooks, RQA and InfiniByte would suit the anneal. Its card
  says models trained on it may be bound by the Qwen and DeepSeek licence terms, so read those before an open release.
- **`nvidia/OpenMathReasoning`:** small share in the anneal. Join `problem` and `generated_solution` into one text.
- **`IFM/MegaMath` megamath-text-code-block:** 50B tokens of math interleaved with code.
- **`common-pile/comma_v0.1_training_dataset`, arxiv_papers / peS2o / books:** papers and public-domain books.
- **`EssentialAI/eai-taxonomy-code-w-dclm`:** an alternative to opc-fineweb-code.

**Rejected:**
- Gated: Nemotron-CC v2 and v2.1, Nemotron-CC-Math, Nemotron code, starcoderdata, the-stack-v2-dedup.
- Non-commercial licence: natural_reasoning, MathPile.
- No text column: InfiMM-WebMath (image/text lists), stack-edu (blob ids only).
- Swallow v1: Llama-licensed. Use the v2 sets instead.

## Vision (milestone MV, [vprep.py](vprep.py))

The datasets below all have images embedded in the files. Text is rendered with `<|image|>` placeholders, text 13-grams
are checked against the text and vision eval sets (ChartQA, DocVQA, TextVQA, AI2D, MathVista, MMStar, OCRBench,
ScienceQA, InfographicVQA, RealWorldQA, MMMU-Pro), and images are exact-deduped by hash.

**Still to do before any vision training (LOOP-45):** remove images that nearly match eval images, using SSCD against
`HuggingFaceM4/lmms-eval-embeddings`. FineVision's own paper measured about 1% overlap with eval images and released
the data unfiltered anyway.

| Source | Stage | Budget | Notes |
|---|---|---|---|
| BLIP3o/BLIP3o-Pretrain-Long-Caption | caption alignment | 150 GB | 27M images; dense captions by Qwen2.5-VL-7B (Apache-2.0) |
| mlfoundations/dcvlm-baseline-6_25b | mixed: captions, interleaved, OCR/doc instruction | 250 GB | 2026; its authors decontaminated it against 52 benchmarks. Allowlist of `ds_name` only (`DCVLM_OK`). Left out: benchmark train sets, GPT/Claude/Gemini-derived sets, art500k (non-commercial), FLAN |
| HuggingFaceM4/Docmatix | multi-page document QA | 60 GB | MIT; the card doesn't name the Q/A generator |
| HuggingFaceM4/FineVision, 36 allowlisted subsets | SFT, OCR, tables, grounding, GUI | 20 GB each | Synthetic or human-labelled, no benchmark splits, no closed-model outputs (`FINEVISION_OK`) |

**Encoder:** `google/siglip2-base-patch16-naflex` (Apache-2.0, ~86M), with pixel shuffle to 64 tokens per 512px tile
and a 2-layer MLP projector. This is the same pairing as nanoVLM-230M (MMStar 36.9, DocVQA 77.2). The ablation against
a from-scratch encoder is LOOP-46. No encoder-free VLM under ~2B was found to be competitive (NEO, arXiv 2510.14979).

**Not yet fetched** (only URLs, no embedded images, so they need an img2dataset step): allenai/pixmo-points
(pointing), OBELICS (interleaved). PixMo-cap and CoSyn have text written by Claude or GPT, so they're out.

**Rejected:**
- `LLaVA-OneVision-Data`: academic use only, GPT-4V.
- `Cambrian-10M`: GPT-4V.
- `ShareGPT4V`: non-commercial licence.
- `PixelProse`: Gemini captions.
- `DataCompDR`: Apple research-only licence.
- `blip3-kale`: research only.
- `DenseFusion`: built on GPT-4V output.
- `olmOCR-mix`: GPT-4.1/4o transcriptions.
- `Infinity-MM`: gated.

## Long context (milestone ML: `prep.py fetch --long`, run in run_m1 phase 2)

In prep.py: lm16k / lm32k / lm64k / lm128k (Longmino length buckets 2e14 to 2e17, adult_content topic dropped),
pdflong (finepdfs with `token_count` >= 16K), books (Gutenberg minus the PG19 validation/test books), books1929, arxiv,
agswelong and agotlong (whole agent sessions, not windowed). About 4.7B tokens, kept out of the pretrain mix and the
tokenizer sample (prep.LONG).

**Repo-level code** (`prep.py repos`): stackv2 has one file per row, sorted by language, with each repo scattered
across shards. One pass over all 764 shards keeps a fixed 1/64 of repos by hash, so the kept repos are complete across
languages. Files are filtered and decontaminated one at a time, and SWE-bench repos are dropped. The files are grouped
into one document per repo (`<repo_name>` and `<file_sep>path`, README first, then by path), and repos with 48K to 2M
characters are kept.

**Long-doc decontamination:** documents in long sources lose only the spans that match an eval 13-gram; they are not
dropped. In the test, dropping whole documents cost 6.8% of pre-1929 books and 2.9% of arXiv over single quotes.

| Source | Type | Size | Notes |
|---|---|---|---|
| allenai/dolma3_longmino_pool | science PDFs, bucketed by length (8–16K up to 1M+) | 639B tokens | ODC-By; jsonl.zst. README says "research and educational use"; check before release |
| allenai/dolma3_longmino_mix-50B-1025 | OLMo 3's stage-3 mix: 34% long / 66% short | 50B tokens | a template for the 32K stage |
| HuggingFaceFW/finepdfs eng_Latn | PDFs | 1.19T tokens | filter `token_count` >= 16K/64K plus edu and OCR scores; keep PDFs under 25% of the mix |
| common-pile/project_gutenberg | public-domain books | 72K books | **contains the PG19 test and validation books: drop them by id** |
| common-pile/pre_1929_books_filtered | public-domain books | — | use the filtered version (the raw one is OCR noise) |
| common-pile/arxiv_papers, peS2o | papers | 21 GB / 188 GB | per-document open licences |
| common-pile/stackv2 grouped by repo | whole repos | — | group by owner/repo/sha from `metadata.url` |
| unwindowed agent and SWE sessions | 15K–80K-token trajectories | — | the same sources as the agent anneal, without windowing |

**Evals:**
- RULER: generate with NVIDIA/RULER using our tokenizer.
- HELMET Recall/RAG/Re-rank/ICL: string metrics only, no GPT-4o-judged tasks.
- BABILong qa1–qa5 up to 32K.
- InfiniteBench passkey, number string and KV retrieval.
- LongBench v2 is skipped: a 230M model sits at chance.

The QA sources behind them (SQuAD, HotpotQA, NQ, TriviaQA, PopQA) are in the decontamination index, questions and
answers only; book haystacks are never 13-gram matched.

**Rejected:**
- prolong-data: Llama-3 token ids, plus Books3 via SlimPajama.
- ChatQA2-Long: non-commercial, and contains NarrativeQA.
- LongAlpaca: non-commercial.
- LongWriter: written by GPT-4o.
- LongAlign: written by Claude.
- Synthetic long SFT in general: ProLong found it hurts.

## Agent sessions (mid-training anneal and SFT, M6)

The context limit is 8K. Most SWE-agent trajectories run 15K-80K tokens, so they can only go into the anneal, cut into
windows of whole turns: the system prompt and task, then the latest turns up to about 7.5K tokens, with loss on
assistant turns only. Convert every set to one tool-call schema: OpenAI-style `tool_calls`.

| Dataset | Type | Median tokens / share over 8K | Role | Caveat |
|---|---|---|---|---|
| nvidia/Nemotron-SFT-Agentic-v4 `tool_calling` | multi-step tool use | 1.8K / 4% | SFT core | |
| nvidia/Nemotron-SFT-Agentic-v4 `knowledge_agent` | tool use over policy documents | 15K / 65% | anneal, windowed | |
| nvidia/Nemotron-SFT-Agentic-v2 `interactive_agent` | customer-service tools | 3.2K | SFT | drop airline and retail domains if we evaluate on tau-bench |
| nvidia/Nemotron-SFT-Agentic-v2 `search` | web-search agent | 27K / 99% | anneal, windowed | |
| Agent-Ark/Toucan-1.5M `SFT`/`Qwen3`/`OSS` | MCP tool use | 12K | SFT, filtered to <=8K | needs re-templating; Kimi config has an attribution clause |
| nvidia/Nemotron-Terminal-Corpus `skill_based_*` | terminal sessions | 3.9K | SFT plus anneal | check which datasets the adapters used |
| open-thoughts/OpenThoughts-Agent-v1-SFT | terminal | 3.9K / 1% | SFT | best fit for 8K |
| open-thoughts/AgentTrove | mixed agent traces | 5.1K / 32% | SFT | keep only open-model teachers via `original_teacher`, and `result==1` |
| open-thoughts/OpenThoughts-Agent-SFT-100K | terminal SWE | 26K / 99% | anneal, windowed | |
| nvidia/Open-SWE-Traces | SWE edit/run/test loops | 68K / 100% | anneal, windowed | keep `resolved`; drop SWE-bench Verified repos |
| nvidia/SWE-Zero-openhands-trajectories | SWE (OpenHands) | 27K / 100% | anneal, windowed | |
| nebius/SWE-rebench-openhands-trajectories | SWE (OpenHands) | 81K / 100% | anneal, windowed | check repo overlap with SWE-bench |
| nvidia/When2Call `train_*` | when to call a tool, ask or refuse | 1.7K | SFT | the `test` config is the benchmark itself |
| nvidia/Nemotron-Post-Training-Dataset-v1 `tool_calling` | function calling | not measured | SFT | |
| NousResearch/hermes-function-calling-v1 | function calling, JSON mode | 1.8K | SFT | Hermes XML format |

**Rejected:**
- Closed-model traces (Claude, GPT, Gemini): SWE-smith-trajectories, AFM-WebAgent, SWE-Gym.
- Non-commercial licence: APIGen-MT, WebLINX.
- Gated: xlam-function-calling, OSWorld trajectories.
- Built on benchmark tasks: AgentInstruct, AgentTraj-L, Mind2Web, the terminal-bench repos.
- Screenshot-based computer use, unusable for a text-only model: ProCUA, AgentNet.
