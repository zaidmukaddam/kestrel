"""
prep.py — M1 data pipeline: fetch -> decontaminate -> dedupe -> tokenizer -> packed uint16 shards.

  python prep.py evalgrams  --dir D            # 13-gram hashes of eval sets (decontamination index)
  python prep.py fetch      --dir D [--only a,b]  # download, filter, decontaminate each source up to its byte budget
  python prep.py dedup      --dir D            # exact dedup across all sources (first occurrence wins, SOURCES order)
  python prep.py tokenizer  --dir D            # 32K byte-level BPE on a mix-proportional sample
  python prep.py tokenize   --dir D            # clean parquet -> D/tokens/<source>[-hq]/<i>.bin + index.json

Every step is resumable: finished files are skipped on rerun.
"""
import argparse, gzip, hashlib, json, math, os, random, re, time, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np

# name: repo, file glob, token target, est. bytes per token, [field] text column, [filter], [hq] rule for the anneal
# split. Format comes from the file extension. Order matters for dedup: earlier sources win a duplicate.
# Mix ~64B: web 34 / code 13 / math 9 / reference 3 / synthetic 2 / Hindi 3 (SmolLM3-like web/code/math split).
SOURCES = {
    # web
    "fwedu":    dict(repo="HuggingFaceFW/fineweb-edu", glob="sample/100BT/*.parquet", tokens=14e9, bpt=4.4, hq=("int_score", 4)),
    "dclm":     dict(repo="mlfoundations/dclm-baseline-1.0-parquet", glob="filtered/*/*/*/*/*.parquet", tokens=12e9, bpt=4.4),
    "ultrafw":  dict(repo="openbmb/Ultra-FineWeb", glob="data/ultrafineweb_en/*.parquet", tokens=6e9, bpt=4.4, field="content"),
    "pdfedu":   dict(repo="HuggingFaceFW/finepdfs-edu", glob="data/eng_Latn/train/*.parquet", tokens=2e9, bpt=4.4),
    # code
    "code":     dict(repo="common-pile/stackv2", glob="documents/*.jsonl.gz", tokens=7e9, bpt=3.3, filter="code"),
    "swcode":   dict(repo="tokyotech-llm/swallow-code-v2", glob="stage5-auto-format/python/medium/*.jsonl", tokens=3e9, bpt=3.3),
    "codeweb":  dict(repo="OpenCoder-LLM/opc-fineweb-code-corpus", glob="data/*.parquet", tokens=3e9, bpt=4.0),
    # math
    "finemath": dict(repo="HuggingFaceTB/finemath", glob="finemath-4plus/*.parquet", tokens=3e9, bpt=3.8),
    "megamath": dict(repo="IFM/MegaMath", glob="megamath-web-pro/*.parquet", tokens=3e9, bpt=3.8),
    "swmath":   dict(repo="tokyotech-llm/swallow-math-v2", glob="stage3-textbook/*.jsonl", tokens=2e9, bpt=3.8),
    "swmathqa": dict(repo="tokyotech-llm/swallow-math-v2", glob="stage3-qa/*.jsonl", tokens=1e9, bpt=3.8),  # anneal
    # reference + synthetic
    "stackex":  dict(repo="common-pile/comma_v0.1_training_dataset", glob="stackexchange/*.jsonl.gz", tokens=1.5e9, bpt=4.2),
    "wiki":     dict(repo="common-pile/comma_v0.1_training_dataset", glob="wikimedia/*.jsonl.gz", tokens=1.5e9, bpt=4.4),
    "cosmo":    dict(repo="HuggingFaceTB/smollm-corpus", glob="cosmopedia-v2/*.parquet", tokens=2e9, bpt=4.4),
    # Hindi
    "hindi":    dict(repo="HuggingFaceFW/fineweb-2", glob="data/hin_Deva/train/*.parquet", tokens=2e9, bpt=6.0),
    "sangraha": dict(repo="ai4bharat/sangraha", glob="verified/hin/*.parquet", tokens=1e9, bpt=6.0),
    # agent sessions (anneal only): rendered as chat text, long trajectories cut into windows (see chat_windows)
    # 11-24: Nemotron-SFT-Agentic-v4 is gone from HF (404); v2 (CC BY 4.0) still has tool calling. v4's
    # knowledge_agent split has no counterpart, so agknow is out until a replacement is found.
    "agtool":   dict(repo="nvidia/Nemotron-SFT-Agentic-v2", glob="data/tool_calling.jsonl", tokens=0.4e9, bpt=3.5, chat="messages"),
    "agsearch": dict(repo="nvidia/Nemotron-SFT-Agentic-v2", glob="data/search.jsonl", tokens=0.2e9, bpt=3.5, chat="messages"),
    "agterm":   dict(repo="nvidia/Nemotron-Terminal-Corpus", glob="synthetic_tasks/skill_based/*.parquet", tokens=0.5e9, bpt=3.5,
                     chat="conversations"),
    "agot1":    dict(repo="open-thoughts/OpenThoughts-Agent-v1-SFT", glob="data/*.parquet", tokens=0.06e9, bpt=3.5, chat="conversations"),
    "agot100k": dict(repo="open-thoughts/OpenThoughts-Agent-SFT-100K", glob="data/*.parquet", tokens=1e9, bpt=3.5, chat="conversations"),
    "agtrove":  dict(repo="open-thoughts/AgentTrove", glob="data/*.parquet", tokens=0.5e9, bpt=3.5, chat="conversations",
                     keep="open_teacher"),
    "agswe":    dict(repo="nvidia/Open-SWE-Traces", glob="data/*.parquet", tokens=1e9, bpt=3.5, chat="messages", keep="swe_resolved"),
    "agswez":   dict(repo="nvidia/SWE-Zero-openhands-trajectories", glob="data/*.parquet", tokens=0.5e9, bpt=3.5,
                     chat="trajectory", keep="swe_repo"),
    "agrebench": dict(repo="nebius/SWE-rebench-openhands-trajectories", glob="trajectories.parquet", tokens=0.5e9, bpt=3.5,
                      chat="trajectory", keep="swe_resolved"),
}
# long-context extension data (milestone ML): fetched only with `fetch --long`, never in the pretrain mix or the
# tokenizer sample. Longmino buckets are 2^N tokens (2e14 = 16-32K ... 2e17 = 128-256K); its adult_content topic is out.
_LM = "allenai/dolma3_longmino_pool"
SOURCES.update({
    "lm16k":    dict(repo=_LM, glob="data/olmocr_science_pdfs-*-2e14/*.jsonl.zst", tokens=0.6e9, bpt=4.2, long=True, skip="*adult_content*"),
    "lm32k":    dict(repo=_LM, glob="data/olmocr_science_pdfs-*-2e15/*.jsonl.zst", tokens=0.6e9, bpt=4.2, long=True, skip="*adult_content*"),
    "lm64k":    dict(repo=_LM, glob="data/olmocr_science_pdfs-*-2e16/*.jsonl.zst", tokens=0.4e9, bpt=4.2, long=True, skip="*adult_content*"),
    "lm128k":   dict(repo=_LM, glob="data/olmocr_science_pdfs-*-2e17/*.jsonl.zst", tokens=0.4e9, bpt=4.2, long=True, skip="*adult_content*"),
    "pdflong":  dict(repo="HuggingFaceFW/finepdfs", glob="data/eng_Latn/train/*.parquet", tokens=0.8e9, bpt=4.4, long=True,
                     keep="min_tokens"),
    "books":    dict(repo="common-pile/project_gutenberg", glob="v0/documents/*.jsonl.gz", tokens=0.6e9, bpt=4.2, long=True,
                     keep="not_pg19"),
    "books1929": dict(repo="common-pile/pre_1929_books_filtered", glob="*.json.gz", tokens=0.3e9, bpt=4.2, long=True),
    "arxiv":    dict(repo="common-pile/arxiv_papers", glob="*_arxiv-papers.jsonl.gz", tokens=0.4e9, bpt=3.8, long=True),
    "agswelong": dict(repo="nvidia/Open-SWE-Traces", glob="data/*.parquet", tokens=0.4e9, bpt=3.5, long=True,
                      chat="messages", keep="swe_resolved", window=None),
    "repos":    dict(repo="common-pile/stackv2", glob="documents/*.jsonl.gz", tokens=0.6e9, bpt=3.3, long=True,
                     build="repos"),  # whole repositories: built by `prep.py repos`, not by fetch
    "agotlong": dict(repo="open-thoughts/OpenThoughts-Agent-SFT-100K", glob="data/*.parquet", tokens=0.2e9, bpt=3.5, long=True,
                     chat="conversations", window=None),
})
# SFT (Stage 4): hybrid reasoning (low/medium/high) + non-reasoning (none) chat, math, code, and agentic tool sessions.
# Whole sessions stored as normalized messages (column `msgs`) with `Reasoning: none|low|medium|high` in the system turn
# so ChatMix can compute assistant-only loss and calibrate thinking length to the requested effort level.
SOURCES.update({
    # Agentic tool-use & terminal (direct + reasoning)
    "sftool":  dict(repo="nvidia/Nemotron-SFT-Agentic-v2", glob="data/tool_calling.jsonl", tokens=0.5e9, bpt=3.5, sft=True,
                    chat="messages"),
    "sftint":  dict(repo="nvidia/Nemotron-SFT-Agentic-v2", glob="data/interactive_agent.jsonl", tokens=0.6e9, bpt=3.5, sft=True,
                    chat="messages", keep="not_tau_domain"),
    "sftterm": dict(repo="nvidia/Nemotron-Terminal-Corpus", glob="synthetic_tasks/skill_based/*.parquet", tokens=0.3e9, bpt=3.5,
                    sft=True, chat="conversations"),
    "sftot1":  dict(repo="open-thoughts/OpenThoughts-Agent-v1-SFT", glob="data/*.parquet", tokens=0.06e9, bpt=3.5, sft=True,
                    chat="conversations"),
    "sftrove": dict(repo="open-thoughts/AgentTrove", glob="data/*.parquet", tokens=0.4e9, bpt=3.5, sft=True,
                    chat="conversations", keep="open_teacher"),
    "sftw2c":  dict(repo="nvidia/When2Call", glob="train/when2call_train_sft.jsonl", tokens=0.03e9, bpt=3.5, sft=True,
                    chat="messages"),  # the test/ files are the When2Call benchmark
    "sftpost": dict(repo="nvidia/Nemotron-Post-Training-Dataset-v1", glob="data/tool-*.parquet", tokens=0.3e9, bpt=3.5, sft=True,
                    chat="messages", keep="open_generator"),
    "sft_agent_think": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/smolagents_toolcalling_traces_think-*.parquet",
                            tokens=0.05e9, bpt=3.5, sft=True, chat="messages"),
    "sft_hermes_direct": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/hermes_function_calling_v1_no_think-*.parquet",
                              tokens=0.05e9, bpt=3.5, sft=True, chat="messages"),
    # Hybrid reasoning (low / medium / high effort via <think>...</think> length bucketing)
    "sft_smol_think": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/smoltalk_everyday_convs_reasoning_Qwen3_32B_think-*.parquet",
                           tokens=0.05e9, bpt=3.8, sft=True, chat="messages"),
    "sft_smol_sys_think": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/smoltalk_systemchats_Qwen3_32B_think-*.parquet",
                               tokens=0.08e9, bpt=3.8, sft=True, chat="messages"),
    "sft_mt_if_think": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/multi_turn_reasoning_if_think-*.parquet",
                            tokens=0.08e9, bpt=3.8, sft=True, chat="messages"),
    "sft_ot3_think": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/OpenThoughts3_1.2M_think-*.parquet",
                          tokens=0.25e9, bpt=3.6, sft=True, chat="messages"),
    "sft_s1k_think": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/s1k_1.1_think-*.parquet",
                          tokens=0.02e9, bpt=3.6, sft=True, chat="messages"),
    # Nemotron open-generator chat, math, and code (contains both reasoning=on and reasoning=off traces)
    "sft_nem_chat": dict(repo="nvidia/Nemotron-Post-Training-Dataset-v1", glob="data/chat-*.parquet",
                         tokens=0.15e9, bpt=3.8, sft=True, chat="messages", keep="open_generator"),
    "sft_nem_math": dict(repo="nvidia/Nemotron-Post-Training-Dataset-v1", glob="data/math-*.parquet",
                         tokens=0.20e9, bpt=3.6, sft=True, chat="messages", keep="open_generator"),
    "sft_nem_code": dict(repo="nvidia/Nemotron-Post-Training-Dataset-v1", glob="data/code-*.parquet",
                         tokens=0.20e9, bpt=3.4, sft=True, chat="messages", keep="open_generator"),
    # Non-reasoning direct chat, instruction-following, and direct math/science (Reasoning: none)
    "sft_smol_chat": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/smoltalk_smollm3_everyday_conversations_no_think-*.parquet",
                          tokens=0.05e9, bpt=4.0, sft=True, chat="messages"),
    "sft_smol_magpie": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/smoltalk_smollm3_smol_magpie_ultra_no_think-*.parquet",
                            tokens=0.25e9, bpt=4.0, sft=True, chat="messages"),
    "sft_smol_if": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/tulu_3_sft_personas_instruction_following_no_think-*.parquet",
                        tokens=0.08e9, bpt=4.0, sft=True, chat="messages"),
    "sft_ot3_direct": dict(repo="HuggingFaceTB/smoltalk2", glob="SFT/OpenThoughts3_1.2M_no_think_no_think-*.parquet",
                           tokens=0.15e9, bpt=3.8, sft=True, chat="messages"),
})
SFT = {n for n, s in SOURCES.items() if s.get("sft")}
SFT_MAX_CHARS = 26000     # ~7.5K tokens: SFT sessions are kept whole or dropped
LONG = {n for n, s in SOURCES.items() if s.get("long")}
LONG_MIN_TOKENS = 16000
ANNEAL_ONLY = ({"swmathqa"} | {n for n, s in SOURCES.items() if "chat" in s}) - LONG
ANNEAL_ONLY -= SFT
NOT_PRETRAIN = ANNEAL_ONLY | LONG | SFT   # train.py leaves these out of the pretrain mix
WINDOW_CHARS = 26000      # ~7.5K tokens per agent window (8K context)
SWEBENCH_REPOS = {"django/django", "sympy/sympy", "sphinx-doc/sphinx", "matplotlib/matplotlib", "scikit-learn/scikit-learn",
                  "astropy/astropy", "pydata/xarray", "pytest-dev/pytest", "pylint-dev/pylint", "psf/requests",
                  "mwaskom/seaborn", "pallets/flask"}
CLOSED = re.compile(r"gpt|gemini|claude|openai|\bo[134]\b|4o", re.I)  # closed-model traces: their terms bar training rivals
OVERFETCH = 1.08          # bytes estimates are rough; tokenize reports the real counts
N = 13                    # decontamination n-gram
VOCAB = 32768
SPECIALS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|image|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|reserved_0|>",
]
# GPT-4 style split, but numbers split into single digits (better arithmetic at small scale)
SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

CODE_LANGS = {"Python", "JavaScript", "TypeScript", "Java", "C", "C++", "C#", "Go", "Rust", "PHP", "Ruby", "Shell",
              "SQL", "Kotlin", "Swift", "Scala", "HTML", "CSS", "Markdown", "Lua", "R", "Haskell", "Dart", "Julia",
              "TeX", "Perl", "Vue", "SCSS", "Dockerfile", "Makefile", "YAML", "TOML", "Batchfile", "PowerShell",
              "Objective-C", "OCaml", "Elixir", "Erlang", "Clojure", "F#", "Fortran", "MATLAB", "Zig", "Nim", "CMake"}

EVALS = [  # (dataset, config, splits); every string field is used
    ("Rowan/hellaswag", None, ["validation", "test"]),
    ("allenai/ai2_arc", "ARC-Easy", ["validation", "test"]), ("allenai/ai2_arc", "ARC-Challenge", ["validation", "test"]),
    ("cais/mmlu", "all", ["validation", "test", "dev"]),
    ("TIGER-Lab/MMLU-Pro", None, ["validation", "test"]),
    ("openai/gsm8k", "main", ["test"]),
    ("openai/openai_humaneval", None, ["test"]),
    ("google-research-datasets/mbpp", "full", ["validation", "test", "prompt"]),
    ("allenai/winogrande", "winogrande_xl", ["validation"]),
    ("google/boolq", None, ["validation"]),
    ("allenai/openbookqa", "main", ["validation", "test"]),
    ("EleutherAI/lambada_openai", "default", ["test"]),
    ("allenai/social_i_qa", None, ["validation"]),
    ("tau/commonsense_qa", None, ["validation", "test"]),
    ("Idavidrein/gpqa", "gpqa_main", ["train"]),
    ("princeton-nlp/SWE-bench_Verified", None, ["test"]),
    # vision benchmarks (question/answer text; image near-dup checks are separate, LOOP-45)
    ("lmms-lab/ChartQA", None, ["test"]), ("lmms-lab/DocVQA", "DocVQA", ["validation", "test"]),
    ("lmms-lab/textvqa", None, ["validation", "test"]), ("lmms-lab/ai2d", None, ["test"]),
    ("AI4Math/MathVista", None, ["testmini", "test"]), ("Lin-Chen/MMStar", None, ["val"]),
    ("echo840/OCRBench", None, ["test"]), ("derek-thomas/ScienceQA", None, ["validation", "test"]),
    ("lmms-lab/DocVQA", "InfographicVQA", ["validation", "test"]), ("lmms-lab/RealWorldQA", None, ["test"]),
    ("MMMU/MMMU_Pro", "standard (10 options)", ["test"]),
    # long-context eval QA sources (RULER, HELMET); questions/answers only, never the book haystacks
    ("rajpurkar/squad", None, ["validation"]), ("hotpotqa/hotpot_qa", "distractor", ["validation"]),
    ("google-research-datasets/nq_open", None, ["validation"]), ("mandarjoshi/trivia_qa", "rc.nocontext", ["validation"]),
    ("akariasai/PopQA", None, ["test"]),
] + [("EleutherAI/hendrycks_math", c, ["test"]) for c in
     ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]]

WORD = re.compile(r"[a-z0-9]+")
P = np.uint64(1099511628211)


def ngram_hashes(text):
    w = WORD.findall(text.lower())
    if len(w) < N: return np.empty(0, np.uint64)
    h = np.fromiter((zlib.crc32(x.encode()) for x in w), np.uint64, len(w))
    win = np.lib.stride_tricks.sliding_window_view(h, N)
    with np.errstate(over="ignore"):
        return (win * (P ** np.arange(N, dtype=np.uint64))).sum(1)  # wraps mod 2^64


def excise(text):
    """Long docs: cut out the spans that share a 13-gram with an eval instead of dropping a whole book.
    Returns (text, n_cut)."""
    low = text.lower()
    spans = [m.span() for m in WORD.finditer(low)]
    if len(spans) < N or len(low) != len(text): return text, 0  # case-folding changed lengths: leave to the caller
    g = ngram_hashes(text)
    hit = np.nonzero(_EG[np.searchsorted(_EG, g).clip(max=len(_EG) - 1)] == g)[0]
    if not len(hit): return text, 0
    cut, out, last = [(spans[j][0], spans[j + N - 1][1]) for j in hit], [], 0
    for a, b in cut:
        if a > last: out.append(text[last:a])
        last = max(last, b)
    out.append(text[last:])
    return "".join(out), len(hit)


def doc_hash(text):
    return int.from_bytes(hashlib.blake2b(text.strip().encode(), digest_size=8).digest(), "little")


def log(d, msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(Path(d) / "prep.log", "a") as f: f.write(line + "\n")


# ---------------- decontamination index ----------------
def cmd_evalgrams(a):
    from datasets import load_dataset
    out, allh = Path(a.dir) / "evalgrams.npy", []
    for ds, cfg, splits in EVALS:
        for sp in splits:
            n0 = len(allh)
            try:
                rows = load_dataset(ds, cfg, split=sp)
                rows = rows.select_columns([c for c, f in rows.features.items() if "Image" not in repr(f)])  # text only
                for r in rows:
                    hs = ngram_hashes(" ".join(strings(r)))
                    if len(hs): allh.append(hs)
            except Exception as e:
                del allh[n0:]
                log(a.dir, f"evalgrams: skip {ds}/{cfg}/{sp}: {str(e)[:120]}"); continue
            log(a.dir, f"evalgrams: {ds}/{cfg}/{sp} {len(rows)} rows, {len(allh) - n0} with >= {N} words")
    h = np.unique(np.concatenate(allh))
    np.save(str(out) + ".tmp.npy", h); os.replace(str(out) + ".tmp.npy", out)
    log(a.dir, f"evalgrams: {len(h)} unique {N}-grams -> {out}")


def strings(x):
    if isinstance(x, str): return [x]
    if isinstance(x, dict): return [s for v in x.values() for s in strings(v)]
    if isinstance(x, (list, tuple)): return [s for v in x for s in strings(v)]
    return []


# ---------------- fetch ----------------
_EG = None

def _init(dirp):
    global _EG
    _EG = np.load(Path(dirp) / "evalgrams.npy")


def keep_code(r):
    m = r.get("metadata") or {}
    t = r.get("text") or ""
    if isinstance(m, str): m = json.loads(m)
    if m.get("language") not in CODE_LANGS or m.get("is_vendor") or m.get("is_generated"): return False
    if not (100 <= len(t) <= 100_000): return False
    lines = t.split("\n")
    if max(map(len, lines)) > 1000 or sum(map(len, lines)) / len(lines) > 100: return False
    return sum(c.isalpha() for c in t) / len(t) > 0.25


_PG19 = None

def keep_agent(r, rule):  # per-row keep rules (agent and long sources)
    global _PG19
    if rule is None: return True
    if rule == "min_tokens":
        return (r.get("token_count") or 0) >= LONG_MIN_TOKENS
    if rule == "not_pg19":  # PG19 validation/test books are an eval: drop them by Gutenberg id
        if _PG19 is None: _PG19 = set(json.load(open(Path(os.environ["PREP_DIR"]) / "pg19_ids.json")))
        m = re.search(r"/(\d+)", json.dumps(_json(r.get("metadata")) or {}).replace("\\/", "/"))
        return not (m and m.group(1) in _PG19)
    if rule == "not_tau_domain":  # tau-bench's domains
        return not re.search(r"airline|retail", r.get("domain") or "", re.I)
    if rule == "open_generator":
        return not CLOSED.search(r.get("generator") or "")
    if rule == "open_teacher":
        return not CLOSED.search(f"{r.get('original_teacher') or ''} {r.get('model') or ''}")
    if rule in ("swe_resolved", "swe_repo"):
        if (r.get("repo") or "") in SWEBENCH_REPOS: return False
        return rule == "swe_repo" or bool(r.get("resolved"))
    return True


def _json(x):
    if isinstance(x, str) and x[:1] in "[{":
        try: return json.loads(x)
        except ValueError: pass
    return x


def _clip(s, n):
    return s if len(s) <= n else s[: n // 2] + "\n…[truncated]…\n" + s[-n // 2:]


_GSM8K_CALC_RE = re.compile(r"<<[^>\n]+>>")


def strip_gsm8k_calc(text: str) -> str:
    """Remove raw GSM8K calculator annotations like `<<14*6=84>>` so traces stay clean."""
    return _GSM8K_CALC_RE.sub("", text)


def _normalize_tool_call(tc):
    """Normalize OpenAI (`function`), Dolci (`name`/`parameters`/`args`), or Hermes tool call dicts."""
    if not isinstance(tc, dict):
        return None
    f = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = f.get("name") or f.get("function_name") or f.get("tool_name")
    if not name:
        return None
    raw_args = f.get("arguments")
    if raw_args is None:
        raw_args = f.get("parameters")
    if raw_args is None:
        raw_args = f.get("args")
    if raw_args is None:
        raw_args = f.get("input")
    args = _json(raw_args) if raw_args is not None else {}
    return {"name": name, "arguments": args}


def render_turn(m, clip=WINDOW_CHARS // 2, strip_calc: bool = False):
    raw_role = m.get("role") or {"human": "user", "gpt": "assistant"}.get(m.get("from"), m.get("from") or "user")
    role = {
        "function": "tool",
        "tool_response": "tool",
        "tool_result": "tool",
        "observation": "tool",
        "model": "assistant",
    }.get(str(raw_role).lower(), str(raw_role))

    body_raw = m.get("content")
    if body_raw is None:
        body_raw = m.get("value")
    if body_raw is None:
        body_raw = ""

    embedded_calls = []
    if isinstance(body_raw, list):  # content parts (OpenAI / Anthropic / Dolci multimodal or tool_use blocks)
        parts = []
        for p in body_raw:
            if isinstance(p, dict):
                ptype = str(p.get("type") or "").lower()
                if ptype in ("tool_use", "tool_call", "function_call"):
                    embedded_calls.append(p)
                else:
                    parts.append(p.get("text") or p.get("content") or "")
            else:
                parts.append(str(p))
        body = "".join(parts)
    else:
        body = str(body_raw)

    if strip_calc and role == "assistant":
        body = strip_gsm8k_calc(body)

    if m.get("reasoning_content"):
        rc = strip_gsm8k_calc(str(m["reasoning_content"])) if strip_calc else str(m["reasoning_content"])
        body = f"<think>\n{rc}\n</think>\n{body}"

    raw_calls = []
    for key in ("tool_calls", "function_calls"):
        val = _json(m.get(key))
        if isinstance(val, list):
            raw_calls.extend(val)
        elif isinstance(val, dict):
            raw_calls.append(val)
    for key in ("function_call", "tool_call"):
        val = _json(m.get(key))
        if isinstance(val, dict):
            raw_calls.append(val)
    raw_calls.extend(embedded_calls)

    for tc in raw_calls:
        call = _normalize_tool_call(_json(tc))
        if call is not None:
            body += f"\n<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"
    return f"<|im_start|>{role}\n{_clip(body.strip(), clip)}<|im_end|>\n", role


def session_tools(r):  # tools live in `tools`, `functions`, `available_tools`, or `metadata.{tools,functions}`
    t = None
    for key in ("tools", "functions", "available_tools", "function_declarations"):
        val = _json(r.get(key))
        if val:
            t = val
            break
    if not t:
        md = _json(r.get("metadata"))
        if isinstance(md, dict):
            for key in ("tools", "functions", "available_tools"):
                val = _json(md.get(key))
                if val:
                    t = val
                    break
    if isinstance(t, dict):
        t = [t]
    return [_json(x) for x in (t or []) if x]


def validate_sft_sessions(sessions):
    """Hard prep-time guard ensuring zero empty assistant turns leak into SFT shards."""
    empty_asst = 0
    for norm in sessions:
        if not isinstance(norm, list):
            norm = json.loads(norm)
        for m in norm:
            if m.get("role") == "assistant" and not str(m.get("content") or "").strip():
                empty_asst += 1
    assert empty_asst == 0, f"SFT validation failed: found {empty_asst} empty assistant turns"
    return True


_TOOLS_BLOCK_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)
_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def extract_tool_constraints(system_text: str):
    """Parse `<tools>...</tools>` JSON schemas into `(known_tool_names, required_args_by_tool)`."""
    known: set[str] = set()
    required: dict[str, set[str]] = {}
    for block in _TOOLS_BLOCK_RE.findall(system_text or ""):
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = _json(line)
            if not isinstance(obj, dict):
                continue
            fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            known.add(name)
            params = fn.get("parameters")
            if isinstance(params, dict) and isinstance(params.get("required"), list):
                required[name] = {str(x) for x in params["required"]}
    return known, required


def is_bad_assistant_turn(
    content: str,
    known_tools: set[str] | None = None,
    required_args: dict[str, set[str]] | None = None,
) -> str | None:
    """Return a failure reason if an assistant turn is malformed (LFM3 Sec. 7.1 turn-level loss masking).

    Flags: empty content, unbalanced `<think>` / `<tool_call>` tags, malformed tool JSON,
    unknown tool names, missing required arguments, or 6-word repetition loops (>=3 occurrences).
    """
    text = (content or "").strip()
    if not text:
        return "empty"
    if text.count("<think>") != text.count("</think>"):
        return "unbalanced_think"
    if text.count("<tool_call>") != text.count("</tool_call>"):
        return "unbalanced_tool_call"
    for raw_tc in _TC_BLOCK_RE.findall(text):
        parsed = _json(raw_tc.strip())
        if not isinstance(parsed, dict) or not parsed.get("name"):
            return "malformed_tool_json"
        tname = str(parsed["name"])
        if known_tools and tname not in known_tools:
            return f"unknown_tool:{tname}"
        if required_args and tname in required_args:
            args_dict = parsed.get("arguments")
            if not isinstance(args_dict, dict):
                return f"bad_tool_args:{tname}"
            if not required_args[tname].issubset(args_dict.keys()):
                return f"missing_required_arg:{tname}"
    words = WORD.findall(text.lower())
    if len(words) >= 18:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 5):
            ng = tuple(words[i : i + 6])
            c = counts.get(ng, 0) + 1
            if c >= 3:
                return "repetition_loop"
            counts[ng] = c
    return None


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
_EMPTY_THINK_RE = re.compile(r"^\s*<think>\s*</think>\s*", re.S)
# Character-length thresholds for reasoning effort buckets (~4 chars/token):
#   none:   0 think chars (direct response, no <think> block)
#   low:    <= 1,000 chars (~<= 250 tokens)
#   medium: 1,001 - 3,500 chars (~250 - 900 tokens)
#   high:   > 3,500 chars (~> 900 tokens)
REASONING_LOW_MAX_CHARS = 1000
REASONING_MED_MAX_CHARS = 3500


def classify_reasoning_effort(norm):
    """Inspect assistant turns in normalized messages and return ('none'|'low'|'medium'|'high', ok).
    Returns ok=False if an assistant turn has an unclosed/malformed <think> tag."""
    think_lens = []
    for m in norm:
        if m["role"] != "assistant":
            continue
        body = _EMPTY_THINK_RE.sub("", m["content"])
        m["content"] = body.strip()
        n_open, n_close = body.count("<think>"), body.count("</think>")
        if n_open != n_close:
            return "none", False
        for inner in _THINK_RE.findall(body):
            s = inner.strip()
            if s:
                think_lens.append(len(s))
    if not think_lens:
        return "none", True
    avg_len = sum(think_lens) / len(think_lens)
    if avg_len <= REASONING_LOW_MAX_CHARS:
        return "low", True
    if avg_len <= REASONING_MED_MAX_CHARS:
        return "medium", True
    return "high", True


def sft_session(r, field, strip_calc: bool = True):
    """Whole session -> (rendered text, normalized messages JSON) or None if it doesn't fit SFT_MAX_CHARS.
    Tags every session's system prompt with `Reasoning: none|low|medium|high` calibrated to <think> trace length.
    Rejects any session with an empty assistant turn (hard guard against malformed tool-use schemas)."""
    msgs = [m for m in (_json(r.get(field)) or []) if isinstance(m, dict)]
    if not msgs: return None
    tools = session_tools(r)
    norm = []
    if tools:
        norm.append({"role": "system", "content": "<tools>\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
                     + "\n</tools>"})
    for m in msgs:
        turn, role = render_turn(m, SFT_MAX_CHARS, strip_calc=strip_calc)
        body = turn[len(f"<|im_start|>{role}\n"):-len("<|im_end|>\n")]
        if role == "system" and norm and norm[0]["role"] == "system":
            norm[0]["content"] = body + "\n" + norm[0]["content"]
        else:
            norm.append({"role": role, "content": body})
    effort, ok = classify_reasoning_effort(norm)
    if not ok:
        return None
    # Prepend unified `Reasoning: <effort>` directive to the system turn (strip any legacy /think /no_think tags).
    directive = f"Reasoning: {effort}"
    if norm and norm[0]["role"] == "system":
        cleaned = re.sub(r"^\s*(?:Reasoning:\s*(?:none|low|medium|high)|/(?:no_)?think)\s*\n?", "", norm[0]["content"], flags=re.I).strip()
        norm[0]["content"] = f"{directive}\n{cleaned}" if cleaned else directive
    else:
        norm.insert(0, {"role": "system", "content": directive})
    asst_turns = [m for m in norm if m["role"] == "assistant"]
    if not asst_turns or any(not m["content"].strip() for m in asst_turns):
        return None
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in norm)
    if len(text) > SFT_MAX_CHARS: return None
    return text, json.dumps(norm, ensure_ascii=False)


def chat_windows(r, field, window=WINDOW_CHARS):
    """One agent session -> windows of whole turns, each starting with the system prompt and the task.
    window=None keeps the whole session as one document (long-context stage)."""
    if window is None:
        msgs = [m for m in (_json(r.get(field)) or []) if isinstance(m, dict)]
        tools = session_tools(r)
        head = (f"<|im_start|>system\n<tools>\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
                + "\n</tools><|im_end|>\n") if tools else ""
        return [head + "".join(render_turn(m, 60000)[0] for m in msgs)] if msgs else []
    msgs = [m for m in (_json(r.get(field)) or []) if isinstance(m, dict)]
    tools = session_tools(r)
    turns = [render_turn(m) for m in msgs]
    if not turns: return []
    if tools:
        tl = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        sys_t = f"<|im_start|>system\n<tools>\n{_clip(tl, WINDOW_CHARS // 4)}\n</tools><|im_end|>\n"
        if turns[0][1] == "system":
            turns[0] = (turns[0][0].replace("<|im_end|>\n", f"\n<tools>\n{_clip(tl, WINDOW_CHARS // 4)}\n</tools><|im_end|>\n", 1), "system")
        else:
            turns.insert(0, (sys_t, "system"))
    h = next((i for i, (_, role) in enumerate(turns) if role == "user"), 0) + 1   # header = through the first user turn
    header = _clip("".join(t for t, _ in turns[:h]), WINDOW_CHARS // 2)
    out, cur = [], ""
    for t, _ in turns[h:]:
        if cur and len(header) + len(cur) + len(t) > WINDOW_CHARS:
            out.append(header + cur); cur = ""
        cur += t
    out.append(header + cur)
    return out


def read_rows(path, cols):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(path).iter_batches(columns=cols, batch_size=4096):
            yield from b.to_pylist()
    elif path.endswith(".zst"):
        import io, zstandard
        with open(path, "rb") as fb, io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fb), encoding="utf-8") as f:
            for line in f: yield json.loads(line)
    else:
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
            for line in f: yield json.loads(line)


def fetch_one(job):
    name, i, fn, dirp, *rest = job
    max_bytes = rest[0] if rest else 0
    import pyarrow as pa, pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    s = SOURCES[name]
    out = Path(dirp) / "clean" / name / f"{i:05d}.parquet"
    if out.exists():
        return name, pq.read_metadata(out).num_rows, int(json.loads(pq.read_metadata(out).metadata[b"bytes"])), 0, 0
    tmp = Path(dirp) / "raw" / name
    for attempt in range(8):
        try:
            raw = hf_hub_download(s["repo"], fn, repo_type="dataset", local_dir=tmp); break
        except Exception as e:
            if attempt == 7: raise
            time.sleep(30 * (attempt + 1))
    field = s.get("field", "text")
    cols = None if ("chat" in s or s.get("keep")) else [field] + ([s["hq"][0]] if "hq" in s else [])
    schema = pa.schema([("text", pa.string()), ("h", pa.uint64()), ("hq", pa.bool_()), ("msgs", pa.string())])
    out.parent.mkdir(parents=True, exist_ok=True)
    w = pq.ParquetWriter(str(out) + ".tmp", schema)
    texts, hashes, hqs, msgs, ndocs, nbytes, contam, filt = [], [], [], [], 0, 0, 0, 0
    def flush():
        if texts: w.write_table(pa.table({"text": texts, "h": pa.array(hashes, pa.uint64()), "hq": hqs, "msgs": msgs}, schema=schema))
        texts.clear(); hashes.clear(); hqs.clear(); msgs.clear()
    for r in read_rows(raw, cols):
        if not keep_agent(r, s.get("keep")): filt += 1; continue
        m_json = None
        if s.get("sft"):
            res = sft_session(r, s["chat"])
            if res is None: filt += 1; continue
            docs, m_json = [res[0]], res[1]
        elif "chat" in s:
            docs = chat_windows(r, s["chat"], s.get("window", WINDOW_CHARS))
        else:
            docs = [r.get(field) or ""]
            if s.get("filter") == "code" and not keep_code(r): filt += 1; continue
        for t in docs:
            if len(t) < 200: filt += 1; continue
            if s.get("long"):
                t, cut = excise(t)
                contam += bool(cut)
            g = ngram_hashes(t)
            if len(g) and (_EG[np.searchsorted(_EG, g).clip(max=len(_EG) - 1)] == g).any(): contam += 1; continue  # _EG sorted
            texts.append(t); hashes.append(doc_hash(t)); nbytes += len(t.encode()); ndocs += 1; msgs.append(m_json)
            hqs.append(bool("hq" in s and (r.get(s["hq"][0]) or 0) >= s["hq"][1]))
        if len(texts) >= 20000: flush()
        if max_bytes and nbytes >= max_bytes: break
    flush()
    w.add_key_value_metadata({"bytes": json.dumps(nbytes), "contam": json.dumps(contam), "filtered": json.dumps(filt)})
    w.close(); os.replace(str(out) + ".tmp", out)
    os.remove(raw)
    return name, ndocs, nbytes, contam, filt


def cmd_fetch(a):
    from huggingface_hub import HfApi
    import fnmatch
    api = HfApi()
    os.environ["PREP_DIR"] = a.dir  # workers inherit it (PG19 id list)
    names = a.only.split(",") if a.only else [n for n in SOURCES if (n in LONG) == a.long and (n in SFT) == a.sft
                                              and not (a.pretrain_only and n in NOT_PRETRAIN)
                                              and "build" not in SOURCES[n]]
    if a.long and not (Path(a.dir) / "pg19_ids.json").exists():
        from datasets import load_dataset
        ids = {m.group(1) for sp in ("validation", "test") for u in load_dataset("emozilla/pg19", split=sp)["url"]
               if (m := re.search(r"/(\d+)", u))}
        json.dump(sorted(ids), open(Path(a.dir) / "pg19_ids.json", "w")); log(a.dir, f"pg19 eval book ids: {len(ids)}")
    for name in names:
        if (Path(a.dir) / "clean" / name / "files.json").exists():
            log(a.dir, f"fetch {name}: already complete (files.json exists), skipping")
            continue
        s = SOURCES[name]
        files = sorted(f for f in api.list_repo_files(s["repo"], repo_type="dataset")
                       if fnmatch.fnmatch(f, s["glob"]) and not fnmatch.fnmatch(f, s.get("skip", "\0")))
        random.Random(0).shuffle(files)  # spread over dumps / languages / shards
        budget = s["tokens"] * s["bpt"] * OVERFETCH * a.scale
        log(a.dir, f"fetch {name}: {len(files)} files, budget {budget / 1e9:.2f} GB text")
        got = docs = contam = filt = done = 0
        max_b = int(budget * 1.15) if a.scale < 1 else 0
        jobs = iter([(name, i, f, a.dir, max_b) for i, f in enumerate(files)])
        # Bounded in-flight window: probe 1 file at small scale (avoids 4x overshoot on multi-GB shards), else 4;
        # then as many as the remaining budget needs at the average size so far (max --workers).
        init_w = 1 if a.scale < 0.5 else min(4, a.workers)
        with Pool(a.workers, initializer=_init, initargs=(a.dir,)) as pool:
            inflight, exhausted = [], False
            while True:
                want = 0 if got >= budget else (init_w if not done else
                                                min(a.workers, math.ceil((budget - got) / max(got / done, 1)) + 1))
                while not exhausted and len(inflight) < want:
                    j = next(jobs, None)
                    if j is None: exhausted = True; break
                    inflight.append(pool.apply_async(fetch_one, (j,)))
                if not inflight: break
                while not any(r.ready() for r in inflight): time.sleep(1)
                r = next(r for r in inflight if r.ready()); inflight.remove(r)
                _, n, b, c, fl = r.get()
                got += b; docs += n; contam += c; filt += fl; done += 1
                if done % 5 == 0: log(a.dir, f"fetch {name}: {done} files, {got / 1e9:.1f} GB, {docs} docs, contam {contam}, filtered {filt}")
        log(a.dir, f"fetch {name} done: {got / 1e9:.1f} GB, {docs} docs, contam dropped {contam}, filtered {filt}"
                   + ("" if got >= budget else "  (SOURCE EXHAUSTED before budget)"))
        # files beyond the budget that a worker finished anyway stay; dedup/tokenize use the index below
        done = sorted(p.name for p in (Path(a.dir) / "clean" / name).glob("*.parquet"))
        json.dump(done, open(Path(a.dir) / "clean" / name / "files.json", "w"))


# ---------------- repo-level code (long context) ----------------
REPO_MOD = 64                   # keep a fixed 1/64 of repos by hash, complete across all shards and languages
REPO_MIN_CHARS, REPO_MAX_CHARS = 48_000, 2_000_000   # ~16K tokens .. ~600K tokens


def repo_pass1(job):
    i, fn, dirp = job
    import pyarrow as pa, pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    out = Path(dirp) / "repos_tmp" / f"{i:05d}.parquet"
    if out.exists(): return 0
    for attempt in range(8):
        try:
            raw = hf_hub_download("common-pile/stackv2", fn, repo_type="dataset", local_dir=Path(dirp) / "raw" / "repos"); break
        except Exception:
            if attempt == 7: raise
            time.sleep(30 * (attempt + 1))
    rows = {"repo": [], "path": [], "text": []}
    for r in read_rows(raw, None):
        m = r.get("metadata") or {}
        if isinstance(m, str): m = json.loads(m)
        repo = m.get("repo_name") or ""
        if not repo or zlib.crc32(repo.encode()) % REPO_MOD or repo in SWEBENCH_REPOS: continue
        if not keep_code(r): continue
        g = ngram_hashes(r["text"])
        if len(g) and (_EG[np.searchsorted(_EG, g).clip(max=len(_EG) - 1)] == g).any(): continue
        rows["repo"].append(repo); rows["path"].append(m.get("path") or ""); rows["text"].append(r["text"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), str(out) + ".tmp"); os.replace(str(out) + ".tmp", out)
    os.remove(raw)
    return len(rows["repo"])


def cmd_repos(a):
    """Rebuild whole repositories from common-pile/stackv2 (one file per row, sorted by language, repos scattered)."""
    from huggingface_hub import HfApi
    import fnmatch, pyarrow as pa, pyarrow.parquet as pq
    files = sorted(f for f in HfApi().list_repo_files("common-pile/stackv2", repo_type="dataset")
                   if fnmatch.fnmatch(f, "documents/*.jsonl.gz"))
    log(a.dir, f"repos pass 1: {len(files)} shards, keeping repos with crc32 % {REPO_MOD} == 0")
    n = 0
    with Pool(a.workers, initializer=_init, initargs=(a.dir,)) as pool:
        for k, m in enumerate(pool.imap_unordered(repo_pass1, [(i, f, a.dir) for i, f in enumerate(files)])):
            n += m
            if k % 50 == 0: log(a.dir, f"repos pass 1: {k + 1}/{len(files)} shards, {n} files kept")
    t = pa.concat_tables([pq.read_table(p) for p in sorted((Path(a.dir) / "repos_tmp").glob("*.parquet"))])
    by = {}
    for repo, path, text in zip(t["repo"].to_pylist(), t["path"].to_pylist(), t["text"].to_pylist()):
        by.setdefault(repo, []).append((path, text))
    docs = []
    for repo, fs in by.items():
        fs.sort(key=lambda x: (not Path(x[0]).name.lower().startswith("readme"), x[0]))  # README first, then by path
        doc, size = f"<repo_name>{repo}\n", 0
        for path, text in fs:
            if size + len(text) > REPO_MAX_CHARS: break
            doc += f"<file_sep>{path}\n{text}\n"; size += len(text)
        if size >= REPO_MIN_CHARS: docs.append(doc)
    random.Random(0).shuffle(docs)
    outd = Path(a.dir) / "clean" / "repos"; outd.mkdir(parents=True, exist_ok=True)
    names = []
    schema = pa.schema([("text", pa.string()), ("h", pa.uint64()), ("hq", pa.bool_()), ("msgs", pa.string())])
    for j in range(0, len(docs), 2000):
        part = docs[j:j + 2000]
        p_out = outd / f"{j // 2000:05d}.parquet"
        w = pq.ParquetWriter(str(p_out) + ".tmp", schema)
        w.write_table(pa.table({"text": part, "h": pa.array([doc_hash(d) for d in part], pa.uint64()),
                                "hq": [False] * len(part), "msgs": [None] * len(part)}, schema=schema))
        w.add_key_value_metadata({"bytes": json.dumps(sum(len(d.encode()) for d in part))})
        w.close(); os.replace(str(p_out) + ".tmp", p_out)
        names.append(p_out.name)
    json.dump(names, open(outd / "files.json", "w"))
    log(a.dir, f"repos: {len(by)} repos seen, {len(docs)} kept (>= {REPO_MIN_CHARS} chars), "
               f"{sum(map(len, docs)) / 1e9:.1f} GB text")


# ---------------- dedup ----------------
def clean_files(d, name):
    p = Path(d) / "clean" / name
    return [p / f for f in json.load(open(p / "files.json"))]


def _recheck(job):
    """Files cleaned before evalgrams.npy was last rebuilt: mask docs that hit the new index."""
    f, dirp = job
    import pyarrow.parquet as pq
    _init(dirp)
    bad = []   # stream batches: whole files are ~13 GB as Python strings (44 workers OOM-killed the box, 11-23)
    for b in pq.ParquetFile(f).iter_batches(columns=["text"], batch_size=4096):
        for t in b.column(0).to_pylist():
            g = ngram_hashes(t)
            bad.append(bool(len(g)) and bool((_EG[np.searchsorted(_EG, g).clip(max=len(_EG) - 1)] == g).any()))
    bad = np.array(bad, bool)
    np.save(f + ".recheck.npy", bad)
    os.utime(f + ".recheck.npy")
    return int(bad.sum())


def cmd_dedup(a):
    import pyarrow.parquet as pq
    eg_time = (Path(a.dir) / "evalgrams.npy").stat().st_mtime
    stale = [str(f) for n in SOURCES if n not in SFT and (Path(a.dir) / "clean" / n / "files.json").exists()
             for f in clean_files(a.dir, n)
             if f.stat().st_mtime < eg_time and not (Path(str(f) + ".recheck.npy").exists()
                                                     and Path(str(f) + ".recheck.npy").stat().st_mtime > eg_time)]
    if stale:
        with Pool(min(a.workers, 24), maxtasksperchild=1) as pool:
            hits = sum(pool.map(_recheck, [(f, a.dir) for f in stale], chunksize=1))
        log(a.dir, f"dedup: rechecked {len(stale)} files cleaned before the last evalgrams rebuild, {hits} docs now contaminated")
    seen, total, dup = set(), 0, 0
    for name in SOURCES:
        if name in SFT or not (Path(a.dir) / "clean" / name / "files.json").exists(): continue  # SFT keeps its own copies
        for f in clean_files(a.dir, name):
            h = pq.read_table(f, columns=["h"])["h"].to_numpy()
            keep = np.ones(len(h), bool)
            rc = Path(str(f) + ".recheck.npy")
            if rc.exists(): keep &= ~np.load(rc)
            for j, x in enumerate(h.tolist()):
                if x in seen: keep[j] = False
                else: seen.add(x)
            np.save(str(f) + ".keep.npy", keep)
            total += len(h); dup += int((~keep).sum())
        log(a.dir, f"dedup through {name}: {total} docs, {dup} exact dups")


# ---------------- tokenizer ----------------
def iter_texts(d, name):
    import pyarrow.parquet as pq
    for f in clean_files(d, name):
        keep = np.load(str(f) + ".keep.npy")
        t = pq.read_table(f, columns=["text"])["text"].to_pylist()
        yield from (x for x, k in zip(t, keep) if k)


def cmd_tokenizer(a):
    from tokenizers import Tokenizer, Regex, models, pre_tokenizers, decoders, trainers
    base = {n: s for n, s in SOURCES.items() if n not in LONG and n not in SFT}
    tot = sum(s["tokens"] for s in base.values())
    def sample():
        for name, s in base.items():
            if not (Path(a.dir) / "clean" / name / "files.json").exists(): continue
            want, got = a.chars * s["tokens"] / tot, 0
            for t in iter_texts(a.dir, name):
                yield t[:20000]; got += min(len(t), 20000)
                if got >= want: break
            log(a.dir, f"tokenizer sample: {name} {got / 1e9:.2f}G chars")
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=SPECIALS, min_frequency=2,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(sample(), tr)
    tok.save(str(Path(a.dir) / "tokenizer.json"))
    for s in ["The derivative of x^2 is 2x, so f'(3) = 6.", "def add(a, b):\n    return a + b\n", "भारत एक विशाल देश है।"]:
        log(a.dir, f"tokenizer: {len(tok.encode(s).ids):3d} tokens  {s!r}")


# ---------------- tokenize ----------------
_TOK = None
_TOK_RAW = None

def _tinit(dirp):
    global _TOK, _TOK_RAW
    from tokenizers import Tokenizer
    _TOK = Tokenizer.from_file(str(Path(dirp) / "tokenizer.json"))
    # raw pretrain text should never turn literal "<|endoftext|>" or "<|image|>" into control token IDs
    raw_cfg = json.loads(_TOK.to_str())
    raw_cfg["added_tokens"] = []
    _TOK_RAW = Tokenizer.from_str(json.dumps(raw_cfg))


def tok_one(job):
    name, f, dirp, out_name, max_toks = job
    import pyarrow.parquet as pq
    stem, res = Path(f).stem, {}
    keep = np.load(str(f) + ".keep.npy")
    eos = _TOK.token_to_id("<|endoftext|>")
    use_tok = _TOK if "chat" in SOURCES[name] else _TOK_RAW
    has_hq = "hq" in SOURCES[name]
    outs = {sel: Path(dirp) / out_name / (name + ("-hq" if sel else "")) / f"{stem}.bin" for sel in (False, True)}
    done_flag = Path(dirp) / out_name / name / f"{stem}.done"
    if not (done_flag.exists() or (not has_hq and outs[False].exists())):
        # stream batches (whole files are ~13 GB as Python strings); both splits written in one pass
        fos, wrote, pos, n_toks = {}, {False: 0, True: 0}, 0, 0
        for b in pq.ParquetFile(f).iter_batches(columns=["text", "hq"], batch_size=1024):
            texts, hq = b.column(0).to_pylist(), b.column(1).to_pylist()
            for sel in (False, True):
                sub = [t for j, t in enumerate(texts) if keep[pos + j] and bool(hq[j]) == sel]
                if not sub: continue
                if sel not in fos:
                    outs[sel].parent.mkdir(parents=True, exist_ok=True)
                    fos[sel] = open(str(outs[sel]) + ".tmp", "wb")
                enc = use_tok.encode_batch(sub, add_special_tokens=False)
                arr = np.concatenate([np.array(e.ids + [eos], np.uint16) for e in enc])
                arr.tofile(fos[sel])
                n_toks += len(arr); wrote[sel] += 1
            pos += len(texts)
            if max_toks and n_toks >= max_toks: break
        for sel, fo in fos.items():
            fo.close(); os.replace(str(outs[sel]) + ".tmp", outs[sel])
        done_flag.parent.mkdir(parents=True, exist_ok=True)
        done_flag.touch()
    for sel, o in outs.items():
        if o.exists(): res[o.parent.name] = (o.name, o.stat().st_size // 2)
    return res


def cmd_tokenize(a):
    """--scale < 1: per source, only the first files (files.json order) up to that share of its byte budget;
    --pretrain-only: skip anneal / long / SFT sources; --out-name: tokens dir name (default tokens)."""
    import pyarrow.parquet as pq
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    jobs = []
    for n in SOURCES:
        if n in SFT or (a.pretrain_only and n in NOT_PRETRAIN): continue
        if not (Path(a.dir) / "clean" / n / "files.json").exists(): continue
        cap, got = SOURCES[n]["tokens"] * SOURCES[n]["bpt"] * a.scale, 0
        max_toks = int(SOURCES[n]["tokens"] * a.scale * 1.25) if a.scale < 1 else 0
        for f in clean_files(a.dir, n):
            if a.scale < 1 and got >= cap: break
            jobs.append((n, str(f), a.dir, a.out_name, max_toks))
            if a.scale < 1: got += int(pq.read_metadata(f).metadata[b"bytes"])
    index = {}
    with Pool(a.workers, initializer=_tinit, initargs=(a.dir,), maxtasksperchild=4) as pool:
        for k, r in enumerate(pool.imap_unordered(tok_one, jobs)):
            for sub, (fn, n) in r.items():
                index.setdefault(sub, {})[fn] = n
            if k % 20 == 0: log(a.dir, f"tokenize: {k + 1}/{len(jobs)} files")
    index = {s: dict(sorted(v.items())) for s, v in sorted(index.items())}
    (Path(a.dir) / a.out_name).mkdir(exist_ok=True)
    json.dump(index, open(Path(a.dir) / a.out_name / "index.json", "w"), indent=1)
    for s, v in index.items():
        log(a.dir, f"tokens {s}: {sum(v.values()) / 1e9:.2f}B in {len(v)} shards")
    log(a.dir, f"tokens total: {sum(sum(v.values()) for v in index.values()) / 1e9:.2f}B")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evalgrams", "fetch", "repos", "dedup", "tokenizer", "tokenize"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--chars", type=float, default=5e9)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every source's budget (tiny for tests)")
    ap.add_argument("--long", action="store_true", help="fetch the long-context sources (milestone ML) instead")
    ap.add_argument("--sft", action="store_true", help="fetch the SFT sessions (milestone M6) instead")
    ap.add_argument("--pretrain-only", action="store_true", help="tokenize: skip anneal / long / SFT sources")
    ap.add_argument("--out-name", default="tokens", help="tokenize: output dir name under --dir")
    a = ap.parse_args()
    Path(a.dir).mkdir(parents=True, exist_ok=True)
    globals()["cmd_" + a.cmd](a)
