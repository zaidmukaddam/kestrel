"""
longeval.py — long-context evals for milestone ML (LOOP-55), swept over k.

  python longeval.py build --tok D/tokenizer.json --out E [--lengths 4096,8192,...] [--n 50]
  python longeval.py run   --ckpt CKPT --tok D/tokenizer.json --data E --out results.json [--k 1,2,4] [--tasks ...]

Tasks (all built with our tokenizer, so every prompt is exactly the target length):
- RULER (Hsieh et al. 2024; base-model templates): niah_single_{1,2,3}, niah_multikey_{1,2,3}, niah_multivalue,
  niah_multiquery, vt (variable tracking), cwe (common words), qa_squad, qa_hotpot. Haystack text is PG19 *test*
  (those books are dropped from training by prep.py). Scored with string match (all refs / any ref for QA).
- HELMET (Yen et al. 2025): recall_json_kv (built here, as in the paper), and rag_* / icl_* / rerank_* read from the
  released data (evaldata/helmet) when present. String metrics only; the GPT-4o-judged tasks are skipped.
- MRCR (openai/mrcr, 2/4/8 needles) and GraphWalks (openai/graphwalks): long multi-needle retrieval and graph BFS, the
  tasks where TML-d24-varloop shows its biggest gains from extra loops.

Every prompt is a base-model completion prompt; greedy decoding, stop at newline or EOS.
"""
import argparse, glob, json, math, os, random, re, string, time, uuid
from difflib import SequenceMatcher
from pathlib import Path

LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072]
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "


# ---------------- building ----------------
class Fit:
    """Token-exact context fitting with our tokenizer."""
    def __init__(self, tok_path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tok_path)
    def n(self, s): return len(self.tok.encode(s, add_special_tokens=False).ids)
    def fill(self, make, target, lo=1, hi=None):
        """Largest size x (binary search) such that n(make(x)) <= target. make(x) -> prompt string."""
        hi, prev = hi or 1, -1
        while (cur := self.n(make(hi))) <= target:
            if cur == prev or hi > 1 << 22: return make(hi)   # source ran out of text: take what there is
            lo, hi, prev = hi, hi * 2, cur
        while hi - lo > 1:
            mid = (lo + hi) // 2
            (lo, hi) = (mid, hi) if self.n(make(mid)) <= target else (lo, mid)
        return make(lo)


def pg19_sentences():
    from datasets import load_dataset
    text = " ".join(load_dataset("emozilla/pg19", split="test")["text"][:40])
    return [s.strip() + "." for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if 20 < len(s) < 400]


def place(sentences, needles, rng):
    out = list(sentences)
    for nd in needles: out.insert(rng.randint(0, len(out)), nd)
    return " ".join(out)


def ruler_niah(fit, L, n, rng, kind, hay):
    tmpl = ("Some special magic {t} are hidden within the following text. Make sure to memorize it. I will quiz you "
            "about the {t} afterwards.\n{ctx}\nWhat are all the special magic {t} for {q} mentioned in the provided "
            "text? The special magic {t} for {q} mentioned in the provided text are")
    words = [w for w in re.findall(r"[a-z]{5,10}", " ".join(hay[:4000]).lower())]
    out = []
    for _ in range(n):
        uuid_v = kind in ("single_3", "multikey_3")
        val = (lambda: str(uuid.UUID(int=rng.getrandbits(128)))) if uuid_v else (lambda: str(rng.randint(1000000, 9999999)))
        key = (lambda: str(uuid.UUID(int=rng.getrandbits(128)))) if kind == "multikey_3" else (lambda: f"{rng.choice(words)}-{rng.choice(words)}")
        t = "uuids" if uuid_v else "numbers"
        k0 = key(); vals = [val()]
        needles = [f"One of the special magic {t} for {k0} is: {vals[0]}."]
        queries = [k0]
        if kind == "multivalue":
            vals += [val() for _ in range(3)]; needles = [f"One of the special magic {t} for {k0} is: {v}." for v in vals]
        elif kind == "multiquery":
            ks = [k0] + [key() for _ in range(3)]; vals += [val() for _ in range(3)]
            needles = [f"One of the special magic {t} for {k} is: {v}." for k, v in zip(ks, vals)]; queries = ks
        elif kind.startswith("multikey"):
            needles += [f"One of the special magic {t} for {key()} is: {val()}." for _ in range(3)]
        q = ", ".join(queries)
        if kind == "single_1":
            make = lambda x: tmpl.format(t=t, q=q, ctx=place([NOISE.strip()] * x, needles, random.Random(x)))
        elif kind == "multikey_2":   # haystack made of distractor needles
            make = lambda x: tmpl.format(t=t, q=q, ctx=place([f"One of the special magic {t} for {key()} is: {val()}."
                                                              for _ in range(x)], needles, random.Random(x)))
        else:
            start = rng.randint(0, max(0, len(hay) - 20000))
            make = lambda x: tmpl.format(t=t, q=q, ctx=place(hay[start:start + x], needles, random.Random(x)))
        out.append({"prompt": fit.fill(make, L - 64), "refs": vals, "metric": "all", "max_new": 32 * len(vals)})
    return out


def ruler_vt(fit, L, n, rng):
    tmpl = ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{ctx}\nQuestion: "
            "Find all variables that are assigned the value {v} in the text above. Answer: According to the chain(s) "
            "of variable assignment in the text above, 5 variables are assgined the value {v}, they are: ")
    out = []
    for _ in range(n):
        v = str(rng.randint(10000, 99999))
        names = ["".join(rng.choice(string.ascii_uppercase) for _ in range(5)) for _ in range(5)]
        chain = [f"VAR {names[0]} = {v}."] + [f"VAR {names[i]} = VAR {names[i - 1]}." for i in range(1, 5)]
        make = lambda x: tmpl.format(v=v, ctx=" ".join(_ordered_insert([NOISE.strip()] * x, chain, random.Random(x))))
        out.append({"prompt": fit.fill(make, L - 64), "refs": names, "metric": "all", "max_new": 30})
    return out


def _ordered_insert(base, items, rng):  # keep the chain's order
    pos = sorted(rng.randint(0, len(base)) for _ in items)
    out, j = [], 0
    for i, b in enumerate(base):
        while j < len(items) and pos[j] == i: out.append(items[j]); j += 1
        out.append(b)
    return out + items[j:]


def ruler_cwe(fit, L, n, rng, vocab):
    tmpl = ("Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones "
            "that appear most often.\n{ctx}\nQuestion: What are the 10 most common words in the above list? Answer: "
            "The top 10 words that appear most often in the list are:")
    out = []
    for _ in range(n):
        words = rng.sample(vocab, 400); common, rare = words[:10], words[10:]
        def make(x, common=common, rare=rare):
            r = random.Random(x)
            lst = common * 30 + [r.choice(rare) for _ in range(x)]
            r.shuffle(lst)
            return tmpl.format(ctx=" ".join(f"{i + 1}. {w}" for i, w in enumerate(lst)))
        out.append({"prompt": fit.fill(make, L - 64), "refs": common, "metric": "all", "max_new": 120})
    return out


def ruler_qa(fit, L, n, rng, which):
    from datasets import load_dataset
    tmpl = ("Answer the question based on the given documents. Only give me the answer and do not output any other "
            "words.\n\nThe following are given documents.\n\n{ctx}\n\nAnswer the question based on the given documents. "
            "Only give me the answer and do not output any other words.\n\nQuestion: {q} Answer:")
    if which == "squad":
        ds = load_dataset("rajpurkar/squad", split="validation")
        items = [(r["question"], [r["context"]], r["answers"]["text"]) for r in ds]
    else:
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        items = [(r["question"], [" ".join(s) for s in r["context"]["sentences"]], [r["answer"]]) for r in ds]
    pool = [d for _, ds_, _ in items for d in ds_]
    out = []
    for i in rng.sample(range(len(items)), n):
        q, gold, ans = items[i]
        distract = rng.sample(pool, 3000)
        def make(x, gold=gold, distract=distract, q=q):
            docs = distract[:x] + gold
            random.Random(x).shuffle(docs)
            return tmpl.format(q=q, ctx="\n\n".join(f"Document {j + 1}:\n{d}" for j, d in enumerate(docs)))
        out.append({"prompt": fit.fill(make, L - 64, hi=8), "refs": list(ans), "metric": "part", "max_new": 32})
    return out


def helmet_json_kv(fit, L, n, rng):  # HELMET Recall: JSON key-value retrieval
    tmpl = ("Extract the value corresponding to the specified key in the JSON object below.\n\nJSON data:\n{ctx}\n\n"
            "Key: \"{k}\"\nCorresponding value: \"")
    u = lambda: str(uuid.UUID(int=rng.getrandbits(128)))
    out = []
    for _ in range(n):
        kvs = [(u(), u()) for _ in range(6000)]
        def make(x, kvs=kvs):
            sub = kvs[:x]
            return tmpl.format(ctx=json.dumps(dict(sub), indent=0), k=sub[x // 2][0])
        p = fit.fill(make, L - 64)
        x = p.count('": "')
        out.append({"prompt": p, "refs": [kvs[x // 2][1]], "metric": "all", "max_new": 40})
    return out


RAG_K = {4096: "k20", 8192: "k50", 16384: "k105", 32768: "k220", 65536: "k440", 131072: "k1000"}
RERANK_K = {4096: "k14", 8192: "k50", 16384: "k130", 32768: "k285", 65536: "k600", 131072: "k1000"}


def helmet_rag(fit, L, n, rng, name):
    """HELMET RAG (KILT NQ / TriviaQA / HotpotQA / PopQA): 2-shot, passages trimmed from the end (gold kept) to fit."""
    if L not in RAG_K: return []
    H = f"{ARGS.evaldata}/helmet/data/kilt"
    dev = glob.glob(f"{H}/{name}-dev-multikilt_1000_{RAG_K[L]}_*.jsonl") or glob.glob(f"{H}/{name}_test_1000_{RAG_K[L]}_*.jsonl")
    tr = glob.glob(f"{H}/{name}-train-multikilt_1000_k3_*.jsonl") or glob.glob(f"{H}/{name}_test_1000_k3_*.jsonl")
    if not dev or not tr: return []
    doc = lambda c: f"Document (Title: {c.get('title', '')}): {c['text']}"
    demos = [json.loads(l) for l in open(tr[0])][:2]
    demo_txt = "".join("\n\n".join(doc(c) for c in d["ctxs"]) + f"\n\nQuestion: {d['question']}\nAnswer: {d['answers'][0]}\n\n"
                       for d in demos)
    head = ("Use the given documents to write a concise and short answer to the question. Write your answer in the "
            "following format:\nAnswer: [answer]\n\n")
    out = []
    for line in list(open(dev[0]))[:n]:
        r = json.loads(line)
        gold = {c["text"] for c in r.get("positive_ctxs", [])}
        ctxs = r["ctxs"]
        def make(x, ctxs=ctxs, r=r):
            keep = [c for i, c in enumerate(ctxs) if i < x or c["text"] in gold]
            return head + demo_txt + "\n\n".join(doc(c) for c in keep) + f"\n\nQuestion: {r['question']}\nAnswer:"
        out.append({"prompt": fit.fill(make, L - 64, hi=len(ctxs)), "refs": r["answers"], "metric": "part", "max_new": 20})
    return out


def helmet_rerank(fit, L, n, rng):
    """HELMET re-rank (MS MARCO): output a ranking of passage IDs; NDCG@10 against graded labels."""
    if L not in RERANK_K: return []
    f = glob.glob(f"{ARGS.evaldata}/helmet/data/msmarco/test_reranking_data_{RERANK_K[L]}_*.jsonl")
    if not f: return []
    head = ("You are provided with a list of documents, each indicated by their ID. Rank each document based on their "
            "relevance to the question in descending order from most relevant to least relevant texts. Include all "
            "documents in the rankings. Write your answer using the unique IDs, with the following format:\n"
            "Ranking: ID3 > ID1 > ID2\n\n")
    out = []
    for line in list(open(f[0]))[:n]:
        r = json.loads(line)
        def make(x, r=r):
            return head + "\n".join(f"[ID: {c['id']}] Document: {c['text']}" for c in r["ctxs"][:x]) + \
                   f"\n\nQuery: {r['query']}\nRanking:"
        p = fit.fill(make, L - 300, hi=len(r["ctxs"]))
        labels = {c["id"]: c["label"] for c in r["ctxs"] if f"[ID: {c['id']}]" in p}
        out.append({"prompt": p, "refs": [json.dumps(labels)], "metric": "ndcg10", "max_new": 200})
    return out


ICL_SETS = {  # name: (repo, config, test split, train split, text column, label column)
    "banking77": ("mteb/banking77", None, "test", "train", "text", "label"),
    "clinc150": ("clinc/clinc_oos", "plus", "test", "train", "text", "intent"),
    "trec_coarse": ("SetFit/TREC-QC", None, "test", "train", "text", "label_coarse")}


def helmet_icl(fit, L, n, rng, name):
    """HELMET ICL: many-shot classification with labels mapped to integers (tests in-context learning, not priors)."""
    from datasets import load_dataset
    repo, cfg, te, trn, tcol, lcol = ICL_SETS[name]
    try:
        test, train = load_dataset(repo, cfg, split=te), load_dataset(repo, cfg, split=trn)
    except Exception as e:
        print(f"icl {name}: skip ({str(e)[:80]})"); return []
    labels = sorted(set(train[lcol])); lid = {l: i for i, l in enumerate(rng.sample(labels, len(labels)))}
    tr = list(zip(train[tcol], train[lcol])); rng.shuffle(tr)
    out = []
    for i in rng.sample(range(len(test)), min(n, len(test))):
        q, lab = test[i][tcol], test[i][lcol]
        def make(x, q=q):
            return "".join(f"{t}\nlabel: {lid[l]}\n\n" for t, l in tr[:x]) + f"{q}\nlabel:"
        out.append({"prompt": fit.fill(make, L - 32, hi=64), "refs": [str(lid[lab])], "metric": "label", "max_new": 6})
    return out


def mrcr(fit, L, n, rng, needles):
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(glob.glob(f"{ARGS.evaldata}/mrcr/{needles}needle/*.parquet")):
        rows += pq.read_table(f).to_pylist()
    out = []
    for r in rows:
        if r.get("n_chars") and not (L * 2 <= r["n_chars"] <= L * 5): continue   # cheap pre-filter (~3-4 chars/token)
        msgs = json.loads(r["prompt"])
        prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        if fit.n(prompt) > L - 256: continue
        out.append({"prompt": prompt, "refs": [r["answer"]], "prefix": r["random_string_to_prepend"], "metric": "mrcr",
                    "max_new": 1024, "multiline": True})
        if len(out) >= n: break
    return out


def graphwalks(fit, L, n, rng):
    import pyarrow.parquet as pq
    p = f"{ARGS.evaldata}/graphwalks/graphwalks_128k_and_shorter.parquet"
    if not os.path.exists(p): return []
    out = []
    for r in pq.read_table(p).to_pylist():
        if fit.n(r["prompt"]) > L - 256: continue
        out.append({"prompt": r["prompt"], "refs": list(r["answer_nodes"]), "metric": "graph", "max_new": 400,
                    "multiline": True})
        if len(out) >= n: break
    return out


def cmd_build(a):
    fit = Fit(a.tok)
    rng = random.Random(0)
    hay = pg19_sentences()
    vocab = sorted({w for w in re.findall(r"[a-z]{4,9}", " ".join(hay[:20000]).lower())})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for L in [int(x) for x in a.lengths.split(",")]:
        tasks = {**{f"ruler_niah_{k}": (lambda k=k: ruler_niah(fit, L, a.n, rng, k, hay)) for k in
                    ["single_1", "single_2", "single_3", "multikey_1", "multikey_2", "multikey_3", "multivalue", "multiquery"]},
                 "ruler_vt": lambda: ruler_vt(fit, L, a.n, rng), "ruler_cwe": lambda: ruler_cwe(fit, L, a.n, rng, vocab),
                 "ruler_qa_squad": lambda: ruler_qa(fit, L, a.n, rng, "squad"),
                 "ruler_qa_hotpot": lambda: ruler_qa(fit, L, a.n, rng, "hotpot"),
                 "helmet_json_kv": lambda: helmet_json_kv(fit, L, a.n, rng),
                 **{f"helmet_rag_{k}": (lambda k=k: helmet_rag(fit, L, a.n, rng, k)) for k in ("nq", "triviaqa", "hotpotqa", "popqa")},
                 "helmet_rerank": lambda: helmet_rerank(fit, L, a.n, rng),
                 **{f"helmet_icl_{k}": (lambda k=k: helmet_icl(fit, L, a.n, rng, k)) for k in ICL_SETS},
                 **{f"mrcr_{k}needle": (lambda k=k: mrcr(fit, L, a.n, rng, k)) for k in (2, 4, 8)},
                 "graphwalks": lambda: graphwalks(fit, L, a.n, rng)}
        for name, fn in tasks.items():
            p = Path(a.out) / f"{name}.{L}.jsonl"
            if p.exists(): continue
            t0 = time.time(); rows = fn()
            with open(p, "w") as f:
                for r in rows: f.write(json.dumps(r) + "\n")
            print(f"{name} @ {L}: {len(rows)} prompts ({time.time() - t0:.0f}s)", flush=True)


# ---------------- scoring ----------------
def score(row, out):
    m, refs = row["metric"], row["refs"]
    o = out.lower()
    if m == "all": return sum(r.lower() in o for r in refs) / len(refs)
    if m == "part": return float(any(r.lower() in o for r in refs))
    if m == "mrcr":  # OpenAI's grader: must start with the random prefix, then sequence similarity
        if not out.startswith(row["prefix"]): return 0.0
        return SequenceMatcher(None, out[len(row["prefix"]):], refs[0][len(row["prefix"]):]
                               if refs[0].startswith(row["prefix"]) else refs[0]).ratio()
    if m == "label":
        mt = re.match(r"\s*(\d+)", out)
        return float(bool(mt) and mt.group(1) == refs[0])
    if m == "ndcg10":
        labels = json.loads(refs[0])
        ranked = [x.strip() for x in re.split(r">", out.replace("ID:", "").replace("[", "").replace("]", "")) if x.strip()]
        ranked = [x for x in dict.fromkeys(ranked) if x in labels]   # first mention of each known ID, in order
        dcg = sum((2 ** labels[d] - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
        ideal = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(labels.values(), reverse=True)[:10]))
        return dcg / ideal if ideal > 0 else 0.0
    if m == "graph":  # F1 of the node set after "Final Answer:"
        mt = re.search(r"Final Answer:\s*\[(.*?)\]", out, re.S)
        pred = {x.strip().strip("'\"") for x in mt.group(1).split(",") if x.strip()} if mt else set()
        gold = set(refs)
        if not pred or not gold: return float(pred == gold)
        tp = len(pred & gold); p_, r_ = tp / len(pred), tp / len(gold)
        return 0.0 if tp == 0 else 2 * p_ * r_ / (p_ + r_)
    raise ValueError(m)


# ---------------- running ----------------
def load_model(path, dev, overrides):
    from kestrel.model.checkpoint import load_checkpoint

    return load_checkpoint(path, dev, overrides)


def cmd_run(a):
    import torch
    from tokenizers import Tokenizer
    global ARGS
    tok = Tokenizer.from_file(a.tok)
    ov = {}
    if a.rope_full: ov["rope_base_full"] = a.rope_full
    if a.yarn: ov.update(yarn_scale=a.yarn, yarn_orig=a.yarn_orig)
    m = load_model(a.ckpt, "cuda", ov)
    eos, nl = tok.token_to_id("<|endoftext|>"), {i for t, i in tok.get_vocab().items() if "Ċ" in t}
    imend = tok.token_to_id("<|im_end|>")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    files = sorted(glob.glob(f"{a.data}/*.jsonl"))
    if a.tasks: files = [f for f in files if any(Path(f).name.startswith(t) for t in a.tasks.split(","))]
    if a.lengths: files = [f for f in files if int(Path(f).stem.rsplit(".", 1)[1]) in {int(x) for x in a.lengths.split(",")}]
    for f in files:
        rows = [json.loads(l) for l in open(f)][: a.n]
        if not rows: continue
        for k in [int(x) for x in a.k.split(",")]:
            key = f"{Path(f).stem}@k{k}"
            if key in res: continue
            t0, scores = time.time(), []
            for r in rows:
                ids = torch.tensor([tok.encode(r["prompt"], add_special_tokens=False).ids], device="cuda")
                stop = {eos, imend} | (set() if r.get("multiline") else nl)
                with torch.autocast("cuda", torch.bfloat16):
                    g = m.generate(ids, max_new=r["max_new"], k=k, temperature=0, stop=stop)
                out = tok.decode(g[0, ids.shape[1]:].tolist())
                scores.append(score(r, out.strip() if r["metric"] != "mrcr" else out))
            res[key] = {"score": round(100 * sum(scores) / len(scores), 2), "n": len(scores), "secs": round(time.time() - t0)}
            print(key, res[key], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--tok", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS))); ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--evaldata", default="/opt/dlami/nvme/evaldata")
    ap.add_argument("--ckpt"); ap.add_argument("--data"); ap.add_argument("--k", default="1,2,4"); ap.add_argument("--tasks", default="")
    ap.add_argument("--rope-full", type=float, default=0.0); ap.add_argument("--yarn", type=float, default=0.0)
    ap.add_argument("--yarn-orig", type=int, default=8192)
    ARGS = ap.parse_args()
    globals()["cmd_" + ARGS.cmd](ARGS)
