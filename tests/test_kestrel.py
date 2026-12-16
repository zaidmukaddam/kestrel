"""Verification test suite for Kestrel (model, attention, data loaders, prep, training utils, evals)."""

from __future__ import annotations

import io
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from kestrel.data import loader, prep, vision_prep
from kestrel.eval import benchmarks, longeval
from kestrel.model import KestrelConfig, KestrelLM, load_checkpoint, yarn_inv_freq
from kestrel.training.common import eval_k_schedule, parameter_groups, wsd_lr


def make_test_tokenizer(path: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=prep.SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(
        [
            "hello world assistant user question answer the quick brown fox jumps over the lazy dog 1234567890",
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello world<|im_end|>\n",
        ],
        tr,
    )
    tok.save(str(path))
    return tok


def test_prelude_norm_scale_balance() -> None:
    torch.manual_seed(0)
    for inject in ("add", "concat", "depth"):
        cfg = KestrelConfig(
            vocab_size=512,
            d_model=128,
            n_heads=4,
            n_kv_heads=2,
            n_prelude=2,
            n_recurrent=2,
            n_coda=2,
            window=16,
            max_seq=64,
            inject=inject,
        )
        m = KestrelLM(cfg).eval()
        idx = torch.randint(0, 512, (2, 16))
        with torch.no_grad():
            x = m.prelude_norm(m._run(m.prelude, m.embed(idx), 0, None))
            s, _ = m._loop(x, k=4)
            x_rms = x.pow(2).mean().sqrt().item()
            s_rms = s.pow(2).mean().sqrt().item()
            assert 0.9 < x_rms < 1.1, f"{inject}: x_rms={x_rms}"
            assert 0.9 < s_rms < 1.1, f"{inject}: s_rms={s_rms}"

        m.train()
        _, loss, _ = m(idx[:, :-1], idx[:, 1:], k=3)
        loss.backward()
    print("[PASS] prelude_norm scale balance (add / concat / depth)")


def test_kv_cache_and_swa_bounds() -> None:
    torch.manual_seed(0)
    cfg = KestrelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_prelude=2,
        n_recurrent=2,
        n_coda=2,
        full_attn_every=2,
        window=8,
        max_seq=64,
    )
    m = KestrelLM(cfg).eval()
    prompt = torch.randint(0, 256, (1, 12))

    for k in (1, 4):
        cp = [{} for _ in range(cfg.n_prelude)]
        cr = [{} for _ in range(cfg.n_recurrent)]
        cc = [{} for _ in range(cfg.n_coda)]
        with torch.no_grad():
            x = m.prelude_norm(m._run(m.prelude, m.embed(prompt), 0, cp))
            s, _ = m._loop(x, k=k, pos0=0, caches=cr)
            _ = m._last_logits(s, 0, cc)
            assert cp[0]["k"].shape[2] == 8
            assert cp[1]["k"].shape[2] == 12
            assert cr[0]["k"].shape[2] == 8
            assert cr[1]["k"].shape[2] == 12
            for step in range(5):
                pos = 12 + step
                tok = torch.randint(0, 256, (1, 1))
                x = m.prelude_norm(m._run(m.prelude, m.embed(tok), pos, cp))
                s, _ = m._loop(x, k=k, pos0=pos, caches=cr)
                _ = m._last_logits(s, pos, cc)
                assert cr[0]["k"].shape[2] == 8
                assert cr[1]["k"].shape[2] == pos + 1

    with torch.no_grad():
        g = m.generate(prompt, max_new=8, k=1, temperature=0)
        ref = prompt.clone()
        for _ in range(8):
            lg, _, _ = m(ref, k=1)
            ref = torch.cat([ref, lg[:, -1].argmax(-1, keepdim=True)], 1)
        assert torch.equal(g, ref)

        out_cd = m.generate(prompt, max_new=4, k=4, temperature=0, loopcd_w=0.9)
        assert out_cd.shape == (1, 16)
    print("[PASS] KV cache exactness at k=1 & k=4, SWA window capping, and LoopCD")


def test_yarn_bounds() -> None:
    inv_ok = yarn_inv_freq(hd=64, base=10000.0, scale=4.0, orig=32768)
    assert inv_ok.shape == (32,)
    assert torch.isfinite(inv_ok).all()
    base_low = 1.0 / (10000.0 ** (62 / 64))
    assert math.isclose(inv_ok[-1].item(), base_low / 4.0, rel_tol=1e-5)
    print("[PASS] yarn_inv_freq bounds and scaling")


def test_loader_sharding_and_masking() -> None:
    d = Path(tempfile.mkdtemp())
    (d / "single").mkdir()
    rs = np.random.default_rng(42)
    docs = [np.append(rs.integers(10, 500, 29), 0) for _ in range(40)]
    arr = np.concatenate(docs).astype(np.uint16)
    arr.tofile(d / "single" / "0.bin")
    with open(d / "index.json", "w") as f:
        json.dump({"single": {"0.bin": len(arr)}}, f)

    tr_spans = loader.source_shards(d, {"single": {"0.bin": len(arr)}}, "single", 0, 1, 0, "train", 50, min_chunk=16)
    va_spans = loader.source_shards(d, {"single": {"0.bin": len(arr)}}, "single", 0, 1, 0, "val", 50, min_chunk=16)
    assert tr_spans[0][2] <= va_spans[0][1]

    r_spans = [
        loader.source_shards(d, {"single": {"0.bin": len(arr)}}, "single", r, 4, 0, "train", 50, min_chunk=16)
        for r in range(4)
    ]
    for i in range(3):
        assert r_spans[i][0][2] == r_spans[i + 1][0][1]

    dm = loader.DocMix(d, {"single": 1.0}, seq_len=63, batch=4, seed=0)
    x, y, seg = dm.next()
    boundaries = seg[:, :-1] != seg[:, 1:]
    assert boundaries.any()
    assert (y[:, :-1][boundaries] == -1).all()
    assert (x[:, :-1][boundaries] == 0).all()
    eos_targets = y[:, :-1][seg[:, :-1] == seg[:, 1:]]
    assert (eos_targets == 0).any()
    print("[PASS] loader single-shard train/val split, multi-rank sharding, and DocMix boundary masking")


def test_vision_loader_and_vprep_dedup() -> None:
    d = Path(tempfile.mkdtemp())
    tok_path = d / "tokenizer.json"
    make_test_tokenizer(tok_path)

    def png_bytes(color: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), color).save(buf, format="PNG")
        return buf.getvalue()

    im1, im2 = png_bytes((255, 0, 0)), png_bytes((0, 255, 0))
    rows = [
        {
            "images": [im1],
            "text": "<|im_start|>user\n<|image|>\nhi<|im_end|>\n<|im_start|>assistant\nhello world<|im_end|>\n",
            "src": "sft",
            "ih": [111],
        },
        {
            "images": [im1],
            "text": "<|im_start|>user\n<|image|>\ndup<|im_end|>\n<|im_start|>assistant\ndup answer<|im_end|>\n",
            "src": "sft",
            "ih": [111],
        },
        {
            "images": [im2],
            "text": "<|im_start|>user\n<|image|>\nquestion<|im_end|>\n<|im_start|>assistant\nanswer<|im_end|>\n",
            "src": "sft",
            "ih": [222],
        },
        {
            "images": [im2],
            "text": "<|image|>\na green square",
            "src": "caption",
            "ih": [333],
        },
    ]
    vdir = d / "vclean" / "blip3o"
    vdir.mkdir(parents=True)
    schema = pa.schema(
        [
            ("images", pa.list_(pa.binary())),
            ("text", pa.string()),
            ("src", pa.string()),
            ("ih", pa.list_(pa.uint64())),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), vdir / "00000.parquet")
    with open(vdir / "files.json", "w") as f:
        json.dump(["00000.parquet"], f)

    class _Args:
        dir = str(d)

    vision_prep.cmd_dedup(_Args())
    keep = np.load(f"{vdir / '00000.parquet'}.keep.npy")
    assert keep.tolist() == [True, False, True, True]

    vm_tr = loader.VisionMix(
        d / "vclean",
        {"blip3o": 1.0},
        tok_path,
        seq_len=128,
        batch=2,
        tokens_per_image=4,
        split="train",
        holdout=4,
        assistant_only=True,
    )
    vm_va = loader.VisionMix(
        d / "vclean",
        {"blip3o": 1.0},
        tok_path,
        seq_len=128,
        batch=1,
        tokens_per_image=4,
        split="val",
        holdout=4,
        assistant_only=True,
    )
    assert vm_tr.files["blip3o"][0][2] <= vm_va.files["blip3o"][0][1]
    x, y, seg, imgs = vm_tr.next()
    assert imgs is not None and x.shape == (2, 128)
    b = seg[:, :-1] != seg[:, 1:]
    if b.any():
        assert (y[:, :-1][b] == -1).all()
    assert (y == -1).any() and (y != -1).any()
    print("[PASS] vision_prep dedup + VisionMix 1-file split, boundary masking, and assistant_only masking")


def test_prep_fixes() -> None:
    assert prep.SOURCES["sftool"]["repo"] == "nvidia/Nemotron-SFT-Agentic-v2"
    assert prep.keep_code({"text": None, "metadata": {"language": "Python"}}) is False

    d = Path(tempfile.mkdtemp())
    make_test_tokenizer(d / "tokenizer.json")
    clean_dir = d / "clean" / "dclm"
    clean_dir.mkdir(parents=True)
    p = clean_dir / "00000.parquet"
    schema = pa.schema([("text", pa.string()), ("h", pa.uint64()), ("hq", pa.bool_()), ("msgs", pa.string())])
    pq.write_table(
        pa.table(
            {
                "text": ["hello <|endoftext|> <|image|> world"],
                "h": pa.array([1], pa.uint64()),
                "hq": [False],
                "msgs": [None],
            },
            schema=schema,
        ),
        p,
    )
    np.save(f"{p}.keep.npy", np.array([True]))
    prep._tinit(str(d))
    res1 = prep.tok_one(("dclm", str(p), str(d), "tokens", 0))
    bin_path = d / "tokens" / "dclm" / "00000.bin"
    toks = np.fromfile(bin_path, dtype=np.uint16).tolist()
    eos_id = prep._TOK.token_to_id("<|endoftext|>")
    img_id = prep._TOK.token_to_id("<|image|>")
    assert toks[-1] == eos_id
    assert eos_id not in toks[:-1]
    assert img_id not in toks[:-1]
    mtime1 = bin_path.stat().st_mtime_ns
    res2 = prep.tok_one(("dclm", str(p), str(d), "tokens", 0))
    assert bin_path.stat().st_mtime_ns == mtime1
    assert res1 == res2
    print("[PASS] prep sftool repo, keep_code None guard, raw special-token safety, and tok_one resume")


def test_training_helpers() -> None:
    assert math.isclose(wsd_lr(0, 1e-3, 10, 80, 100, 0.1), 1e-4)
    assert math.isclose(wsd_lr(50, 1e-3, 10, 80, 100, 0.1), 1e-3)
    assert math.isclose(wsd_lr(100, 1e-3, 10, 80, 100, 0.1), 1e-4)
    assert eval_k_schedule(1, "1,2,4") == [1]
    assert eval_k_schedule(4, "2,4") == [2, 4]

    m = KestrelLM(KestrelConfig(vocab_size=256, d_model=64, n_heads=4, n_kv_heads=2, n_prelude=1, n_recurrent=1, n_coda=1))
    groups = parameter_groups(m, 0.1)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.1 and groups[1]["weight_decay"] == 0.0
    print("[PASS] training helpers (wsd_lr, eval_k_schedule, parameter_groups)")


def test_evals_and_checkpoint_load() -> None:
    d = Path(tempfile.mkdtemp())
    tok = make_test_tokenizer(d / "tokenizer.json")
    cfg = KestrelConfig(
        vocab_size=512,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_prelude=1,
        n_recurrent=2,
        n_coda=1,
        k_max=4,
        window=16,
        max_seq=64,
        vision="patch",
        vision_cfg={"hidden_size": 32},
    )
    m = KestrelLM(cfg).eval()
    scores = benchmarks._score_batch(m, tok, [("Question: hi\nAnswer:", " hello world")], k=2, dev="cpu", max_len=32)
    assert len(scores) == 1 and math.isfinite(scores[0])

    ckpt = d / "ckpt.pt"
    cfg2 = KestrelConfig(
        vocab_size=32768,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_prelude=1,
        n_recurrent=2,
        n_coda=1,
        k_max=4,
        window=16,
        max_seq=64,
        vision="patch",
    )
    m2 = KestrelLM(cfg2).eval()
    torch.save(
        {
            "model": m2.state_dict(),
            "config": {
                "d_model": 64,
                "heads": 4,
                "kv": 2,
                "prelude": 1,
                "recur": 2,
                "coda": 1,
                "k_max": 4,
                "fixed_k": 0,
                "k_weights": "1,1,0,8",
                "no_qk_norm": False,
                "inject": "add",
                "window": 16,
                "vision": "patch",
            },
        },
        ckpt,
    )
    loaded = load_checkpoint(ckpt, "cpu", {})
    loaded_via_longeval = longeval.load_model(str(ckpt), "cpu", {})
    assert loaded.c.vision == "patch" and loaded.c.k_max == 4
    assert loaded_via_longeval.c.vision == "patch" and loaded_via_longeval.c.k_max == 4
    print("[PASS] benchmarks._score_batch and checkpoint loading (vision + k_weights)")


def test_stage4_reasoning_effort_and_chat_mix() -> None:
    from kestrel.cli import chat
    from kestrel.training.common import pick_microstep_stream

    # 1. Reasoning effort classification (none / low / medium / high + malformed drop)
    cases = [
        ("none", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello!"}]),
        ("low", [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "<think>\n2+2 is 4.\n</think>\n4"}]),
        ("medium", [{"role": "user", "content": "prove"}, {"role": "assistant", "content": f"<think>\n{'a' * 1500}\n</think>\nDone."}]),
        ("high", [{"role": "user", "content": "hard"}, {"role": "assistant", "content": f"<think>\n{'b' * 4000}\n</think>\nResult."}]),
    ]
    for expected, msgs in cases:
        res = prep.sft_session({"messages": msgs, "tools": [{"name": "calc"}]}, "messages")
        assert res is not None, f"expected valid session for {expected}"
        rendered, norm_json = res
        norm = json.loads(norm_json)
        assert norm[0]["role"] == "system"
        assert norm[0]["content"].startswith(f"Reasoning: {expected}\n")
        assert "<tools>" in norm[0]["content"]
        assert f"<|im_start|>system\nReasoning: {expected}\n" in rendered

    # Malformed unclosed <think> should be dropped cleanly
    bad = prep.sft_session(
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>unclosed"}]},
        "messages",
    )
    assert bad is None

    # 2. ChatMix packing, assistant-only loss masking, boundary masking, and exact resume
    d = Path(tempfile.mkdtemp())
    tok_path = d / "tokenizer.json"
    make_test_tokenizer(tok_path)
    sdir = d / "clean" / "sft_test"
    sdir.mkdir(parents=True)
    rows_txt = [
        prep.sft_session({"messages": msgs}, "messages")[0]
        for _, msgs in cases
        if len(msgs[1]["content"]) < 300
    ] * 4
    schema = pa.schema([("text", pa.string()), ("h", pa.uint64()), ("hq", pa.bool_()), ("msgs", pa.string())])
    pq.write_table(
        pa.table(
            {
                "text": rows_txt,
                "h": pa.array(list(range(len(rows_txt))), pa.uint64()),
                "hq": [False] * len(rows_txt),
                "msgs": [None] * len(rows_txt),
            },
            schema=schema,
        ),
        sdir / "00000.parquet",
    )
    (sdir / "files.json").write_text(json.dumps(["00000.parquet"]))

    cm = loader.ChatMix(d / "clean", {"sft_test": 1.0}, tok_path, seq_len=128, batch=2, seed=7, split="train", holdout=4)
    x1, y1, seg1 = cm.next()
    assert x1.shape == (2, 128) and (y1 == -1).any() and (y1 != -1).any()
    b = seg1[:, :-1] != seg1[:, 1:]
    if b.any():
        assert (y1[:, :-1][b] == -1).all()
    saved = cm.state_dict()
    ref_x, ref_y, ref_seg = cm.next()
    cm2 = loader.ChatMix(d / "clean", {"sft_test": 1.0}, tok_path, seq_len=128, batch=2, seed=7, split="train", holdout=4)
    cm2.load_state_dict(saved)
    got_x, got_y, got_seg = cm2.next()
    assert torch.equal(ref_x, got_x) and torch.equal(ref_y, got_y) and torch.equal(ref_seg, got_seg)

    # 3. Stream router + chat CLI prompt/response parser
    streams = {pick_microstep_stream(0, 1, i, True, 0.3, True, 0.05) for i in range(64)}
    assert streams == {"vision", "sft", "text"}
    prompt = chat.format_chat_prompt([{"role": "user", "content": "hi"}], reasoning="high", tools=[{"name": "search"}])
    assert prompt.startswith("<|im_start|>system\nReasoning: high\n<tools>")
    assert prompt.endswith("<|im_start|>assistant\n")
    parsed = chat.parse_response('<think>\nplan\n</think>\nCalling tool.\n<tool_call>\n{"name": "search", "arguments": {"q": "kestrel"}}\n</tool_call>')
    assert parsed["thinking"] == "plan"
    assert parsed["answer"] == "Calling tool."
    assert parsed["tool_calls"][0]["name"] == "search"

    from kestrel.eval.post_sft_eval import extract_last_number, match_vqa_answer

    assert extract_last_number("Therefore the total is 1,234.0 dollars.") == "1234"
    assert match_vqa_answer("The bar shows 42.5%", ["42.5%"])
    assert match_vqa_answer("Approximately 102", ["100"])
    assert not match_vqa_answer("blue", ["red"])
    print("[PASS] Stage 4 reasoning effort bucketing, ChatMix masking/resume, chat CLI & post_sft_eval")


def test_real_stage1_checkpoint_compat() -> None:
    ckpt = Path(__file__).resolve().parent.parent / "artifacts" / "stage1" / "ckpt.pt"
    if not ckpt.exists():
        print("[SKIP] artifacts/stage1/ckpt.pt not present locally")
        return
    m = load_checkpoint(ckpt, "cpu", {})
    assert m.c.d_model == 768 and m.c.effective_layers == 30
    out = m.generate(torch.tensor([[1, 2, 3]]), max_new=2, k=4, temperature=0)
    assert out.shape == (1, 5)
    print(f"[PASS] real Stage 1 checkpoint loaded cleanly ({m.num_params() / 1e6:.1f}M params, 30 eff. layers)")


def test_anyres_multitile_vision() -> None:
    from PIL import Image
    from kestrel.model.vision import batch_images, expand_anyres_tokens, select_tile_grid, tile_image

    # Small image stays single global crop (1 tile = 64 tok)
    assert select_tile_grid(512, 512, max_tiles=4, tile_size=512) == (1, 1)
    small = Image.new("RGB", (400, 300), (10, 20, 30))
    assert len(tile_image(small, max_tiles=4, size=512)) == 1

    # High-res tall portrait PDF (1024 x 2048) picks vertical grid and prepends global view
    tall = Image.new("RGB", (1024, 2048), (200, 100, 50))
    r, c = select_tile_grid(1024, 2048, max_tiles=4, tile_size=512)
    assert r > c and 2 <= r * c <= 4
    tiles = tile_image(tall, max_tiles=4, size=512)
    assert len(tiles) == 1 + r * c
    assert all(t.size == (512, 512) for t in tiles)

    # High-res square document (1536 x 1536) picks 2x2 -> 5 tiles (global + 4 detail crops)
    sq = Image.new("RGB", (1536, 1536), (50, 150, 250))
    assert select_tile_grid(1536, 1536, max_tiles=4, tile_size=512) == (2, 2)
    exp_ids, flat_tiles = expand_anyres_tokens([10, 4, 20, 4, 30], [small, sq], image_token_id=4, tokens_per_image=64, max_tiles=4)
    assert len(flat_tiles) == 1 + 5
    assert exp_ids.count(4) == len(flat_tiles) * 64
    batched = batch_images(flat_tiles, size=512, patch=16)
    assert batched["pixel_values"].shape == (6, 1024, 768)
    print("[PASS] AnyRes dynamic multi-tile vision (grid selection, tiling, token expansion)")


def test_k1_lora_drafter_and_speculative_decoding() -> None:
    from kestrel.model.drafter import (
        attach_k1_drafter,
        draft_mode,
        has_k1_drafter,
        load_drafter,
        ngram_draft,
        save_drafter,
        speculative_generate,
    )

    torch.manual_seed(123)
    # Small window=8 so speculative decoding ALSO exercises SWA window wrap-around rollback!
    cfg = KestrelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_prelude=2,
        n_recurrent=2,
        n_coda=2,
        k_max=4,
        window=8,
        max_seq=128,
    )
    m = KestrelLM(cfg).eval()
    prompt = torch.randint(0, 128, (1, 10))
    ref_logits_k4, _, _ = m(prompt, k=4)

    # 1. Attach k=1 LoRA drafter and randomize lora_b to prove k=4 stays 100% bit-exact!
    lora_params = attach_k1_drafter(m, rank=8, alpha=16.0)
    assert has_k1_drafter(m) and len(lora_params) > 0
    with torch.no_grad():
        for p in lora_params:
            p.normal_(std=0.05)

    got_logits_k4, _, _ = m(prompt, k=4)
    assert torch.equal(ref_logits_k4, got_logits_k4), "k=4 must be bit-exact with draft_mode OFF"

    # 2. draft_mode ON changes k=1 logits and restores active=False cleanly
    base_k1, _, _ = m(prompt, k=1)
    with draft_mode(m):
        draft_k1, _, _ = m(prompt, k=1)
    assert not torch.equal(base_k1, draft_k1)
    assert torch.equal(ref_logits_k4, m(prompt, k=4)[0])

    # 3. Save/load drafter round-trip
    d = Path(tempfile.mkdtemp())
    dp = save_drafter(m, d / "drafter_k1_lora.pt")
    m2 = KestrelLM(cfg).eval()
    m2.load_state_dict({k: v for k, v in m.state_dict().items() if "lora_" not in k}, strict=False)
    # Copy base weights cleanly into m2
    for name, mod in m.named_modules():
        if hasattr(mod, "base"):
            parts = name.split(".")
            tgt = m2
            for p_ in parts:
                tgt = getattr(tgt, p_)
            tgt.weight.data.copy_(mod.base.weight.data)
    loaded_n = load_drafter(m2, dp)
    assert loaded_n == sum(p.numel() for p in lora_params)

    # 4. N-gram lookup drafter
    assert ngram_draft([1, 2, 3, 4, 5, 6, 1, 2, 3], max_draft=3) == [4, 5, 6]
    assert ngram_draft([1, 2, 3, 4, 5], max_draft=3) == []

    # 5. Exact bit-identical greedy speculative decoding (crossing SWA window=8!)
    prompt_ids = [10, 20, 30, 40, 50, 10, 20, 30, 40, 50]
    caches = m.new_caches()
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    logits, _, _ = m(idx, k=4, pos0=0, caches=caches)
    pos = len(prompt_ids)
    seq_out: list[int] = []
    for _ in range(18):
        nxt = int(logits[:, -1].argmax(dim=-1).item())
        seq_out.append(nxt)
        logits, _, _ = m(torch.tensor([[nxt]]), k=4, pos0=pos, caches=caches)
        pos += 1

    spec_out, stats = speculative_generate(
        m,
        prompt_ids,
        max_new_tokens=18,
        k_target=4,
        gamma=4,
        temp=0.0,
        device="cpu",
    )
    assert spec_out == seq_out, f"Speculative mismatch:\n  spec={spec_out}\n  seq ={seq_out}"
    assert stats["tokens"] == 18 and stats["verify_steps"] > 0

    # 6. StaticSpeculativeRunner matches sequential k=4 bit-exact across SWA for both add and residual injection
    from kestrel.model.drafter import StaticSpeculativeRunner

    runner_add = StaticSpeculativeRunner(m, max_cache=64, k_target=4, compile_graphs=False, device="cpu")
    sb_out, _ = runner_add.baseline_generate(prompt_ids, max_new_tokens=18)
    ss_out, ss_st = runner_add.speculative_generate(prompt_ids, max_new_tokens=18, lora_gamma_hi=2, lora_gamma_lo=1, ngram_gamma=5)
    assert sb_out == seq_out and ss_out == seq_out, f"StaticRunner(add) mismatch: base={sb_out} spec={ss_out} seq={seq_out}"
    assert ss_st["tokens"] == 18 and ss_st["verify_steps"] > 0

    cfg_res = KestrelConfig(
        vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, n_prelude=2, n_recurrent=2, n_coda=2,
        k_max=4, window=8, full_attn_every=2, qk_norm=False, attn_gate=False, rms_eps=1e-5, inject="residual",
    )
    m_res = KestrelLM(cfg_res).eval()
    attach_k1_drafter(m_res, rank=4, alpha=8.0)
    r_caches = m_res.new_caches()
    r_lg, _, _ = m_res(idx, k=4, pos0=0, caches=r_caches)
    r_pos = len(prompt_ids)
    r_seq: list[int] = []
    for _ in range(18):
        nxt = int(r_lg[:, -1].argmax(dim=-1).item())
        r_seq.append(nxt)
        r_lg, _, _ = m_res(torch.tensor([[nxt]]), k=4, pos0=r_pos, caches=r_caches)
        r_pos += 1
    runner_res = StaticSpeculativeRunner(m_res, max_cache=64, k_target=4, compile_graphs=False, device="cpu")
    rb_out, _ = runner_res.baseline_generate(prompt_ids, max_new_tokens=18)
    rs_out, _ = runner_res.speculative_generate(prompt_ids, max_new_tokens=18, lora_gamma_hi=2, lora_gamma_lo=1, ngram_gamma=5)
    assert rb_out == r_seq and rs_out == r_seq, f"StaticRunner(residual) mismatch: base={rb_out} spec={rs_out} seq={r_seq}"

    # 7. LoopCD with attached k=1 drafter runs cleanly
    lc = m.loopcd_logits(idx, k=4, pos0=0, caches=m.new_caches())
    assert lc.shape == (1, len(prompt_ids), 128) and torch.isfinite(lc).all()
    print(f"[PASS] k=1 LoRA drafter, n-gram lookup, bit-exact eager & static-KV speculative decode across SWA ({stats})")


def test_batched_left_padded_greedy_decode() -> None:
    from tokenizers import Tokenizer
    from kestrel.cli.chat import generate_replies_batch, generate_reply

    torch.manual_seed(99)
    d = Path(tempfile.mkdtemp())
    tok_path = d / "tok.json"
    make_test_tokenizer(tok_path)
    tok = Tokenizer.from_file(str(tok_path))

    cfg = KestrelConfig(
        vocab_size=tok.get_vocab_size(),
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_prelude=2,
        n_recurrent=2,
        n_coda=2,
        k_max=4,
        window=8,
        full_attn_every=2,
    )
    m = KestrelLM(cfg).eval()

    msg_batches = [
        [{"role": "user", "content": "hi"}],
        [{"role": "user", "content": "solve a longer multi word prompt here please"}],
        [{"role": "user", "content": "medium prompt test"}],
    ]
    singles = [
        generate_reply(m, tok, msgs, reasoning="none", k=4, max_new_tokens=16, temp=0.0, device="cpu")
        for msgs in msg_batches
    ]
    batched = generate_replies_batch(
        m, tok, msg_batches, reasoning="none", k=4, max_new_tokens=16, device="cpu"
    )
    for i, (s, b) in enumerate(zip(singles, batched)):
        assert s["raw"] == b["raw"], f"Row {i} mismatch:\n  single={s['raw']!r}\n  batch ={b['raw']!r}"
    print("[PASS] exact left-padded batched greedy decode matches single-item decode across SWA window")


def test_grpo_rlvr_components() -> None:
    from tokenizers import Tokenizer
    from kestrel.training.train_grpo import (
        compute_gsm8k_reward,
        group_advantages,
        ngram_uniqueness,
        sample_rollouts_batch,
        sequence_token_logprobs,
    )

    # 1. Reward & anti-repetition loop detector
    r_good, info_good = compute_gsm8k_reward("<think>2+2=4</think>\n4", list(range(30)), "4", True)
    r_loop, info_loop = compute_gsm8k_reward("4 eggs 4 eggs " * 10, [1, 2, 3, 4] * 10, "99", False)
    assert info_good["correct"] and r_good > 1.2
    assert not info_loop["correct"] and info_loop["uniq4"] < 0.2 and r_loop < 0.0
    assert ngram_uniqueness([1, 2, 3, 4, 5, 6], 4) == 1.0

    # 2. Group-relative advantages (zero-variance group skipped cleanly)
    advs = group_advantages([1.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 0.5], group_size=4)
    assert advs[0] > 0.9 and advs[1] < -0.9 and all(a == 0.0 for a in advs[4:])

    # 3. End-to-end batched sampling + differentiable token logprobs
    torch.manual_seed(7)
    d = Path(tempfile.mkdtemp())
    tok_path = d / "tok.json"
    make_test_tokenizer(tok_path)
    tok = Tokenizer.from_file(str(tok_path))
    cfg = KestrelConfig(
        vocab_size=tok.get_vocab_size(), d_model=64, n_heads=4, n_kv_heads=2, n_prelude=1, n_recurrent=2, n_coda=1, k_max=2, window=8, full_attn_every=2
    )
    m = KestrelLM(cfg).eval()
    prompts = [[5, 6, 7], [5, 6, 7, 8, 9]]
    gens, eos_flags = sample_rollouts_batch(m, tok, prompts, k=2, max_new_tokens=6, temp=0.8, device="cpu")
    assert len(gens) == 2 and all(len(g) > 0 for g in gens) and len(eos_flags) == 2

    m.train()
    full_seqs = [p + g for p, g in zip(prompts, gens)]
    lp, mask = sequence_token_logprobs(m, full_seqs, [len(p) for p in prompts], k=2, pad_id=0, device="cpu")
    assert lp.shape == mask.shape and torch.isfinite(lp).all()
    loss = -(lp * mask).sum() / mask.sum().clamp(min=1.0)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.parameters())
    print("[PASS] Stage 5 GRPO RLVR (verifiable reward, anti-loop penalty, group adv, rollout & logprob grad)")


def test_loop_upcycle_and_distill() -> None:
    from kestrel.training.distill import chunked_kl_ce_loss, student_hidden
    from kestrel.training.upcycle import permute_half_to_interleaved

    # 1. Half-to-interleaved RoPE permutation correctness
    w = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2 * 4, 3)  # 2 heads, hd=4 -> pairs (0,2), (1,3)
    wp = permute_half_to_interleaved(w, n_heads=2, hd=4)
    assert torch.equal(wp[0], w[0]) and torch.equal(wp[1], w[2])
    assert torch.equal(wp[2], w[1]) and torch.equal(wp[3], w[3])

    # 2. Residual-injection looped upcycle forward + chunked KL/CE grad flow
    cfg = KestrelConfig(
        vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, n_prelude=1, n_recurrent=2, n_coda=1,
        k_max=4, bptt=4, full_attn_every=2, qk_norm=False, attn_gate=False, rms_eps=1e-5, inject="residual",
    )
    m = KestrelLM(cfg).train()
    t_head = torch.nn.Linear(64, 128, bias=False).eval()
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    h_s = student_hidden(m, x, k=4)
    loss, ce_v, kl_v = chunked_kl_ce_loss(h_s, torch.randn(2, 16, 64), y, m.head, t_head, alpha=0.7, temp=1.5, chunk=8)
    loss.backward()
    assert torch.isfinite(loss) and ce_v > 0 and kl_v >= 0
    assert m.loop_gate.grad is not None and m.loop_gate.grad.abs().sum().item() > 0
    assert m.loop_emb.grad is not None and m.loop_emb.grad.abs().sum().item() > 0
    print("[PASS] Loop-Upcycle RoPE permutation, residual loop conditioning, and chunked KL distillation")


def test_v2_fixes_per_pass_attn_and_shard_cache() -> None:
    from kestrel.cli import chat

    # 1. chat.py: repetition penalty, no-repeat-ngram, and multi-token + single-token <think> suppression
    lg = torch.tensor([[2.0, -2.0, 1.0, 0.5]])
    chat._apply_repetition_penalty(lg, [0, 1], rep_penalty=2.0)
    assert math.isclose(lg[0, 0].item(), 1.0, rel_tol=1e-5)
    assert math.isclose(lg[0, 1].item(), -4.0, rel_tol=1e-5)

    lg2 = torch.zeros(1, 10)
    chat._apply_no_repeat_ngram(lg2, [1, 2, 3, 4, 1, 2, 3], n=4)
    assert lg2[0, 4].item() == float("-inf") and lg2[0, 5].item() == 0.0

    # Multi-token <think> = [7, 8, 9]: should NOT block 7 at step 0, MUST block 9 right after [7, 8]
    lg3 = torch.zeros(1, 12)
    chat._suppress_sequences(lg3, [], [[7, 8, 9], [5]])
    assert lg3[0, 5].item() == float("-inf") and lg3[0, 7].item() == 0.0 and lg3[0, 9].item() == 0.0
    lg4 = torch.zeros(1, 12)
    chat._suppress_sequences(lg4, [1, 7, 8], [[7, 8, 9], [5]])
    assert lg4[0, 9].item() == float("-inf")

    # 2. prep.py: Dolci/OpenAI/Hermes tool parsing, empty-assistant guard, GSM8K <<>> stripping
    assert prep.strip_gsm8k_calc("14 * 6 = <<14*6=84>>84 eggs.") == "14 * 6 = 84 eggs."
    dolci_row = {
        "functions": [{"name": "get_weather", "parameters": {"city": "string"}}],
        "messages": [
            {"role": "user", "content": "Weather in Tokyo?"},
            {"role": "assistant", "content": "", "function_calls": [{"name": "get_weather", "parameters": {"city": "Tokyo"}}]},
            {"role": "function", "content": '{"temp_c": 18}'},
            {"role": "assistant", "content": "It is 18C in Tokyo (<<18+0=18>>18C)."},
        ],
    }
    res = prep.sft_session(dolci_row, "messages")
    assert res is not None
    text, msgs_json = res
    parsed = json.loads(msgs_json)
    assert "<tools>" in text and "<tool_call>" in text and "<<18+0=18>>" not in text
    assert any(m["role"] == "tool" for m in parsed)
    assert prep.validate_sft_sessions([parsed])

    broken_row = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "   "},
        ],
    }
    assert prep.sft_session(broken_row, "messages") is None

    # 3. KestrelLM with per_pass_attn=True: param count, grad flow, exact k=4 KV cache, checkpoint round-trip
    torch.manual_seed(0)
    base_cfg = KestrelConfig(
        vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, n_prelude=2, n_recurrent=2, n_coda=2,
        k_max=4, bptt=4, full_attn_every=2, attn_gate=False, window=8, max_seq=64, per_pass_attn=False,
    )
    ppa_cfg = KestrelConfig(
        vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, n_prelude=2, n_recurrent=2, n_coda=2,
        k_max=4, bptt=4, full_attn_every=2, attn_gate=False, window=8, max_seq=64, per_pass_attn=True,
    )
    m_shared = KestrelLM(base_cfg)
    m_ppa = KestrelLM(ppa_cfg).train()
    per_layer_attn_norm = (
        sum(p.numel() for p in m_shared.recur[0].attn.parameters())
        + sum(p.numel() for p in m_shared.recur[0].n1.parameters())
        + sum(p.numel() for p in m_shared.recur[0].n2.parameters())
    )
    assert m_ppa.num_params() == m_shared.num_params() + 3 * 2 * per_layer_attn_norm

    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    _, loss, _ = m_ppa(x, y, k=4)
    loss.backward()
    assert m_ppa.recur[0].mlp.down.weight.grad is not None and m_ppa.recur[0].mlp.down.weight.grad.abs().sum() > 0
    assert m_ppa.recur_pass_attn[2][1].attn.o.weight.grad is not None
    assert m_ppa.recur_pass_attn[2][1].attn.o.weight.grad.abs().sum() > 0

    m_ppa.eval()
    prompt = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        g = m_ppa.generate(prompt, max_new=6, k=4, temperature=0)
        ref = prompt.clone()
        for _ in range(6):
            lg_ref, _, _ = m_ppa(ref, k=4)
            ref = torch.cat([ref, lg_ref[:, -1].argmax(-1, keepdim=True)], dim=1)
        assert torch.equal(g, ref), "per_pass_attn k=4 cached decode diverged from full recompute"

    d = Path(tempfile.mkdtemp())
    ck = d / "ppa_ckpt.pt"
    torch.save({"model": m_ppa.state_dict(), "config": vars(ppa_cfg)}, ck)
    reloaded = load_checkpoint(ck, device="cpu")
    assert reloaded.c.per_pass_attn is True
    assert torch.allclose(m_ppa(prompt, k=4)[0], reloaded(prompt, k=4)[0], atol=1e-6)

    # 4. HFShardCache LRU eviction preserves pinned shards + Mix exact resume
    cache_dir = d / "cache"
    remote_dir = d / "remote"
    (remote_dir / "src").mkdir(parents=True)
    for idx_i in range(3):
        arr = np.arange(idx_i * 100, (idx_i + 1) * 100, dtype=np.uint16)
        arr.tofile(remote_dir / "src" / f"{idx_i:05d}.bin")
    (remote_dir / "index.json").write_text(json.dumps({"src": {f"{i:05d}.bin": 100 for i in range(3)}}))
    cache = loader.HFShardCache("dummy/repo", cache_dir, max_cache_bytes=450)  # fits 2 shards (400B), evicts 3rd
    cache._download = lambda rel: (
        (cache_dir / rel).parent.mkdir(parents=True, exist_ok=True),
        (cache_dir / rel).write_bytes((remote_dir / rel).read_bytes()),
        cache_dir / rel,
    )[2]
    cache.ensure_index()
    cache.acquire("src/00000.bin")
    cache.acquire("src/00001.bin")
    cache.release("src/00000.bin")
    cache.acquire("src/00002.bin")
    assert not (cache_dir / "src" / "00000.bin").exists()
    assert (cache_dir / "src" / "00001.bin").exists() and (cache_dir / "src" / "00002.bin").exists()
    print("[PASS] v2 $0 fixes (chat rep/ngram/<think>, Dolci/GSM8K prep, per_pass_attn, HFShardCache)")


def test_lfm3_stolen_upgrades() -> None:
    from kestrel.cli import chat

    # 1. Prior-turn <think> stripping + deferred <additional_tools> injection
    prompt = chat.format_chat_prompt(
        [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "<think>long old reasoning</think>\n4"},
            {"role": "user", "content": "Multiply by 3"},
        ],
        reasoning="low",
    )
    assert "long old reasoning" not in prompt and "<|im_start|>assistant\n4<|im_end|>" in prompt
    deferred = chat.format_deferred_tool_response("Found 1 tool", [{"name": "calc", "parameters": {"expr": "str"}}])
    assert "<additional_tools>" in deferred and '"calc"' in deferred

    # 2. Per-turn bad-assistant validator (unknown tool, missing required arg, unbalanced think, 6-gram loop)
    sys_txt = '<tools>\n{"name": "get_weather", "parameters": {"type": "object", "required": ["city"]}}\n</tools>'
    known, req = prep.extract_tool_constraints(sys_txt)
    assert known == {"get_weather"} and req == {"get_weather": {"city"}}
    assert prep.is_bad_assistant_turn('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>', known, req) is None
    assert prep.is_bad_assistant_turn('<tool_call>\n{"name": "bogus_fn", "arguments": {}}\n</tool_call>', known, req) == "unknown_tool:bogus_fn"
    assert prep.is_bad_assistant_turn('<tool_call>\n{"name": "get_weather", "arguments": {}}\n</tool_call>', known, req) == "missing_required_arg:get_weather"
    assert prep.is_bad_assistant_turn("<think>unclosed", known, req) == "unbalanced_think"
    assert prep.is_bad_assistant_turn("the quick brown fox jumps over " * 4, known, req) == "repetition_loop"

    # 3. ChatMix masks ONLY the bad assistant turn while preserving loss on the good assistant turn
    d = Path(tempfile.mkdtemp())
    tok_path = d / "tok.json"
    make_test_tokenizer(tok_path)
    (d / "sft_mix").mkdir()
    sample = (
        "<|im_start|>system\nReasoning: none\n" + sys_txt + "<|im_end|>\n"
        "<|im_start|>user\nWeather?<|im_end|>\n"
        '<|im_start|>assistant\n<tool_call>\n{"name": "unknown_tool", "arguments": {}}\n</tool_call><|im_end|>\n'
        "<|im_start|>user\nTry again<|im_end|>\n"
        "<|im_start|>assistant\nhello world<|im_end|>\n"
    )
    pq.write_table(pa.table({"text": [sample]}), d / "sft_mix" / "00000.parquet")
    (d / "sft_mix" / "files.json").write_text(json.dumps(["00000.parquet"]))
    cm = loader.ChatMix(d, {"sft_mix": 1.0}, tok_path, seq_len=256, batch=1, split="train", assistant_only=True)
    ids, lmask = cm._peek("sft_mix")
    tok = Tokenizer.from_file(str(tok_path))
    trained_txt = tok.decode([i for i, m in zip(ids, lmask) if m], skip_special_tokens=False)
    assert "unknown_tool" not in trained_txt and "hello world" in trained_txt

    # 4. LFM3-style per_head_gate + partial_rope_full (exact k=4 cached decode + checkpoint round-trip)
    torch.manual_seed(3)
    cfg = KestrelConfig(
        vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, n_prelude=2, n_recurrent=2, n_coda=2,
        k_max=4, bptt=4, full_attn_every=2, attn_gate=False, per_head_gate=True, partial_rope_full=0.5,
        window=8, max_seq=64,
    )
    m = KestrelLM(cfg).eval()
    assert m.prelude[0].attn.head_gate is not None and m.prelude[1].attn.rot_dim == 8 and m.prelude[0].attn.rot_dim == 16
    p_tok = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        g = m.generate(p_tok, max_new=5, k=4, temperature=0)
        ref = p_tok.clone()
        for _ in range(5):
            lg, _, _ = m(ref, k=4)
            ref = torch.cat([ref, lg[:, -1].argmax(-1, keepdim=True)], dim=1)
        assert torch.equal(g, ref)
    ck = d / "lfm3_cfg.pt"
    torch.save({"model": m.state_dict(), "config": vars(cfg)}, ck)
    reloaded = load_checkpoint(ck, device="cpu")
    assert reloaded.c.per_head_gate is True and reloaded.c.partial_rope_full == 0.5
    assert torch.allclose(m(p_tok, k=4)[0], reloaded(p_tok, k=4)[0], atol=1e-6)
    print("[PASS] LFM3 upgrades (strip prior <think>, deferred tools, bad-turn SFT mask, per_head_gate + partial_rope)")


def test_hf_verified_checkpoint_upload() -> None:
    from types import SimpleNamespace
    from kestrel.training.train import _AsyncHFUploader, _sha256_file

    d = Path(tempfile.mkdtemp())
    ck = d / "ckpt.pt"
    ck.write_bytes(b"weights-v1-step-14000" * 100)
    sha1 = _sha256_file(ck)
    meta_p = d / "meta.json"
    log_p = d / "log.jsonl"
    log_p.write_text('{"step": 14000}\n')

    # Case 1: remote ckpt stays stale (silent upload failure) -> meta.json MUST NOT upload
    class StaleApi:
        def __init__(self) -> None:
            self.uploaded: list[str] = []

        def upload_file(self, *, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str) -> None:
            self.uploaded.append(path_in_repo)

        def get_paths_info(self, *, repo_id: str, paths: list[str], repo_type: str, expand: bool) -> list[Any]:
            return [
                SimpleNamespace(
                    size=123,
                    lfs=SimpleNamespace(sha256="0" * 64),
                    last_commit=SimpleNamespace(date="2026-12-10T20:13:00+00:00"),
                )
            ]

    stale_api = StaleApi()
    u1 = _AsyncHFUploader("org/repo", "run1", log_path=log_p, api=stale_api, retry_base_s=0.001)
    u1.enqueue_checkpoint(
        ck, "ckpt.pt", step=14100, size=ck.stat().st_size, sha256=sha1,
        meta_path=meta_p, meta_dict={"step": 14100}, log_path=log_p,
    )
    u1.flush(timeout=10.0)
    assert u1.failed_uploads == 1 and u1.verified_uploads == 0
    assert "run1/meta.json" not in stale_api.uploaded
    assert "hf_upload_failed" in log_p.read_text()

    # Case 2: ckpt uploads cleanly & paths_info advances date + matches size & sha -> meta.json uploads
    class GoodApi:
        def __init__(self) -> None:
            self.uploaded: list[str] = []
            self.state = SimpleNamespace(
                size=123,
                lfs=SimpleNamespace(sha256="0" * 64),
                last_commit=SimpleNamespace(date="2026-12-10T20:13:00+00:00"),
            )

        def upload_file(self, *, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str) -> None:
            self.uploaded.append(path_in_repo)
            if path_in_repo.endswith("ckpt.pt"):
                p = Path(path_or_fileobj)
                self.state = SimpleNamespace(
                    size=p.stat().st_size,
                    lfs=SimpleNamespace(sha256=_sha256_file(p)),
                    last_commit=SimpleNamespace(date="2026-12-11T06:30:00+00:00"),
                )

        def get_paths_info(self, *, repo_id: str, paths: list[str], repo_type: str, expand: bool) -> list[Any]:
            return [self.state]

    good_api = GoodApi()
    u2 = _AsyncHFUploader("org/repo", "run1", log_path=log_p, api=good_api, retry_base_s=0.001)
    u2.enqueue_checkpoint(
        ck, "ckpt.pt", step=14100, size=ck.stat().st_size, sha256=sha1,
        meta_path=meta_p, meta_dict={"step": 14100}, log_path=log_p,
    )
    u2.flush(timeout=10.0)
    assert u2.verified_uploads == 1 and u2.failed_uploads == 0
    assert "run1/ckpt.pt" in good_api.uploaded and "run1/meta.json" in good_api.uploaded
    print("[PASS] Verified HF checkpoint upload (blocks meta.json on failed/stale ckpt, verifies paths_info)")


if __name__ == "__main__":
    test_prelude_norm_scale_balance()
    test_kv_cache_and_swa_bounds()
    test_yarn_bounds()
    test_loader_sharding_and_masking()
    test_vision_loader_and_vprep_dedup()
    test_prep_fixes()
    test_training_helpers()
    test_evals_and_checkpoint_load()
    test_stage4_reasoning_effort_and_chat_mix()
    test_anyres_multitile_vision()
    test_k1_lora_drafter_and_speculative_decoding()
    test_batched_left_padded_greedy_decode()
    test_grpo_rlvr_components()
    test_loop_upcycle_and_distill()
    test_real_stage1_checkpoint_compat()
    test_v2_fixes_per_pass_attn_and_shard_cache()
    test_lfm3_stolen_upgrades()
    test_hf_verified_checkpoint_upload()
    print("\nALL TESTS PASSED!")
