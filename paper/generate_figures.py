#!/usr/bin/env python3
"""Generate publication-quality SVG + PNG figures for the Kestrel Technical Report using WarpPlot.

Reads verified training logs directly from artifacts/stage1..3 (and automatically
generates Stage 4 + full-split peer comparison figures once artifacts/stage4/ lands).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WARPPLOT_DIR = ROOT.parent / "warpplot"
if WARPPLOT_DIR.exists() and str(WARPPLOT_DIR) not in sys.path:
    sys.path.insert(0, str(WARPPLOT_DIR))

import warpplot as wp  # noqa: E402

FIG_DIR = ROOT / "paper" / "figures"
THEME = "paper"
PNG_SCALE = 3.0
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def save_both(chart, stem: str) -> dict:
    svg_path = FIG_DIR / f"{stem}.svg"
    png_path = FIG_DIR / f"{stem}.png"
    chart.save(str(svg_path))
    chart.save(str(png_path), scale=PNG_SCALE)
    spec = chart.spec()
    notes = spec.get("notes", []) if isinstance(spec, dict) else []
    print(f"[ok] {stem}: saved .svg + .png | notes={notes}")
    return spec


# ---------------------------------------------------------------------------
# Figure 1: M3d 6-Arm Looped Ablation (Val Loss vs Params + 8-Task Bench)
# ---------------------------------------------------------------------------
def build_fig1_m3d_ablation():
    scatter_rows = [
        {"params_m": 41.4, "val_loss": 2.7614, "arm": "B_unsh8 (8L floor)"},
        {"params_m": 41.4, "val_loss": 2.7003, "arm": "Q_k4mix (elastic)"},
        {"params_m": 41.4, "val_loss": 2.6942, "arm": "N_depth_k4mix"},
        {"params_m": 41.4, "val_loss": 2.6930, "arm": "Q_k4mix_lr3e3"},
        {"params_m": 41.4, "val_loss": 2.6718, "arm": "P_fixed4 (winner)"},
        {"params_m": 72.2, "val_loss": 2.6177, "arm": "D_unsh18 (18L ceiling)"},
    ]
    left = (
        wp.scatter(scatter_rows, x="params_m", y="val_loss", color="arm")
        .theme(THEME)
        .rule(y=2.7614, label="41.4M unshared floor (2.761)")
        .rule(y=2.6177, label="72.2M unshared ceiling (2.618)")
        .annotate(41.4, 2.6718, "P_fixed4 (2.672)", at="right")
        .limits(x=(35, 78), y=(2.59, 2.79))
        .labels(x="Unique Parameters (M)", y="Val Loss @ k=4 (lower is better)")
        .title("A. Validation Loss vs Parameter Budget", subtitle="P_fixed4 closes 62.4% of gap to 72.2M ceiling")
        .legend("top")
    )

    bar_rows = [
        {"arm": "Q_k4mix", "bench": 33.35},
        {"arm": "N_depth", "bench": 33.98},
        {"arm": "B_unsh8\n(41.4M)", "bench": 34.33},
        {"arm": "Q_lr3e3", "bench": 34.55},
        {"arm": "P_fixed4\n(41.4M)", "bench": 35.58},
        {"arm": "D_unsh18\n(72.2M)", "bench": 35.73},
    ]
    right = (
        wp.bar(bar_rows, x="arm", y="bench")
        .theme(THEME)
        .highlight("P_fixed4\n(41.4M)")
        .limits(y=(32.0, 36.5))
        .format(values="{:.2f}%")
        .labels(x="Ablation Arm (2B Tokens Each)", y="8-Task Bench avg@k4 (%)")
        .title("B. 8-Task Downstream Benchmark", subtitle="Within 0.15 pts of 74% larger D_unsh18")
    )

    fig = (
        wp.grid(left, right, cols=2)
        .theme(THEME)
        .size(860, 370)
        .title("M3d Looped-Depth Ablation (41.4M Unique Params, 2B Tokens)")
    )
    save_both(fig, "fig1_m3d_ablation")


# ---------------------------------------------------------------------------
# Figure 2: 256K Context KV-Cache Footprint (30 Effective Layers)
# ---------------------------------------------------------------------------
def build_fig2_kv_cache():
    rows = [
        {"arch": "30L Full MHA\n(12 KV, BF16)", "gib": 23.04},
        {"arch": "30L Full GQA\n(4 KV, BF16)", "gib": 7.68},
        {"arch": "Kestrel 2:1 Hybrid\n(10F+20S, BF16)", "gib": 2.58},
        {"arch": "Kestrel 2:1 Hybrid\n(FP8 / Q8 KV)", "gib": 1.29},
    ]
    fig = (
        wp.bar(rows, x="arch", y="gib")
        .theme(THEME)
        .highlight("Kestrel 2:1 Hybrid\n(10F+20S, BF16)", "Kestrel 2:1 Hybrid\n(FP8 / Q8 KV)")
        .format(values="{:.2f} GiB")
        .size(640, 330)
        .labels(x="Attention Architecture (30 Effective Layers)", y="KV Cache at 256K (GiB)")
        .title(
            "KV-Cache Footprint at Full 256K Context",
            subtitle="2:1 SWA (W=1024) + 3:1 GQA + last-loop KV caching reduces 256K memory 8.9x vs Full MHA",
        )
    )
    save_both(fig, "fig2_kv_cache")


# ---------------------------------------------------------------------------
# Figure 3: Stage 1 (18B Tokens @ 4K) WSD Loss Curve & 8-Task Bench
# ---------------------------------------------------------------------------
def build_fig3_stage1_wsd():
    rows = load_jsonl(ROOT / "artifacts/stage1/log.jsonl")
    tok_per_step = 524_288

    loss_data = []
    for r in rows:
        if "eval" in r:
            tok_b = (r["step"] * tok_per_step) / 1e9
            ev = r["eval"]
            for key, label in [
                ("all@k4", "all@k4 (26-domain mean)"),
                ("fwedu-hq@k4", "fwedu-hq (web)"),
                ("code@k4", "code"),
                ("finemath@k4", "finemath"),
            ]:
                if key in ev:
                    loss_data.append({"tokens_b": round(tok_b, 3), "loss": ev[key], "split": label})

    left = (
        wp.line(loss_data, x="tokens_b", y="loss", color="split")
        .theme(THEME)
        .rule(x=14.40, label="WSD decay + anneal (14.4B)")
        .limits(x=(0, 18.4), y=(1.55, 3.70))
        .labels(x="Tokens Seen (Billions)", y="Validation Cross-Entropy (nats)")
        .title("A. Stage 1 Validation Loss", subtitle="Plateau stability followed by -0.49 nat WSD cliff")
        .legend("top")
    )

    bench_data = []
    for r in rows:
        if "bench" in r and "avg@k4" in r["bench"]:
            tok_b = (r["step"] * tok_per_step) / 1e9
            bench_data.append({"tokens_b": round(tok_b, 3), "avg": r["bench"]["avg@k4"]})

    right = (
        wp.line(bench_data, x="tokens_b", y="avg")
        .theme(THEME)
        .dots()
        .rule(x=14.40, label="WSD decay ON")
        .limits(x=(0, 18.4), y=(33.5, 39.2))
        .format(y="{:.1f}%")
        .labels(x="Tokens Seen (Billions)", y="8-Task Cloze Bench avg@k4 (%)")
        .title("B. 8-Task Downstream Trajectory", subtitle="Steady climb from 34.27% (1.3B) to 38.45% (18.0B)")
    )

    fig = (
        wp.grid(left, right, cols=2)
        .theme(THEME)
        .size(860, 370)
        .title("Stage 1 Pretraining (107.8M Unique Params, 18.0B Tokens @ 4K)")
    )
    save_both(fig, "fig3_stage1_wsd")


# ---------------------------------------------------------------------------
# Figure 4: Mechanistic Proof — Recurrent Loop Delta Norms ||s_t - s_{t-1}||_2
# ---------------------------------------------------------------------------
def build_fig4_loop_norms():
    rows = load_jsonl(ROOT / "artifacts/stage1/log.jsonl")
    tok_per_step = 524_288
    # Sample every 5th logged row (~350 points per curve) so curves are crisp and un-downsampled
    ln_rows = [r for r in rows if "loop_norms" in r and len(r["loop_norms"]) == 4]
    sampled = ln_rows[::6]
    if ln_rows and sampled[-1]["step"] != ln_rows[-1]["step"]:
        sampled.append(ln_rows[-1])

    data = []
    labels = ["Loop 1", "Loop 2", "Loop 3 (peak shift)", "Loop 4 (polish)"]
    for r in sampled:
        tok_b = round((r["step"] * tok_per_step) / 1e9, 3)
        for i, lbl in enumerate(labels):
            data.append({"tokens_b": tok_b, "norm": float(r["loop_norms"][i]), "loop": lbl})

    fig = (
        wp.line(data, x="tokens_b", y="norm", color="loop")
        .theme(THEME)
        .rule(x=14.40, label="WSD decay + anneal (14.4B)")
        .limits(x=(0, 18.4), y=(0, 62))
        .size(680, 340)
        .labels(x="Tokens Seen (Billions)", y="Mean L2 State Delta ||s(t) - s(t-1)||")
        .title(
            "Self-Organization of Latent Loop Trajectories During Pretraining",
            subtitle="From contractive init [4.9, 1.9, 0.7, 0.3] to specialized 4-phase refinement [38.8, 24.9, 53.0, 42.3]",
        )
        .legend("top")
    )
    save_both(fig, "fig4_loop_norms")


# ---------------------------------------------------------------------------
# Figure 5: Stage 2 Context Extension (4K -> 256K, YaRN s=64)
# ---------------------------------------------------------------------------
def build_fig5_stage2_longctx():
    # Verify final numbers directly from artifacts/stage2 logs
    s2_files = [
        ("16K\n(2a, s=4)", ROOT / "artifacts/stage2/M4_108M_stage2a_16k_log.jsonl"),
        ("64K\n(2b, s=16)", ROOT / "artifacts/stage2/M4_108M_stage2b_64k_log.jsonl"),
        ("128K\n(2c, s=32)", ROOT / "artifacts/stage2/M4_108M_stage2c_128k_log.jsonl"),
        ("256K\n(2d, s=64)", ROOT / "artifacts/stage2/M4_108M_stage2d_256k_log.jsonl"),
    ]

    bench_rows = []
    loss_rows = []

    for label, path in s2_files:
        rows = load_jsonl(path)
        benches = [r["bench"]["avg@k4"] for r in rows if "bench" in r and "avg@k4" in r["bench"]]
        evals = [r["eval"] for r in rows if "eval" in r]
        bench_rows.append({"stage": label, "score": benches[-1], "metric": "Final 8-task avg"})
        bench_rows.append({"stage": label, "score": max(benches), "metric": "Peak 8-task avg"})
        last_ev = evals[-1]
        loss_rows.append({"stage": label, "loss": last_ev["books@k4"], "split": "books@k4"})
        loss_rows.append({"stage": label, "loss": last_ev["lm128k@k4"], "split": "lm128k@k4"})
        loss_rows.append({"stage": label, "loss": last_ev["all@k4"], "split": "all@k4 (36 splits)"})

    left = (
        wp.bar(bench_rows, x="stage", y="score", color="metric")
        .theme(THEME)
        .rule(y=38.45)
        .limits(y=(37.5, 39.8))
        .format(y="{:.1f}%", values="{:.2f}")
        .values()
        .labels(x="Context Stage (YaRN Scale)", y="8-Task Short-Context Bench (%)")
        .title("A. Short-Context Positive Transfer", subtitle="Dashed line: Stage 1 baseline (38.45%); peaks at 39.25%")
        .legend("top")
    )

    right = (
        wp.bar(loss_rows, x="stage", y="loss", color="split")
        .theme(THEME)
        .limits(y=(1.4, 3.35))
        .format(values="{:.2f}")
        .values()
        .labels(x="Context Stage (YaRN Scale)", y="Validation Loss (nats, lower is better)")
        .title("B. Long-Document Validation Loss", subtitle="books@k4 falls to 2.73 at 256K; all@k4 holds at 1.69")
        .legend("top")
    )

    fig = (
        wp.grid(left, right, cols=2)
        .theme(THEME)
        .size(860, 370)
        .title("Stage 2: 64x Context Extension via Staged YaRN (4K -> 256K)")
    )
    save_both(fig, "fig5_stage2_longctx")


# ---------------------------------------------------------------------------
# Figure 6: 766.71 GiB Long-Context Inference OOM Bug Fix (Log Scale)
# ---------------------------------------------------------------------------
def build_fig6_inference_oom():
    rows = [
        {"cfg": "128K Before Fix\n(eager OOM)", "gb": 766.71},
        {"cfg": "4K After Fix\n(0.15 s)", "gb": 0.86},
        {"cfg": "128K After Fix\n(4.69 s)", "gb": 8.45},
        {"cfg": "256K After Fix\n(~9 s)", "gb": 21.40},
    ]
    fig = (
        wp.bar(rows, x="cfg", y="gb")
        .theme(THEME)
        .log(y=True)
        .highlight("128K After Fix\n(4.69 s)", "256K After Fix\n(~9 s)")
        .limits(y=(0.5, 1200))
        .format(values="{:.2f} GB")
        .size(640, 330)
        .labels(x="Inference Configuration", y="Peak VRAM (GB)")
        .title(
            "Long-Context Prefill Peak VRAM: Before vs After Systems Fix",
            subtitle="Adding @no_grad + FlashAttention full-attn fast path + power-of-2 SWA bucketing cut 128K VRAM ~90x",
        )
    )
    save_both(fig, "fig6_inference_oom")


# ---------------------------------------------------------------------------
# Figure 7: Stage 3a (Frozen SigLIP 2) vs Stage 3b (Unfrozen End-to-End)
# ---------------------------------------------------------------------------
def build_fig7_stage3_vision():
    s3a = load_jsonl(ROOT / "artifacts/stage3/M4_108M_stage3a_vis_align_log.jsonl")
    s3b = load_jsonl(ROOT / "artifacts/stage3/M4_108M_stage3b_vis_joint_log.jsonl")

    splits = [
        ("img@k4", "img@k4 (11-src mean)"),
        ("img:fv_SynthFormulaNet@k4", "SynthFormulaNet"),
        ("img:fv_latexformulas@k4", "latexformulas"),
        ("img:fv_SynthChartNet@k4", "SynthChartNet"),
        ("img:docmatix@k4", "docmatix"),
        ("img:fv_rendered_text@k4", "rendered_text (OCR)"),
    ]

    data = []
    # Stage 3a steps: 0..953 (0..0.5B tok)
    for r in s3a:
        if "eval" in r:
            tok_b = round((r["step"] * 524_288) / 1e9, 3)
            ev = r["eval"]
            for k, lbl in splits:
                if k in ev:
                    data.append({"tokens_b": tok_b, "loss": ev[k], "domain": lbl})

    # Stage 3b steps: offset by 0.5B tokens (953 steps)
    offset_b = (953 * 524_288) / 1e9
    for r in s3b:
        if "eval" in r:
            tok_b = round(offset_b + (r["step"] * 524_288) / 1e9, 3)
            ev = r["eval"]
            for k, lbl in splits:
                if k in ev:
                    data.append({"tokens_b": tok_b, "loss": ev[k], "domain": lbl})

    fig = (
        wp.line(data, x="tokens_b", y="loss", color="domain")
        .theme(THEME)
        .dots()
        .rule(x=round(offset_b, 3), label="Unfreeze SigLIP 2 (3b start)")
        .rule(x=round(offset_b + (2860 * 524_288) / 1e9, 3), label="WSD cooldown")
        .limits(x=(0.0, 2.60), y=(0.0, 3.85))
        .size(700, 360)
        .labels(x="Cumulative Stage 3 Tokens (Billions)", y="Validation Loss (nats)")
        .title(
            "Stage 3a (Frozen SigLIP 2) vs Stage 3b (Unfrozen End-to-End)",
            subtitle="Unfreezing SigLIP 2 cut SynthFormula -81%, latexformulas -74%, and snapped OCR out of its frozen stall",
        )
        .legend("top")
    )
    save_both(fig, "fig7_stage3_vision")


# ---------------------------------------------------------------------------
# Figure 8: Training Checkpoint vs Shipped Deployment Footprint
# ---------------------------------------------------------------------------
def build_fig8_footprint():
    rows = [
        {"artifact": "Training ckpt.pt\n(resumable)", "mb": 815, "part": "FP32 Weights"},
        {"artifact": "Training ckpt.pt\n(resumable)", "mb": 815, "part": "AdamW m (FP32)"},
        {"artifact": "Training ckpt.pt\n(resumable)", "mb": 815, "part": "AdamW v (FP32)"},
        {"artifact": "Kestrel BF16\n(full precision)", "mb": 216, "part": "LM Core (107.8M)"},
        {"artifact": "Kestrel BF16\n(full precision)", "mb": 191, "part": "SigLIP 2 + Proj (95.8M)"},
        {"artifact": "Kestrel Q8_0\n(8-bit)", "mb": 215, "part": "Quantized VLM"},
        {"artifact": "Kestrel Q4_K_M\n(4-bit)", "mb": 120, "part": "Quantized VLM"},
    ]
    fig = (
        wp.bar(rows, x="artifact", y="mb", color="part", stacked=True)
        .theme(THEME)
        .format(values="{:.0f} MB")
        .values()
        .size(660, 340)
        .labels(x="Artifact Format (203.6M Total Parameters)", y="Disk / Weight Size (MB)")
        .title(
            "Training Checkpoint vs Shipped Kestrel Deployment Footprint",
            subtitle="Resumable AdamW checkpoint is 2.44 GB (3x FP32); shipped weights fit in 407 MB (BF16) or 120 MB (Q4)",
        )
        .legend("top")
    )
    save_both(fig, "fig8_footprint")


# ---------------------------------------------------------------------------
# Figure 9: Stage 4a + 4b AnyRes SFT Trajectory (Verified RunPod Metrics)
# ---------------------------------------------------------------------------
def build_fig9_stage4_sft():
    pts = [
        (0, 1.6136, 1.3552, 2.4760, 1.8473),
        (250, 1.3369, 1.4662, 0.7453, 1.8646),
        (500, 1.3124, 1.4822, 0.6693, 1.8706),
        (750, 1.3062, 1.4765, 0.6386, 1.8723),
        (953, 1.3058, 1.4740, 0.6294, 1.8728),
        (1013, 1.2710, 1.3889, 0.6442, 1.8708),
        (1067, 1.2708, 1.3916, 0.6447, 1.8705),
    ]
    data = []
    for step, sft, img, w2c, base in pts:
        data.append({"step": step, "loss": sft, "split": "sft@k4 (20 chat/tool)"})
        data.append({"step": step, "loss": img, "split": "img@k4 (9 vision SFT)"})
        data.append({"step": step, "loss": w2c, "split": "When2Call (tool/abstain)"})
        data.append({"step": step, "loss": base, "split": "all@k4 (base anchor)"})

    fig = (
        wp.line(data, x="step", y="loss", color="split")
        .theme(THEME)
        .dots()
        .rule(x=953, label="Stage 4b AnyRes (4-tile)")
        .limits(x=(0, 1100), y=(0.5, 2.6))
        .size(700, 360)
        .labels(x="Cumulative Stage 4 Steps (524K tok/step)", y="Validation Loss (nats)")
        .title(
            "Stage 4a Hybrid SFT + Stage 4b AnyRes Multi-Tile Vision",
            subtitle="When2Call dropped -1.85 nats, sft@k4 hit 1.271, and AnyRes cut img@k4 from 1.474 to 1.392",
        )
        .legend("top")
    )
    save_both(fig, "fig9_stage4_sft")


# ---------------------------------------------------------------------------
# Figure 10: k=1 Self-Speculative LoRA Drafter + N-Gram Speedup (CUDA BF16)
# ---------------------------------------------------------------------------
def build_fig10_speculative():
    rows = [
        {"task": "Math CoT\n(1.39x)", "tps": 60.62, "mode": "Baseline k=4 (30L)"},
        {"task": "Math CoT\n(1.39x)", "tps": 84.08, "mode": "Self-Spec (k=1 LoRA + N-Gram)"},
        {"task": "Python Code\n(1.98x)", "tps": 59.31, "mode": "Baseline k=4 (30L)"},
        {"task": "Python Code\n(1.98x)", "tps": 117.25, "mode": "Self-Spec (k=1 LoRA + N-Gram)"},
        {"task": "Tool JSON\n(2.21x)", "tps": 60.06, "mode": "Baseline k=4 (30L)"},
        {"task": "Tool JSON\n(2.21x)", "tps": 132.44, "mode": "Self-Spec (k=1 LoRA + N-Gram)"},
        {"task": "Extract\n(2.75x)", "tps": 56.57, "mode": "Baseline k=4 (30L)"},
        {"task": "Extract\n(2.75x)", "tps": 155.43, "mode": "Self-Spec (k=1 LoRA + N-Gram)"},
        {"task": "Mean\n(1.97x)", "tps": 59.10, "mode": "Baseline k=4 (30L)"},
        {"task": "Mean\n(1.97x)", "tps": 116.26, "mode": "Self-Spec (k=1 LoRA + N-Gram)"},
    ]
    fig = (
        wp.bar(rows, x="task", y="tps", color="mode")
        .theme(THEME)
        .limits(y=(0, 175))
        .format(values="{:.0f}")
        .values()
        .size(720, 360)
        .labels(x="Decode Workload (96 Tokens, Blackwell BF16)", y="Throughput (tok/s)")
        .title(
            "Self-Speculative Decode Speedup (3.94 MB k=1 LoRA + Free N-Gram)",
            subtitle="1.97x mean speedup (up to 2.75x / 155 tok/s; 3.33 tok/verify) with 100% frozen k=4 weights",
        )
        .legend("top")
    )
    save_both(fig, "fig10_speculative")


# ---------------------------------------------------------------------------
# Optional Post-Eval Figures (auto-built when artifacts/stage4/ JSONs land)
# ---------------------------------------------------------------------------
def build_stage4_figures_if_ready():
    s4_dir = ROOT / "artifacts" / "stage4"
    post_path = s4_dir / "post_sft_eval.json"
    peer_path = s4_dir / "compare_baselines.json"

    if peer_path.exists():
        peer = json.loads(peer_path.read_text())
        raw_models = peer.get("text_models", [])
        if isinstance(raw_models, dict):
            models = [{"name": k, **v} for k, v in raw_models.items()]
        else:
            models = list(raw_models)

        valid = [m for m in models if m.get("avg") is not None]
        if valid:
            short_names = {
                "Kestrel (ours)": "Kestrel\n(108M, 24B)",
                "GPT-2 Small": "GPT-2\n(124M, 40B)",
                "Pythia-160M": "Pythia\n(160M, 300B)",
                "SmolLM2-135M": "SmolLM2\n(135M, 2T)",
                "SmolLM2-360M": "SmolLM2\n(360M, 4T)",
                "Qwen3-0.6B": "Qwen3\n(0.6B, 36T)",
                "SmolLM3-3B": "SmolLM3\n(3B, 11T)",
            }
            bar_rows = [
                {"model": short_names.get(m["name"], m["name"]), "avg": float(m["avg"])}
                for m in sorted(valid, key=lambda r: r["avg"])
            ]
            left = (
                wp.bar(bar_rows, x="model", y="avg")
                .theme(THEME)
                .highlight("Kestrel\n(108M, 24B)")
                .limits(y=(25.0, 68.0))
                .format(values="{:.2f}%")
                .labels(x="Model (LM Params, Train Tokens)", y="8-Task Cloze Avg (33,890 Items, %)")
                .title("A. Full 33,890-Item 8-Task Cloze Suite", subtitle="Beats GPT-2 (+4.03) and Pythia-160M (+6.04)")
            )

            scatter_rows = [
                {
                    "tokens_b": float(m.get("train_tokens_b", 0.0)),
                    "avg": float(m["avg"]),
                    "model": m["name"],
                }
                for m in valid
                if m.get("train_tokens_b")
            ]
            right = (
                wp.scatter(scatter_rows, x="tokens_b", y="avg", color="model")
                .theme(THEME)
                .log(x=True)
                .annotate(23.9, 39.23, "Kestrel (23.9B -> 39.2%)", at="right")
                .limits(x=(15, 65000), y=(30.0, 67.0))
                .format(y="{:.0f}%")
                .labels(x="Training Tokens (Billions, log scale)", y="8-Task Cloze Average (%)")
                .title("B. Data Efficiency Frontier", subtitle="Within 3.9 pts of SmolLM2-135M on 83x less data")
                .legend("top")
            )
            fig = (
                wp.grid(left, right, cols=2)
                .theme(THEME)
                .size(920, 380)
                .title("Full-Split Peer Comparison (Zero Subsets, Identical 33,890-Item Harness)")
            )
            save_both(fig, "fig11_peer_comparison")

        vlm_peers = peer.get("vlm_peers", {})
        smolvlm = vlm_peers.get("HuggingFaceTB/SmolVLM-256M-Instruct", {})
        s4d_path = ROOT / "artifacts" / "stage4d" / "vqa_stage4d.json"
        soup_path = ROOT / "artifacts" / "stage4d" / "vqa_soup.json"
        if post_path.exists() and smolvlm and "error" not in smolvlm:
            post = json.loads(post_path.read_text())
            kvqa = post.get("vqa", {})
            vqa_4d = json.loads(s4d_path.read_text()).get("vqa", {}) if s4d_path.exists() else {}
            vqa_soup = json.loads(soup_path.read_text()).get("vqa", {}) if soup_path.exists() else {}
            vqa_order = [
                ("ai2d", "AI2D\n(3,088)"),
                ("chartqa", "ChartQA\n(2,500)"),
                ("ocrbench", "OCRBench\n(1,000)"),
                ("docvqa", "DocVQA\n(5,349)"),
            ]
            vqa_rows = []
            for key, lbl in vqa_order:
                if key in kvqa and key in smolvlm:
                    vqa_rows.append({"bench": lbl, "acc": float(kvqa[key]["acc"]), "model": "Kestrel 4b (tiles=4)"})
                    if key in vqa_4d:
                        vqa_rows.append({"bench": lbl, "acc": float(vqa_4d[key]["acc"]), "model": "Kestrel 4d (tiles=6, SWE)"})
                    if key in vqa_soup:
                        vqa_rows.append({"bench": lbl, "acc": float(vqa_soup[key]["acc"]), "model": "Kestrel 50/50 Soup"})
                    vqa_rows.append({"bench": lbl, "acc": float(smolvlm[key]["acc"]), "model": "SmolVLM-256M-Instruct"})
            if vqa_rows:
                fig_vqa = (
                    wp.bar(vqa_rows, x="bench", y="acc", color="model")
                    .theme(THEME)
                    .limits(y=(0, 74))
                    .format(values="{:.1f}%")
                    .values()
                    .size(780, 380)
                    .labels(x="Official Full VQA Split (11,937 Items Total)", y="Accuracy (%)")
                    .title(
                        "Full-Split Multimodal VQA: Kestrel (4b, 4d, 50/50 Soup) vs SmolVLM-256M",
                        subtitle="4b wins AI2D (+3.82 pts); 6-tile 4c/4d lifts ChartQA/OCRBench/DocVQA 2.3x-3.0x; Soup rebounds AI2D",
                    )
                    .legend("top")
                )
                save_both(fig_vqa, "fig12_vqa_comparison")


def build_fig13_kestrel145m_scaling():
    # Panel A: From-scratch 8-task cloze scaling curve (Kestrel-145M curated mix vs Kestrel-108M web mix)
    s1_rows = load_jsonl(ROOT / "artifacts/stage1/log.jsonl")
    curve_rows = []
    for r in s1_rows:
        if "bench" in r and "avg@k4" in r["bench"]:
            tok_b = round((r["step"] * 524_288) / 1e9, 2)
            curve_rows.append({"tokens_b": tok_b, "avg": float(r["bench"]["avg@k4"]), "model": "Kestrel-108M (web-heavy scratch)"})
    curve_rows.append({"tokens_b": 23.9, "avg": 39.23, "model": "Kestrel-108M (web-heavy scratch)"})

    k145_points = [
        (1.31, 36.13),
        (2.00, 37.00),
        (10.00, 39.00),
        (15.00, 38.40),
        (20.00, 39.93),
    ]
    for tok_b, avg in k145_points:
        curve_rows.append({"tokens_b": tok_b, "avg": avg, "model": "Kestrel-145M (curated pure-CE)"})

    left = (
        wp.line(curve_rows, x="tokens_b", y="avg", color="model")
        .theme(THEME)
        .dots()
        .rule(y=40.28, label="Kestrel-185M Phase 1 Base (40.28%, 1.5B KL)")
        .annotate(20.0, 39.93, "20B Final (39.93%)", at="left")
        .annotate(23.9, 39.23, "108M (39.23%)", at="below")
        .limits(x=(0, 26.2), y=(33.5, 41.4))
        .format(y="{:.1f}%")
        .labels(x="Pretraining Tokens (Billions)", y="8-Task Cloze Avg (%)")
        .title("A. From-Scratch Data Efficiency", subtitle="+1.9 pts early lead; 39.93% at 20B beats 108M (23.9B)")
        .legend("top")
    )

    # Panel B: Kestrel-145M validation loss trajectory across plateau + 16B->20B WSD cooldown
    log20 = load_jsonl(ROOT / "artifacts/kestrel_v2_20b/log.jsonl")
    loss_rows = []
    domain_specs = [
        ("all@k4", "all@k4 (5-domain mean)"),
        ("fwedu4@k4", "FineWeb-Edu-4"),
        ("code_edu@k4", "Code-Edu"),
        ("cosmopedia@k4", "Cosmopedia"),
        ("finemath4@k4", "FineMath-4"),
    ]
    for r in log20:
        if "eval" in r:
            tok_b = round(r.get("tokens", r["step"] * 262_144) / 1e9, 2)
            ev = r["eval"]
            for key, lbl in domain_specs:
                if key in ev:
                    loss_rows.append({"tokens_b": tok_b, "loss": float(ev[key]), "split": lbl})

    right = (
        wp.line(loss_rows, x="tokens_b", y="loss", color="split")
        .theme(THEME)
        .rule(x=16.0, label="WSD cooldown ON (16.0B)")
        .annotate(20.0, 2.2511, "2.251 (ppl 9.50)", at="below")
        .limits(x=(4.0, 20.6), y=(1.50, 3.35))
        .labels(x="Tokens Seen (Billions)", y="Validation Cross-Entropy @ k=4 (nats)")
        .title("B. Kestrel-145M WSD Cooldown Cliff", subtitle="all@k4 drops -0.236 nats (2.487 -> 2.251) in final 4B tok")
        .legend("top")
    )

    fig = (
        wp.grid(left, right, cols=2)
        .theme(THEME)
        .size(920, 385)
        .title("Kestrel-145M: 20B-Token Pure From-Scratch Pretraining on Curated Data")
    )
    save_both(fig, "fig13_kestrel145m_scaling")


def main():
    build_fig1_m3d_ablation()
    build_fig2_kv_cache()
    build_fig3_stage1_wsd()
    build_fig4_loop_norms()
    build_fig5_stage2_longctx()
    build_fig6_inference_oom()
    build_fig7_stage3_vision()
    build_fig8_footprint()
    build_fig9_stage4_sft()
    build_fig10_speculative()
    build_stage4_figures_if_ready()
    build_fig13_kestrel145m_scaling()


if __name__ == "__main__":
    main()
