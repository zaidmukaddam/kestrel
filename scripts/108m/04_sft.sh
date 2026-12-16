#!/usr/bin/env bash
# stage4_sft.sh — Stage 4: Multimodal + Hybrid Reasoning/Non-Reasoning + Agentic Tool-Use Chat SFT
#   Initializes from M4_108M_stage3b_vis_joint (203.6M VLM, 256K YaRN s=64, unfrozen SigLIP 2).
#   Supports 4 reasoning effort levels (`Reasoning: none | low | medium | high`) calibrated to
#   <think>...</think> length, with assistant-only loss masking across both text ChatMix and VisionMix.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export ARROW_NUM_THREADS=2

REPO="${HF_BACKUP_REPO:?Set HF_BACKUP_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)}"
PREFIX="looped-slm/m4-108m"
WORK_ROOT="${KESTREL_ROOT:-$([ -d /workspace ] && echo /workspace || echo /content)}"
DATA="${KESTREL_DATA:-$WORK_ROOT/data}"
RUNS="${KESTREL_RUNS:-$WORK_ROOT/runs}"
DL_TMP="$WORK_ROOT/_hf_tmp"
INIT_RUN="M4_108M_stage3b_vis_joint"
STAGE4="M4_108M_stage4_sft"
TOTAL_TOKENS="${STAGE4_TOKENS:-0.5e9}"
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME="${HF_HOME:-$WORK_ROOT/.cache/huggingface}"
export TMPDIR="${TMPDIR:-$WORK_ROOT/tmp}"

mkdir -p "$DATA" "$RUNS/$INIT_RUN" "$RUNS/$STAGE4" "$DL_TMP" "$HF_HOME" "$TMPDIR"
log() { echo "$(date -u +%H:%M) $*" | tee -a "$RUNS/queue_stage4.log"; }

command -v rsync >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y rsync >/dev/null 2>&1 || true)
pip -q install --break-system-packages -U numpy "transformers>=4.50" pillow datasets huggingface_hub tokenizers pyarrow zstandard

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1e9))")
log "Stage 4 SFT start — GPU VRAM=${VRAM_GB}GB, target=${TOTAL_TOKENS} tokens"

squash_hf() {
  python3 - "$REPO" <<'PY' >/dev/null 2>&1 || true
import sys
from huggingface_hub import HfApi
api = HfApi()
repo = sys.argv[1]
if len(api.list_repo_commits(repo)) > 12:
    api.super_squash_history(repo_id=repo, branch="main", commit_message="Auto-squash intermediate checkpoint history")
PY
}

sync_run() {
  local R="$1"
  [ -d "$RUNS/$R" ] || return 0
  squash_hf
  hf upload "$REPO" "$RUNS/$R" "$PREFIX/runs/$R" --exclude "*.tmp" >/dev/null 2>&1 || true
  hf upload "$REPO" "$RUNS/queue_stage4.log" "$PREFIX/runs/queue_stage4.log" >/dev/null 2>&1 || true
}

# ---- 1. Ensure Stage 1 + Stage 2 text replay datasets & tokenizer are present ----
if [ ! -f "$DATA/tokens/index.json" ] || [ ! -f "$DATA/tokenizer.json" ]; then
  log "pulling Stage 1 base data from HF..."
  hf download "$REPO" --include "$PREFIX/data/**" --local-dir "$DL_TMP/dl"
  rsync -a "$DL_TMP/dl/$PREFIX/data/" "$DATA/"
  rm -rf "$DL_TMP/dl"
fi
if [ ! -f "$DATA/tokens_long/index.json" ]; then
  log "pulling Stage 2 long-context data from HF..."
  hf download "$REPO" --include "$PREFIX/data_long/**" --local-dir "$DL_TMP/dl_long"
  rsync -a "$DL_TMP/dl_long/$PREFIX/data_long/" "$DATA/"
  rm -rf "$DL_TMP/dl_long"
fi
python3 - "$DATA" <<'PY'
import json, shutil, sys
from pathlib import Path
d = Path(sys.argv[1])
base_idx = json.load(open(d / "tokens" / "index.json"))
long_idx = json.load(open(d / "tokens_long" / "index.json"))
for src, files in long_idx.items():
    dst = d / "tokens" / src
    dst.mkdir(parents=True, exist_ok=True)
    for fn in files:
        s_p, d_p = d / "tokens_long" / src / fn, dst / fn
        if s_p.exists() and not d_p.exists():
            try: d_p.hardlink_to(s_p)
            except Exception: shutil.copy2(s_p, d_p)
    base_idx[src] = files
json.dump(dict(sorted(base_idx.items())), open(d / "tokens" / "index.json", "w"), indent=1)
PY

if [ ! -f "$DATA/evalgrams.npy" ]; then
  log "building evalgrams.npy for SFT decontamination..."
  python3 -m kestrel.data.prep evalgrams --dir "$DATA"
fi

# ---- 2. Pull existing Stage 4 checkpoint (if resuming) + Stage 3b init checkpoint ----
if [ ! -f "$RUNS/$STAGE4/ckpt.pt" ] && [ ! -f "$RUNS/$STAGE4/log.jsonl" ]; then
  if hf download "$REPO" --include "$PREFIX/runs/$STAGE4/**" --local-dir "$DL_TMP/$STAGE4" >/dev/null 2>&1; then
    [ -d "$DL_TMP/$STAGE4/$PREFIX/runs/$STAGE4" ] && rsync -a "$DL_TMP/$STAGE4/$PREFIX/runs/$STAGE4/" "$RUNS/$STAGE4/" && log "restored $STAGE4 from HF"
    rm -rf "$DL_TMP/$STAGE4"
  fi
fi
if [ ! -f "$RUNS/$STAGE4/ckpt.pt" ] && [ ! -f "$RUNS/$INIT_RUN/ckpt.pt" ]; then
  log "pulling $INIT_RUN ckpt.pt from HF..."
  hf download "$REPO" "$PREFIX/runs/$INIT_RUN/ckpt.pt" --local-dir "$DL_TMP/init"
  mv "$DL_TMP/init/$PREFIX/runs/$INIT_RUN/ckpt.pt" "$RUNS/$INIT_RUN/ckpt.pt"
  rm -rf "$DL_TMP/init"
fi

WORKERS="${STAGE4_WORKERS:-10}"
# ---- 3. Fetch & deduplicate hybrid reasoning/non-reasoning + agentic SFT text corpus ----
SFT_SOURCES="sft_smol_think,sft_smol_sys_think,sft_mt_if_think,sft_ot3_think,sft_s1k_think,sft_nem_chat,sft_nem_math,sft_nem_code,sft_smol_chat,sft_smol_magpie,sft_smol_if,sft_ot3_direct,sft_agent_think,sft_hermes_direct,sftool,sftint,sftw2c,sftterm,sftot1,sftpost"
if [ ! -f "$DATA/clean/.stage4_sft_ready" ]; then
  log "fetching Stage 4 hybrid reasoning/non-reasoning + agentic SFT sources (workers=$WORKERS)..."
  python3 -m kestrel.data.prep fetch --dir "$DATA" --sft --only "$SFT_SOURCES" --scale 0.25 --workers "$WORKERS"
  touch "$DATA/clean/.stage4_sft_ready"
  log "Stage 4 text SFT corpus ready ($(du -sh "$DATA/clean" | awk '{print $1}'))"
fi

# ---- 4. Ensure Multimodal Instruction SFT vision corpus (Docmatix + FineVision SFT, no raw captions) ----
VISION_SFT_SOURCES="docmatix,fv_SynthChartNet,fv_SynthCodeNet,fv_SynthFormulaNet,fv_DoclingMatix,fv_Unichart,fv_latexformulas,fv_rendered_text,fv_aguvis-stage-1"
if [ ! -f "$DATA/vclean/.stage4_vis_ready" ]; then
  log "fetching Stage 4 multimodal SFT vision corpus (Docmatix + FineVision SFT, workers=$WORKERS)..."
  python3 -m kestrel.data.vision_prep fetch --dir "$DATA" --only docmatix --scale 0.12 --workers "$WORKERS"
  python3 -m kestrel.data.vision_prep fetch --dir "$DATA" --only fv_SynthChartNet,fv_SynthCodeNet,fv_SynthFormulaNet,fv_DoclingMatix,fv_Unichart,fv_latexformulas,fv_rendered_text,fv_aguvis-stage-1 --scale 0.05 --workers "$WORKERS"
  log "deduplicating Stage 4 vision SFT images..."
  python3 -m kestrel.data.vision_prep dedup --dir "$DATA"
  rm -rf "$DATA/vraw"
  touch "$DATA/vclean/.stage4_vis_ready"
  log "Stage 4 vision SFT corpus ready ($(du -sh "$DATA/vclean" | awk '{print $1}'))"
fi

# ---- 5. Background HF sync every 25 min ----
(
  while true; do
    sleep 1500
    sync_run "$STAGE4"
  done
) &
SYNC_PID=$!
cleanup() {
  kill "$SYNC_PID" 2>/dev/null || true
  sync_run "$STAGE4"
}
trap cleanup EXIT

if [ "$VRAM_GB" -ge 70 ]; then
  MICRO=8
  ACT_CKPT_FLAG=()
elif [ "$VRAM_GB" -ge 20 ]; then
  MICRO=2
  ACT_CKPT_FLAG=(--act-ckpt)
else
  MICRO=1
  ACT_CKPT_FLAG=(--act-ckpt)
fi

# ---- 6. Stage 4 Hybrid Multimodal + Reasoning/Non-Reasoning + Agentic SFT ----
if grep -q '"event": "done"' "$RUNS/$STAGE4/log.jsonl" 2>/dev/null; then
  log "$STAGE4 already done, skipping"
else
  log "$STAGE4 start (micro=$MICRO, total=$TOTAL_TOKENS, vision_frac=0.30, sft_replay_frac=0.05, lr=5e-5 -> 0)"
  python3 -m kestrel.training.train \
    --name "$STAGE4" \
    --out "$RUNS/$STAGE4" \
    --init-from "$RUNS/$INIT_RUN/ckpt.pt" \
    --d-model 768 --heads 12 --kv 4 \
    --prelude 3 --recur 6 --coda 3 --full-attn-every 3 \
    --fixed-k 4 --bptt 4 --inject add --eval-k 4 \
    --seq 4096 --window 1024 --rope-full 500000 \
    --yarn 64 --yarn-orig 4096 \
    --docs --long-frac 0.15 "${ACT_CKPT_FLAG[@]}" \
    --vision siglip2 --vision-data "$DATA/vclean" \
    --vision-sources "$VISION_SFT_SOURCES" \
    --vision-assistant-only --vision-frac 0.30 \
    --sft-data "$DATA/clean" --sft-sources "$SFT_SOURCES" \
    --sft-replay-frac 0.05 \
    --tokenizer "$DATA/tokenizer.json" \
    --mix "$REPO_ROOT/configs/mix.json" --tokens "$DATA/tokens" \
    --bench-dir "$DATA/bench" \
    --batch 128 --micro "$MICRO" --total-tokens "$TOTAL_TOKENS" \
    --lr 5e-5 --min-lr-frac 0.0 --warmup 50 --decay 0.50 \
    --wd 0.05 --clip 1.0 \
    --eval-every 250 --bench-every 500 --ckpt-every 150 \
    2>&1 | tee -a "$RUNS/$STAGE4/stdout.log"
  sync_run "$STAGE4"
  log "$STAGE4 done"
fi

# ---- 7. Full-Split Post-SFT Evaluation Suite (zero subsets: GSM8K efforts + When2Call + 4x VQA) ----
if [ ! -f "$RUNS/$STAGE4/post_sft_eval.json" ] && [ -f "$RUNS/$STAGE4/ckpt.pt" ]; then
  log "$STAGE4 running FULL post-SFT eval suite (GSM8K 1,319 x 4 efforts + When2Call + 4x VQA)..."
  python3 -m kestrel.eval.post_sft_eval \
    --ckpt "$RUNS/$STAGE4/ckpt.pt" \
    --tokenizer "$DATA/tokenizer.json" \
    --out "$RUNS/$STAGE4/post_sft_eval.json" \
    --gsm8k-n 0 --when2call-n 0 --vqa-n 0 \
    2>&1 | tee -a "$RUNS/$STAGE4/post_sft_eval.log" || true
  sync_run "$STAGE4"
  log "$STAGE4 post-SFT eval done"
fi

# ---- 8. Full-Split Peer Comparison Suite (33,890 8-task items + full SmolVLM-256M VQA) ----
if [ ! -f "$RUNS/$STAGE4/compare_baselines.json" ] && [ -f "$RUNS/$STAGE4/ckpt.pt" ]; then
  log "$STAGE4 running FULL peer baseline comparison (Kestrel vs GPT-2/Pythia/SmolLM2/Qwen3/SmolLM3/SmolVLM)..."
  python3 -m kestrel.eval.compare_baselines \
    --kestrel-ckpt "$RUNS/$STAGE4/ckpt.pt" \
    --kestrel-tok "$DATA/tokenizer.json" \
    --bench-dir "$DATA/bench" \
    --out "$RUNS/$STAGE4/compare_baselines.json" \
    2>&1 | tee -a "$RUNS/$STAGE4/compare_baselines.log" || true
  sync_run "$STAGE4"
  log "$STAGE4 peer comparison done"
fi

log "M4 Stage 4 (Multimodal + Hybrid Reasoning/Agentic SFT) done"
