#!/usr/bin/env bash
# colab_m4_stage3_vision.sh — Stage 3: SigLIP2 Vision Mid-Training (google/siglip2-base-patch16-naflex, ~86M -> ~195M VLM)
#   Starts from M4_108M_stage2d_256k (107.8M LM, 256K YaRN s=64) so 256K context RoPE geometry is preserved!
#   Sub-stage 3a: Projector Alignment (0.5B tok, --freeze-vision, --vision-frac 0.5, lr 2e-4 -> 6e-5)
#   Sub-stage 3b: Joint Vision+Text Mid-Training (2.0B tok, unfrozen SigLIP2, --vision-frac 0.3, lr 1e-4 -> 0)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

REPO="${HF_BACKUP_REPO:?Set HF_BACKUP_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)}"
PREFIX="looped-slm/m4-108m"
DATA="/content/data"
RUNS="/content/runs"
INIT_RUN="M4_108M_stage2d_256k"
STAGE3A="M4_108M_stage3a_vis_align"
STAGE3B="M4_108M_stage3b_vis_joint"
export HF_XET_HIGH_PERFORMANCE=1

mkdir -p "$DATA" "$RUNS/$INIT_RUN" "$RUNS/$STAGE3A" "$RUNS/$STAGE3B"
log() { echo "$(date -u +%H:%M) $*" | tee -a "$RUNS/queue_stage3.log"; }

pip -q install -U "transformers>=4.50" pillow datasets huggingface_hub tokenizers pyarrow zstandard

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1e9))")
log "Stage 3 start — GPU VRAM=${VRAM_GB}GB"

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
  hf upload "$REPO" "$RUNS/queue_stage3.log" "$PREFIX/runs/queue_stage3.log" >/dev/null 2>&1 || true
}

# ---- 1. Ensure Stage 1 + Stage 2 text replay datasets are present & merged ----
if [ ! -f "$DATA/tokens/index.json" ] || [ ! -f "$DATA/tokenizer.json" ]; then
  log "pulling Stage 1 base data from HF..."
  hf download "$REPO" --include "$PREFIX/data/**" --local-dir /content/_hf_dl
  rsync -a "/content/_hf_dl/$PREFIX/data/" "$DATA/"
  rm -rf /content/_hf_dl
fi
if [ ! -f "$DATA/tokens_long/index.json" ]; then
  log "pulling Stage 2 long-context data from HF..."
  hf download "$REPO" --include "$PREFIX/data_long/**" --local-dir /content/_hf_dl_long
  rsync -a "/content/_hf_dl_long/$PREFIX/data_long/" "$DATA/"
  rm -rf /content/_hf_dl_long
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
  log "building evalgrams.npy for vision decontamination..."
  python3 -m kestrel.data.prep evalgrams --dir "$DATA"
fi

# Free Stage 2 longeval prompt cache (~20GB) if present so disk has huge headroom for vision shards
if [ -d "$DATA/longeval" ]; then
  rm -rf "$DATA/longeval"
  log "freed /content/data/longeval prompt cache"
fi

# ---- 2. Pull any existing Stage 3 checkpoints from HF (+ Stage 2d init only if Stage 3a not done) ----
for R in "$STAGE3A" "$STAGE3B"; do
  if [ ! -f "$RUNS/$R/ckpt.pt" ] && [ ! -f "$RUNS/$R/log.jsonl" ]; then
    if hf download "$REPO" --include "$PREFIX/runs/$R/**" --local-dir "/content/_hf_$R" >/dev/null 2>&1; then
      [ -d "/content/_hf_$R/$PREFIX/runs/$R" ] && rsync -a "/content/_hf_$R/$PREFIX/runs/$R/" "$RUNS/$R/" && log "restored $R from HF"
      rm -rf "/content/_hf_$R"
    fi
  fi
done
if ! grep -q '"event": "done"' "$RUNS/$STAGE3A/log.jsonl" 2>/dev/null && [ ! -f "$RUNS/$INIT_RUN/ckpt.pt" ]; then
  log "pulling $INIT_RUN ckpt.pt from HF..."
  hf download "$REPO" "$PREFIX/runs/$INIT_RUN/ckpt.pt" --local-dir /content/_hf_init
  mv "/content/_hf_init/$PREFIX/runs/$INIT_RUN/ckpt.pt" "$RUNS/$INIT_RUN/ckpt.pt"
  rm -rf /content/_hf_init
fi

# ---- 3. Fetch & deduplicate curated Stage 3 vision corpus (~35-40 GB total) ----
if [ ! -f "$DATA/vclean/.stage3_ready" ]; then
  log "fetching Stage 3 vision corpus (blip3o, dcvlm, docmatix, 8 FineVision subsets)..."
  python3 -m kestrel.data.vision_prep fetch --dir "$DATA" --only blip3o --scale 0.08 --workers 6
  python3 -m kestrel.data.vision_prep fetch --dir "$DATA" --only dcvlm --scale 0.05 --workers 6
  python3 -m kestrel.data.vision_prep fetch --dir "$DATA" --only docmatix --scale 0.12 --workers 6
  python3 -m kestrel.data.vision_prep fetch --dir "$DATA" --only fv_SynthChartNet,fv_SynthCodeNet,fv_SynthFormulaNet,fv_DoclingMatix,fv_Unichart,fv_latexformulas,fv_rendered_text,fv_aguvis-stage-1 --scale 0.05 --workers 6
  log "deduplicating Stage 3 vision images (blake2b exact dedup)..."
  python3 -m kestrel.data.vision_prep dedup --dir "$DATA"
  rm -rf "$DATA/vraw"
  touch "$DATA/vclean/.stage3_ready"
  log "Stage 3 vision corpus ready ($(du -sh "$DATA/vclean" | awk '{print $1}'))"
fi

# ---- 4. Background HF sync every 25 min ----
ACTIVE_RUN_FILE="/content/runs/.active_stage3_run"
(
  while true; do
    sleep 1500
    if [ -f "$ACTIVE_RUN_FILE" ]; then
      CUR=$(cat "$ACTIVE_RUN_FILE")
      [ -n "$CUR" ] && sync_run "$CUR"
    fi
  done
) &
SYNC_PID=$!
cleanup() {
  kill "$SYNC_PID" 2>/dev/null || true
  if [ -f "$ACTIVE_RUN_FILE" ]; then
    CUR=$(cat "$ACTIVE_RUN_FILE")
    [ -n "$CUR" ] && sync_run "$CUR"
  fi
}
trap cleanup EXIT

if [ "$VRAM_GB" -ge 70 ]; then
  MICRO_3A=8; MICRO_3B=4
elif [ "$VRAM_GB" -ge 45 ]; then
  MICRO_3A=4; MICRO_3B=2
else
  MICRO_3A=2; MICRO_3B=1
fi

COMMON_MODEL=(
  --d-model 768 --heads 12 --kv 4
  --prelude 3 --recur 6 --coda 3 --full-attn-every 3
  --fixed-k 4 --bptt 4 --inject add --eval-k 4
  --seq 4096 --window 1024 --rope-full 500000
  --yarn 64 --yarn-orig 4096
  --docs --long-frac 0.15 --act-ckpt
  --vision siglip2 --vision-data "$DATA/vclean"
  --tokenizer "$DATA/tokenizer.json"
  --mix "$REPO_ROOT/configs/mix.json" --tokens "$DATA/tokens"
  --bench-dir "$DATA/bench"
  --wd 0.1 --clip 1.0
)

# ---- 5. Stage 3a: Projector Alignment (0.5B tok, frozen SigLIP2, 50% vision) ----
if grep -q '"event": "done"' "$RUNS/$STAGE3A/log.jsonl" 2>/dev/null; then
  log "$STAGE3A already done, skipping"
else
  echo "$STAGE3A" > "$ACTIVE_RUN_FILE"
  log "$STAGE3A start (SigLIP2 frozen, vision_frac=0.5, 0.5B tok, micro=$MICRO_3A, lr=2e-4 -> 6e-5)"
  python3 -m kestrel.training.train \
    --name "$STAGE3A" \
    --out "$RUNS/$STAGE3A" \
    --init-from "$RUNS/$INIT_RUN/ckpt.pt" \
    "${COMMON_MODEL[@]}" \
    --freeze-vision --vision-frac 0.5 \
    --batch 128 --micro "$MICRO_3A" --total-tokens 0.5e9 \
    --lr 2e-4 --min-lr-frac 0.3 --warmup 60 --decay 0.25 \
    --eval-every 300 --bench-every 500 --ckpt-every 250 \
    2>&1 | tee -a "$RUNS/$STAGE3A/stdout.log"
  sync_run "$STAGE3A"
  log "$STAGE3A done"
fi

# ---- 6. Stage 3b: Joint Vision + Text Mid-Training (2.0B tok, unfrozen SigLIP2, 30% vision / 70% text replay) ----
if grep -q '"event": "done"' "$RUNS/$STAGE3B/log.jsonl" 2>/dev/null; then
  log "$STAGE3B already done, skipping"
else
  echo "$STAGE3B" > "$ACTIVE_RUN_FILE"
  log "$STAGE3B start (SigLIP2 UNFROZEN, vision_frac=0.3, 2.0B tok, micro=$MICRO_3B, lr=1e-4 -> 0)"
  python3 -m kestrel.training.train \
    --name "$STAGE3B" \
    --out "$RUNS/$STAGE3B" \
    --init-from "$RUNS/$STAGE3A/ckpt.pt" \
    "${COMMON_MODEL[@]}" \
    --vision-frac 0.3 \
    --batch 128 --micro "$MICRO_3B" --total-tokens 2.0e9 \
    --lr 1e-4 --min-lr-frac 0.0 --warmup 100 --decay 0.25 \
    --eval-every 500 --bench-every 1000 --ckpt-every 400 \
    2>&1 | tee -a "$RUNS/$STAGE3B/stdout.log"
  sync_run "$STAGE3B"
  log "$STAGE3B done"
fi

log "M4 Stage 3 (SigLIP2 Vision) done"
