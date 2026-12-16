#!/usr/bin/env bash
# colab_m4_108m.sh — Resumable single-GPU Colab full training for M4-108M (128K-ready):
#   Stage 1: 107.8M unique params (d=768, 3+6+3, full_attn_every=3 -> 30 eff. layers at fixed k=4),
#            18B tokens @ seq=4096, window=1024, rope_full=500K, WSD pretrain->anneal (mix.json).
#
# Re-running this script on a fresh Colab session automatically pulls data + ckpt.pt from HF and
# resumes bit-exact from the last checkpoint!
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

REPO="${HF_BACKUP_REPO:?Set HF_BACKUP_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)}"
PREFIX="looped-slm/m4-108m"
M3D_PREFIX="looped-slm/m3d-g4"
RUN_NAME="M4_108M_stage1"
DATA="/content/data"
RUNS="/content/runs"
SCALE="0.30"
export HF_HUB_ENABLE_HF_TRANSFER=1

mkdir -p "$DATA" "$RUNS/$RUN_NAME"
log() { echo "$(date -u +%H:%M) $*" | tee -a "$RUNS/queue.log"; }

pip -q install -U datasets huggingface_hub hf_transfer tokenizers pyarrow zstandard

python3 - <<'PY'
import torch
print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
PY

# ---- 1. Data + Bench (resume from HF if already built, else prep --scale 0.30) ----
if [ ! -f "$DATA/tokens/index.json" ] || [ ! -f "$DATA/tokenizer.json" ]; then
  log "checking HF for existing $PREFIX/data..."
  if hf download "$REPO" "$PREFIX/data/tokens/index.json" --local-dir /content/_hf_chk >/dev/null 2>&1; then
    log "pulling tokenized dataset + bench from HF ($PREFIX/data)..."
    hf download "$REPO" --include "$PREFIX/data/**" --local-dir /content/_hf_dl
    rsync -a "/content/_hf_dl/$PREFIX/data/" "$DATA/"
    rm -rf /content/_hf_dl /content/_hf_chk
    log "pulled data from HF"
  else
    rm -rf /content/_hf_chk
    log "prep start (scale=$SCALE, pretrain + anneal)"
    # Reuse verified tokenizer.json, evalgrams.npy, and bench/ from M3d data.tar if missing
    if [ ! -f "$DATA/tokenizer.json" ] || [ ! -f "$DATA/evalgrams.npy" ] || [ ! -d "$DATA/bench" ]; then
      log "reusing tokenizer.json, evalgrams.npy, and bench/ from $M3D_PREFIX/data.tar..."
      if hf download "$REPO" "$M3D_PREFIX/data.tar" --local-dir /content/_m3d; then
        tar -xf "/content/_m3d/$M3D_PREFIX/data.tar" -C "$DATA" tokenizer.json evalgrams.npy bench 2>/dev/null || true
        rm -rf /content/_m3d
      fi
    fi
    [ -f "$DATA/evalgrams.npy" ] || python3 -m kestrel.data.prep evalgrams --dir "$DATA"
    [ -d "$DATA/bench" ] || python3 -m kestrel.eval.benchmarks build --out "$DATA/bench" --n 500

    # Parallel fetch across all pretrain + anneal sources (4 concurrent sources x 3 workers = 12 CPUs)
    # Tolerate individual optional anneal repo errors while logging them clearly.
    python3 -c "from kestrel.data import prep; print('\n'.join(n for n in prep.SOURCES if n not in prep.LONG and n not in prep.SFT and 'build' not in prep.SOURCES[n]))" \
      | xargs -P 4 -I {} bash -c 'python3 -m kestrel.data.prep fetch --dir "'"$DATA"'" --scale "'"$SCALE"'" --workers 3 --only "{}" || echo "WARN: fetch {} failed" >> "'"$RUNS/queue.log"'"'

    python3 -m kestrel.data.prep dedup --dir "$DATA" --workers 12
    [ -f "$DATA/tokenizer.json" ] || python3 -m kestrel.data.prep tokenizer --dir "$DATA" --chars 1e9
    python3 -m kestrel.data.prep tokenize --dir "$DATA" --scale "$SCALE" --workers 12

    # Free raw/clean parquet (~100 GB) now that uint16 shards are built
    rm -rf "$DATA/clean" "$DATA/raw"
    log "prep tokenize done; uploading sharded dataset to HF ($PREFIX/data)..."
    hf upload "$REPO" "$DATA" "$PREFIX/data" --exclude "clean/**" --exclude "raw/**" --exclude "*.tmp"
    log "prep done, data + bench on HF"
  fi
fi

# ---- 2. Pull any existing Stage 1 checkpoint/logs from HF for seamless multi-session resume ----
if [ ! -f "$RUNS/$RUN_NAME/ckpt.pt" ]; then
  log "checking HF for existing $RUN_NAME checkpoint..."
  if hf download "$REPO" --include "$PREFIX/runs/$RUN_NAME/**" --local-dir /content/_hf_run >/dev/null 2>&1; then
    if [ -d "/content/_hf_run/$PREFIX/runs/$RUN_NAME" ]; then
      rsync -a "/content/_hf_run/$PREFIX/runs/$RUN_NAME/" "$RUNS/$RUN_NAME/"
      log "restored $RUN_NAME from HF"
    fi
    rm -rf /content/_hf_run
  fi
fi

# ---- 3. Background HF sync every 15 min + final sync on exit ----
(
  while true; do
    sleep 900
    hf upload "$REPO" "$RUNS/$RUN_NAME" "$PREFIX/runs/$RUN_NAME" --exclude "*.tmp" >/dev/null 2>&1 || true
    hf upload "$REPO" "$RUNS/queue.log" "$PREFIX/runs/queue.log" >/dev/null 2>&1 || true
  done
) &
SYNC_PID=$!
cleanup() {
  kill "$SYNC_PID" 2>/dev/null || true
  hf upload "$REPO" "$RUNS/$RUN_NAME" "$PREFIX/runs/$RUN_NAME" --exclude "*.tmp" || true
  hf upload "$REPO" "$RUNS/queue.log" "$PREFIX/runs/queue.log" || true
}
trap cleanup EXIT

# ---- 4. Pick optimal micro-batch / act-ckpt for the attached GPU ----
VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1e9))")
if [ "$VRAM_GB" -ge 70 ]; then
  MICRO="${M4_MICRO:-8}"
  ACT_FLAG="${M4_ACT_CKPT:-}"
else
  MICRO="${M4_MICRO:-4}"
  ACT_FLAG="${M4_ACT_CKPT:-}"
fi

if grep -q '"event": "done"' "$RUNS/$RUN_NAME/log.jsonl" 2>/dev/null; then
  log "$RUN_NAME already done, skipping"
else
  log "$RUN_NAME start (VRAM=${VRAM_GB}GB, micro=$MICRO, act_flag='$ACT_FLAG')"
  python3 -m kestrel.training.train \
    --name "$RUN_NAME" \
    --tokens "$DATA/tokens" \
    --out "$RUNS/$RUN_NAME" \
    --mix "$REPO_ROOT/configs/mix.json" \
    --d-model 768 --heads 12 --kv 4 \
    --prelude 3 --recur 6 --coda 3 --full-attn-every 3 \
    --fixed-k 4 --bptt 4 --inject add --eval-k 4 \
    --seq 4096 --window 1024 --rope-full 500000 \
    --batch 128 --micro "$MICRO" --total-tokens 18e9 \
    --lr 2e-3 --warmup 1000 --decay 0.2 --wd 0.1 --clip 1.0 \
    --eval-every 1000 --bench-every 2500 --ckpt-every 250 \
    --bench-dir "$DATA/bench" \
    --compile $ACT_FLAG \
    2>&1 | tee -a "$RUNS/$RUN_NAME/stdout.log"
  log "$RUN_NAME done"
fi

log "M4 Stage 1 done"
