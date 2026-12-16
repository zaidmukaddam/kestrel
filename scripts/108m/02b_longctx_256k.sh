#!/usr/bin/env bash
# colab_m4_stage2d_256k.sh — Stage 2d: 256K (262,144 tokens) Context Extension on G4 Blackwell (98 GB VRAM):
#   Extends M4_108M_stage2c_128k -> M4_108M_stage2d_256k (seq=262144, YaRN s=64, 0.4B tok, lr 5e-5 -> 0)
#   Then runs longeval.py up to 262,144 tokens (RULER NIAH + VT + HELMET JSON-KV).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

REPO="${HF_BACKUP_REPO:?Set HF_BACKUP_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)}"
PREFIX="looped-slm/m4-108m"
DATA="/content/data"
RUNS="/content/runs"
NAME="M4_108M_stage2d_256k"
PREV="M4_108M_stage2c_128k"
export HF_XET_HIGH_PERFORMANCE=1

mkdir -p "$DATA" "$RUNS/$NAME" "$RUNS/$PREV"
log() { echo "$(date -u +%H:%M) $*" | tee -a "$RUNS/queue_stage2d.log"; }

pip -q install -U datasets huggingface_hub tokenizers pyarrow zstandard

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1e9))")
log "GPU VRAM=${VRAM_GB}GB"
if [ "$VRAM_GB" -lt 70 ]; then
  log "ERROR: Stage 2d (256K) requires >=70GB VRAM (G4 Blackwell); got ${VRAM_GB}GB"
  exit 1
fi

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
  squash_hf
  hf upload "$REPO" "$RUNS/$NAME" "$PREFIX/runs/$NAME" --exclude "*.tmp" >/dev/null 2>&1 || true
  hf upload "$REPO" "$RUNS/queue_stage2d.log" "$PREFIX/runs/queue_stage2d.log" >/dev/null 2>&1 || true
}

# ---- 1. Ensure base + long tokenized datasets are present & merged ----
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

# ---- 2. Ensure Stage 2c (128K) checkpoint + any existing Stage 2d state are present ----
if [ ! -f "$RUNS/$PREV/ckpt.pt" ]; then
  log "pulling $PREV ckpt.pt from HF..."
  hf download "$REPO" "$PREFIX/runs/$PREV/ckpt.pt" --local-dir /content/_hf_prev
  mv "/content/_hf_prev/$PREFIX/runs/$PREV/ckpt.pt" "$RUNS/$PREV/ckpt.pt"
  rm -rf /content/_hf_prev
fi
if [ ! -f "$RUNS/$NAME/ckpt.pt" ] && [ ! -f "$RUNS/$NAME/log.jsonl" ]; then
  if hf download "$REPO" --include "$PREFIX/runs/$NAME/**" --local-dir /content/_hf_2d >/dev/null 2>&1; then
    [ -d "/content/_hf_2d/$PREFIX/runs/$NAME" ] && rsync -a "/content/_hf_2d/$PREFIX/runs/$NAME/" "$RUNS/$NAME/"
    rm -rf /content/_hf_2d
  fi
fi

# ---- 3. Background HF sync every 25 min ----
(
  while true; do
    sleep 1500
    sync_run
  done
) &
SYNC_PID=$!
cleanup() {
  kill "$SYNC_PID" 2>/dev/null || true
  sync_run
}
trap cleanup EXIT

# ---- 4. Train Stage 2d (256K = 262,144 tokens, YaRN s=64) ----
if grep -q '"event": "done"' "$RUNS/$NAME/log.jsonl" 2>/dev/null; then
  log "$NAME already done, skipping"
else
  log "$NAME start (seq=262144, yarn=64, batch=2, micro=1, tok=0.4e9, lr=5e-5)"
  python3 -m kestrel.training.train \
    --name "$NAME" \
    --tokens "$DATA/tokens" \
    --out "$RUNS/$NAME" \
    --mix "$REPO_ROOT/configs/mix.json" \
    --init-from "$RUNS/$PREV/ckpt.pt" \
    --d-model 768 --heads 12 --kv 4 \
    --prelude 3 --recur 6 --coda 3 --full-attn-every 3 \
    --fixed-k 4 --bptt 4 --inject add --eval-k 4 \
    --seq 262144 --window 1024 --rope-full 500000 \
    --yarn 64 --yarn-orig 4096 \
    --docs --long-frac 0.5 --act-ckpt \
    --batch 2 --micro 1 --total-tokens 0.4e9 \
    --lr 5e-5 --min-lr-frac 0.0 --warmup 50 --decay 0.30 \
    --wd 0.1 --clip 1.0 \
    --eval-every 250 --bench-every 400 --ckpt-every 150 \
    --bench-dir "$DATA/bench" \
    2>&1 | tee -a "$RUNS/$NAME/stdout.log"
  log "$NAME done"
  sync_run
fi

# ---- 5. 256K Long-Context Verification (longeval.py @ 4K, 16K, 64K, 128K, 256K) ----
if [ ! -f "$RUNS/$NAME/longeval_256k.json" ]; then
  log "building longeval prompts up to 262144 (n=15)..."
  python3 -m kestrel.eval.longeval build \
    --tok "$DATA/tokenizer.json" \
    --out "$DATA/longeval" \
    --lengths 4096,16384,65536,131072,262144 \
    --n 15
  log "running longeval on Stage 2d 256K checkpoint (k=4)..."
  python3 -m kestrel.eval.longeval run \
    --ckpt "$RUNS/$NAME/ckpt.pt" \
    --tok "$DATA/tokenizer.json" \
    --data "$DATA/longeval" \
    --out "$RUNS/$NAME/longeval_256k.json" \
    --k 4 \
    --lengths 4096,16384,65536,131072,262144 \
    --tasks ruler_niah_single_1,ruler_niah_single_2,ruler_niah_single_3,ruler_niah_multikey_1,ruler_vt,helmet_json_kv \
    --n 15 \
    2>&1 | tee -a "$RUNS/$NAME/longeval.log"
  log "longeval 256k done"
  sync_run
fi

log "M4 Stage 2d (256K) done"
