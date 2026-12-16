#!/usr/bin/env bash
# colab_m4_stage2_128k.sh — Resumable single-GPU Colab Stage 2 (128K Long-Context Extension) for M4-108M:
#   Stage 2a: 16K  (seq=16384,  YaRN s=4,  1.0B tok, lr 3e-4 -> 9e-5)
#   Stage 2b: 64K  (seq=65536,  YaRN s=16, 0.8B tok, lr 1.5e-4 -> 4.5e-5)
#   Stage 2c: 128K (seq=131072, YaRN s=32, 0.7B tok, lr 8e-5 -> 0)
#   Eval:     longeval.py (RULER NIAH + VT + HELMET JSON-KV across 4K, 16K, 64K, 128K)
#
# Uses FlexAttention document masking (--docs, 40% long / 60% short anneal replay) + --act-ckpt.
# Auto-squashes HF git history periodically so intermediate checkpoints never exhaust HF storage.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

REPO="${HF_BACKUP_REPO:?Set HF_BACKUP_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)}"
PREFIX="looped-slm/m4-108m"
DATA="/content/data"
RUNS="/content/runs"
LONG_SCALE="${LONG_SCALE:-0.35}"
export HF_XET_HIGH_PERFORMANCE=1

mkdir -p "$DATA" "$RUNS"
log() { echo "$(date -u +%H:%M) $*" | tee -a "$RUNS/queue_stage2.log"; }

pip -q install -U datasets huggingface_hub tokenizers pyarrow zstandard

python3 - <<'PY'
import torch
print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
PY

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
  local name="$1"
  [ -d "$RUNS/$name" ] || return 0
  squash_hf
  hf upload "$REPO" "$RUNS/$name" "$PREFIX/runs/$name" --exclude "*.tmp" >/dev/null 2>&1 || true
  hf upload "$REPO" "$RUNS/queue_stage2.log" "$PREFIX/runs/queue_stage2.log" >/dev/null 2>&1 || true
}

# ---- 1. Pull Stage 1 base data + bench + tokenizer from HF ----
if [ ! -f "$DATA/tokens/index.json" ] || [ ! -f "$DATA/tokenizer.json" ]; then
  log "pulling Stage 1 tokenized dataset + bench from HF ($PREFIX/data)..."
  hf download "$REPO" --include "$PREFIX/data/**" --local-dir /content/_hf_dl
  rsync -a "/content/_hf_dl/$PREFIX/data/" "$DATA/"
  rm -rf /content/_hf_dl
  log "pulled Stage 1 data from HF"
fi

# ---- 2. Pull or build Stage 2 long-context tokenized data (10 prep.LONG direct sources) ----
if [ ! -f "$DATA/tokens_long/index.json" ]; then
  log "checking HF for existing $PREFIX/data_long/tokens_long..."
  if hf download "$REPO" "$PREFIX/data_long/tokens_long/index.json" --local-dir /content/_hf_chk >/dev/null 2>&1; then
    log "pulling tokenized long-context data from HF ($PREFIX/data_long)..."
    hf download "$REPO" --include "$PREFIX/data_long/**" --local-dir /content/_hf_dl_long
    rsync -a "/content/_hf_dl_long/$PREFIX/data_long/" "$DATA/"
    rm -rf /content/_hf_dl_long /content/_hf_chk
    log "pulled long-context data from HF"
  else
    rm -rf /content/_hf_chk
    log "long-context data prep start (scale=$LONG_SCALE)"
    # Pre-build pg19_ids.json once before parallel fetch workers start
    python3 - "$DATA" <<'PY'
import json, re, sys
from pathlib import Path
from datasets import load_dataset
p = Path(sys.argv[1]) / "pg19_ids.json"
if not p.exists():
    ids = {m.group(1) for sp in ("validation", "test") for u in load_dataset("emozilla/pg19", split=sp)["url"]
           if (m := re.search(r"/(\d+)", u))}
    json.dump(sorted(ids), open(p, "w"))
    print(f"pg19_ids.json ready ({len(ids)} eval books)", flush=True)
PY

    # Fetch all 10 direct LONG sources in parallel (4 concurrent sources x 3 workers)
    python3 -c "from kestrel.data import prep; print('\n'.join(n for n in prep.SOURCES if n in prep.LONG and 'build' not in prep.SOURCES[n]))" \
      | xargs -P 4 -I {} bash -c 'python3 -m kestrel.data.prep fetch --dir "'"$DATA"'" --long --scale "'"$LONG_SCALE"'" --workers 3 --only "{}" || echo "WARN: long fetch {} failed" >> "'"$RUNS/queue_stage2.log"'"'

    python3 -m kestrel.data.prep dedup --dir "$DATA" --workers 12
    python3 -m kestrel.data.prep tokenize --dir "$DATA" --scale "$LONG_SCALE" --workers 12 --out-name tokens_long
    rm -rf "$DATA/clean" "$DATA/raw"

    log "uploading tokens_long to HF ($PREFIX/data_long/tokens_long)..."
    squash_hf
    hf upload "$REPO" "$DATA/tokens_long" "$PREFIX/data_long/tokens_long" --exclude "*.tmp"
    log "long-context data prep done & uploaded to HF"
  fi
fi

# Merge tokens_long shards + index.json into $DATA/tokens (idempotent)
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
            try:
                d_p.hardlink_to(s_p)
            except Exception:
                shutil.copy2(s_p, d_p)
    base_idx[src] = files
json.dump(dict(sorted(base_idx.items())), open(d / "tokens" / "index.json", "w"), indent=1)
long_toks = sum(sum(v.values()) for v in long_idx.values())
print(f"Merged {len(long_idx)} long sources ({long_toks/1e9:.2f}B tokens) into tokens/index.json (total {len(base_idx)} sources)", flush=True)
PY

# ---- 3. Pull Stage 1 final checkpoint (step 34,332) + any existing Stage 2 runs from HF ----
mkdir -p "$RUNS/M4_108M_stage1"
if [ ! -f "$RUNS/M4_108M_stage1/ckpt.pt" ]; then
  log "pulling Stage 1 final ckpt.pt from HF..."
  hf download "$REPO" "$PREFIX/runs/M4_108M_stage1/ckpt.pt" --local-dir /content/_hf_s1
  mv "/content/_hf_s1/$PREFIX/runs/M4_108M_stage1/ckpt.pt" "$RUNS/M4_108M_stage1/ckpt.pt"
  rm -rf /content/_hf_s1
  python3 -c "import torch; st=torch.load('$RUNS/M4_108M_stage1/ckpt.pt', map_location='cpu', weights_only=False)['step']; assert st == 34332, f'Expected step 34332, got {st}'; print('Verified Stage 1 ckpt step:', st)"
  log "pulled & verified Stage 1 final ckpt.pt (step 34332)"
fi

for R in M4_108M_stage2a_16k M4_108M_stage2b_64k M4_108M_stage2c_128k; do
  mkdir -p "$RUNS/$R"
  if [ ! -f "$RUNS/$R/ckpt.pt" ] && [ ! -f "$RUNS/$R/log.jsonl" ]; then
    if hf download "$REPO" --include "$PREFIX/runs/$R/**" --local-dir "/content/_hf_$R" >/dev/null 2>&1; then
      if [ -d "/content/_hf_$R/$PREFIX/runs/$R" ]; then
        rsync -a "/content/_hf_$R/$PREFIX/runs/$R/" "$RUNS/$R/"
        log "restored $R from HF"
      fi
      rm -rf "/content/_hf_$R"
    fi
  fi
done

# ---- 4. Background HF sync every 25 min (with auto-squash) ----
ACTIVE_RUN_FILE="/content/runs/.active_stage2_run"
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

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1e9))")
if [ "$VRAM_GB" -ge 70 ]; then
  MICRO_16K=4; MICRO_64K=2; MICRO_128K=1
else
  MICRO_16K=2; MICRO_64K=1; MICRO_128K=1
fi

run_stage() {
  local NAME="$1" INIT="$2" SEQ="$3" BATCH="$4" MICRO="$5" YARN="$6" TOKENS="$7" LR="$8" MINLR="$9" WARMUP="${10}" DECAY="${11}" EVAL_EV="${12}" BENCH_EV="${13}" CKPT_EV="${14}"
  if grep -q '"event": "done"' "$RUNS/$NAME/log.jsonl" 2>/dev/null; then
    log "$NAME already done, skipping"
    return 0
  fi
  echo "$NAME" > "$ACTIVE_RUN_FILE"
  log "$NAME start (seq=$SEQ, yarn=$YARN, batch=$BATCH, micro=$MICRO, tok=$TOKENS, lr=$LR, VRAM=${VRAM_GB}GB)"
  python3 -m kestrel.training.train \
    --name "$NAME" \
    --tokens "$DATA/tokens" \
    --out "$RUNS/$NAME" \
    --mix "$REPO_ROOT/configs/mix.json" \
    --init-from "$INIT" \
    --d-model 768 --heads 12 --kv 4 \
    --prelude 3 --recur 6 --coda 3 --full-attn-every 3 \
    --fixed-k 4 --bptt 4 --inject add --eval-k 4 \
    --seq "$SEQ" --window 1024 --rope-full 500000 \
    --yarn "$YARN" --yarn-orig 4096 \
    --docs --long-frac 0.4 --act-ckpt \
    --batch "$BATCH" --micro "$MICRO" --total-tokens "$TOKENS" \
    --lr "$LR" --min-lr-frac "$MINLR" --warmup "$WARMUP" --decay "$DECAY" \
    --wd 0.1 --clip 1.0 \
    --eval-every "$EVAL_EV" --bench-every "$BENCH_EV" --ckpt-every "$CKPT_EV" \
    --bench-dir "$DATA/bench" \
    2>&1 | tee -a "$RUNS/$NAME/stdout.log"
  log "$NAME done"
  sync_run "$NAME"
}

# ---- 5. Run Stage 2a (16K) -> Stage 2b (64K) -> Stage 2c (128K) ----
run_stage M4_108M_stage2a_16k  "$RUNS/M4_108M_stage1/ckpt.pt"       16384  32 "$MICRO_16K"  4  1.0e9 3e-4   0.3 100 0.25 500 1000 250
run_stage M4_108M_stage2b_64k  "$RUNS/M4_108M_stage2a_16k/ckpt.pt"  65536   8 "$MICRO_64K"  16 0.8e9 1.5e-4 0.3  80 0.25 500 1000 250
run_stage M4_108M_stage2c_128k "$RUNS/M4_108M_stage2b_64k/ckpt.pt"  131072  4 "$MICRO_128K" 32 0.7e9 8e-5   0.0  60 0.30 400  700 200

# ---- 6. Long-Context Verification (longeval.py: RULER NIAH + VT + HELMET JSON-KV @ 4K..128K) ----
if [ ! -f "$RUNS/M4_108M_stage2c_128k/longeval_128k.json" ]; then
  log "building longeval prompts (4K, 16K, 64K, 128K; n=20)..."
  python3 -m kestrel.eval.longeval build \
    --tok "$DATA/tokenizer.json" \
    --out "$DATA/longeval" \
    --lengths 4096,16384,65536,131072 \
    --n 20
  log "running longeval on Stage 2c 128K checkpoint (k=4)..."
  python3 -m kestrel.eval.longeval run \
    --ckpt "$RUNS/M4_108M_stage2c_128k/ckpt.pt" \
    --tok "$DATA/tokenizer.json" \
    --data "$DATA/longeval" \
    --out "$RUNS/M4_108M_stage2c_128k/longeval_128k.json" \
    --k 4 \
    --lengths 4096,16384,65536,131072 \
    --tasks ruler_niah_single_1,ruler_niah_single_2,ruler_niah_single_3,ruler_niah_multikey_1,ruler_vt,helmet_json_kv \
    --n 20 \
    2>&1 | tee -a "$RUNS/M4_108M_stage2c_128k/longeval.log"
  log "longeval done"
  sync_run M4_108M_stage2c_128k
fi

log "M4 Stage 2 (128K) done"
