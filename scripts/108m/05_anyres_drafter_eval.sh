#!/usr/bin/env bash
# Kestrel Post-Stage-4 Upgrades & 100% Full-Split Benchmark Pipeline (RunPod Blackwell 98GB)
#
# Runs sequentially right after M4_108M_stage4_sft hits step 953 ("event": "done"):
#   1. Stage 4b AnyRes Dynamic Multi-Tile High-Res Vision Polish (0.06B tok, ~114 steps, --anyres-tiles 4)
#   2. k=1 Self-Speculative LoRA Drafter Distillation (~2.9M params, 400 steps) + Speculative Benchmark
#   3. 100% Full-Split post_sft_eval (4-effort GSM8K 1,319x4 + full When2Call + full 11,937 AnyRes VQA)
#   4. 100% Full-Split compare_baselines (33,890-item 8-task suite + SmolVLM-256M-Instruct 11,937 VQA)
#   5. Sync ALL final artifacts to Hugging Face
set -euo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=4

WORK_ROOT="/workspace"
REPO="${WORK_ROOT}/kestrel_repo"
DATA="${WORK_ROOT}/data"
RUNS="${WORK_ROOT}/runs"
S4_DIR="${RUNS}/M4_108M_stage4_sft"
ANYRES_DIR="${RUNS}/M4_108M_stage4b_anyres"
LOG="${RUNS}/post_stage4_upgrades.log"

cd "${REPO}"
export PYTHONPATH="${REPO}"
if [ -f "${REPO}/.env" ]; then
  set -a; source "${REPO}/.env"; set +a
fi

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "${LOG}"; }

log "=== [1/5] Stage 4b AnyRes Dynamic Multi-Tile Vision Polish (--anyres-tiles 4) ==="
if [ ! -f "${ANYRES_DIR}/ckpt.pt" ] || ! grep -q '"event": "done"' "${ANYRES_DIR}/log.jsonl" 2>/dev/null; then
  # Focus on dense OCR, charts, formulas, UI, and multi-page docs with 35% ChatMix/text replay
  python3 -m kestrel.training.train \
    --name M4_108M_stage4b_anyres \
    --out "${ANYRES_DIR}" \
    --init-from "${S4_DIR}/ckpt.pt" \
    --d-model 768 --heads 12 --kv 4 --prelude 3 --recur 6 --coda 3 \
    --full-attn-every 3 --fixed-k 4 --bptt 4 --inject add --eval-k 4 \
    --seq 4096 --window 1024 --rope-full 500000 --yarn 64 --yarn-orig 4096 \
    --docs --long-frac 0.10 \
    --vision siglip2 --vision-data "${DATA}/vclean" \
    --vision-sources docmatix,fv_SynthChartNet,fv_SynthCodeNet,fv_SynthFormulaNet,fv_DoclingMatix,fv_Unichart,fv_latexformulas,fv_rendered_text,fv_aguvis-stage-1 \
    --vision-assistant-only --anyres-tiles 4 --vision-frac 0.65 \
    --sft-data "${DATA}/clean" \
    --sft-sources sft_smol_think,sft_smol_sys_think,sft_mt_if_think,sft_ot3_think,sft_s1k_think,sft_nem_chat,sft_nem_math,sft_nem_code,sft_smol_chat,sft_smol_magpie,sft_smol_if,sft_ot3_direct,sft_agent_think,sft_hermes_direct,sftool,sftint,sftw2c,sftterm,sftot1,sftpost \
    --sft-replay-frac 0.05 \
    --tokenizer "${DATA}/tokenizer.json" --mix "${REPO}/configs/mix.json" \
    --tokens "${DATA}/tokens" --bench-dir "${DATA}/bench" \
    --batch 128 --micro 4 --total-tokens 0.06e9 \
    --lr 1.5e-5 --min-lr-frac 0.0 --warmup 15 --decay 0.60 --wd 0.05 --clip 1.0 \
    --eval-every 60 --bench-every 114 --ckpt-every 60 \
    2>&1 | tee -a "${ANYRES_DIR}.out"
fi

FINAL_CKPT="${ANYRES_DIR}/ckpt.pt"
log "Final Kestrel checkpoint: ${FINAL_CKPT}"

log "=== [2/5] k=1 Self-Speculative LoRA Drafter Distillation + Benchmark ==="
if [ ! -f "${ANYRES_DIR}/drafter_bench.json" ]; then
  python3 -m kestrel.training.train_drafter \
    --ckpt "${FINAL_CKPT}" \
    --tokenizer "${DATA}/tokenizer.json" \
    --sft-data "${DATA}/clean" \
    --tokens "${DATA}/tokens" \
    --mix "${REPO}/configs/mix.json" \
    --out-dir "${ANYRES_DIR}" \
    --rank 16 --alpha 32.0 --steps 400 --batch 32 --micro 4 --seq 2048 --lr 3e-4 \
    2>&1 | tee -a "${ANYRES_DIR}/drafter.out"
fi

log "=== [3/5] 100% Full-Split post_sft_eval (GSM8K 4-effort + When2Call + AnyRes 4x VQA) ==="
python3 -m kestrel.eval.post_sft_eval \
  --ckpt "${FINAL_CKPT}" \
  --tokenizer "${DATA}/tokenizer.json" \
  --out "${ANYRES_DIR}/post_sft_eval.json" \
  --k 4 --anyres-tiles 4 --gsm8k-n 0 --when2call-n 0 --vqa-n 0 \
  2>&1 | tee -a "${ANYRES_DIR}/post_sft_eval.out"

log "=== [4/5] 100% Full-Split Peer Comparison (33,890 8-task + SmolVLM-256M 11,937 VQA) ==="
python3 -m kestrel.eval.compare_baselines \
  --kestrel-ckpt "${FINAL_CKPT}" \
  --kestrel-tok "${DATA}/tokenizer.json" \
  --bench-dir "${DATA}/bench" \
  --out "${ANYRES_DIR}/compare_baselines.json" \
  2>&1 | tee -a "${ANYRES_DIR}/compare_baselines.out"

log "=== [5/5] Syncing Stage 4 + Stage 4b AnyRes + Drafter + Full-Split Evals to HF ==="
python3 - <<'PY'
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo = os.environ.get("HF_BACKUP_REPO", "")
if not repo:
    raise SystemExit("Set HF_BACKUP_REPO to your Hugging Face repo (e.g. your-user/kestrel-runs)")
for folder, remote in [
    ("/workspace/runs/M4_108M_stage4_sft", "looped-slm/m4-108m/runs/M4_108M_stage4_sft"),
    ("/workspace/runs/M4_108M_stage4b_anyres", "looped-slm/m4-108m/runs/M4_108M_stage4b_anyres"),
]:
    if os.path.isdir(folder):
        api.upload_folder(
            folder_path=folder,
            repo_id=repo,
            repo_type="model",
            path_in_repo=remote,
            ignore_patterns=["*.tmp"],
        )
        print(f"synced {folder} -> {remote}", flush=True)
PY
log "=== ALL POST-STAGE-4 UPGRADES AND FULL-SPLIT BENCHMARKS COMPLETE ==="
