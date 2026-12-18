#!/bin/bash
#SBATCH -A uppmax2026-1-95
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 3
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -J lrmt_llama_en_batch
#SBATCH -o slurm/logs/%x_%A_%a.out
#SBATCH -e slurm/logs/%x_%A_%a.err
#
# Batched Llama-3.1-8B English control: splits 12 source languages into 4 merged
# GPU jobs (--array=0-3, 3 languages per job), running ICL + QLoRA train + LoRA
# inference per shard instead of 24 separate single-language jobs.
#
# Usage:
#   sbatch -A uppmax2026-1-95 --gpus=l40s:1 --array=0-3 slurm/10_llama_en_batched.sh

# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
print_job_header

MODEL="${MODEL:-llama3.1-8b}"
TGT="${TGT:-eng_Latn}"
K_LIST="${K_LIST:-5 20 50}"
CHUNK_SIZE="${CHUNK_SIZE:-3}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

START=$(( TASK_ID * CHUNK_SIZE ))
if (( START < 0 || START >= ${#SOURCE_LANGS[@]} )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=${TASK_ID} out of range for ${#SOURCE_LANGS[@]} languages (chunk=${CHUNK_SIZE})." >&2
    exit 1
fi

LANG_SLICE=("${SOURCE_LANGS[@]:${START}:${CHUNK_SIZE}}")
echo "Running batched ${MODEL} -> ${TGT} shard ${TASK_ID}: langs=(${LANG_SLICE[*]}) k=[${K_LIST}] pools=[${POOLS:-all}]"

echo "[1/3] Running ICL for (${LANG_SLICE[*]})..."
activate_infer
# shellcheck disable=SC2086
if [[ -n "${POOLS:-}" ]]; then
    python scripts/run_icl.py --model "${MODEL}" --langs "${LANG_SLICE[@]}" --tgt "${TGT}" --k ${K_LIST} --pools ${POOLS}
else
    python scripts/run_icl.py --model "${MODEL}" --langs "${LANG_SLICE[@]}" --tgt "${TGT}" --k ${K_LIST}
fi
deactivate

echo "[2/3] Training QLoRA adapters for (${LANG_SLICE[*]})..."
activate_train
# shellcheck disable=SC2086
if [[ -n "${POOLS:-}" ]]; then
    python scripts/train_lora.py --model "${MODEL}" --langs "${LANG_SLICE[@]}" --tgt "${TGT}" --pools ${POOLS}
else
    python scripts/train_lora.py --model "${MODEL}" --langs "${LANG_SLICE[@]}" --tgt "${TGT}"
fi
deactivate

echo "[3/3] Running vLLM inference for trained adapters (${LANG_SLICE[*]})..."
activate_infer
# shellcheck disable=SC2086
if [[ -n "${POOLS:-}" ]]; then
    python scripts/run_lora.py --model "${MODEL}" --langs "${LANG_SLICE[@]}" --tgt "${TGT}" --pools ${POOLS}
else
    python scripts/run_lora.py --model "${MODEL}" --langs "${LANG_SLICE[@]}" --tgt "${TGT}"
fi
deactivate

echo "Finished batched shard ${TASK_ID} (${LANG_SLICE[*]}) at $(date '+%Y-%m-%d %H:%M:%S')"
