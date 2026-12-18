#!/bin/bash
#SBATCH -A uppmax2026-1-95
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 3
#SBATCH --mem=32G
#SBATCH -t 05:00:00
#SBATCH -J lrmt_conf_ext
#SBATCH -o slurm/logs/%x_%A_%a.out
#SBATCH -e slurm/logs/%x_%A_%a.err
#
# Optional out-of-sample Nordic/Baltic validation (0=fao_Latn, 1=ltg_Latn).
# Submit: sbatch --array=0-1 slurm/09_conf_external_array.sh

# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
print_job_header

MODEL="${MODEL:-qwen3-8b}"
TGT="${TGT:-cmn_Hans}"
K_LIST="${K_LIST:-5 20 50}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if (( TASK_ID < 0 || TASK_ID >= ${#EXTERNAL_LANGS[@]} )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=${TASK_ID} out of range (0..$(( ${#EXTERNAL_LANGS[@]} - 1 )))" >&2
    exit 1
fi
SRC="${EXTERNAL_LANGS[$TASK_ID]}"

echo "[1/4] Computing indicators and k=0 (dev & devtest) for ${SRC} (${MODEL} -> ${TGT})..."
activate_infer
python scripts/tokenizer_parity.py --models "${MODEL}" --langs "${SRC}"
python scripts/info_parity.py --models "${MODEL}" --langs "${SRC}"
python scripts/cond_info_gain.py --models "${MODEL}" --langs "${SRC}" --tgts "${TGT}"
python scripts/run_icl.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}" --split dev --k 0
python scripts/run_icl.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}" --split devtest --k 0

echo "[2/4] Running ICL for ${SRC} (${MODEL} -> ${TGT}, k=[${K_LIST}])..."
# shellcheck disable=SC2086
if [[ -n "${POOLS:-}" ]]; then
    python scripts/run_icl.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}" --k ${K_LIST} --pools ${POOLS}
else
    python scripts/run_icl.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}" --k ${K_LIST}
fi
deactivate

echo "[3/4] Training QLoRA adapters for ${SRC} (${MODEL} -> ${TGT})..."
activate_train
# shellcheck disable=SC2086
if [[ -n "${POOLS:-}" ]]; then
    python scripts/train_lora.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}" --pools ${POOLS}
else
    python scripts/train_lora.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}"
fi
deactivate

echo "[4/4] Running vLLM LoRA inference for ${SRC} (${MODEL} -> ${TGT})..."
activate_infer
# shellcheck disable=SC2086
if [[ -n "${POOLS:-}" ]]; then
    python scripts/run_lora.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}" --pools ${POOLS}
else
    python scripts/run_lora.py --model "${MODEL}" --langs "${SRC}" --tgt "${TGT}"
fi
deactivate

echo "Finished external validation runs for ${SRC} at $(date '+%Y-%m-%d %H:%M:%S')"
