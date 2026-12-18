#!/bin/bash
#SBATCH -A uppmax2026-1-95
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 3
#SBATCH --mem=32G
#SBATCH -t 02:30:00
#SBATCH -J lrmt_conf_comet
#SBATCH -o slurm/logs/%x_%j.out
#SBATCH -e slurm/logs/%x_%j.err
#
# Neural semantic MT evaluation (COMET) across existing translation outputs.

# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
print_job_header
activate_comet

COMET_MODEL="${COMET_MODEL:-Unbabel/wmt22-comet-da}"
SCOPE="${SCOPE:-primary}"
BATCH_SIZE="${BATCH_SIZE:-128}"

echo "[1/2] Running COMET (${COMET_MODEL}, scope=${SCOPE})..."
python scripts/score_comet.py \
    --comet-model "${COMET_MODEL}" \
    --scope "${SCOPE}" \
    --batch-size "${BATCH_SIZE}" \
    --gpus 1

echo "[2/2] Refreshing analysis tables and plots..."
python analysis/run_all.py

echo "Finished COMET scoring at $(date '+%Y-%m-%d %H:%M:%S')"
