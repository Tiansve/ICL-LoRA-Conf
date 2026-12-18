#!/bin/bash
#SBATCH -A uppmax2026-1-95
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 3
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -J lrmt_conf_ind
#SBATCH -o slurm/logs/%x_%j.out
#SBATCH -e slurm/logs/%x_%j.err
#
# Incremental indicators: leak-free dev-split zero-shot (k=0), generation-free
# Conditional Information Gain (IG), and CPU retrieval overlap.

# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
print_job_header
activate_infer

echo "[1/4] Running leak-free dev-split Zero-Shot (k=0) and Llama English devtest k=0..."
python scripts/run_icl.py --model qwen3-8b --langs all-with-external --tgt cmn_Hans --split dev --k 0
python scripts/run_icl.py --model llama3.1-8b --langs all-with-external --tgt cmn_Hans --split dev --k 0
python scripts/run_icl.py --model qwen3-8b --langs all-with-external --tgt eng_Latn --split dev --k 0
python scripts/run_icl.py --model llama3.1-8b --langs all-with-external --tgt eng_Latn --split dev --k 0
python scripts/run_icl.py --model llama3.1-8b --langs all-with-external --tgt eng_Latn --split devtest --k 0

echo "[2/4] Computing Conditional Information Gain on dev (one process per model to release vLLM VRAM)..."
python scripts/cond_info_gain.py --models qwen3-8b --langs all --split dev
python scripts/cond_info_gain.py --models llama3.1-8b --langs all --split dev

echo "[3/4] Computing BM25 / character 3-gram retrieval overlap on dev..."
python scripts/retrieval_overlap.py --langs all

echo "[4/4] Updating indicators/zeroshot_dev.csv and scores..."
python scripts/score.py

echo "Finished incremental indicators at $(date '+%Y-%m-%d %H:%M:%S')"
