#!/bin/bash
#SBATCH -A uppmax2026-1-95
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 3
#SBATCH --mem=32G
#SBATCH -t 05:00:00
#SBATCH -J lrmt_conf_abl
#SBATCH -o slurm/logs/%x_%j.out
#SBATCH -e slurm/logs/%x_%j.err
#
# Cross-model symmetry ablations:
# 1. Qwen3-8B multi-turn ICL on the 4 pilot languages -> outputs/ablation_multiturn/icl
# 2. Llama-3.1-8B held-out Zulu QLoRA 2x2 hyperparameter grid -> scores/lora_tuning.csv

# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
print_job_header

echo "[1/3] Running Qwen3-8B multi-turn ICL symmetry ablation on 4 pilot languages..."
activate_infer
python scripts/run_icl.py \
    --model qwen3-8b \
    --langs pilot \
    --tgt cmn_Hans \
    --k 5 20 50 \
    --multi-turn \
    --out-dir outputs/ablation_multiturn/icl
deactivate

echo "[2/3] Training Llama-3.1-8B held-out Zulu QLoRA grid (1:50, 1:200, 1:997)..."
activate_train
python scripts/train_lora.py \
    --model llama3.1-8b \
    --langs zul_Latn \
    --tgt cmn_Hans \
    --pools 1:50 1:200 1:997 \
    --grid-search
deactivate

echo "[3/3] Evaluating Llama-3.1-8B Zulu grid and scoring multi-turn ablation..."
activate_infer
python scripts/run_lora.py \
    --model llama3.1-8b \
    --langs zul_Latn \
    --tgt cmn_Hans \
    --pools 1:50 1:200 1:997 \
    --grid-search
python scripts/score.py
deactivate

echo "Finished cross-model ablations at $(date '+%Y-%m-%d %H:%M:%S')"
