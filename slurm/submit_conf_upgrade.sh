#!/bin/bash
# Submit incremental conference-upgrade jobs on UPPMAX Pelle.
# Usage:
#   bash slurm/submit_conf_upgrade.sh [--with-external] [--with-llama-en] [--gpu l40s|h100] [-A uppmax2026-1-95]

set -euo pipefail

WITH_EXTERNAL=0
WITH_LLAMA_EN=0
GPU_TYPE="l40s"
ACCOUNT="${SBATCH_ACCOUNT:-uppmax2026-1-95}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-external)
            WITH_EXTERNAL=1
            shift
            ;;
        --with-llama-en)
            WITH_LLAMA_EN=1
            shift
            ;;
        --gpu)
            GPU_TYPE="$2"
            shift 2
            ;;
        -A|--account)
            ACCOUNT="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

for venv_dir in "${VENV_INFER}" "${VENV_TRAIN}"; do
    if [[ ! -f "${venv_dir}/bin/activate" ]]; then
        echo "ERROR: Missing ${venv_dir}. Run 'bash slurm/setup_pelle.sh' first." >&2
        exit 1
    fi
done

echo "Submitting conference upgrade jobs under account ${ACCOUNT} (GPU=${GPU_TYPE}:1)..."
if command -v gpuavail >/dev/null 2>&1; then
    gpuavail || true
fi

J_IND=$(sbatch --parsable -A "${ACCOUNT}" --gpus="${GPU_TYPE}:1" slurm/06_conf_indicators.sh)
echo "  [06] Incremental indicators (dev k=0 + IG) : Job ${J_IND}"

J_ABL=$(sbatch --parsable -A "${ACCOUNT}" --gpus="${GPU_TYPE}:1" slurm/07_conf_ablations.sh)
echo "  [07] Cross-model ablations (MT + Zulu)     : Job ${J_ABL}"

if [[ -f "${VENV_COMET}/bin/activate" ]]; then
    J_COM=$(sbatch --parsable -A "${ACCOUNT}" --gpus="${GPU_TYPE}:1" slurm/08_conf_comet.sh)
    echo "  [08] COMET neural evaluation               : Job ${J_COM}"
else
    echo "  [08] Skipped COMET job (.venv-comet not installed)."
fi

if [[ "${WITH_EXTERNAL}" -eq 1 ]]; then
    J_EXT=$(sbatch --parsable -A "${ACCOUNT}" --gpus="${GPU_TYPE}:1" --array=0-1 slurm/09_conf_external_array.sh)
    echo "  [09] Nordic/Baltic external array (0-1)    : Job ${J_EXT}"
fi

if [[ "${WITH_LLAMA_EN}" -eq 1 ]]; then
    J_LICL=$(sbatch --parsable -A "${ACCOUNT}" --gpus="${GPU_TYPE}:1" --export=ALL,MODEL=llama3.1-8b,TGT=eng_Latn --array=0-11 slurm/02_icl_array.sh)
    J_LLORA=$(sbatch --parsable -A "${ACCOUNT}" --gpus="${GPU_TYPE}:1" --export=ALL,MODEL=llama3.1-8b,TGT=eng_Latn --array=0-11 slurm/05_lora_array.sh)
    echo "  [02] Llama-3.1-8B English ICL (0-11)       : Job ${J_LICL}"
    echo "  [05] Llama-3.1-8B English LoRA (0-11)      : Job ${J_LLORA}"
fi

echo "Monitor progress with: squeue --me"
echo "After jobs complete, run:"
echo "  source .venv-infer/bin/activate && python scripts/score.py && python analysis/run_all.py && deactivate"
if [[ "${WITH_LLAMA_EN}" -eq 1 && -f "${VENV_COMET}/bin/activate" ]]; then
    echo "To also score new Llama English outputs with COMET (cached runs are skipped):"
    echo "  sbatch -A ${ACCOUNT} --gpus=${GPU_TYPE}:1 slurm/08_conf_comet.sh"
fi
