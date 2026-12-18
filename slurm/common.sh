#!/bin/bash
# Shared environment configuration sourced by Slurm batch scripts on UPPMAX Pelle.
# Compute project: UPPMAX 2026/1-95 (override with -A uppmax2026-1-123 if needed)
# Storage project: UPPMAX 2026/1-123 (/proj/uppmax2026-1-123)

set -euo pipefail

export UPPMAX_COMPUTE_ACCOUNT="${SBATCH_ACCOUNT:-uppmax2026-1-95}"
export SBATCH_ACCOUNT="${UPPMAX_COMPUTE_ACCOUNT}"
export UPPMAX_STORAGE_ROOT="/proj/uppmax2026-1-123"

module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null || module load Python 2>/dev/null || true

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/pyproject.toml" ]]; then
    export PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
else
    export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "${PROJECT_ROOT}"
mkdir -p slurm/logs

export HF_HOME="${LRMT_HF_HOME:-${PROJECT_ROOT}/.hf_cache}"
export PIP_CACHE_DIR="${LRMT_PIP_CACHE_DIR:-${PROJECT_ROOT}/.pip_cache}"
export TMPDIR="${TMPDIR:-${SNIC_TMP:-${PROJECT_ROOT}/.tmp}}"
mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}" "${TMPDIR}"

export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

export VENV_INFER="${LRMT_VENV_INFER:-${PROJECT_ROOT}/.venv-infer}"
export VENV_TRAIN="${LRMT_VENV_TRAIN:-${PROJECT_ROOT}/.venv-train}"
export VENV_COMET="${LRMT_VENV_COMET:-${PROJECT_ROOT}/.venv-comet}"

export SOURCE_LANGS=(
    swh_Latn
    kaz_Cyrl
    amh_Ethi
    sat_Olck
    hau_Latn
    yor_Latn
    quy_Latn
    ayr_Latn
    khk_Cyrl
    uig_Arab
    tir_Ethi
    dzo_Tibt
)

export PILOT_LANGS=(
    swh_Latn
    kaz_Cyrl
    amh_Ethi
    sat_Olck
)

export EXTERNAL_LANGS=(
    fao_Latn
    ltg_Latn
)

activate_infer() {
    if [[ ! -f "${VENV_INFER}/bin/activate" ]]; then
        echo "ERROR: Inference venv missing at ${VENV_INFER}. Run bash slurm/setup_pelle.sh first." >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${VENV_INFER}/bin/activate"
}

activate_train() {
    if [[ ! -f "${VENV_TRAIN}/bin/activate" ]]; then
        echo "ERROR: Training venv missing at ${VENV_TRAIN}. Run bash slurm/setup_pelle.sh first." >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${VENV_TRAIN}/bin/activate"
}

activate_comet() {
    if [[ ! -f "${VENV_COMET}/bin/activate" ]]; then
        echo "ERROR: COMET venv missing at ${VENV_COMET}. Run bash slurm/setup_pelle.sh first." >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${VENV_COMET}/bin/activate"
}

print_job_header() {
    echo "============================================================"
    echo "Job ID       : ${SLURM_JOB_ID:-local} (Array: ${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none})"
    echo "Account      : ${SLURM_JOB_ACCOUNT:-${SBATCH_ACCOUNT}}"
    echo "Job Name     : ${SLURM_JOB_NAME:-unknown}"
    echo "Host         : $(hostname)"
    echo "Start Time   : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Project Root : ${PROJECT_ROOT}"
    echo "HF_HOME      : ${HF_HOME}"
    echo "TMPDIR       : ${TMPDIR}"
    echo "CUDA Devices : ${CUDA_VISIBLE_DEVICES:-unset}"
    echo "============================================================"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
    fi
}
