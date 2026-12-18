#!/bin/bash
# Environment setup and optional migration script on UPPMAX Pelle.
# Recommended location under UPPMAX 2026/1-123 storage:
#   mkdir -p /proj/uppmax2026-1-123/$USER
#   cd /proj/uppmax2026-1-123/$USER
#   git clone https://github.com/Tiansve/ICL-LoRA-Conf.git
#   cd ICL-LoRA-Conf
#   bash slurm/setup_pelle.sh [--migrate-from /proj/uppmax2026-1-123/$USER/RD_Prj] [--copy-cache] [--skip-comet]

set -euo pipefail

OLD_DIR=""
COPY_CACHE=0
SKIP_COMET=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --migrate-from)
            OLD_DIR="$2"
            shift 2
            ;;
        --copy-cache)
            COPY_CACHE=1
            shift
            ;;
        --skip-comet)
            SKIP_COMET=1
            shift
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ -d "${UPPMAX_STORAGE_ROOT}" ]]; then
    mkdir -p "${UPPMAX_STORAGE_ROOT}/${USER}" 2>/dev/null || true
fi

if [[ -z "${OLD_DIR}" && -d "/proj/uppmax2026-1-123/${USER}/RD_Prj" ]]; then
    OLD_DIR="/proj/uppmax2026-1-123/${USER}/RD_Prj"
fi

if [[ -n "${OLD_DIR}" && -d "${OLD_DIR}" ]]; then
    echo "[0/5] Migrating reusable artifacts from ${OLD_DIR}..."
    if [[ -d "${OLD_DIR}/outputs" ]]; then
        mkdir -p "${PROJECT_ROOT}/outputs"
        rsync -a --ignore-existing "${OLD_DIR}/outputs/" "${PROJECT_ROOT}/outputs/"
        echo "  Synced outputs/ ($(find "${PROJECT_ROOT}/outputs" -name '*.jsonl' | wc -l) jsonl files)."
    fi
    if [[ -d "${OLD_DIR}/data/flores_plus" ]]; then
        mkdir -p "${PROJECT_ROOT}/data/flores_plus"
        rsync -a --ignore-existing "${OLD_DIR}/data/flores_plus/" "${PROJECT_ROOT}/data/flores_plus/"
        echo "  Synced existing FLORES+ files."
    fi
    if [[ -d "${OLD_DIR}/.hf_cache" ]]; then
        if [[ "${COPY_CACHE}" -eq 1 ]]; then
            rsync -a --ignore-existing "${OLD_DIR}/.hf_cache/" "${HF_HOME}/"
            echo "  Copied .hf_cache into ${HF_HOME}."
        elif [[ -z "$(ls -A "${HF_HOME}" 2>/dev/null || true)" ]]; then
            rmdir "${HF_HOME}"
            ln -s "${OLD_DIR}/.hf_cache" "${HF_HOME}"
            echo "  Linked ${HF_HOME} -> ${OLD_DIR}/.hf_cache (pass --copy-cache for physical copy)."
        fi
    fi
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "Using Python interpreter: $(command -v "${PYTHON_BIN}") ($(${PYTHON_BIN} --version))"

echo "[1/5] Preparing inference venv (${VENV_INFER})..."
[[ -d "${VENV_INFER}" ]] || "${PYTHON_BIN}" -m venv "${VENV_INFER}"
activate_infer
python -m pip install --upgrade pip wheel
python -m pip install -r requirements-infer.txt -r requirements-analysis.txt
python -m pip install -e .
deactivate

echo "[2/5] Preparing training venv (${VENV_TRAIN})..."
[[ -d "${VENV_TRAIN}" ]] || "${PYTHON_BIN}" -m venv "${VENV_TRAIN}"
activate_train
python -m pip install --upgrade pip wheel
python -m pip install -r requirements-train.txt -r requirements-analysis.txt
python -m pip install -e .
deactivate

if [[ "${SKIP_COMET}" -eq 0 ]]; then
    echo "[3/5] Preparing COMET venv (${VENV_COMET})..."
    [[ -d "${VENV_COMET}" ]] || "${PYTHON_BIN}" -m venv "${VENV_COMET}"
    activate_comet
    python -m pip install --upgrade pip wheel
    python -m pip install -r requirements-comet.txt
    python -m pip install -e .
    deactivate
else
    echo "[3/5] Skipping COMET venv (--skip-comet)."
fi

activate_train
echo "[4/5] Downloading and validating FLORES+ parallel data (including external subsets)..."
python scripts/download_flores.py

echo "[5/5] Updating nested pools, tokenizer parity, and retrieval overlap..."
python scripts/make_pools.py
python scripts/tokenizer_parity.py
deactivate

activate_infer
python scripts/retrieval_overlap.py
deactivate

echo "Setup complete in ${PROJECT_ROOT}"
echo "  Compute account : ${SBATCH_ACCOUNT}"
echo "  Inference venv  : ${VENV_INFER}"
echo "  Training venv   : ${VENV_TRAIN}"
echo "  COMET venv      : ${VENV_COMET}"
echo "  HF cache        : ${HF_HOME}"
