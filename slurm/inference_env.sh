#!/usr/bin/env bash
# Source from the repository root in setup and inference jobs.
if [[ -n ${SCRATCH:-} ]]; then
    export ISTS_STORAGE_ROOT="${ISTS_STORAGE_ROOT:-$SCRATCH/ists}"
fi
if [[ -n ${ISTS_STORAGE_ROOT:-} ]]; then
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$ISTS_STORAGE_ROOT/uv-cache}"
    export HF_HOME="${HF_HOME:-$ISTS_STORAGE_ROOT/huggingface}"
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ISTS_STORAGE_ROOT/cache}"
    export ISTS_VLLM_ENV="${ISTS_VLLM_ENV:-$ISTS_STORAGE_ROOT/venv-vllm}"
else
    export ISTS_VLLM_ENV="${ISTS_VLLM_ENV:-$PWD/.venv-vllm}"
fi
export ISTS_VLLM_PROJECT="${ISTS_VLLM_PROJECT:-$PWD/slurm/vllm}"
export ISTS_VLLM="${ISTS_VLLM:-$ISTS_VLLM_ENV/bin/vllm}"
