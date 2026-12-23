#!/usr/bin/env bash
# Prepare the locked evaluator and selected vLLM environment on shared storage.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

model=""
revision=""
while (( $# )); do
    case "$1" in
        --model|--download-model)
            model=${2:?Provide a Hugging Face model ID}
            shift 2
            ;;
        --revision)
            revision=${2:?Provide a model revision}
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [--model HUB_ID [--revision COMMIT]]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1. See --help." >&2
            exit 2
            ;;
    esac
done
if [[ -n $revision && -z $model ]]; then
    echo "--revision requires --model" >&2
    exit 2
fi

source slurm/inference_env.sh
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --locked --group tracking --python 3.12
UV_PROJECT_ENVIRONMENT="$ISTS_VLLM_ENV" uv sync --project "$ISTS_VLLM_PROJECT" \
    --locked --inexact --python 3.12

# Use FlashInfer directly so setup also works on CPU-only login nodes.
if [[ -x "$ISTS_VLLM_ENV/bin/flashinfer" ]]; then
    "$ISTS_VLLM_ENV/bin/flashinfer" download-kernels
fi

printf 'vLLM executable: %s\n' "$ISTS_VLLM_ENV/bin/vllm"
if [[ -n $model ]]; then
    # The Hub returns a directory that includes the resolved commit hash.
    echo "Downloading $model to the Hugging Face cache..."
    snapshot=$(HF_HUB_OFFLINE=0 "$ISTS_VLLM_ENV/bin/python" -c \
        'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2]))' \
        "$model" "${revision:-main}")
    revision=${snapshot##*/}
    if [[ ! -d $snapshot || ! $revision =~ ^[0-9a-f]{40}$ ]]; then
        echo "Could not determine the downloaded model snapshot from: $snapshot" >&2
        exit 1
    fi
    printf 'Model snapshot: %s\n' "$snapshot"
    printf 'Use these arguments for the inference job:\n'
    printf -- '--model %q --revision %q\n' "$model" "$revision"
fi
