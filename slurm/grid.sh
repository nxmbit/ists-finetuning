#!/usr/bin/env bash
# Launch a named grid from the login node. Only the Slurm worker trains.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    echo "Usage: bash slurm/grid.sh [experiment.yaml] [--dry-run | --resume | --report]"
}

source slurm/cluster.env
profile=${ISTS_EXPERIMENT:-}
action=submit
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --resume|--report|--dry-run)
            [[ $action == submit ]] || { usage >&2; exit 2; }
            action=$arg ;;
        -*) usage >&2; exit 2 ;;
        *) [[ -z ${specified:-} ]] || { usage >&2; exit 2; }
           profile=$arg
           specified=1 ;;
    esac
done
if [[ -z $profile ]]; then
    shopt -s nullglob
    profiles=(training/experiments/*.yaml)
    [[ ${#profiles[@]} == 1 ]] || { usage >&2; exit 2; }
    profile=${profiles[0]}
fi
[[ -f $profile ]] || { echo "Missing experiment: $profile" >&2; exit 2; }

source slurm/inference_env.sh
: "${ISTS_STORAGE_ROOT:?Set ISTS_STORAGE_ROOT in slurm/cluster.env or provide SCRATCH}"
name=$(basename "$profile" .yaml)
run="${ISTS_RUNS_DIR:-$ISTS_STORAGE_ROOT/training_runs}/$name"
export UV_PROJECT_ENVIRONMENT="${ISTS_TRAINING_ENV:-$ISTS_STORAGE_ROOT/venv-training}"
if [[ -z ${ISTS_PYTHON:-} ]]; then
    if [[ $action != --report ]]; then
        uv sync --locked --group training --python 3.12
    fi
    export ISTS_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
fi
if [[ $action == --report ]]; then
    exec "$ISTS_PYTHON" -m training.grid "$run"
fi

export KERNELS_CACHE="${KERNELS_CACHE:-$ISTS_STORAGE_ROOT/kernels}"
# The login node can fetch missing kernels. Preflight sets offline mode before sbatch.
export HF_HUB_OFFLINE=0
echo "Experiment: $profile"
echo "Output: $run"
echo "One allocation for all remaining trials. Time limit: ${SBATCH_TIMELIMIT:-partition default}"
echo "Log: slurm-$name-<job-id>.out"
options=()
if [[ $action != submit ]]; then
    options+=("$action")
fi
exec "$ISTS_PYTHON" -m training.launch --slurm --single-job --experiment "$profile" \
    --output "$run" "${options[@]}"
