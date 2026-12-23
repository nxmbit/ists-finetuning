#!/usr/bin/env bash
#SBATCH --job-name=ists
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mode=$1
shift

# Model snapshots do not include optional Hub kernels. Set this before torchrun.
case ${HF_HUB_OFFLINE:-} in
    1|[Oo][Nn]|[Yy][Ee][Ss]|[Tt][Rr][Uu][Ee])
        export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"
        echo "Hugging Face Hub offline, USE_HUB_KERNELS=$USE_HUB_KERNELS" >&2
        ;;
esac

# Each trial starts a fresh torchrun. A failed trial stops the allocation.
if [[ $mode == serial ]]; then
    root=$1
    IFS=, read -ra indices <<< "$2"
    shift 2
    for index in "${indices[@]}"; do
        echo "Starting trial-$index in $root"
        "$@" --trial-index "$index"
        if [[ ! -s "$root/trial-$index/summary.json" || ! -d "$root/trial-$index/best" ]]; then
            echo "Missing summary or best checkpoint for trial-$index" >&2
            exit 1
        fi
        "$1" -m training.grid "$root"
    done
    exit 0
fi

# Grid workers read their seed and hyperparameters from the saved plan.
if [[ $mode == seeds ]]; then
    first_seed=$1
    shift
    task=${SLURM_ARRAY_TASK_ID:?Missing Slurm array index}
    set -- "$@" --seed "$((first_seed + task))"
fi
exec "$@"
