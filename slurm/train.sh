#!/usr/bin/env bash
#SBATCH --job-name=ists
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mode=$1
shift

# Only array jobs change the training arguments.
if [[ $mode == pilot ]]; then
    task=${SLURM_ARRAY_TASK_ID:?Missing Slurm array index}
    export ISTS_PILOT=1
    ranks=(16 16 32 32)
    rates=(0.0001 0.0002 0.0001 0.0002)
    set -- "$@" --seed 42 --rank "${ranks[$task]}" --learning-rate "${rates[$task]}"
elif [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    set -- "$@" --seed "$((42 + SLURM_ARRAY_TASK_ID))"
fi
exec "$@"
