#!/usr/bin/env bash
#SBATCH --job-name=ists-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source slurm/inference_env.sh
exec "${ISTS_PYTHON:-.venv/bin/python}" -u -m slurm.inference "$@"
