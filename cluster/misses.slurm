#!/bin/bash
# Do the models miss building edges or whole buildings? (scripts/analyze_misses.py, val split)
# Submit FROM THE REPO ROOT:   sbatch cluster/misses.slurm unet_b_s42 b_aux_xbdfull_s42
#SBATCH -A student
#SBATCH -p dgxh100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=bright-misses
#SBATCH --output=slurm-%x-%j.out

set -uo pipefail
[ $# -ge 1 ] || { echo "usage: sbatch cluster/misses.slurm <run-name> [<run-name> ...]"; exit 1; }
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
SIF="${BRIGHT_SIF:-$HOME/bright.sif}"
DATA="${BRIGHT_DATA_ROOT:?set BRIGHT_DATA_ROOT to the shared dataset folder}"
cd "$REPO"
echo "job ${SLURM_JOB_ID:-?} on $(hostname)  runs: $*"

apptainer exec --nv --bind "$REPO" --bind "$DATA" --env BRIGHT_DATA_ROOT="$DATA" "$SIF" \
    python scripts/analyze_misses.py --env cluster --split val --runs "$@"
