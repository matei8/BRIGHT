#!/bin/bash
# Train (+ evaluate) one BRIGHT run on the cluster. Submit FROM THE REPO ROOT:
#
#   sbatch cluster/train.slurm <run-name> [extra train.py args...]
#   sbatch cluster/train.slurm unet_a_s42
#   sbatch cluster/train.slurm unet_a_s43 --set train.seed=43
#   sbatch -p dgxa100 cluster/train.slurm unet_a_fp32 --set runtime.amp=none
#
# Extra args are passed to train.py AND evaluate.py, so use --set (not --epochs etc.).
#
# Required environment (export in ~/.bashrc on fep, or prefix the sbatch call):
#   BRIGHT_DATA_ROOT   shared path holding pre-event/ post-event/ target/
#   BRIGHT_SIF         path to bright.sif   (default: ~/bright.sif)
#   XBD_DATA_ROOT      xBD folder with train/ (only for runs with aux.xbd_batch_size > 0)
#
# Always runs train.py with --resume: a fresh run starts from scratch, an interrupted
# one continues from checkpoints/<run>/last.pth. If the time limit approaches, SLURM's
# early SIGTERM makes train.py stop cleanly (exit 3) and this script resubmits itself.
# When training finishes, best.pth is evaluated on val and test.
#SBATCH -A student
#SBATCH -p dgxh100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00     # student account max is 12:00:00; a full run on H100 is ~2 h
#SBATCH --signal=B:TERM@300
#SBATCH --job-name=bright
#SBATCH --output=slurm-%x-%j.out

set -uo pipefail
RUN_NAME="${1:?usage: sbatch cluster/train.slurm <run-name> [train.py args]}"; shift
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
SIF="${BRIGHT_SIF:-$HOME/bright.sif}"
SRC_DATA="${BRIGHT_DATA_ROOT:?set BRIGHT_DATA_ROOT to the shared dataset folder}"
cd "$REPO"

echo "job ${SLURM_JOB_ID:-?} on $(hostname)  partition ${SLURM_JOB_PARTITION:-?}  run $RUN_NAME"
echo "commit $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --- stage the dataset to node-local disk (21 GB); fall back to the shared copy ---------
# One folder per job (parallel runs on the same node must not share or delete each
# other's copy), removed when the job ends so node-local disk is not left full.
DATA="$SRC_DATA"
LOCAL="${TMPDIR:-/tmp}/${USER}_bright_${SLURM_JOB_ID:-$$}"
cleanup() { [ -d "$LOCAL" ] && rm -rf "$LOCAL" && echo "removed staged data $LOCAL"; }
trap cleanup EXIT
need_kb=$(( 23 * 1024 * 1024 ))
# xBD (optical-only batches for the building head), only when this run asks for it
XBD=""
if [[ " $* " =~ aux\.xbd_batch_size=[1-9] ]]; then
    XBD_SRC="${XBD_DATA_ROOT:?this run uses xBD: set XBD_DATA_ROOT to the folder holding train/}"
    XBD="$XBD_SRC"
    need_kb=$(( 37 * 1024 * 1024 ))   # + pre-disaster files of train and tier3
fi
free_kb=$(df -Pk "$(dirname "$LOCAL")" | awk 'NR==2{print $4}')
if [ "${BRIGHT_NO_STAGE:-0}" != "1" ] && [ "${free_kb:-0}" -gt "$need_kb" ]; then
    echo "staging data to $LOCAL ..."; t0=$(date +%s)
    mkdir -p "$LOCAL"
    if rsync -a "$SRC_DATA"/{pre-event,post-event,target} "$LOCAL"/; then
        DATA="$LOCAL"; echo "staged in $(( $(date +%s) - t0 ))s"
    else
        echo "WARNING: staging failed, reading from shared storage"
    fi
    if [ -n "$XBD" ]; then
        if rsync -am --include='*/' --include='index.csv' --include='*_pre_disaster.png' \
                 --include='*_pre_disaster_target.png' --exclude='*' "$XBD_SRC"/ "$LOCAL/xbd"/; then
            XBD="$LOCAL/xbd"; echo "staged xBD"
        else
            echo "WARNING: staging xBD failed, reading it from shared storage"
        fi
    fi
else
    echo "WARNING: not staging (free ${free_kb:-?} KB on $(dirname "$LOCAL")), reading from shared storage"
fi

# `exec` replaces the calling subshell, so the PID we hold is the container/python process
# itself (needed to forward SIGTERM). Always call run_py in a subshell: `run_py .. &` or `(run_py ..)`.
# The container has no git, so record the code version here on the host for run_config.json.
GIT_COMMIT=$(git -C "$REPO" rev-parse HEAD 2>/dev/null)
GIT_BRANCH=$(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null)
if [ -z "$GIT_COMMIT" ]; then GIT_DIRTY=""
elif [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then GIT_DIRTY=1
else GIT_DIRTY=0; fi
echo "code: ${GIT_BRANCH:-?} ${GIT_COMMIT:-unknown} (dirty=${GIT_DIRTY:-?})"

XBD_ARGS=()
[ -n "$XBD" ] && XBD_ARGS=(--bind "$XBD" --env XBD_DATA_ROOT="$XBD")

run_py() {
    exec apptainer exec --nv --bind "$REPO" --bind "$DATA" --bind "$SRC_DATA" "${XBD_ARGS[@]}" \
        --env BRIGHT_DATA_ROOT="$DATA" --env BRIGHT_GIT_COMMIT="$GIT_COMMIT" \
        --env BRIGHT_GIT_BRANCH="$GIT_BRANCH" --env BRIGHT_GIT_DIRTY="$GIT_DIRTY" \
        "$SIF" python "$@"
}

# --- train. In the background so the batch shell can forward SLURM's early SIGTERM. ----
run_py scripts/train.py --env cluster --run-name "$RUN_NAME" --resume "$@" &
child=$!
trap 'echo "SIGTERM from SLURM, forwarding to training"; kill -TERM "$child" 2>/dev/null' TERM
wait "$child"; rc=$?
if [ $rc -gt 128 ]; then wait "$child"; rc=$?; fi   # wait was interrupted by the trap
trap - TERM

if [ $rc -eq 3 ]; then
    echo "stopped before the end: resubmitting to resume"
    sbatch -p "${SLURM_JOB_PARTITION}" cluster/train.slurm "$RUN_NAME" "$@"
    exit $rc
fi
[ $rc -ne 0 ] && { echo "training failed with exit code $rc"; exit $rc; }

# --- final report with best.pth (full 1024 tiles) --------------------------------------
for split in val test; do
    (run_py scripts/evaluate.py --env cluster --run "$RUN_NAME" --split "$split" --ckpt best "$@") || exit $?
done
