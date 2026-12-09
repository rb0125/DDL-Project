#!/usr/bin/env bash
#SBATCH --job-name=mtr-export-predictions
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --time=01:30:00

set -euo pipefail

if [[ $# -ne 4 ]]; then
    printf 'Usage: %s CONFIG CHECKPOINT DATA_ROOT RUN_TAG\n' "$0" >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:?Start the allocation from the repository root}"
config=$(realpath -e -- "$1")
checkpoint=$(realpath -e -- "$2")
data=$(realpath -e -- "$3")
tag=$4
test -s "$data/processed_scenarios_val_infos.pkl"

nodes=${SLURM_JOB_NUM_NODES:?Run inside a Slurm GPU allocation}
mapfile -t hosts < <(scontrol show hostnames "${SLURM_JOB_NODELIST:?}")
if [[ ${#hosts[@]} -ne "$nodes" ]]; then
    printf 'Slurm reported %s nodes and %s hosts.\n' "$nodes" "${#hosts[@]}" >&2
    exit 2
fi
export MASTER_ADDR="${hosts[0]}"
export MASTER_PORT="${MASTER_PORT:-$((15000 + SLURM_JOB_ID % 40000))}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 SLURM_CPU_BIND=cores

# Every worker loads the complete checkpoint and evaluates two scenes per batch.
srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 --cpus-per-task=128 \
    --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 bash -c '
        exec python -u -m torch.distributed.run --nnodes="$SLURM_JOB_NUM_NODES" --nproc-per-node=4 \
            --node-rank="$SLURM_PROCID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
            tools/test.py "$@"
    ' _ --launcher pytorch --cfg_file "$config" --ckpt "$checkpoint" --strict-ckpt \
    --predictions-only --batch_size "$((nodes * 8))" --workers 4 --extra_tag "$tag" \
    --eval_tag "$SLURM_JOB_ID" --set DATA_CONFIG.DATA_ROOT "$data" DATA_CONFIG.SAMPLE_INTERVAL.test 1
