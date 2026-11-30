#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --job-name=mtr-pp-8gpu
#SBATCH --time=00:10:00

set -euo pipefail

# Submit from the repository root with the training environment active.
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch [Slurm options] %s CONFIG [train_pipeline.py arguments...]\n' "$0" >&2
    exit 2
fi
config_file=$(realpath "$1")
shift
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

mapfile -t allocated_hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${allocated_hosts[0]}"
export MASTER_PORT="${MASTER_PORT:-$((15000 + SLURM_JOB_ID % 40000))}"

# One agent per node, with all four GPUs visible to each local agent.
srun --ntasks=2 --ntasks-per-node=1 --gpus-per-node=4 --gpu-bind=none bash -c '
    set -euo pipefail
    if [[ -n "${MTR_ENV_SETUP:-}" ]]; then
        source "$MTR_ENV_SETUP"
    fi
    config_file=$1
    shift
    exec python -m torch.distributed.run --nnodes=2 --nproc-per-node=4 \
        --node-rank="$SLURM_PROCID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        tools/train_pipeline.py --cfg-file "$config_file" "$@"
' _ "$config_file" "$@"
