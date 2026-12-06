#!/usr/bin/env bash
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --job-name=mtr-pp-16gpu
#SBATCH --time=02:00:00

set -euo pipefail

# Submit from the repository root with the training environment active.
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch [Slurm options] %s CONFIG [train_pipeline.py arguments...]\n' "$0" >&2
    exit 2
fi
config_file=$(realpath -e "$1")
shift
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

if [[ "${MTR_PP_PRODUCTION:-0}" == 1 ]]; then
    end_time=$(SLURM_TIME_FORMAT=standard squeue --noheader --jobs="${SLURM_JOB_ID:?}" --format='%e')
    [[ "$end_time" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]] || {
        printf 'Cannot determine the production allocation deadline: %s\n' "$end_time" >&2
        exit 2
    }
    end_seconds=$(date --date="$end_time" +%s)
    set -- "$@" --production-deadline "$((end_seconds - 180))"
fi

mapfile -t allocated_hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [[ ${#allocated_hosts[@]} -ne 4 ]]; then
    printf 'Expected four GPU nodes, got %s\n' "${#allocated_hosts[@]}" >&2
    exit 2
fi
export MASTER_ADDR="${allocated_hosts[0]}"
export MASTER_PORT="${MASTER_PORT:-$((15000 + SLURM_JOB_ID % 40000))}"

# One torchrun agent per node, with its four GPUs visible to all workers.
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 --gpus-per-node=4 --gpu-bind=none bash -c '
    set -euo pipefail
    if [[ -n "${MTR_ENV_SETUP:-}" ]]; then
        source "$MTR_ENV_SETUP"
    fi
    config_file=$1
    shift
    exec python -m torch.distributed.run --nnodes=4 --nproc-per-node=4 \
        --node-rank="$SLURM_PROCID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        tools/train_pipeline.py --cfg-file "$config_file" "$@"
' _ "$config_file" "$@"
