#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --job-name=mtr-ddp-8gpu
#SBATCH --time=20:00:00
#SBATCH --qos=regular

set -euo pipefail

# Submit from the repository root: sbatch --account=ACCOUNT this_script CONFIG [train.py options...]
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch [Slurm options] %s CONFIG [train.py arguments...]\n' "$0" >&2
    exit 2
fi
config_file=$(realpath "$1")
shift
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}/tools"

# All torchrun agents rendezvous on the first allocated node. Override the port
# if another job on that host happens to use the same port.
mapfile -t allocated_hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${allocated_hosts[0]}"
export MASTER_PORT="${MASTER_PORT:-$((15000 + SLURM_JOB_ID % 40000))}"

# Load CUDA 12.9
module load cudatoolkit/12.9

# Load NCCL
module load nccl/2.18.3-cu12

# Use the compatible GCC 14 C++ runtime
export GCC_LIBSTDCPP=/usr/lib64/gcc/x86_64-suse-linux/14/libstdc++.so
export LD_PRELOAD=$GCC_LIBSTDCPP

# srun creates one agent per node; each agent starts four GPU workers. Slurm's
# task rank becomes torchrun's node rank, while torchrun sets worker ranks.
# Match the validated smoke test: each agent must see all four local GPUs.
srun --ntasks=2 --ntasks-per-node=1 --gpu-bind=none bash -c '
    set -euo pipefail
    if [[ -n "${MTR_ENV_SETUP:-}" ]]; then
        source "$MTR_ENV_SETUP"
    fi
    config_file=$1
    shift
    # Launch from the active environment so workers see its installed packages.
    python -c "import sys, easydict; print(sys.executable, flush=True)"
    exec python -m torch.distributed.run --nnodes=2 --nproc_per_node=4 --node_rank="$SLURM_PROCID" \
        --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
        train.py --launcher pytorch --cfg_file "$config_file" "$@"
' _ "$config_file" "$@"
