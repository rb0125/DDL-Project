#!/usr/bin/env bash
#SBATCH --job-name=mtr-real-ddp-smoke
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --time=00:10:00

set -euo pipefail

# Submit from the repository root with the mtr-train environment active.
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
mapfile -t allocated_hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${allocated_hosts[0]}"
export MASTER_PORT="${MASTER_PORT:-$((15000 + SLURM_JOB_ID % 40000))}"

# Use the compatible GCC 14 C++ runtime
export GCC_LIBSTDCPP=/usr/lib64/gcc/x86_64-suse-linux/14/libstdc++.so
export LD_PRELOAD=$GCC_LIBSTDCPP

# NCCL debugging
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET

# The smoke subset is shared across nodes; each node launches four workers.
srun --ntasks=2 --ntasks-per-node=1 --gpu-bind=none bash -c '
    set -euo pipefail
    # Launch from the active environment so workers see its installed packages.
    # python -c "import sys, easydict; print(sys.executable, flush=True)"
    exec python -m torch.distributed.run --nnodes=2 --nproc_per_node=4 --node_rank="$SLURM_PROCID" \
        --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
        tools/mtr_ddp_smoke_test.py \
        --cfg-file tools/cfgs/waymo/mrt+100_percent_data.yaml \
        --data-root "data/waymo/ddp_smoke_16" --batch-size 2
'
