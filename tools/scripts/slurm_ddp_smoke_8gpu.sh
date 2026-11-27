#!/usr/bin/env bash
#SBATCH --job-name=mtr-ddp-smoke
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --time=00:10:00

set -euo pipefail

# Submit from the repository root after loading the desired PyTorch module:
# sbatch --account=YOUR_GPU_ACCOUNT tools/scripts/slurm_ddp_smoke_8gpu.sh
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

mapfile -t allocated_hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${allocated_hosts[0]}"
export MASTER_PORT="${MASTER_PORT:-$((15000 + SLURM_JOB_ID % 40000))}"

# One Slurm task per node launches four torchrun workers. Avoid per-task GPU
# binding so all four local GPUs remain visible to each torchrun agent.
srun --ntasks=2 --ntasks-per-node=1 --gpu-bind=none bash -c '
    set -euo pipefail
    command -v torchrun
    exec torchrun --nnodes=2 --nproc_per_node=4 --node_rank="$SLURM_PROCID" \
        --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
        tools/ddp_smoke_test.py --expected-world-size 8 --expected-nodes 2
'
