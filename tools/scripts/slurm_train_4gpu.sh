#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --job-name=mtr-ddp
#SBATCH --time=04:00:00

set -euo pipefail

# Submit with: sbatch --account=ACCOUNT tools/scripts/slurm_train_4gpu.sh CONFIG [train.py arguments...]
# Activate the required PyTorch/MTR environment before submitting, or provide
# a shell setup file through MTR_ENV_SETUP that activates it on the node.
if [[ -n "${MTR_ENV_SETUP:-}" ]]; then
    source "$MTR_ENV_SETUP"
fi

if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch [Slurm options] %s CONFIG [train.py arguments...]\n' "$0" >&2
    exit 2
fi
config_file=$(realpath "$1")
shift

# Slurm starts one torchrun agent; torchrun starts one worker per GPU and
# supplies RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT.
# SLURM_SUBMIT_DIR should be the repository root when submitting this script.
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}/tools"
# Launch through the active environment's python (not the bare `torchrun` script, whose
# shebang points at the module's python), so workers see packages installed in a venv.
python -c "import sys, easydict; print(sys.executable, flush=True)"
srun --ntasks=1 --gpus-per-task=4 python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
    train.py --launcher pytorch --cfg_file "$config_file" "$@"
