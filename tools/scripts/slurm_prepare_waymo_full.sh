#!/usr/bin/env bash
#SBATCH --job-name=waymo-prep
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load python
conda_base=$(conda info --base)
source "$conda_base/etc/profile.d/conda.sh"
conda activate mtr-prep

set -u
cpus=${SLURM_CPUS_PER_TASK:?}
srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=cores \
    python -u tools/prepare_waymo_full.py --workers "$cpus" "$@"
