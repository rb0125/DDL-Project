#!/usr/bin/env bash
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --job-name=mtr-pp-tf32-prof
#SBATCH --time=00:15:00
#SBATCH --no-requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ $# -ne 2 ]]; then
    printf 'Usage: sbatch %s DATA_ROOT PILOT_RESULTS_DIR\n' "$0" >&2
    exit 2
fi

dataset=$(realpath -e "$1")
checkpoint=$(realpath -e "$2/checkpoints/step-000040")
test -s "$dataset/processed_scenarios_training_infos.pkl"
run_dir="${SCRATCH:?}/mtr_pp16_tf32_profile_${SLURM_JOB_ID:?}"
mkdir "$run_dir"
printf 'Experiment outputs: %s\n' "$run_dir"

launcher=tools/scripts/slurm_train_pipeline_16gpu.sh
training=(tools/cfgs/waymo/mtr_24e24d_full.yaml --data-root "$dataset" --batch-size 80 --microbatches 2
    --epochs 20 --resume "$checkpoint" --log-every-steps 5 --benchmark-loop-only --benchmark-warmup-steps 5)
port=$((15000 + SLURM_JOB_ID % 40000))
comparison_failed=0

for mode in off on; do
    printf 'Unprofiled timing with CUDA matmul TF32 %s\n' "$mode"
    if ! MASTER_PORT=$port bash "$launcher" "${training[@]}" --matmul-tf32 "$mode" --stop-after-step 65 \
        --checkpoint-dir "$run_dir/tf32_${mode}_checkpoints" --benchmark-output "$run_dir/tf32_$mode.json" \
        >"$run_dir/tf32_$mode.log" 2>&1; then
        printf 'TF32 %s failed; see %s/tf32_%s.log\n' "$mode" "$run_dir" "$mode" >&2
        comparison_failed=1
        break
    fi
    port=$((port + 1))
done

if (( ! comparison_failed )); then
    if ! python3 tools/summarize_pipeline_kineto.py --comparison-dir "$run_dir" | tee "$run_dir/tf32_summary.txt"; then
        comparison_failed=1
    fi
fi

printf 'Collecting PyTorch CPU/CUDA traces with CUDA matmul TF32 off\n'
MASTER_PORT=$((15002 + SLURM_JOB_ID % 40000)) bash "$launcher" "${training[@]}" --matmul-tf32 off --stop-after-step 49 \
    --checkpoint-dir "$run_dir/profile_checkpoints" --benchmark-output "$run_dir/profile.json" \
    --torch-profile-dir "$run_dir/traces" >"$run_dir/profile.log" 2>&1

python3 tools/summarize_pipeline_kineto.py "$run_dir"/traces/rank-{00,01,04,05}.json | tee "$run_dir/trace_summary.txt"
exit "$comparison_failed"
