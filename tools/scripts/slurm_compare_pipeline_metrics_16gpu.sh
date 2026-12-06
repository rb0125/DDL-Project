#!/usr/bin/env bash
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --job-name=mtr-pp-metrics-ab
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
if [[ ! -s $dataset/processed_scenarios_training_infos.pkl ]]; then
    printf 'Missing training index in %s\n' "$dataset" >&2
    exit 2
fi

run_dir="${SCRATCH:?}/mtr_pp16_metrics_ab_${SLURM_JOB_ID:?}"
mkdir "$run_dir"
printf 'Comparison outputs: %s\n' "$run_dir"

launcher=tools/scripts/slurm_train_pipeline_16gpu.sh
training=(tools/cfgs/waymo/mtr_24e24d_full.yaml --data-root "$dataset" --batch-size 80 --microbatches 2
    --epochs 20 --resume "$checkpoint" --stop-after-step 65 --log-every-steps 5
    --benchmark-loop-only --benchmark-warmup-steps 5)
port=$((15000 + SLURM_JOB_ID % 40000))

printf 'Running baseline with decoder metrics\n'
MASTER_PORT=$port bash "$launcher" "${training[@]}" \
    --checkpoint-dir "$run_dir/baseline_checkpoints" --benchmark-output "$run_dir/baseline.json" \
    >"$run_dir/baseline.log" 2>&1

printf 'Running with decoder metrics skipped\n'
MASTER_PORT=$((port + 1)) bash "$launcher" "${training[@]}" --skip-decoder-metrics \
    --checkpoint-dir "$run_dir/metrics_off_checkpoints" --benchmark-output "$run_dir/metrics_off.json" \
    >"$run_dir/metrics_off.log" 2>&1

python3 - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
baseline = json.loads((root / 'baseline.json').read_text())
metrics_off = json.loads((root / 'metrics_off.json').read_text())
assert baseline['decoder_metrics_enabled'] and not metrics_off['decoder_metrics_enabled']
for key in ('gpu_count', 'node_count', 'start_step', 'target_steps', 'measured_steps', 'measured_scenarios',
            'logical_parameter_count', 'dataset_scenario_count', 'nominal_global_batch_size'):
    if baseline[key] != metrics_off[key]:
        raise SystemExit(f'Timing reports disagree on {key}')
baseline_hosts = [rank['hostname'] for rank in baseline['gpu_memory_by_rank']]
metrics_off_hosts = [rank['hostname'] for rank in metrics_off['gpu_memory_by_rank']]
if baseline_hosts != metrics_off_hosts:
    raise SystemExit('Timing reports have different rank placement')

before = baseline['average_loop_step_ms']
after = metrics_off['average_loop_step_ms']
delta = before - after
print(f'Baseline: {before:.2f} ms/step; metrics skipped: {after:.2f} ms/step')
print(f'Savings: {delta:.2f} ms/step ({delta / before:.1%})')
for name, report in (('Baseline', baseline), ('Metrics skipped', metrics_off)):
    slowest_loading = max(rank['average_batch_preparation_ms'] for rank in report['gpu_memory_by_rank'])
    print(f'{name}: slowest rank averaged {slowest_loading:.2f} ms/step preparing batches')
steps_to_epoch_6 = 6 * baseline['steps_per_epoch'] - baseline['start_step']
saved_hours = delta * steps_to_epoch_6 / 3_600_000
print(f'Projected savings through epoch 6: {saved_hours:.2f} wall hours; '
      f'{saved_hours:.2f} charged GPU node-hours in one uninterrupted preempt job')
PY
