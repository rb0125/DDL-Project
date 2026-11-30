#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --job-name=mtr-ddp-pp-compare
#SBATCH --time=00:20:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ $# -ne 2 && $# -ne 4 ]]; then
    printf 'Usage: sbatch --account=ACCOUNT %s CONFIG PROCESSED_DATA_ROOT [ENCODER_LAYERS DECODER_LAYERS]\n' "$0" >&2
    exit 2
fi
config=$(realpath -e "$1")
data_root=$(realpath -e "$2")
run_dir="${SCRATCH:?}/mtr_matched_${SLURM_JOB_ID:?}"
mkdir "$run_dir"
printf 'Comparison outputs: %s\n' "$run_dir"

if [[ $# -eq 4 ]]; then
    # Freeze the resolved config once so both modes use exactly the same model.
    python - "$config" "$run_dir/expanded_model.yaml" "$3" "$4" <<'PY'
import sys
from pathlib import Path

import yaml

source, output, encoder_layers, decoder_layers = sys.argv[1:]
encoder_layers, decoder_layers = int(encoder_layers), int(decoder_layers)
if min(encoder_layers, decoder_layers) < 1:
    raise SystemExit('Encoder and decoder layer counts must be positive')
model_config = yaml.safe_load(Path(source).read_text())
if '_BASE_CONFIG_' in model_config:
    raise SystemExit('Depth scaling needs a self-contained base YAML')
model_config['MODEL']['CONTEXT_ENCODER']['NUM_ATTN_LAYERS'] = encoder_layers
model_config['MODEL']['MOTION_DECODER']['NUM_DECODER_LAYERS'] = decoder_layers
Path(output).write_text(yaml.safe_dump(model_config, sort_keys=False))
print(f'Expanded model: {encoder_layers} encoder layers, {decoder_layers} decoder layers')
PY
    config="$run_dir/expanded_model.yaml"
fi

steps=60
warmup=10
batch_size=16
port_base=$((15000 + SLURM_JOB_ID % 39990))
ddp=(bash tools/scripts/slurm_train_8gpu.sh "$config"
    --batch_size "$batch_size" --workers 0 --without_sync_bn
    --not_eval_with_train --skip_final_eval)

# Each wrapper starts an srun step inside this allocation. Use fresh processes
# and a different rendezvous port for each timed run and the separate profile.
MASTER_PORT=$port_base "${ddp[@]}" --extra_tag "ddp_matched_${SLURM_JOB_ID}" \
    --comparison_steps "$steps" --benchmark_warmup_steps "$warmup" \
    --benchmark_output "$run_dir/ddp.json" --set DATA_CONFIG.DATA_ROOT "$data_root" \
    > "$run_dir/ddp.log" 2>&1

MASTER_PORT=$((port_base + 1)) bash tools/scripts/slurm_train_pipeline_8gpu.sh "$config" \
    --data-root "$data_root" --batch-size "$batch_size" --microbatches 2 --seed 666 \
    --steps "$steps" --benchmark-warmup-steps "$warmup" \
    --benchmark-output "$run_dir/pp.json" --checkpoint-dir "$run_dir/pp_checkpoints" \
    > "$run_dir/pp.log" 2>&1

python - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
ddp, pp = [json.loads((folder / name).read_text()) for name in ('ddp.json', 'pp.json')]
expected = dict(gpu_count=8, node_count=2, nominal_global_batch_size=16,
                warmup_steps=10, measured_steps=50, measured_scenarios=800)
for name, result in [('DDP', ddp), ('PP', pp)]:
    for key, value in expected.items():
        if result[key] != value:
            raise RuntimeError(f'{name}: {key}={result[key]}, expected {value}')
for key in ('logical_parameter_count', 'dataset_scenario_count', 'slurm_job_id'):
    if ddp[key] != pp[key]:
        raise RuntimeError(f'DDP and PP disagree on {key}')
if {gpu['hostname'] for gpu in ddp['gpu_memory_by_rank']} != {gpu['hostname'] for gpu in pp['gpu_memory_by_rank']}:
    raise RuntimeError('DDP and PP ran on different nodes')
print('PASS: matched nodes, model, global batch, and measurement counts')
print(f'Model: {pp["logical_parameter_count"]:,} parameters; dataset: {pp["dataset_scenario_count"]:,} scenarios')
for name, result in [('DDP', ddp), ('PP', pp)]:
    allocated = max(gpu['allocated_bytes'] for gpu in result['gpu_memory_by_rank']) / 2**30
    print(f'{name}: {result["average_optimizer_step_ms"]:.2f} ms/step, '
          f'{result["training_throughput_scenarios_per_second"]:.2f} scenarios/s, '
          f'{allocated:.2f} GiB peak allocated')
PY

MASTER_PORT=$((port_base + 2)) "${ddp[@]}" --extra_tag "ddp_profile_${SLURM_JOB_ID}" \
    --comparison_steps 5 --profile_dir "$run_dir/ddp_profile" --benchmark_warmup_steps 2 \
    --benchmark_output "$run_dir/ddp_profile_timing.json" --set DATA_CONFIG.DATA_ROOT "$data_root" \
    > "$run_dir/ddp_profile.log" 2>&1

printf 'DDP profiles: %s/ddp_profile\n' "$run_dir"
