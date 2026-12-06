#!/usr/bin/env bash
# Run from the Perlmutter login node in the repository root, with mtr-pp active.
set -euo pipefail

if [[ $# -ne 2 || $1 != /* ]]; then
    printf 'Usage: bash %s /absolute/processed/waymo/root GPU_ACCOUNT\n' "$0" >&2
    exit 2
fi
dataset=$(realpath -e "$1")
account=$2
launcher=tools/scripts/slurm_train_pipeline_16gpu.sh
config=tools/cfgs/waymo/mtr_24e24d_full.yaml
if [[ ! -r $launcher || ! -r $config || ! -r tools/train_pipeline.py ]]; then
    printf 'Run from the updated DDL-Project checkout.\n' >&2
    exit 2
fi
if [[ ! -r "$dataset/processed_scenarios_training_infos.pkl" ||
      ! -d "$dataset/processed_scenarios_training" || ! -x "$dataset/processed_scenarios_training" ]]; then
    printf 'Processed Waymo training inputs are missing or inaccessible at %s\n' "$dataset" >&2
    exit 2
fi

run_dir=$(mktemp -d "${SCRATCH:?}/mtr_pp16_pilot_XXXXXXXX")
checkpoints="$run_dir/checkpoints"
printf 'Pilot results: %s\n' "$run_dir"

submit=(sbatch --parsable --account="$account" --qos=debug --time=00:10:00)
training=("$launcher" "$config" --data-root "$dataset" --batch-size 80 --microbatches 2
    --epochs 20 --log-every-steps 5 --checkpoint-dir "$checkpoints" --benchmark-warmup-steps 5)

first=$(
    "${submit[@]}" --output="$run_dir/pilot_%j.log" "${training[@]}" \
        --stop-after-step 20 --benchmark-output "$run_dir/pilot.json"
)
first=${first%%;*}
printf 'Pilot job: %s\n' "$first"

second=$(
    "${submit[@]}" --output="$run_dir/resume_%j.log" \
        --dependency="afterok:$first" --kill-on-invalid-dep=yes "${training[@]}" \
        --resume "$checkpoints/step-000020" --stop-after-step 40 \
        --benchmark-output "$run_dir/resume.json"
)
printf 'Resume job: %s\n' "${second%%;*}"
