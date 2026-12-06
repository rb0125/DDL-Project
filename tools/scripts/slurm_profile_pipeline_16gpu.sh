#!/usr/bin/env bash
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --job-name=mtr-pp-profile
#SBATCH --time=00:10:00
#SBATCH --no-requeue

set -euo pipefail
if [[ $# -ne 2 ]]; then
    printf 'Usage: sbatch %s DATA_ROOT PILOT_RESULTS_DIR\n' "$0" >&2
    exit 2
fi

repo=$(realpath -e "${SLURM_SUBMIT_DIR:?Submit from the repository root}")
dataset=$(realpath -e "$1")
checkpoint=$(realpath -e "$2/checkpoints/step-000040")
test -s "$dataset/processed_scenarios_training_infos.pkl"
test -s "$repo/tools/train_pipeline.py"
command -v nsys

run_dir="${SCRATCH:?}/mtr_pp16_profile_${SLURM_JOB_ID:?}"
mkdir "$run_dir"
cd "$run_dir"
printf 'Profiling outputs: %s\n' "$run_dir"
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#hosts[@]} -eq 4 ]]
export MASTER_ADDR="${hosts[0]}"
export MASTER_PORT="$((15000 + SLURM_JOB_ID % 40000))"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

srun --nodes=4 --ntasks=4 --ntasks-per-node=1 --gpus-per-node=4 --gpu-bind=none \
    --kill-on-bad-exit=1 bash -c '
    set -euo pipefail
    repo=$1
    shift
    worker=(python -m torch.distributed.run --nnodes=4 --nproc-per-node=4
        --node-rank="$SLURM_PROCID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT"
        "$repo/tools/train_pipeline.py" "$@")
    if (( SLURM_PROCID >= 2 )); then
        export MTR_NSYS_NODE=0
        exec "${worker[@]}"
    fi

    export MTR_NSYS_NODE=1
    # GPU counter collection is optional. Probe support in this allocation
    # before starting the four-node training step so a refusal cannot abort it.
    help=$(nsys profile --help)
    metrics=()
    if [[ $help == *--gpu-metrics-devices* ]]; then
        metrics=(--gpu-metrics-devices=all --gpu-metrics-frequency=1000)
    elif [[ $help == *--gpu-metrics-device* ]]; then
        metrics=(--gpu-metrics-device=all --gpu-metrics-frequency=1000)
    fi
    if (( ${#metrics[@]} )); then
        probe="metrics-probe-$SLURM_PROCID"
        if ! nsys profile --trace=none --sample=none --cpuctxsw=none "${metrics[@]}" \
            --output="$probe" sleep 1 >"$probe.log" 2>&1 ||
            grep -Eiq "ERR_NVGPUCTRPERM|permission denied|insufficient privileg|no supported GPU|GPU metrics.*(not supported|disabled|fail)" "$probe.log"; then
            metrics=()
        fi
    fi
    printf "Node %s Nsight GPU counter options: %s\n" "$SLURM_PROCID" "${metrics[*]:-unavailable}"
    exec nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        --output="node-$SLURM_PROCID" "${metrics[@]}" "${worker[@]}"
' _ "$repo" --cfg-file "$repo/tools/cfgs/waymo/mtr_24e24d_full.yaml" --data-root "$dataset" \
    --batch-size 80 --microbatches 2 --epochs 20 --resume "$checkpoint" --stop-after-step 53 \
    --log-every-steps 5 --checkpoint-dir "$run_dir/profile_checkpoints" --benchmark-loop-only \
    --benchmark-warmup-steps 5 --benchmark-output "$run_dir/profile.json" --profile-nsys

python3 "$repo/tools/summarize_pipeline_nsys.py" node-0.sqlite node-1.sqlite >summary.txt
cat summary.txt
