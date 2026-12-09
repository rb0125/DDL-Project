# Pipeline Parallelism Handoff

## Status for the team

Production job `62821892` completed **20 epochs** on **16 GPUs across four Perlmutter nodes**, taking **17 h 21 min 28 s** and **69.43 GPU node-hours**. Eight data-parallel replicas each used a two-stage encoder and decoder pipeline on the same node. The model has 24 encoder and 24 decoder layers. The global batch of 80 gives each replica two microbatches of five scenes.

The finished run selected every fifth training entry before object filtering, yielding 97,399 scenes and 1,217 steps per epoch. The earlier full-data pilot trained to step 20 and resumed through step 40. The finished 20% run started fresh and verified identical matching-stage parameters before saving `step-024340`. Inference exported predictions for all 44,097 validation scenes. [Production results](PRODUCTION_RESULTS.md)

## Launch a production run

### Checkout and inputs

Run the commands on a Perlmutter login node. Use your own authorized GPU account and a writable run directory. Coordinate with the original submitter before launching another job against the same allocation or run directory.

```bash
git clone --branch pipeline-parallel https://github.com/rb0125/DDL-Project.git "$HOME/DDL-Project"
cd "$HOME/DDL-Project"
git rev-parse HEAD
```

If you already have a checkout, use `git switch pipeline-parallel` and `git pull --ff-only`. [The README setup](../README.md#perlmutter-setup) covers the PyTorch 2.6.0 environment and MTR KNN and attention extension builds. Place the intention-point file at `data/waymo/cluster_64_center_dict.pkl`. Use a team-readable full processed dataset or prepare your own [using the README](../README.md#full-waymo-motion-dataset). Git contains the code and configs. Obtain the processed data, intention points, and any bootstrap checkpoint separately.

```bash
DATA="$SCRATCH/waymo_mtr_v1_3_1_full"  # Replace with the approved readable root.
RUN="$SCRATCH/mtr_pp16_production_${USER}"  # Keep this path fixed across resumes.
GPU_ACCOUNT=m4431_g                   # Replace if using another approved account.
BALANCE=189                           # Replace with your current Iris balance.
BOOTSTRAP=-                           # Fresh run. Or use a compatible step directory.

METRICS_PYTHON=$(
  module load python >&2
  source activate mtr-prep >&2
  command -v python
)
module load pytorch/2.6.0
source "$HOME/.venvs/mtr-pp/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

For an independent run, use `BOOTSTRAP=-` and a new run directory. Resuming requires the same resolved dataset root, sampling interval, model, topology, batch, microbatches, seed, and 20-epoch target. Use a pilot from the same workload when bootstrapping. [Checkpoint restoration](../tools/train_pipeline.py)

### Preflight and submit

The preflight checks imports and CUDA/NCCL build, filtered dataset counts, sample files, checkpoint compatibility when bootstrapping, Iris accounting, the Slurm request via `--test-only`, and the Waymo CPU metrics import.

```bash
MTR_PP_DATA_PERCENT=20 MTR_PP_SAMPLE_INTERVAL=5 MTR_PP_QOS=regular \
  MTR_PP_MAX_HOURS=22 MTR_WAYMO_METRICS_PYTHON="$METRICS_PYTHON" \
  bash tools/scripts/preflight_pipeline_production.sh \
    "$DATA" "$RUN" "$BOOTSTRAP" "$BALANCE" "$GPU_ACCOUNT"
```

After `PASS: Perlmutter production login-node preflight`, submit from the same shell:

```bash
RESUME_ARGS=()
if [[ "$BOOTSTRAP" != - ]]; then
  RESUME_ARGS=(--bootstrap "$BOOTSTRAP")
fi

python tools/submit_pipeline_production.py "$DATA" "$RUN" \
  --account "$GPU_ACCOUNT" --available-node-hours "$BALANCE" \
  --data-percent 20 --sample-interval 5 --qos regular --max-hours 22 "${RESUME_ARGS[@]}"
```

The production submission requested four nodes with four 80 GB GPUs each and a 22-hour wall limit in `regular`. At four charged node-hours per wall hour, that caps the training charge at 88 node-hours. The submitter reserves three node-hours for validation and one for overhead by default. With `--qos preempt`, an admission costs at least eight node-hours and the four-node rate falls to one node-hour per wall hour after the first two hours. The ledger uses final Slurm accounting before resubmission. [NERSC GPU queue charges](https://docs.nersc.gov/jobs/policy/#perlmutter-gpu)

### Monitor, resume, and hand back results

```bash
JOB_ID=62821892  # Replace with the actual ID printed by the submitter.
squeue --start -j "$JOB_ID"
squeue -j "$JOB_ID" -o "%.18i %.10T %.10M %.10L %R"
tail -F "$RUN/train-$JOB_ID.log"
```

Check the resume step, TF32 decision, throughput after the first 250 and 500 production steps, and the first saved checkpoint. Default TF32 qualification compares two fixed batches against FP32 repeatability once and records the chosen mode. Checkpoints are kept every **250 steps** and at every full-epoch boundary. The trainer can finish on a partial epoch and writes a final checkpoint before the wall limit.

If interrupted, first inspect `sacct -X -j "$JOB_ID" --format=JobID,State,Elapsed,ExitCode`. Once the prior job is terminal and accounting has settled, refresh `BALANCE` from Iris and rerun the submit command with the same `RUN`, `DATA`, `GPU_ACCOUNT`, and `BOOTSTRAP`. It selects the newest complete checkpoint. Keep the run ledger, TF32 record, logs, and full-epoch checkpoints. For a comparable PP/TP/DDP result, report the Git revision, job IDs, dataset and remainder policy, global batch, replica layout, precision, completed full epochs and steps, charged node-hours, and the full-epoch checkpoint used for metrics.

### Validate a full-epoch checkpoint

Select the same completed epoch for PP, TP and DDP comparisons. Epoch 20 of the production PP run is step **24,340**. From the repository root in the training environment, export the full model on CPU.

```bash
PP_CHECKPOINT="$RUN/checkpoints/step-024340"
EXPORTED="$RUN/pp_epoch20.pth"
python tools/export_pipeline_checkpoint.py "$PP_CHECKPOINT" "$EXPORTED"
```

Run inference from the repository root with the training environment active. Each of the 16 GPU workers loads the full checkpoint and processes two scenes per batch. The script requests four nodes, uses all validation scenes, and logs the merged `result.pkl` path.

```bash
sbatch --account "$GPU_ACCOUNT" \
  --output="$RUN/validation-%j.log" \
  tools/scripts/slurm_export_predictions.sh tools/cfgs/waymo/mtr_24e24d_full.yaml \
  "$EXPORTED" "$DATA" epoch20_pp
```

The completed job used an interactive allocation with four full GPU nodes and ran PP and TP consecutively. To use a four-node interactive allocation, start it from the repository root and run the export script with `bash`.

On a CPU compute allocation with the validated `mtr-prep` environment active, score the prediction file printed by the GPU job. Share the scoring log and checkpoint step with the team.

```bash
CUDA_VISIBLE_DEVICES='' python mtr/datasets/waymo/waymo_eval.py --pred_infos "$PREDICTIONS"
```

## Work and evidence

The `pipeline-parallel` branch builds on the DDP handoff at `a1c10f8`. The historical runs below used smaller subsets or fewer GPUs. On the 256-scenario subset, DDP was faster and PP reduced peak allocated memory by **28.8%** for standard MTR and **31.2%** for scaled MTR.

| Evidence | Result | Perlmutter record |
|---|---|---|
| Two-GPU parity with two scenario microbatches | Same loss as the one-GPU reference. Passed checks on 699 gradient tensors and 719 parameter updates. | Parity command in the [project README](../README.md#reproduce-the-training-checks) |
| Two-GPU restart | Job `62292395` restored step 2, processed steps 3 and 4, and saved step 4. | `$SCRATCH/mtr_pp_resume_smoke_62292395/` |
| Four-GPU replicas | Job `62293043` completed two steps and verified identical stage parameters. | `$SCRATCH/mtr_pp_4gpu_smoke_62293043/` |
| Eight-GPU smoke | Job `62293431` completed one step on 16 scenarios with four synchronized replicas. | `$SCRATCH/mtr_pp_8gpu_62293431.log` |
| Standard MTR, 65.8M parameters | Job `62295218`. DDP 307.87 ms/step and 5.63 GiB. PP 404.33 ms/step and 4.01 GiB. | `$SCRATCH/mtr_matched_62295218/` |
| Scaled MTR, 247.2M parameters | Job `62294886`. DDP 1,046.84 ms/step and 18.07 GiB. PP 1,439.24 ms/step and 12.43 GiB. | `$SCRATCH/mtr_matched_62294886/` |
| Full-data 16-GPU pilot and resume | Jobs `62722181` and `62722182`. Loop time 2.877 and 2.846 s/step, including warmup. Resume restored step 20 and finished at 40. | `$SCRATCH/mtr_pp16_pilot_PSVbcYbq/` |
| Decoder metrics A/B | Job `62725963`. Skipping training metrics changed step time from 2.592 to 2.560 s, about 1.3%. Production kept the metrics enabled. | `$SCRATCH/mtr_pp16_metrics_ab_62725963/` |
| Full-data TF32 A/B and profiling | Job `62728590`. TF32 off 2.581 s/step, on 2.221 s/step. Pre-clip norms diverged. The short A/B provides a timing estimate and leaves model quality to validation. | `$SCRATCH/mtr_pp16_tf32_profile_62728590/` |

Memory figures above are the highest peak **allocated** bytes across ranks, converted to GiB. Both matched jobs used global batch 16, 10 warmup steps, 50 measured steps, local BatchNorm, and the same ordered batches within each pair. Keep each job’s `ddp.json`, `pp.json`, logs, and DDP profiler summaries with the results. The earlier 16-scenario smoke comparisons are useful for debugging. Use the same-node matched comparisons for reporting.

## Files and environment

- [PP runner](../tools/train_pipeline.py) owns process groups, data order, optimizer updates, stage checkpoints, and benchmarking. [Distributed parity and fill-drain](../tools/mtr_pipeline_distributed_parity.py) implements the stage boundary and the two-microbatch schedule.
- [Two-node PP launcher](../tools/scripts/slurm_train_pipeline_8gpu.sh) starts four ranks per node. The [paired launcher](../tools/scripts/slurm_compare_ddp_pp_8gpu.sh) runs DDP and PP consecutively and profiles DDP separately.
- Perlmutter training used `pytorch/2.6.0` and `$HOME/.venvs/mtr-pp`. Use the compiled MTR KNN and attention extensions and the intention-point file at `data/waymo/cluster_64_center_dict.pkl`. The [README setup](../README.md#perlmutter-setup) has the build commands.
- The processed Waymo Motion v1.3.1 benchmark subset is `$SCRATCH/waymo_mtr_bench_256` for the original submitter. It contains 256 training and 16 validation scenarios. A teammate needs a readable shared copy or a locally prepared equivalent. Evaluation was disabled in the timed runs.

On four and eight GPUs, the working NCCL setup initializes the pipeline and replica communicators independently. An earlier four-GPU launch crashed at the first replica all-reduce with eager communicator splitting enabled. Keep the point-to-point and replica all-reduce startup checks when changing the environment.

## Eight GPU Resume Check

This is an optional standard-model reproduction on the earlier eight-GPU layout. From a Perlmutter login node, resume the checkpoint from job `62295218`. The command assumes access to the original Scratch directory and uses a fresh output directory. Set `GPU_ACCOUNT` to an authorized GPU Slurm account.

```bash
cd "$HOME/DDL-Project"
module load pytorch/2.6.0
source "$HOME/.venvs/mtr-pp/bin/activate"

OLD="$SCRATCH/mtr_matched_62295218/pp_checkpoints/step-000060"
NEW="$SCRATCH/mtr_pp_resume_8gpu_$(date +%Y%m%d_%H%M%S)"
ls -lh "$OLD"

sbatch --account="$GPU_ACCOUNT" --qos=debug \
  --output="$SCRATCH/mtr_pp_resume_8gpu_%j.log" \
  tools/scripts/slurm_train_pipeline_8gpu.sh \
  tools/cfgs/waymo/mrt+100_percent_data.yaml \
  --data-root "$SCRATCH/waymo_mtr_bench_256" \
  --batch-size 16 --microbatches 2 --seed 666 --steps 62 \
  --resume "$OLD" --checkpoint-dir "$NEW"
```

Expect `Resumed checkpoint at step 60`, steps 61 and 62, identical replica parameters, and a fresh `step-000062` containing all eight stage files. The runner restores the model, optimizer, and CPU/CUDA RNG state on each rank. CUDA kernel variation can still affect exact numerical replay.

## Follow-up

Match scene and road-user IDs with the DDP export for qualitative comparisons. Use the same Waymo scoring settings for all three models before comparing prediction quality. Report differences in training precision and data loading alongside the measured training times.
