# Pipeline Parallelism Handoff

## Status for the team

Production uses **16 GPUs on four Perlmutter nodes**. Each of eight data-parallel replicas has a two-stage pipeline with the encoder and decoder on the same node. The model has **24 encoder layers and 24 decoder layers**, a global batch of **80**, two microbatches per replica, and a **20-epoch schedule**. The full WOMD v1.3.1 processed dataset has **486,995 training scenarios** and **44,097 validation scenarios** after filtering. Each epoch has **6,087 optimizer steps** and drops the shuffled tail of 35 scenarios to keep batches at 80.

The original 16-GPU pilot trained from step 0 to 20, resumed through step 40, and verified identical matching-stage parameters. Production job `62732998` was submitted from step 40 after Perlmutter preflight passed. The last checked state was pending. Full validation metrics and production throughput remain unmeasured. For the audit, track the job separately from the Git revision. The audit checkout adds the split validation workflow to the files used to submit the original job.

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
BALANCE=39                            # Replace with your current Iris balance.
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

For a fresh independent run, use `BOOTSTRAP=-` with a new run directory. For an optional pilot bootstrap, use its complete step directory on readable storage. Resume requires the **same resolved data root** used to create that checkpoint, along with the same model, topology, batch, microbatches, seed, and 20-epoch target. If you copied the dataset to a different root, start fresh or run your own pilot on that root. The original input was `$SCRATCH/mtr_pp16_pilot_PSVbcYbq/checkpoints/step-000040` under the original submitter’s Scratch. [Checkpoint restoration](../tools/train_pipeline.py)

### Preflight and submit

The preflight checks imports and CUDA/NCCL build, filtered dataset counts, sample files, checkpoint compatibility when bootstrapping, Iris accounting, the Slurm request via `--test-only`, and the Waymo CPU metrics import.

```bash
MTR_WAYMO_METRICS_PYTHON="$METRICS_PYTHON" \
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
  --account "$GPU_ACCOUNT" --available-node-hours "$BALANCE" "${RESUME_ARGS[@]}"
```

The submitter requests four nodes with four **80 GB GPUs** each in `preempt`. With a balance of 39, it protects **3 charged node-hours for validation** and **1 for overhead**, leaving up to **29 hours of training** in one uninterrupted allocation. Every new admission costs at least **8 charged node-hours**. After its first two hours, the four-node run costs **1 charged node-hour per wall hour**. The ledger records attempts and uses final Slurm accounting before a restart. [NERSC GPU queue charges](https://docs.nersc.gov/jobs/policy/#perlmutter-gpu)

### Monitor, resume, and hand back results

```bash
JOB_ID=62732998  # Replace with the actual ID printed by the submitter.
squeue --start -j "$JOB_ID"
squeue -j "$JOB_ID" -o "%.18i %.10T %.10M %.10L %R"
tail -F "$RUN/train-$JOB_ID.log"
```

Check the resume step, TF32 decision, throughput after the first 250 and 500 production steps, and the first saved checkpoint. Default TF32 qualification compares two fixed batches against FP32 repeatability once and records the chosen mode. Checkpoints are kept every **250 steps** and at every full-epoch boundary. The trainer can finish on a partial epoch and writes a final checkpoint before the wall limit.

If interrupted, first inspect `sacct -X -j "$JOB_ID" --format=JobID,State,Elapsed,ExitCode`. Once the prior job is terminal and accounting has settled, refresh `BALANCE` from Iris and rerun the submit command with the same `RUN`, `DATA`, `GPU_ACCOUNT`, and `BOOTSTRAP`. It selects the newest complete checkpoint. Keep the run ledger, TF32 record, logs, and full-epoch checkpoints. For a comparable PP/TP/DDP result, report the Git revision, job IDs, dataset and remainder policy, global batch, replica layout, precision, completed full epochs and steps, charged node-hours, and the full-epoch checkpoint used for metrics.

### Validate a full-epoch checkpoint

Select a completed epoch shared with the TP and DDP comparisons. This example uses epoch 5 at step **30,435**. From the repo checkout in the training environment, export the full model on CPU.

```bash
PP_CHECKPOINT="$RUN/checkpoints/step-030435"
EXPORTED="$RUN/waymo-epoch-5.pth"
python tools/export_pipeline_checkpoint.py "$PP_CHECKPOINT" "$EXPORTED"
```

Run inference in a separate one-GPU `shared` allocation at batch 2. The evaluator loads the weights strictly and prints the location of `result.pkl`. Use the authorized GPU account and keep the job within the validation reserve.

```bash
export DATA EXPORTED
sbatch --account "$GPU_ACCOUNT" --qos=shared --constraint=gpu \
  --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task=16 --time=12:00:00 \
  --output="$RUN/validation-%j.log" \
  --wrap='srun python tools/test.py --cfg_file tools/cfgs/waymo/mtr_24e24d_full.yaml --ckpt "$EXPORTED" --strict-ckpt --predictions-only --batch_size 2 --set DATA_CONFIG.DATA_ROOT "$DATA"'
```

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

## Decisions for the group

1. **Choose a shared systems workload.** Agree on the MTR configuration, dataset root and split, global batch size, GPU layout, precision, and optimizer settings for DDP, PP, and TP.
2. **Set a capacity test and a stopping point.** A proposed PP test starts at global batch 32 and then 64 on the 247.2M model. Log any OOM and try the other strategy at the same workload. The current paired launcher stops after a failed phase, so run the modes separately or adapt the launcher for capacity tests.
3. **Agree on reporting and quality.** Set warmup, measured steps, repeat count, validation expectations, and a GPU-hour budget. If quality is required, assemble the encoder and decoder weights and BatchNorm buffers from one PP replica and use the same official Waymo evaluator for both models.
