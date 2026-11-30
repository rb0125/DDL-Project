# Pipeline Parallelism Handoff

## Status for the team

The two-stage Motion Transformer pipeline trains on eight GPUs across two Perlmutter nodes. The encoder and decoder stay on the same node within each replica, and matching stages synchronize gradients across replicas. The two-stage step matched the one-GPU reference within its measured repeatability. Training and checkpoint writing passed at eight GPUs. End-to-end restart and resume has been verified at two GPUs.

On the 256-scenario subset, DDP was faster and PP reduced peak allocated memory by **28.8%** for the standard model and **31.2%** for the scaled model. Both modes fit both models at global batch 16. The next performance question is whether PP can train a batch or model that DDP cannot fit.

## Work and evidence

Start from the `pipeline-parallel` working branch, based on Aman’s `ddp-baseline-handoff` at `a1c10f8`. Check the Git status before sharing or cherry-picking. The PP and matched-benchmark changes were developed in this working tree and copied to Perlmutter for tests. Commit and share the reviewed files on the implementation branch before asking teammates to reproduce the runs from Git.

| Evidence | Result | Perlmutter record |
|---|---|---|
| Two-GPU parity with two scenario microbatches | Same loss as the one-GPU reference. Passed checks on 699 gradient tensors and 719 parameter updates. | Parity command in the [project README](../README.md#reproduce-the-training-checks) |
| Two-GPU restart | Job `62292395` restored step 2, processed steps 3 and 4, and saved step 4. | `$SCRATCH/mtr_pp_resume_smoke_62292395/` |
| Four-GPU replicas | Job `62293043` completed two steps and verified identical stage parameters. | `$SCRATCH/mtr_pp_4gpu_smoke_62293043/` |
| Eight-GPU smoke | Job `62293431` completed one step on 16 scenarios with four synchronized replicas. | `$SCRATCH/mtr_pp_8gpu_62293431.log` |
| Standard MTR, 65.8M parameters | Job `62295218`. DDP 307.87 ms/step and 5.63 GiB. PP 404.33 ms/step and 4.01 GiB. | `$SCRATCH/mtr_matched_62295218/` |
| Scaled MTR, 247.2M parameters | Job `62294886`. DDP 1,046.84 ms/step and 18.07 GiB. PP 1,439.24 ms/step and 12.43 GiB. | `$SCRATCH/mtr_matched_62294886/` |

Memory figures above are the highest peak **allocated** bytes across ranks, converted to GiB. Both matched jobs used global batch 16, 10 warmup steps, 50 measured steps, local BatchNorm, and the same ordered batches within each pair. Keep each job’s `ddp.json`, `pp.json`, logs, and DDP profiler summaries with the results. The earlier 16-scenario smoke comparisons are useful for debugging. Use the same-node matched comparisons for reporting.

## Files and environment

- [PP runner](../tools/train_pipeline.py) owns process groups, data order, optimizer updates, stage checkpoints, and benchmarking. [Distributed parity and fill-drain](../tools/mtr_pipeline_distributed_parity.py) implements the stage boundary and the two-microbatch schedule.
- [Two-node PP launcher](../tools/scripts/slurm_train_pipeline_8gpu.sh) starts four ranks per node. The [paired launcher](../tools/scripts/slurm_compare_ddp_pp_8gpu.sh) runs DDP and PP consecutively and profiles DDP separately.
- Perlmutter training used `pytorch/2.6.0` and `$HOME/.venvs/mtr-pp`. Use the compiled MTR KNN and attention extensions and the intention-point file at `data/waymo/cluster_64_center_dict.pkl`. The [README setup](../README.md#perlmutter-setup) has the build commands.
- The processed Waymo Motion v1.3.1 benchmark subset is `$SCRATCH/waymo_mtr_bench_256` for the original submitter. It contains 256 training and 16 validation scenarios. A teammate needs a readable shared copy or a locally prepared equivalent. Evaluation was disabled in the timed runs.

On four and eight GPUs, the working NCCL setup initializes the pipeline and replica communicators independently. An earlier four-GPU launch crashed at the first replica all-reduce with eager communicator splitting enabled. Keep the point-to-point and replica all-reduce startup checks when changing the environment.

## Eight GPU Resume Check

This is the remaining short PP correctness check. From the Perlmutter login node, resume the standard-model checkpoint from job `62295218`. The command assumes access to the original scratch directory and uses a fresh output directory. Set `GPU_ACCOUNT` to the team’s GPU Slurm account.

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

Before the meeting, share the matched results and prepare the resume check. Save larger capacity and accuracy runs for the agreed team protocol.
