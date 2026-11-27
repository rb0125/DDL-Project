# Two-node data-parallel baseline

The training entry point uses one process per GPU and PyTorch DDP. For the
eight-GPU baseline, all eight processes use the default data-parallel group.
The existing MTR model, optimizer, and loss remain in use.

## Inputs

Before running, obtain the experiment YAML (and any base YAML it references),
the prepared training and validation data, and the intention-points file
specified by the configuration. Use an environment with PyTorch, the compiled
MTR CUDA extensions, and the dependencies needed by the Waymo evaluator.
The two project YAML configurations are tracked. Dataset files, intention points,
and compiled extensions are not included; obtain them separately.

## Submit on Perlmutter

From the repository root, with a suitable environment active, submit:

```bash
sbatch --account=YOUR_ACCOUNT --time=04:00:00 \
  tools/scripts/slurm_train_8gpu.sh tools/cfgs/waymo/mrt+100_percent_data.yaml \
  --extra_tag dp_baseline --benchmark_output /path/to/benchmark.json \
  --benchmark_warmup_steps 10
```

Replace the paths and account with your own. Alternatively, set
`MTR_ENV_SETUP` to the path of a shell file that activates the environment
on the compute node. The Slurm script launches one `torchrun` agent per node and four
GPU workers per agent. The one-epoch training path has been tested on two nodes. Forward
other training arguments after the YAML path; `--set` must come last because
it consumes the remaining arguments.

When `--batch_size` is omitted, the YAML's `BATCH_SIZE_PER_GPU` is used per
replica. If specified, `--batch_size` is the nominal global batch size and
must be divisible by eight. A final smaller batch can have fewer scenarios.

## Recovery

Checkpoints are saved at completed epoch boundaries in the experiment's `ckpt`
directory on shared storage. Restart the same command with the same config and
`--extra_tag` to resume the newest readable epoch checkpoint. The unfinished
portion of an interrupted epoch is repeated. Checkpoints retain model,
optimizer, scheduler, epoch and iteration state, but not random-number state;
restarting is not an exact replay. **Resume has not yet been tested.** Ensure the wall-time allocation is long
enough to complete at least one epoch, or no progress can be recovered.

## Benchmark output

Benchmarking is enabled only with `--benchmark_output`. Results describe one
job segment, not cumulative work across resumed jobs. On resume, the output
filename gets an epoch and job identifier suffix to preserve previous results.
Node count is inferred from hostnames participating in the DP group. Step timing begins
before zeroing gradients and ends after optimizer updates, including forward,
backward, and gradient clipping; data loading is outside the timed region.
CUDA synchronization and the maximum duration across DP ranks account for
the slowest worker. Warmup steps are excluded from the step averages,
scenario throughput, and reported mean loss. Throughput is the number of
input dataset scenarios divided by the sum of measured slowest-rank step
times, not end-to-end throughput. It includes any sampler padding.

Training wall time includes warmup, data loading, checkpoints and periodic
validation during `train_model`, but excludes setup and final checkpoint
reevaluation. GPU memory fields report peak allocated and reserved bytes per
rank from the start of benchmarking. The loss is an arithmetic mean of local
rank losses, not weighted by the number of targets in each scenario. The JSON
includes the latest available periodic validation metrics; if validation is
disabled or has not run, that field is empty.

## Extending for model parallelism

`mtr.utils.distributed.get_distributed_context(dp_group=...)` can describe a
caller-created data-parallel group, and `build_dataloader` accepts explicit
`dp_rank` and `dp_world_size`. `train.py` currently constructs the default
context; teammates must connect their group creation to that entry point.
Matching shards or stages must have compatible parameters and collective
ordering. Model-parallel peers need the same logical batch and coordinated
randomness, not merely matching sampler indices. TP/PP also require their own
forward/backward scheduling and shard-aware checkpointing and evaluation.
The benchmark and writer behavior currently target pure DDP; model-parallel
integrations must avoid counting a shared batch more than once and adapt
metrics, memory collection and output ownership to their topology.


## Handoff status (2026-11-26)

The eight-GPU synthetic DDP test passed on two nodes, checking distinct GPU
assignments and synchronized gradients. One real MTR optimizer step passed on
eight GPUs with 16 distinct Waymo v1.3.1 scenarios, including a comparison of
one gradient tensor and its updated parameter across ranks. A one-epoch run
through `tools/train.py` also completed with the real subset, disabled
evaluation, wrote `checkpoint_epoch_1.pth`, and produced benchmark JSON
reporting eight GPUs and two nodes. The single recorded step had no warmup;
its timing is not a representative performance measurement.

The checkpoint resume path, multi-epoch stability, benchmark accuracy over a
longer run and Waymo validation have **not** been verified. The scheduler
currently warns that it is stepped before the optimizer; its behavior should be
reviewed before changing it. The previous time-based checkpoint option remains
in the CLI but checkpoint saving currently occurs at epoch boundaries only.
The full Waymo dataset has not been preprocessed. Driveway map features are
explicitly skipped for v1.3.1 compatibility, and only a small subset has been
checked. All comparisons should use the same preprocessing and data version.

The observed test environment was NERSC `pytorch/2.6.0` (Python 3.12 and CUDA
12.4), with `easydict` installed in a virtual environment inheriting the module's
packages. Build the KNN and attention extensions for the active environment;
the working build used GCC 13 `gcc`/`g++` explicitly and `TORCH_CUDA_ARCH_LIST=8.0`.
The original MTR intention-point file must be placed at the path named in the
YAML. Waymo preprocessing was tested separately with Python 3.10, TensorFlow
2.12, and `waymo-open-dataset-tf-2-12-0==1.6.4`. TensorFlow/Waymo metric
dependencies for evaluation are not yet verified in the training environment.

A short training-only test, from the repository root with the training
environment active, can be submitted as follows. Replace all example paths and
the account with values appropriate to your environment:

```bash
sbatch --account=YOUR_ACCOUNT --qos=debug --time=00:05:00 \
  tools/scripts/slurm_train_8gpu.sh tools/cfgs/waymo/mrt+100_percent_data.yaml \
  --batch_size 16 --epochs 1 --workers 0 --extra_tag ddp_training_smoke \
  --not_eval_with_train --skip_final_eval \
  --benchmark_output /shared/path/ddp_training_smoke.json \
  --set DATA_CONFIG.DATA_ROOT /shared/path/to/processed_subset
```

`--set` must be the last option. Use a fresh `--extra_tag` for a new run:
otherwise existing epoch checkpoints in that experiment directory are loaded
automatically. Do not use the small-subset metrics for model quality claims.
