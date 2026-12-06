# Scalable Motion Prediction with Distributed Deep Learning

This Rutgers Distributed Deep Learning project studies how to train and scale Motion Transformer (MTR) on the Waymo Open Motion Dataset (WOMD). The implemented pipeline parallelism (PP) path runs on eight NVIDIA A100 GPUs across two NERSC Perlmutter nodes. In matched experiments on 256 scenarios, distributed data parallelism (DDP) delivered 31–37% more throughput, while PP used 29–31% less peak allocated GPU memory.

The [PP handoff](docs/PP_HANDOFF.md) is the short guide for the team. [Aman’s DDP baseline](docs/DP_BASELINE.md) records the starting point, and the [upstream MTR README](README_UPSTREAM.md) retains the model’s original citations and published results.

## Scope and status

MTR uses tracked agent trajectories and vectorized map features to predict multiple future trajectories. It takes 11 timestamps of history including the current frame and predicts 80 future timestamps at 10 Hz. The project uses structured motion scenarios. The local Waymo visualization scripts were developed separately and display recorded future trajectories.

| Area | Status |
|---|---|
| DDP control | Aman’s baseline was the starting point. An opt-in comparison mode adds a fixed scenario order and a fixed learning-rate segment. |
| Pipeline parallelism | Two-stage fill-drain training verified on two, four, and eight GPUs. The eight-GPU run used four PP replicas across two nodes. |
| Checkpointing | Restart and resume verified on two GPUs. Four- and eight-GPU checkpoint writes passed. Eight-GPU restart and resume is pending. |
| Performance | Matched DDP and PP comparisons completed for standard and scaled MTR on 256 training scenarios. |
| Model quality | Official Waymo validation and PP checkpoint export are pending. |
| Tensor parallelism and inference | The results here cover DDP and PP training. TP is a separate workstream and distributed inference was deferred. |

## Repository guide

| Path | Role |
|---|---|
| [tools/train.py](tools/train.py) | Existing single-GPU and DDP training entry point. `--comparison_steps` and `--profile_dir` are opt-in. |
| [tools/train_pipeline.py](tools/train_pipeline.py) | PP training, rank groups, gradient averaging and clipping, stage checkpoints, and benchmark output. |
| [tools/mtr_pipeline_parity.py](tools/mtr_pipeline_parity.py) | Reference checks against a one-GPU optimizer step and repeated-run numerical variation. |
| [tools/mtr_pipeline_distributed_parity.py](tools/mtr_pipeline_distributed_parity.py) | NCCL boundary transport, fill-drain schedule, and distributed parity test. |
| [mtr/datasets/training_batches.py](mtr/datasets/training_batches.py) | Shared deterministic global batch order for the matched experiments. |
| [mtr/models/motion_decoder/mtr_decoder.py](mtr/models/motion_decoder/mtr_decoder.py) | MTR decoder and the opt-in microbatch loss weighting. |
| [tools/prepare_waymo_smoke.py](tools/prepare_waymo_smoke.py) | Builds bounded processed subsets from Scenario-format TFRecord shards. |
| [tools/scripts/slurm_train_pipeline_8gpu.sh](tools/scripts/slurm_train_pipeline_8gpu.sh) | Two-node PP launcher with one `torchrun` agent per node. |
| [tools/scripts/slurm_compare_ddp_pp_8gpu.sh](tools/scripts/slurm_compare_ddp_pp_8gpu.sh) | Paired same-allocation benchmark and separate DDP profiling pass. |

## Pipeline design

The context encoder owns the agent and map polyline encoders and context attention. The motion decoder owns query refinement, prediction heads, and the training loss. The boundary sends three differentiable feature tensors, object and map masks, object and map positions, and a shape header. The decoder reconstructs the payload for each microbatch. Decoder ranks read the same scenario records for supervision and target types and verify the scenario order with their encoder peer.

The schedule splits each logical batch into groups of complete scenarios before collation. The encoder and decoder run the forward phases in order, then backpropagate microbatches in reverse order. The decoder sends the input gradients back to the encoder. Each stage accumulates gradients and takes one optimizer step per logical batch. The microbatch objective weights mean regression and dense-future terms by the fraction of prediction targets in that microbatch. MTR’s classification term remains a sum over targets. The one-GPU reference uses the same microbatches to account for training-mode BatchNorm, with attention dropout disabled for parity checks.

| Configuration | Pipeline pairs | Replica synchronization |
|---|---|---|
| 2 GPUs, 1 node | `(0,1)` | One replica |
| 4 GPUs, 1 node | `(0,1)`, `(2,3)` | Encoders `(0,2)`, decoders `(1,3)` |
| 8 GPUs, 2 nodes | `(0,1)` and `(2,3)` on node 0. `(4,5)` and `(6,7)` on node 1. | Encoders `(0,2,4,6)`, decoders `(1,3,5,7)` |

The even rank in each pair runs the encoder. PP traffic stays on each node. Matching stages average gradients across replicas before clipping with a norm computed across both stages. The runner checks that matching parameters are identical after training. BatchNorm running statistics remain local to each replica. On four and eight GPUs, the launcher initializes independent NCCL communicators for the pipeline and replica groups and checks both paths with small transfers before training.

## Perlmutter setup

Use a Linux checkout of the project and run submission commands from its root. The verified training stack was NERSC `pytorch/2.6.0`, Python 3.12, CUDA 12.4, and GCC 13. The module emitted a deprecation notice during these runs. If the module changes, rebuild the KNN and attention CUDA extensions and repeat a smoke test.

```bash
cd "$HOME/DDL-Project"
module load pytorch/2.6.0
python -m venv --system-site-packages "$HOME/.venvs/mtr-pp"
source "$HOME/.venvs/mtr-pp/bin/activate"
python -m pip install -r requirements.txt

CC="$(command -v gcc)" CXX="$(command -v g++)" \
  TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 \
  python setup.py build_ext --inplace
python -c 'from mtr.models.model import MotionTransformer; print("MTR import OK")'
```

The checkout also needs [the upstream intention-point file](https://github.com/sshaoshuai/MTR/blob/master/data/waymo/cluster_64_center_dict.pkl) at `data/waymo/cluster_64_center_dict.pkl`. The dataset, intent file, and compiled extensions are local runtime inputs.

### Data preparation

Use WOMD **v1.3.1 Scenario protobuf** records from the `uncompressed/scenario/training` and `uncompressed/scenario/validation` splits. Both project subsets were built from shard index `00000` of their respective splits, saved as `training.tfrecord` and `validation.tfrecord` in `$SCRATCH/waymo_raw_smoke/`. The existing parser skips driveway features. [Waymo Motion v1.3.1 download](https://console.cloud.google.com/storage/browser/waymo_open_dataset_motion_v_1_3_1)

Preprocessing used a separate CPU environment, `mtr-prep`, with Python 3.10, TensorFlow 2.12, and `waymo-open-dataset-tf-2-12-0==1.6.4`. Create it in a fresh login shell if needed.

```bash
module load python
conda create -y -n mtr-prep -c conda-forge python=3.10 pip
source activate mtr-prep
python -m pip install \
  --find-links https://storage.googleapis.com/jax-releases/jax_releases.html \
  'waymo-open-dataset-tf-2-12-0==1.6.4'
```

Run preprocessing from the repository root on an allocated compute node. The following command uses CPU only. On a GPU allocation, launch it with `srun --ntasks=1 --gpus=1` before `env`, as in the verified runs. The script creates a fresh output directory. For the smaller subset, use `$SCRATCH/waymo_mtr_smoke_16` and counts `16` and `2`.

```bash
env CUDA_VISIBLE_DEVICES= python tools/prepare_waymo_smoke.py \
  --training-shard "$SCRATCH/waymo_raw_smoke/training.tfrecord" \
  --validation-shard "$SCRATCH/waymo_raw_smoke/validation.tfrecord" \
  --output "$SCRATCH/waymo_mtr_bench_256" \
  --train-count 256 --validation-count 16
```

The base config filename is [`mrt+100_percent_data.yaml`](tools/cfgs/waymo/mrt+100_percent_data.yaml). Its training sample interval is 1. The number of scenarios available is determined by the processed dataset root. On Perlmutter, `$SCRATCH` belongs to the current account, so teammates should substitute a readable shared data path or prepare their own subset.

#### Full Waymo Motion dataset

Stage the 1,000 `training` and 150 `validation` Scenario TFRecord shards on Perlmutter Scratch. On a [NERSC data transfer node](https://docs.nersc.gov/systems/dtn/) with `gcloud` installed and signed in to a Waymo-authorized Google account, check space and inode quotas with `showquota`. Budget for both raw shards and the processed samples. Keep the original shard filenames. [Google Cloud Storage copy command](https://docs.cloud.google.com/sdk/gcloud/reference/storage/cp)

```bash
# Set SCRATCH to your Perlmutter Scratch path if the transfer shell omits it.
RAW="${SCRATCH:?Set SCRATCH to your Perlmutter Scratch path}/waymo_v1_3_1_raw"
SOURCE=gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
gcloud storage du -s -r "$SOURCE/training/" "$SOURCE/validation/"
mkdir -p "$RAW/training" "$RAW/validation"
gcloud storage cp --manifest-path="$RAW/training-transfer.csv" \
  "$SOURCE/training/training.tfrecord-*-of-01000" "$RAW/training/"
gcloud storage cp --manifest-path="$RAW/validation-transfer.csv" \
  "$SOURCE/validation/validation.tfrecord-*-of-00150" "$RAW/validation/"
```

From the Perlmutter login node, run these commands in the repo root with `CPU_ACCOUNT` set to an account with CPU allocation. The launcher uses the `mtr-prep` environment described above.

```bash
RAW="$SCRATCH/waymo_v1_3_1_raw"
PROCESSED="$SCRATCH/waymo_mtr_v1_3_1_full"
for split in training validation; do
  sbatch --account="${CPU_ACCOUNT:?Set CPU_ACCOUNT}" \
    --output="$SCRATCH/waymo_prep_${split}_%j.log" \
    tools/scripts/slurm_prepare_waymo_full.sh \
    --raw-root "$RAW" --output "$PROCESSED" --split "$split"
done
```

After an interruption, resubmit with the same paths. Completed shards retain their progress in `.shards`. Keep the raw inputs fixed during processing. For a trial, add `--max-shards 1` to the script arguments and use a separate output root. The full training index is `processed_scenarios_training_infos.pkl` and the validation index is `processed_scenarios_val_infos.pkl`. A split index is published only after all expected shards are complete and every indexed scenario has a matching sample. Use `PROCESSED` as `DATA_ROOT` after the required split indexes are present.

To process both splits on **one full Perlmutter GPU node**, submit this from the repo root after both downloads finish. This reserves all four GPUs and converts the splits sequentially with 32 CPU workers. The two-hour Slurm limit caps this submission at eight GPU-hours. If it times out, use the same output directory on resubmission to continue from the completed shards.

```bash
RAW="$SCRATCH/waymo_v1_3_1_raw"
PROCESSED="$SCRATCH/waymo_mtr_v1_3_1_full"
sbatch --account=m4431_g --qos=regular --constraint=gpu \
  --gpus-per-node=4 --cpus-per-task=128 --time=02:00:00 \
  --output="$SCRATCH/waymo_full_prep_%j.log" \
  tools/scripts/slurm_prepare_waymo_full.sh \
  --raw-root "$RAW" --output "$PROCESSED" --split both --workers 32
```

#### 16-GPU pipeline pilot and full training

With both split indexes present, run from the repo root. The pilot uses the 24-encoder and 24-decoder layer model, eight data-parallel replicas with two pipeline stages each, a global batch of 80, and two microbatches per replica. It writes a step-20 checkpoint, resumes to step 40 with the 20-epoch scheduler, and emits two timing reports.

```bash
module load pytorch/2.6.0
source "$HOME/.venvs/mtr-pp/bin/activate"
bash tools/scripts/submit_pipeline_16gpu_pilot.sh "$SCRATCH/waymo_mtr_v1_3_1_full" m4431_g
```

Once both jobs have completed, set `PILOT_DIR` to the directory printed by the submit script. Use both timing reports to estimate remaining wall time and GPU-hours. The estimator uses whole-loop time, including data loading, and projects the measured checkpoint cost separately. Check both Slurm exit codes and add walltime margin before submitting.

```bash
python tools/estimate_pipeline_budget.py "$PILOT_DIR"
```

For production, use the budgeted four-node launcher below. The 20-epoch training target stays fixed across allocations. The loop retains full-epoch checkpoints, saves recovery checkpoints every 250 steps, and uses the remaining walltime for training even when a full next epoch does not fit. It reports end-to-end timing every 250 steps using the normal loss-logging boundary. It begins the final checkpoint up to three minutes before the allocation expires.

```bash
cd "$HOME/DDL-Project"
module load pytorch/2.6.0
source "$HOME/.venvs/mtr-pp/bin/activate"
DATA="$SCRATCH/waymo_mtr_v1_3_1_full"
RUN="$SCRATCH/mtr_pp16_production"
PILOT="$SCRATCH/mtr_pp16_pilot_PSVbcYbq/checkpoints/step-000040"
bash tools/scripts/preflight_pipeline_production.sh "$DATA" "$RUN" "$PILOT" 39
python tools/submit_pipeline_production.py "$DATA" "$RUN" \
  --available-node-hours 39 --bootstrap "$PILOT" --dry-run
```

Set the balance from Iris before each submission. Remove `--dry-run` after preflight passes to submit a preempt allocation on four 80 GB GPU nodes. The submitter protects three charged node-hours for validation and one for overhead. A surviving allocation can use the remaining balance at the discounted rate. A replacement allocation is admitted only if at least eight charged node-hours remain after reserves, since NERSC bills four nodes at full rate for the first two hours. Each attempt's charge is computed from its final Slurm allocation record. After an interruption, rerun the command with the same run directory, bootstrap path and precision option. The trainer automatically selects the latest complete checkpoint. Keep full-epoch checkpoints and their logs for comparisons even if training finishes partway through a later epoch.

Plan to evaluate one full-epoch checkpoint on one GPU under `shared`. Three charged node-hours correspond to 12 hours on one GPU at the shared rate. For 44,097 scenarios that allows 10 hours for inference at roughly 1.23 scenarios per second, plus two hours for setup, output and metrics. Confirm the rate from the evaluation progress log. This is a planning estimate until the full validation path runs.

The default `--tf32 auto` checks the first two upcoming batches twice in FP32 and once with CUDA matmul TF32. It compares loss, the global pre-clip gradient norm, and sampled post-clip gradients for both stages. The check restores RNG and model buffers and performs no optimizer updates. A finite discrepancy beyond the FP32 repeatability thresholds keeps TF32 off. The chosen precision is recorded and reused on resume. A passing startup check does not replace Waymo validation.

Export the selected published checkpoint on CPU before evaluating. Use the same replica's encoder and decoder weights and running buffers. The evaluator explicitly requires every model key and tensor shape to match. If the training environment lacks TensorFlow, probe the separate `mtr-prep` environment with `CUDA_VISIBLE_DEVICES='' python mtr/datasets/waymo/waymo_eval.py --help`. For a combined preflight, set `MTR_WAYMO_METRICS_PYTHON` to the Python executable in a validated metrics environment.

```bash
PP_CHECKPOINT="$RUN/checkpoints/step-030435"
EXPORTED="$RUN/waymo-epoch-5.pth"
python tools/export_pipeline_checkpoint.py "$PP_CHECKPOINT" "$EXPORTED"
# Run the following command in a separate GPU allocation.
python tools/test.py --cfg_file tools/cfgs/waymo/mtr_24e24d_full.yaml \
  --ckpt "$EXPORTED" --strict-ckpt --predictions-only --batch_size 2 \
  --set DATA_CONFIG.DATA_ROOT "$DATA"
```

Use the logged `result.pkl` path for CPU scoring in the `mtr-prep` environment. Release the GPU allocation after prediction export.

```bash
CUDA_VISIBLE_DEVICES='' python mtr/datasets/waymo/waymo_eval.py \
  --pred_infos "$PREDICTIONS"
```

```bash
sbatch --account=m4431_g --qos=regular --time="${TRAIN_LIMIT:?Set TRAIN_LIMIT}" \
  --output="$PILOT_DIR/train_%j.log" \
  tools/scripts/slurm_train_pipeline_16gpu.sh tools/cfgs/waymo/mtr_24e24d_full.yaml \
  --data-root "$SCRATCH/waymo_mtr_v1_3_1_full" --batch-size 80 --microbatches 2 --epochs 20 \
  --checkpoint-dir "$PILOT_DIR/checkpoints" --resume "$PILOT_DIR/checkpoints/step-000040"
```

## Reproduce the training checks

Run with the `mtr-pp` environment active and GPUs allocated to the Slurm step. The first command verifies a single optimizer step on one GPU. The second verifies the two-microbatch pipeline against a one-GPU reference on a two-GPU allocation.

```bash
CFG=tools/cfgs/waymo/mrt+100_percent_data.yaml
SMOKE="$SCRATCH/waymo_mtr_smoke_16"

srun --ntasks=1 --gpus=1 python tools/mtr_single_gpu_smoke.py \
  --cfg-file "$CFG" --data-root "$SMOKE" --batch-size 2

srun --ntasks=1 --gpus=2 python -m torch.distributed.run \
  --standalone --nproc-per-node=2 tools/mtr_pipeline_distributed_parity.py \
  --cfg-file "$CFG" --data-root "$SMOKE" --batch-size 4 --microbatches 2
```

The two-microbatch parity run matched the loss at `41877.109375` and checked 699 gradient tensors and 719 parameter updates. The repeatability gate compares per-stage relative errors with two one-GPU repeats under bounded tolerances. The four-GPU smoke run completed two steps with identical stage replicas. The eight-GPU smoke ran all 16 scenarios in one optimizer step and saved a stage checkpoint.

Submit a standalone eight-GPU smoke run from the login node. `sbatch` requests the allocation. Set `GPU_ACCOUNT` to your team’s GPU account, for example `m4431_g`.

```bash
sbatch --account="$GPU_ACCOUNT" --qos=debug \
  --output="$SCRATCH/mtr_pp_smoke_%j.log" \
  tools/scripts/slurm_train_pipeline_8gpu.sh "$CFG" \
  --data-root "$SMOKE" --batch-size 16 --microbatches 2 --steps 1 \
  --checkpoint-dir "$SCRATCH/mtr_pp_smoke_$(date +%Y%m%d_%H%M%S)"
```

The runner saves one file per stage on two GPUs and one file per replica-stage pair on four or eight GPUs. A step directory becomes visible at its final path after all ranks finish writing. It includes model and optimizer state, CPU and CUDA RNG states, and the completed step. Resume with `--resume <step-directory>` and a larger `--steps` total using the same topology, model, data root, seed, batch size, and microbatch count. The [handoff](docs/PP_HANDOFF.md#eight-gpu-resume-check) has the proposed eight-GPU restart command.

## Matched benchmark methodology

- Use one Slurm allocation of **two nodes and eight GPUs** for both runs. Start fresh workers for DDP and then PP on the same hosts.
- Use the same MTR YAML, FP32, AdamW with the initial learning rate of `1e-4`, local BatchNorm, and a global batch of **16**. DDP receives two scenarios per rank. PP receives four per replica, split into two microbatches of two. Both receive the same ordered scenarios using the shared seed-`666` batch planner.
- Run **60 optimizer steps**, with **10 warmup** and **50 measured**. Each experiment measures **800 scenario visits**. The 256-scenario subset is revisited across epochs, and the benchmark is for systems performance rather than model quality.
- Time from immediately before optimizer zeroing to after the optimizer update, with CUDA synchronization at the measurement boundaries. Forward, backward, communication, gradient clipping, and optimizer work are included. Data loading and checkpoint writes are outside the step timer. Use the slowest physical rank for each step and count each PP replica’s scenarios once.
- Record per-rank peak CUDA allocator memory from the start of training, including warmup. Compare the maximum allocated or reserved bytes across GPUs and state which metric is used. DDP and PP have different training-wall-time scopes, so the primary comparison uses optimizer-step time, scenario throughput, and peak allocator memory.
- Profile DDP in a separate five-step launch on the same nodes, with two profiler warmup and three captured steps. One rank per node writes a CPU/CUDA trace and a summary. The comparison keeps the timings from the unprofiled runs.

The modes differ in how they group targets for loss reduction and update BatchNorm buffers. These differences matter for any future accuracy comparison. The DDP comparison mode runs a single 60-step segment so it avoids clearing the CUDA cache and saving a checkpoint after every step on the tiny subset. The original DDP entry point remains available for normal epoch-based runs.

### Submit a matched benchmark

Submit from the login node with `mtr-pp` active. The optional depth arguments enable scaling through `NUM_ATTN_LAYERS` and `NUM_DECODER_LAYERS`. The launcher writes one expanded config for both modes and preserves the base YAML. It prints the output directory and checks hostnames, parameter counts, dataset size, and measured step and scenario counts.

```bash
cd "$HOME/DDL-Project"
CFG=tools/cfgs/waymo/mrt+100_percent_data.yaml
DATA="$SCRATCH/waymo_mtr_bench_256"

sbatch --account="$GPU_ACCOUNT" --qos=debug \
  --output="$SCRATCH/mtr_standard_256_%j.log" \
  tools/scripts/slurm_compare_ddp_pp_8gpu.sh "$CFG" "$DATA"

sbatch --account="$GPU_ACCOUNT" --qos=debug \
  --output="$SCRATCH/mtr_scaled_%j.log" \
  tools/scripts/slurm_compare_ddp_pp_8gpu.sh "$CFG" "$DATA" 24 24
```

Each job stores `ddp.json`, `pp.json`, the runner logs, and `ddp_profile/rank-00.*` and `rank-04.*` under `$SCRATCH/mtr_matched_<job-id>/`. The profiling run also has its own timing JSON. Use `sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode` to verify completion. Use job-specific directories and tags to preserve earlier runs.

## Results

### Matched comparisons on 256 scenarios

| Model | Parameters | Slurm job | DDP ms/step | PP ms/step | DDP scenarios/s | PP scenarios/s | DDP peak allocated | PP peak allocated |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Standard, 6 encoder / 6 decoder layers | 65,781,334 | `62295218` | 307.87 | 404.33 | 51.97 | 39.57 | 5.63 GiB | 4.01 GiB |
| Scaled, 24 encoder / 24 decoder layers | 247,226,824 | `62294886` | 1,046.84 | 1,439.24 | 15.28 | 11.12 | 18.07 GiB | 12.43 GiB |

PP cut peak allocated memory by **1.62 GiB (28.8%)** at standard depth and **5.64 GiB (31.2%)** at scaled depth. DDP delivered **31.3%** and **37.4%** more throughput, respectively. Both modes fit the 247.2M model at batch 16. Maximum capacity and prediction quality remain open. Each DDP/PP pair used the same physical nodes within its job. The model-size pairs were submitted as separate jobs.

### Earlier experiments and debugging evidence

| Job or check | Result and use |
|---|---|
| `62292395`, two-GPU resume | Fresh workers loaded step 2, processed steps 3 and 4, and saved step 4. |
| `62293043`, four GPUs | Two replicas trained on disjoint scenarios and matching stage parameters were identical after two steps. |
| `62293431`, eight GPUs | Four replicas consumed all 16 scenarios in one step with synchronized parameters and saved a checkpoint. |
| `62293697`, `62293777`, `62293897`, early timing | PP measured 414 ms/step. DDP measured 6,087 ms/step with SyncBatchNorm and 5,650 ms/step with local BatchNorm. These were four measured steps on a 16-scenario subset on different allocations. The DDP path also cleared CUDA cache and saved at each one-step epoch. The matched comparison supersedes these timings. |
| `62294295`, matched 16-scenario check | DDP measured 300.03 ms/step and 5.43 GiB peak allocated. PP measured 410.32 ms/step and 3.72 GiB. The matched 256-scenario comparisons extend this result. |

The standard-model DDP profile from `62294295` showed about **232 ms per profiled step** in the combined backward/DDP CPU region. NCCL all-reduce accounted for roughly **35–43 ms per profiled step**, or **20–23% of recorded CUDA time**, on the two profiled ranks. CPU regions include waiting, and communication and computation can overlap. These figures do not establish a network-dominated critical path. The standard model has 5.12M encoder parameters and 60.66M decoder parameters, yet an encoder GPU reached the highest allocated-memory peak in the first PP benchmark. Stage memory should be measured directly when evaluating a different partition.

## Troubleshooting

| Symptom | Check |
|---|---|
| Missing `processed_scenarios_training_infos.pkl` | Check the data root on Perlmutter before allocating GPUs. It must contain both processed split directories and their info pickle files. |
| Shared GPU allocation rejects the CPU request | For one or two GPUs, use `shared_interactive` with the default CPU resource request. Use a full-node `interactive` allocation for four GPUs. |
| Job disappears from `squeue` | Use `sacct` to distinguish completion, a timeout, and a failure. Check the job-specific log and the last `PASS` line. |
| NCCL failure before model training | Check that each rank can see its GPU and that both pipeline point-to-point and stage replica all-reduce preflights pass. The working four- and eight-GPU path uses independently initialized communicators. |
| Small gradient differences in parity | Use the one-GPU repeatability controls and the per-stage checks. Custom attention kernels can introduce numerical variation between otherwise identical runs. |

## Next steps and limitations

1. **Verify eight-GPU restart and resume.** Use a completed PP checkpoint with the same configuration and data. Confirm the first resumed step and replica parameter agreement.
2. **Agree on the team protocol.** Confirm shared DDP, PP, and TP workloads, global batch and precision, timing boundaries, repeat counts, capacity-test criteria, and GPU budget before final experiments.
3. **Measure capacity after agreement.** Try global batches of 32 and 64 on the 247.2M model and increase only if warranted. Run each strategy independently or adapt the paired launcher to record an OOM and continue. The current paired launcher exits when a run fails.
4. **Add validation if required.** Export a full model from a single PP replica with its BatchNorm buffers, verify evaluation dependencies, and evaluate PP and DDP on the same Waymo split after comparable training. Official quality metrics remain unmeasured in these runs.
5. **Profile PP or tune the schedule if needed.** Measure stage compute, transfer time, and idle time before attempting a different schedule or splitting decoder layers.

Share code, configs, launch commands, and benchmark summaries. Keep raw and processed Waymo data, intention-point assets, checkpoints, credentials, and raw profiling traces outside Git. Upstream model credit and citations are preserved in [README_UPSTREAM.md](README_UPSTREAM.md).
