# Tensor Parallelism Handoff

How to set up, check and run tensor-parallel (TP) MTR training on NERSC Perlmutter, and what has been measured so far. Everything here was run from the `tensor-parallel` branch.

## Status

- **Works:** TP training end to end (train, checkpoint every epoch, resume), on 4 GPUs of one node.
- **Verified:** split layers match the normal layers (outputs, gradients, checkpoints) to about 1e-6 on real A100s.
- **Not done:** multi-node TP runs (8 or 16 GPUs), validation accuracy (minADE, mAP), a benchmark matched to the DDP/PP protocol.

### Measured results

All on Perlmutter A100s, `--tp_size 2`, one node with 4 GPUs (2 TP groups, so data parallel size 2).

| Model | Scenarios per TP group | Step time | Peak GPU memory (allocated) | Notes |
|---|---|---|---|---|
| Standard MTR, 6+6 layers, 66M parameters | 8 | 474 ms | 14.7–15.3 GB | 20 epochs on 20% data: 16 h 08 m, 16.1 node-hours, job `62726698` |
| Same, plain DDP on 4 GPUs (4 per GPU) | – | ~410 ms | – | short run; TP is about 16% slower at this size |
| 24+24 layers, 247M parameters | 10 | 1,820 ms | 42.5 GiB | 80 GB GPUs, job `62817282` |
| 24+24 layers, with `--tf32` | 10 | 1,660 ms | 42.5 GiB | job `62817283` |
| 24+24 layers on 40 GB GPUs | 10 | – | out of memory | job `62817284` |

The 6-layer numbers were taken before the all-reduce fusion (commit `166170b`); its effect on step time has not been measured on GPUs yet.

The standard model fits easily on one GPU, so TP only adds overhead there. It becomes useful when memory is the limit: a deep model with a large batch.

## What TP does here

`--tp_size N` splits every transformer encoder and decoder layer across `N` GPUs (a TP group): attention heads are divided between them and each feed-forward block is split the same way. All GPUs of a group process the same batch. The rest of the GPUs are data parallel, so 4 GPUs with `--tp_size 2` means 2 groups. Code: `mtr/utils/tensor_parallel.py`. Usage notes: [TRAIN_EVAL.md](TRAIN_EVAL.md#tensor-parallelism).

Rules: `tp_size` must divide the number of attention heads (8) and the GPU count. Keep `tp_size` at 4 or less so a group stays inside one node.

## One-time setup

Run on a Perlmutter login node. Replace `m4431_g` with your GPU account if different.

```bash
cat > $SCRATCH/mtr_env.sh <<'EOF'
module load pytorch/2.6.0
source $SCRATCH/mtr-venv/bin/activate
export NERSC_ACCOUNT=m4431_g
export MTR_REPO=$SCRATCH/DDL-Project
export MTR_ENV_SETUP=$SCRATCH/mtr_env.sh
EOF

cd $SCRATCH
git clone git@github.com:rb0125/DDL-Project.git      # private repo: needs an SSH key added to GitHub
cd DDL-Project && git checkout tensor-parallel

module load pytorch/2.6.0
python -m venv --system-site-packages $SCRATCH/mtr-venv
source $SCRATCH/mtr-venv/bin/activate
pip install easydict tensorboardX

mkdir -p data/waymo
wget -O data/waymo/cluster_64_center_dict.pkl \
  https://github.com/sshaoshuai/MTR/raw/master/data/waymo/cluster_64_center_dict.pkl
```

Build the CUDA extensions on a GPU node (the `pytorch/2.6.0` module already loads GCC 13 and CUDA 12.4):

```bash
source $SCRATCH/mtr_env.sh
salloc --nodes=1 --constraint=gpu --gpus=4 --qos=interactive --time=00:30:00 --account=$NERSC_ACCOUNT
# on the node:
source $SCRATCH/mtr_env.sh && cd $MTR_REPO
TORCH_CUDA_ARCH_LIST=8.0 CC=gcc CXX=g++ python setup.py develop
```

## Data

Waymo Open Motion Dataset **v1.3.1, scenario format**. Each person must accept the license at waymo.com/open with their own Google account.

```bash
# login node; install the gcloud CLI first (see cloud.google.com/sdk), then:
gcloud auth login --no-launch-browser
B=gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
mkdir -p $SCRATCH/waymo_raw/scenario/training $SCRATCH/waymo_raw/scenario/validation
gcloud storage cp -n "$B/training/training.tfrecord-*-of-01000" $SCRATCH/waymo_raw/scenario/training/
gcloud storage cp -n "$B/validation/validation.tfrecord-*-of-00150" $SCRATCH/waymo_raw/scenario/validation/
```

Preprocessing needs a separate Python 3.10 environment (`tensorflow==2.12.0`, `waymo-open-dataset-tf-2-12-0==1.6.4`, `tqdm`). On an interactive node:

```bash
cd $MTR_REPO/mtr/datasets/waymo
CUDA_VISIBLE_DEVICES= /path/to/waymo-env/bin/python -c "import sys; from data_preprocess import create_infos_from_protos as f; f(sys.argv[1], sys.argv[2], num_workers=48)" \
  $SCRATCH/waymo_raw/scenario $SCRATCH/waymo_processed_full
```

Measured: the full download is about 470 GB in a few minutes; preprocessing all 1,000 + 150 files takes about 20 minutes with 48 workers. The result is **486,995 training and 44,097 validation scenarios**, the same counts as the pipeline-parallel run. To use a subset, download fewer files (the first 200 training files give 97,631 scenarios) or set `--set DATA_CONFIG.SAMPLE_INTERVAL.train N`.

Scratch folders are private by default and are purged after weeks without use. To share one processed copy, put it in the project's community file system or open the folder's permissions.

## Check that TP is correct

On an interactive GPU node, from `tools/`:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/test_tensor_parallel.py              # TP=4
python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/test_tensor_parallel.py --tp_size 2   # TP=2 x DP=2
```

Each prints three `[PASS]` lines and `ALL PASSED`. Without GPUs, add `--cpu` (gloo backend, reference attention kernels).

## Run training

Submit from the repository root. `--set` must be the last option. Use a new `--extra_tag` for every new run; reusing one resumes that run from its newest epoch checkpoint.

**Short benchmark** (about 5–10 minutes, debug queue):

```bash
source $SCRATCH/mtr_env.sh && cd $MTR_REPO && mkdir -p $SCRATCH/mtr_bench
sbatch --account=$NERSC_ACCOUNT --qos=debug --time=00:30:00 \
  tools/scripts/slurm_train_4gpu.sh tools/cfgs/waymo/mtr_12e12d.yaml \
  --tp_size 2 --batch_size 20 --epochs 1 --workers 4 --extra_tag tp_bench \
  --not_eval_with_train --skip_final_eval --benchmark_warmup_steps 10 \
  --benchmark_output $SCRATCH/mtr_bench/tp_bench.json \
  --set DATA_CONFIG.DATA_ROOT /path/to/small/processed/data
```

**Long run** (regular queue). Change the config, epochs, time limit and data folder as needed:

```bash
sbatch --account=$NERSC_ACCOUNT --qos=regular --time=24:00:00 \
  tools/scripts/slurm_train_4gpu.sh tools/cfgs/waymo/mtr_12e12d.yaml \
  --tp_size 2 --batch_size 20 --epochs 10 --workers 8 --extra_tag tp_12L_20pct \
  --not_eval_with_train --skip_final_eval --benchmark_warmup_steps 10 \
  --benchmark_output $SCRATCH/mtr_bench/tp_12L_20pct.json \
  --set DATA_CONFIG.DATA_ROOT $SCRATCH/waymo_processed_20pct
```

Options that matter:

| Option | Meaning |
|---|---|
| `--tp_size 2` | GPUs per TP group. Leave it out for plain DDP. |
| `--batch_size` | Global batch, divided across TP groups (4 GPUs, `tp_size 2`: 2 groups). |
| `--tf32` | Faster matmul on A100s (about 9% on the 24-layer model). Use the same setting for every method being compared. |
| `--constraint="gpu&hbm80g"` (an `sbatch` option) | 80 GB GPUs. Required for the 24-layer model at 10 scenarios per group. |
| Config | `mrt+100_percent_data.yaml` (6+6), `mtr_12e12d.yaml` (12+12), `mtr_24e24d_full.yaml` (24+24). |

Planning numbers: wall time is about steps × step time, with steps = epochs × scenarios ÷ global batch. Node-hours are nodes × wall hours. The 12-layer step time has not been measured (about 1.0 s is interpolated).

## Monitor and collect results

```bash
squeue --me -o "%.10i %.12j %.4t %.10M %.10L %R"          # PD = waiting, R = running
grep -a "epoch:" slurm-<jobid>.out | tail -1               # progress: epoch, cur_iter, iter_cost, time left
sacct -j <jobid> -X --format=JobID,State,Elapsed,NNodes    # final state and node time
cat $SCRATCH/mtr_bench/<name>.json                          # step time, throughput, GPU memory
```

Checkpoints are in `output/waymo/<config name>/<extra_tag>/ckpt/`, one per finished epoch (the newest 5 are kept). They hold the full, un-split weights, so they load with any `tp_size`, including 1.

## Things that went wrong before

- **`No module named 'easydict'` in a job:** the workers ran the module's Python, not the venv's. Fixed in `slurm_train_4gpu.sh` (it launches through `python -m torch.distributed.run`); set `MTR_ENV_SETUP` as above.
- **Out of memory:** the 24-layer model at 10 scenarios per TP group needs 80 GB GPUs.
- **Debug queue:** at most 2 of your jobs run at once and each is limited to 30 minutes.
- **Benchmark JSON:** `gpu_count` counts TP groups, not GPUs. Use `physical_gpu_count` (present from commit `166170b`).
- **Loss in the log** is a single batch and is noisy; average it per epoch before reading a trend.
- **Learning rate:** the configs only decay it at epochs 22–28, so runs of 20 epochs or fewer train at a constant rate unless `OPTIMIZATION.DECAY_STEP_LIST` is changed.

## Open decisions for the team

1. One shared workload for DDP, PP and TP: model depth, data fraction, global batch, GPU count, TF32, seed, epochs.
2. A matched TP benchmark in the DDP/PP protocol (two nodes, 8 GPUs, global batch 16, 256 scenarios), so TP can sit in the same table.
3. A capacity test: the largest batch plain DDP fits on one GPU against what TP fits, at the chosen depth.
4. Whether accuracy is required. If so, evaluate all methods at the same epoch on the same validation split.
