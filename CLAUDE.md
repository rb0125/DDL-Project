# Project context for AI assistants

This file gives an assistant (Claude Code or similar) the context needed to help someone work in this repository. Read it before answering questions or changing code here.

## What this project is

A Rutgers Distributed Deep Learning course project. The team trains **Motion Transformer (MTR)**, a model that predicts future trajectories of traffic agents, on the **Waymo Open Motion Dataset v1.3.1** using NERSC **Perlmutter** (4 NVIDIA A100 GPUs per node). The goal is a systems comparison of three ways to spread training over GPUs: step time, throughput, GPU memory and scaling. Model accuracy is secondary and mostly unmeasured.

The code started as the upstream MTR repository (`README_UPSTREAM.md` on some branches, `README.md` on others).

## Branches

| Branch | Method | State |
|---|---|---|
| `main` | Data parallel (DDP) baseline, benchmark tooling, Slurm scripts | Merged. See `docs/DP_BASELINE.md`. |
| `pipeline-parallel` | Pipeline parallel (PP): encoder and decoder on different GPUs, own trainer `tools/train_pipeline.py` | Not merged. See `docs/PP_HANDOFF.md` on that branch. |
| `tensor-parallel` | Tensor parallel (TP): every transformer layer split across GPUs, `--tp_size` flag on `tools/train.py`. TP always runs together with DDP: GPUs form TP groups of `tp_size`, and DDP averages gradients between the groups (16 GPUs with `--tp_size 2` = 8 groups). | Not merged. See `docs/TP_HANDOFF.md`. |

`pipeline-parallel` and `tensor-parallel` both branch from the DDP baseline. Merging them conflicts in one file, `tools/train_utils/train_utils.py` (both wrap the gradient-clipping line).

## Where to look first

- `docs/TP_HANDOFF.md`: **start here for TP.** Part 1 is an exact step-by-step runbook for the agreed run (24+24 layers, 20% data, 20 epochs, global batch 80, on 16 GPUs across 4 nodes: 2-way tensor parallel × 8-way data parallel) with a check after every step. Part 2 lists what has been measured. Part 3 explains the TP code and the rules it relies on. When guiding someone through the run, follow Part 1 in order, one block at a time, and confirm each check before moving on.
- `docs/TRAIN_EVAL.md`: training commands and the TP usage notes.
- `docs/DP_BASELINE.md`: the DDP baseline, benchmark definitions, resume behavior.
- `mtr/utils/tensor_parallel.py`: all TP machinery.
- `tools/scripts/test_tensor_parallel.py`: the TP correctness test.

## Layout

```
mtr/models/context_encoder/      scene encoder (polyline encoders + transformer layers with local attention)
mtr/models/motion_decoder/       decoder with intention queries, prediction heads, losses
mtr/models/utils/transformer/    encoder/decoder layers and the two attention modules
mtr/ops/                         custom CUDA kernels (local attention, kNN); built with `python setup.py develop`
mtr/datasets/                    Waymo preprocessing, dataset, sampler setup
mtr/utils/tensor_parallel.py     TP process groups, parallel layers, model sharding, checkpoint helpers
mtr/utils/distributed.py         data-parallel coordinates (DistributedContext)
mtr/utils/benchmark.py           TrainingBenchmark: step time, throughput, GPU memory JSON
tools/train.py, tools/test.py    training and evaluation entry points
tools/train_utils/, eval_utils/  training loop, checkpointing, evaluation loop
tools/scripts/                   Slurm launchers and the TP test
tools/cfgs/waymo/                configs: 6+6 layers (mrt+100_percent_data), 12+12 (mtr_12e12d), 24+24 (mtr_24e24d_full)
```

## How to help someone here

- **Most users are beginners with cluster work.** Give shell commands as a few complete blocks that can be pasted whole, in order. A block that waits or polls is safest as a script written with a heredoc and run with `bash`. Do not put a command that prompts for input in the middle of a multi-line block.
- **Say whether a number is measured or estimated.** Measured values are in `docs/TP_HANDOFF.md`. Before recommending a long or expensive job, measure the step time and memory with a short debug-queue run.
- **GPU hours are scarce and shared.** All jobs charge one project account. Cost is nodes × wall hours; more nodes shortens the run but does not make it cheaper. Check the balance in NERSC Iris and coordinate with teammates before large jobs.
- **Nothing can be run from a laptop.** Training needs Linux, CUDA and the built extensions. The TP test has a `--cpu` mode that runs anywhere PyTorch is installed.
- **Comparisons need a shared workload.** DDP, PP and TP numbers are only comparable with the same model depth, data, global batch, GPU count, TF32 setting and seed. This is still an open team decision; ask what was agreed before producing "final" numbers.
- **Do not change model math silently.** Any edit to the transformer layers, attention modules or `tensor_parallel.py` must keep `tools/scripts/test_tensor_parallel.py` passing (see the handoff for how to run it).

## Perlmutter facts used by this project

- Software: `module load pytorch/2.6.0` (Python 3.12, CUDA 12.4, GCC 13), plus a venv created with `--system-site-packages` holding `easydict` and `tensorboardX`. Jobs must launch workers with `python -m torch.distributed.run`, not the bare `torchrun`, or the venv's packages are not found.
- Preprocessing uses a separate Python 3.10 environment with `tensorflow==2.12.0` and `waymo-open-dataset-tf-2-12-0==1.6.4`.
- Queues: `debug` (30 minutes, 2 running jobs per user, starts fast), `regular` (up to 48 hours, can wait many hours), `interactive` via `salloc`. 80 GB GPUs: `--constraint="gpu&hbm80g"`; 40 GB: `"gpu&hbm40g"`.
- `$SCRATCH` is per-user, private by default and purged when unused; keep results that matter elsewhere.
- Dataset counts after preprocessing: 486,995 training and 44,097 validation scenarios for the full set.
