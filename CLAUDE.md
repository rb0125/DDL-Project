# Context for AI assistants

## The task

Help the user run one tensor-parallel (TP) training job of Motion Transformer (MTR) on NERSC Perlmutter. The full procedure is in **`docs/TP_HANDOFF.md`**. Follow it in order, one block at a time, and confirm each step's **Check** before moving on.

| | |
|---|---|
| Model | 24 encoder + 24 decoder layers (`tools/cfgs/waymo/mtr_24e24d_full.yaml`) |
| Data | 20% of Waymo Motion v1.3.1, taken as every 5th scenario of the full training set (`DATA_CONFIG.SAMPLE_INTERVAL.train 5`, 97,399 of 486,995), as in the original MTR 20% config. The full dataset must be downloaded and preprocessed. |
| Epochs | 20 |
| GPUs | 4 nodes, 16 GPUs (80 GB A100) |
| Parallelism | `--tp_size 2`: 2-way tensor parallel × 8-way data parallel (DDP) |
| Global batch | 80 |

`--tp_size 2` splits every transformer layer over 2 GPUs. The 16 GPUs form 8 such pairs, and DDP averages gradients between the pairs automatically. There is no separate DDP flag.

## How to help

- The user is new to cluster work. Give commands as complete blocks that can be pasted whole, one at a time. Do not put a command that asks for input in the middle of a block.
- Nothing can be run from a laptop: training needs Perlmutter. The user runs the commands and pastes the output back.
- GPU hours are limited and shared by the team. Do not suggest extra long jobs. The short test in step 7 must pass before the long job in step 8.
- Use the commands in the guide as written. Do not change the node count, batch size, config or flags.
- If a step fails, check the table at the end of the guide first.

## Files for this task

| File | Purpose |
|---|---|
| `docs/TP_HANDOFF.md` | The step-by-step guide |
| `tools/scripts/slurm_train_16gpu.sh` | Slurm launcher for 4 nodes × 4 GPUs |
| `tools/cfgs/waymo/mtr_24e24d_full.yaml` | Model and optimizer settings |
| `tools/train.py` | Training entry point (`--tp_size`, `--tf32`) |
| `mtr/utils/tensor_parallel.py` | The tensor-parallel implementation |

## Perlmutter facts

- Software: `module load pytorch/2.6.0` plus a venv with `easydict` and `tensorboardX`. Preprocessing uses a separate Python 3.10 environment with TensorFlow 2.12.
- Queues: `debug` (30 minutes, 2 running jobs per user), `regular` (long jobs, may wait hours), `interactive` through `salloc`.
- 80 GB GPUs are requested with `--constraint="gpu&hbm80g"`. This model does not fit on 40 GB GPUs at this batch size.
- Cost is nodes × wall hours.
