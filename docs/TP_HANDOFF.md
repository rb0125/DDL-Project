# Tensor Parallelism Handoff

This guide lets a teammate (or their AI assistant) run tensor-parallel (TP) MTR training on NERSC Perlmutter from scratch. Part 1 is an exact runbook for the agreed run. Part 2 has the measured results. Part 3 explains how the code works and what must not be broken.

**The run:** tensor parallelism, 24 encoder + 24 decoder layers (`tools/cfgs/waymo/mtr_24e24d_full.yaml`), 20% of the Waymo Motion training data, 20 epochs.

| | |
|---|---|
| Branch | `tensor-parallel` of `rb0125/DDL-Project` |
| GPUs | **16 GPUs on 4 nodes**, A100 **80 GB**: 2-way tensor parallel (`--tp_size 2`) × 8-way data parallel (DDP) |
| How they combine | The 16 GPUs form 8 TP groups of 2 GPUs. Each group holds one copy of the model, split over its 2 GPUs. DDP averages gradients between the 8 groups. |
| Global batch | 80 (10 scenarios per TP group) |
| Data | first 200 of 1,000 training files = 97,631 scenarios; 1,221 steps per epoch |
| Precision | `--tf32` on |
| Expected time | about 35–40 min per epoch, **about 12–14 h** for 20 epochs. Projected: 24,420 steps × 1.66 s (measured on one node at the same 10 scenarios per group) plus 10–20% for syncing across 4 nodes, which has not been measured. |
| Expected cost | **about 50–55 GPU node-hours** (4 nodes × wall hours) |
| Peak GPU memory | 42.5 GiB allocated, about 50 GiB reserved (measured on one node). Does **not** fit on 40 GB GPUs. |
| Slurm request | **4 nodes, 4 GPUs per node**: `--nodes=4 --gpus-per-node=4 --constraint="gpu&hbm80g"`. Every training command below includes it. A job on fewer nodes is the wrong run. |
| Not yet tested | TP across more than one node, and resuming a TP run. Step 7 tests both before the long job. |

Check the project's GPU balance in [Iris](https://iris.nersc.gov) before starting. One account pays for the whole team.

---

## Part 1: Runbook

Rules for every step:

- Run commands on a Perlmutter **login node** unless the step says "on the GPU node".
- Paste **one block at a time** and wait for the prompt to return. Pasting ahead while a command is running or asking a question loses lines.
- Each step ends with a **Check**. Do not go on until it passes.
- Steps 1–7 are one-time setup (about 1.5 hours, mostly waiting). Steps 8–10 are the run.

### Step 0: What you need first

1. A NERSC account that belongs to project `m4431`, and its GPU account name. List yours with:
   ```bash
   sacctmgr show assoc user=$USER format=account
   ```
   The GPU account is the one ending in `_g` (for this project `m4431_g`).
2. Read access to the private GitHub repository `rb0125/DDL-Project`.
3. A Google account that has accepted the license for the **Motion** dataset at https://waymo.com/open (sign in, open the download page, accept).

### Step 1: Setup file

This file sets the environment in every later step. Replace `m4431_g` if your GPU account is different.

```bash
cat > $SCRATCH/mtr_env.sh <<'EOF'
module load pytorch/2.6.0
source $SCRATCH/mtr-venv/bin/activate
export NERSC_ACCOUNT=m4431_g
export MTR_REPO=$SCRATCH/DDL-Project
export MTR_DATA=$SCRATCH/waymo_processed_20pct
export MTR_ENV_SETUP=$SCRATCH/mtr_env.sh
EOF
cat $SCRATCH/mtr_env.sh
```

**Check:** the file prints with six lines. (The `source` line will complain until step 3 creates the environment; that is expected.)

### Step 2: GitHub access from Perlmutter

```bash
ssh-keygen -t ed25519 -C "perlmutter" -f ~/.ssh/id_ed25519_github -N ""
printf 'Host github.com\n  IdentityFile ~/.ssh/id_ed25519_github\n' >> ~/.ssh/config && chmod 600 ~/.ssh/config
cat ~/.ssh/id_ed25519_github.pub
```

Copy the single printed line (it starts with `ssh-ed25519`). In a browser open https://github.com/settings/ssh/new, title `Perlmutter`, key type **Authentication Key**, paste the line, save. Then:

```bash
ssh -T git@github.com
```

Answer `yes` if asked to continue connecting.

**Check:** it prints `Hi <your-username>! You've successfully authenticated`.

### Step 3: Code and training environment

```bash
cd $SCRATCH
git clone git@github.com:rb0125/DDL-Project.git
cd $SCRATCH/DDL-Project
git checkout tensor-parallel
module load pytorch/2.6.0
python -m venv --system-site-packages $SCRATCH/mtr-venv
source $SCRATCH/mtr-venv/bin/activate
pip install easydict tensorboardX
mkdir -p data/waymo
wget -O data/waymo/cluster_64_center_dict.pkl https://github.com/sshaoshuai/MTR/raw/master/data/waymo/cluster_64_center_dict.pkl
python -c "import torch, easydict, tensorboardX; print('torch', torch.__version__, 'OK')"
ls -l data/waymo/cluster_64_center_dict.pkl tools/cfgs/waymo/mtr_24e24d_full.yaml
```

The "pytorch/2.6.0 is deprecated" message is harmless; keep this version, it is the one every result was measured with.

**Check:** `torch 2.6.0... OK`, and both files are listed (the `.pkl` is about 3.3 KB).

### Step 4: Download the data

Install the Google Cloud CLI and sign in:

```bash
cd $HOME
curl -O https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz
tar -xzf google-cloud-cli-linux-x86_64.tar.gz
./google-cloud-sdk/install.sh --quiet --path-update true
source ~/.bashrc
gcloud auth login --no-launch-browser
```

The last command prints a link. Open it in a browser, sign in with the Google account that accepted the Waymo license, and paste the code back. Then download the first 200 training files and all 150 validation files (about 125 GB, a few minutes):

```bash
B=gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
mkdir -p $SCRATCH/waymo_raw_20pct/scenario/training $SCRATCH/waymo_raw_20pct/scenario/validation
gcloud storage cp -n "$B/training/training.tfrecord-00[0-1][0-9][0-9]-of-01000" $SCRATCH/waymo_raw_20pct/scenario/training/ 2>&1 | tail -2
gcloud storage cp -n "$B/validation/validation.tfrecord-*-of-00150" $SCRATCH/waymo_raw_20pct/scenario/validation/ 2>&1 | tail -2
echo "training files: $(ls $SCRATCH/waymo_raw_20pct/scenario/training | wc -l)   validation files: $(ls $SCRATCH/waymo_raw_20pct/scenario/validation | wc -l)"
```

The screen stays quiet while each copy runs. If it says access denied, the signed-in Google account has not accepted the license. If it says reauthentication is required, run the `gcloud auth login` line again.

**Check:** `training files: 200   validation files: 150`.

### Step 5: Preprocessing environment

Preprocessing needs TensorFlow in a separate Python 3.10 environment.

```bash
module load conda
conda create -p $SCRATCH/waymo-env python=3.10 -y
conda activate $SCRATCH/waymo-env
pip install tensorflow==2.12.0 waymo-open-dataset-tf-2-12-0==1.6.4 tqdm
python -c "import tensorflow as tf; from waymo_open_dataset.protos import scenario_pb2; print('waymo OK', tf.__version__)"
conda deactivate
```

Messages about missing CUDA drivers or TensorRT are harmless.

**Check:** `waymo OK 2.12.0`.

### Step 6: Preprocess, build the CUDA code, run the correctness test (on a GPU node)

Get an interactive node with 80 GB GPUs:

```bash
source $SCRATCH/mtr_env.sh
salloc --nodes=1 --constraint="gpu&hbm80g" --gpus=4 --qos=interactive --time=01:00:00 --account=$NERSC_ACCOUNT
```

Wait until the prompt shows a node name such as `nid001234`. Then, **on the GPU node**, preprocess (about 6 minutes; the screen is quiet until each progress bar completes):

```bash
cd $SCRATCH/DDL-Project/mtr/datasets/waymo
CUDA_VISIBLE_DEVICES= $SCRATCH/waymo-env/bin/python -c "import sys; from data_preprocess import create_infos_from_protos as f; f(sys.argv[1], sys.argv[2], num_workers=48)" $SCRATCH/waymo_raw_20pct/scenario $SCRATCH/waymo_processed_20pct 2>&1 | grep -v "cuda\|CUDA\|Executor\|Placeholder\|NVRM\|GCC version\|nformation for host\|^\"$\|^\s*$"
echo "train: $(ls $SCRATCH/waymo_processed_20pct/processed_scenarios_training | wc -l)   val: $(ls $SCRATCH/waymo_processed_20pct/processed_scenarios_validation | wc -l)"
```

**Check:** `train: 97631   val: 44097`.

Still on the GPU node, build the CUDA extensions (a few minutes; "deprecated" compiler warnings are normal):

```bash
source $SCRATCH/mtr_env.sh
cd $MTR_REPO
TORCH_CUDA_ARCH_LIST=8.0 CC=gcc CXX=g++ python setup.py develop 2>&1 | tail -3
```

**Check:** the last line is `Finished processing dependencies for MotionTransformer==...`.

Still on the GPU node, run the TP correctness test, then leave the node:

```bash
cd $MTR_REPO/tools
python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/test_tensor_parallel.py --tp_size 2 2>&1 | grep "PASS\|FAIL\|ALL"
exit
```

**Check:** three `[PASS]` lines and `ALL PASSED`. The prompt is back on a login node.

### Step 7: Short 16-GPU smoke test and resume test (debug queue, about 15 minutes, about 1 node-hour)

This runs the real configuration (4 nodes, 16 GPUs, batch 80) on 4% of the data for one epoch, then starts a second job that must **resume** from the first one's checkpoint. Neither multi-node TP nor resuming a TP run has been tested before, so do not skip this step. It also gives the real 16-GPU step time.

```bash
source $SCRATCH/mtr_env.sh && cd $MTR_REPO && mkdir -p $SCRATCH/mtr_bench
SMOKE="tools/scripts/slurm_train_16gpu.sh tools/cfgs/waymo/mtr_24e24d_full.yaml --tp_size 2 --tf32 --batch_size 80 --workers 4 --extra_tag tp24_smoke16 --not_eval_with_train --skip_final_eval --benchmark_warmup_steps 5 --benchmark_output $SCRATCH/mtr_bench/tp24_smoke16.json"
TAIL="--set DATA_CONFIG.DATA_ROOT $MTR_DATA DATA_CONFIG.SAMPLE_INTERVAL.train 25"
J1=$(sbatch --parsable --account=$NERSC_ACCOUNT --qos=debug --time=00:20:00 --nodes=4 --gpus-per-node=4 --constraint="gpu&hbm80g" $SMOKE --epochs 1 $TAIL)
J2=$(sbatch --parsable --dependency=afterok:$J1 --account=$NERSC_ACCOUNT --qos=debug --time=00:20:00 --nodes=4 --gpus-per-node=4 --constraint="gpu&hbm80g" $SMOKE --epochs 2 $TAIL)
echo "smoke job: $J1   resume job: $J2"
squeue -j $J1,$J2 -o "%.10i %.6D %.4t %R"
```

The `squeue` line must show `4` under `NODES` for both jobs. Wait for both to finish (`squeue --me` shows nothing), then check them. Put the two job numbers in the first line:

```bash
cd $SCRATCH/DDL-Project; J1=PUT_SMOKE_JOB; J2=PUT_RESUME_JOB
sacct -j $J1,$J2 -X --format=JobID,State,Elapsed,NNodes
grep -ah "\[TP\]\|tensor_parallel_size\|total_batch_size" slurm-$J1.out | cut -c33-
grep -a "epoch:" slurm-$J1.out | tail -1 | grep -o "epoch: [^,]*\|cur_iter=[^,]*\|iter_cost=[^,]*"
grep -o '"average_optimizer_step_ms": [0-9.]*' $SCRATCH/mtr_bench/tp24_smoke16.json
echo "--- resume job ---"
grep -ac "Loading parameters from checkpoint" slurm-$J2.out
grep -a "epoch:" slurm-$J2.out | head -1 | grep -o "epoch: [^,]*"
grep -al "Traceback" slurm-$J1.out slurm-$J2.out
```

**Check:**

- both jobs are `COMPLETED` and the `NNodes` column says **4** for each;
- the log says `total_batch_size: 80` and `tensor_parallel_size: 2, data_parallel_size: 8`;
- the `[TP]` line says `tp_size=2, dp_size=8: sharded 24 encoder layers and 48 decoder layers`;
- `iter_cost` is about 1.7–2.1 s, and `average_optimizer_step_ms` (the more exact figure, it skips the warm-up steps) is about 1,700–2,100. **Write the step time down**: 24,420 × step seconds ÷ 3600 is the real length of the long run in hours. If it is far above 2.1 s, stop and tell the team before spending the hours;
- for the resume job: the count is `1` or more and its first progress line is `epoch: 1/2` (it continued instead of starting again at `0/2`);
- the last command prints nothing (no errors).

If the smoke job itself fails, do not submit step 8: copy the error (`tail -40 slurm-$J1.out`) to the team. If only the resume job starts at `epoch: 0/2` or fails, resume does not work: step 8 can still be submitted because it fits in one job, but a failure part-way would mean starting over.

### Step 8: Submit the 20-epoch run

```bash
source $SCRATCH/mtr_env.sh && cd $MTR_REPO && mkdir -p $SCRATCH/mtr_bench
J=$(sbatch --parsable --account=$NERSC_ACCOUNT --qos=regular --time=24:00:00 --nodes=4 --gpus-per-node=4 --constraint="gpu&hbm80g" tools/scripts/slurm_train_16gpu.sh tools/cfgs/waymo/mtr_24e24d_full.yaml --tp_size 2 --tf32 --batch_size 80 --epochs 20 --workers 8 --extra_tag tp24_20pct_e20 --not_eval_with_train --skip_final_eval --benchmark_warmup_steps 10 --benchmark_output $SCRATCH/mtr_bench/tp24_20pct_e20.json --set DATA_CONFIG.DATA_ROOT $MTR_DATA)
echo "training job: $J"
scontrol update JobId=$J MailType=BEGIN,END,FAIL
squeue --me -o "%.10i %.12j %.6D %.4t %.10M %.20S %R"
```

**Check:** the `NODES` column shows **4**. If it shows anything else, cancel the job (`scancel $J`) and submit again with the command exactly as written.

Write the job number down. NERSC emails you when it starts, ends or fails. Queue wait on `regular` can be many hours; an earlier 24-hour job waited about 11.

What each option does:

| Option | Meaning |
|---|---|
| `--qos=regular --time=24:00:00` | Long-job queue. The run needs about 12–14 h, so 24 h leaves a wide margin. |
| `--nodes=4 --gpus-per-node=4` | Request 4 nodes with 4 GPUs each: 16 GPUs. The launcher asks for the same thing; it is repeated here so the request is explicit. |
| `tools/scripts/slurm_train_16gpu.sh` | Launcher for 4 nodes with 4 GPUs each (16 processes, one per GPU). Do not use `slurm_train_4gpu.sh` for this run; that one is for a single node. |
| `--constraint="gpu&hbm80g"` | 80 GB A100s. On 40 GB GPUs this run fails with out of memory. |
| `tools/cfgs/waymo/mtr_24e24d_full.yaml` | The 24+24 layer model. Must be the first argument after the script. |
| `--tp_size 2` | 2-way tensor parallelism: each transformer layer is split over 2 GPUs. The other factor, 16 ÷ 2 = 8, is data parallel (DDP) automatically; there is no separate DDP flag. Leaving `--tp_size` out gives plain 16-way DDP. |
| `--tf32` | Faster matrix multiplication on A100s, about 9% on this model. |
| `--batch_size 80` | Global batch: 10 scenarios for each of the 8 TP groups. |
| `--epochs 20` | Number of passes over the 97,631 scenarios. |
| `--extra_tag tp24_20pct_e20` | Names the output folder. Resubmitting with the same tag resumes that run. |
| `--not_eval_with_train --skip_final_eval` | Skip validation scoring, which is not set up in this environment. |
| `--benchmark_output ...` | Writes step time, throughput and GPU memory as JSON when training ends. |
| `--set DATA_CONFIG.DATA_ROOT ...` | Where the processed data is. `--set` must be the **last** option. |

### Step 9: Monitor

Put the job number in the first line. Run this any time:

```bash
cd $SCRATCH/DDL-Project; J=PUT_TRAINING_JOB
sacct -j $J -X --format=JobID,State,Start,Elapsed,NNodes,NodeList%40
squeue -j $J -o "%.10i %.6D %.4t %.10M %.10L %.20S %R" 2>/dev/null
grep -a "epoch:" slurm-$J.out 2>/dev/null | tail -1 | grep -o "epoch: [^,]*\|cur_iter=[^,]*\|iter_cost=[^,]*\|time_cost(all): [^,]*"
ls output/waymo/mtr_24e24d_full/tp24_20pct_e20/ckpt/ 2>/dev/null | tail -3
grep -aq Traceback slurm-$J.out 2>/dev/null && echo "ERROR: run  tail -40 slurm-$J.out" || echo "no errors"
```

How to read it:

- `PENDING`: waiting in the queue. `squeue --me --start` shows an estimated start once Slurm has one.
- `NNodes` must be 4, and `NodeList` shows the 4 node names once the job runs.
- `RUNNING`: `epoch: 7/20` is the epoch in progress (counted from 0), `cur_iter=…/1221` the step inside it, `iter_cost` the seconds per step, `time_cost(all): spent/left` the time used and remaining for all 20 epochs.
- **After the first hour of running, compare the "left" time with `TIME_LEFT` from `squeue`.** If "left" is larger, the run will not finish in this job; that is fine as long as resume passed in step 7 (see below).
- A `checkpoint_epoch_N.pth` file appears after every finished epoch, about every 35–40 minutes. The newest 5 are kept.

If the job ends as `TIMEOUT`, `FAILED` after some epochs, or `NODE_FAIL`: submit the **exact command from step 8 again**, changing only `--time` if less is needed (45 minutes per remaining epoch plus 30 minutes). It continues from the newest finished epoch. The epoch that was in progress is repeated.

### Step 10: When it finishes

```bash
cd $SCRATCH/DDL-Project; J=PUT_TRAINING_JOB
sacct -j $J -X --format=JobID,State,Start,End,Elapsed,NNodes,ExitCode
cat $SCRATCH/mtr_bench/tp24_20pct_e20*.json
grep -a "epoch:" slurm-$J.out | sed -n 's/.*epoch: \([0-9]*\)\/20.*, loss=\([0-9.]*\).*/\1 \2/p' | awk '{s[$1]+=$2;n[$1]++} END{for(e=0;e<20;e++) if(n[e]) printf "epoch %2d  mean loss %7.1f\n", e, s[e]/n[e]}'
mkdir -p $HOME/mtr_results/tp24_20pct_e20
cp $SCRATCH/mtr_bench/tp24_20pct_e20*.json slurm-$J.out $HOME/mtr_results/tp24_20pct_e20/
cp output/waymo/mtr_24e24d_full/tp24_20pct_e20/log_train_*.txt output/waymo/mtr_24e24d_full/tp24_20pct_e20/ckpt/checkpoint_epoch_20.pth $HOME/mtr_results/tp24_20pct_e20/
ls -lh $HOME/mtr_results/tp24_20pct_e20/
```

**Check:** state `COMPLETED`, and `checkpoint_epoch_20.pth` is among the copied files. `$SCRATCH` is purged when unused, so the copy to `$HOME` matters.

Report to the team: the job number(s), the Git commit (`git -C $SCRATCH/DDL-Project rev-parse --short HEAD`), `average_optimizer_step_ms`, `training_throughput_scenarios_per_second`, peak GPU memory, total elapsed time and node-hours (`Elapsed` × `NNodes`), and the per-epoch mean loss.

Notes on the benchmark file: `gpu_count` counts TP groups (8), not GPUs; `physical_gpu_count` (16) is the real number. The memory list has one entry per TP group, not per GPU. If the run was resumed, each job writes its own file, with `resume_epoch_N` in the name, covering only that job's steps.

---

## Part 2: What has been measured

All on Perlmutter A100s with `--tp_size 2` on one node (4 GPUs, 2 TP groups).

| Model | Scenarios per TP group | Step time | Peak GPU memory (allocated) | Source |
|---|---|---|---|---|
| 6+6 layers, 66M parameters | 8 | 474 ms | 14.7–15.3 GB | 20 epochs on 20% data: 16 h 08 m, 16.1 node-hours, job `62726698` |
| 6+6 layers, plain DDP on 4 GPUs (4 per GPU) | – | about 410 ms | – | short run, job `62726139` |
| 24+24 layers, 247M parameters | 10 | 1,820 ms | 42.5 GiB | 80 GB GPUs, job `62817282` |
| 24+24 layers with `--tf32` | 10 | 1,660 ms | 42.5 GiB | job `62817283` |
| 24+24 layers on 40 GB GPUs | 10 | – | out of memory | job `62817284` |

- The 6-layer rows were measured before the all-reduce fusion (commit `166170b`). The 24-layer rows include it.
- At 6 layers the model fits easily on one GPU, so TP is pure overhead: about 16% slower than DDP.
- Never measured: 12+12 layers, TP across more than one node, validation accuracy for any TP run, resume of a TP run (step 7 is the first test).
- For reference, the pipeline-parallel branch reports for the 24-layer model, on 8 GPUs with global batch 16: DDP 1,047 ms/step and 18.1 GiB, PP 1,439 ms/step and 12.4 GiB. Those use a different batch and GPU count, so they are not directly comparable with the TP rows.

Planning: wall time ≈ steps × step time, steps = epochs × scenarios ÷ global batch, node-hours = nodes × wall hours. More nodes shorten a run but do not make it cheaper.

The configs lower the learning rate only at epochs 22–28, so a 20-epoch run trains at a constant rate. Changing that (`OPTIMIZATION.DECAY_STEP_LIST`) is a team decision and must be the same for every method compared.

---

## Part 3: Implementation notes

For anyone, human or AI, who has to debug or change the TP code.

### Process layout

`tensor_parallel.initialize_model_parallel(tp_size)` builds two families of process groups from the global ranks:

- **TP groups** are consecutive ranks: with 4 ranks and `tp_size=2`, `[0,1]` and `[2,3]`. Ranks in one group hold different slices of the same layers and must see **the same batch**.
- **DP groups** are strided: `[0,2]` and `[1,3]`. Ranks in one DP group hold the same slice, and DDP averages their gradients.

`torchrun` numbers ranks node by node, so with `tp_size` ≤ 4 a TP group never spans nodes. On 16 GPUs with `tp_size=2` the TP groups are `[0,1] [2,3] … [14,15]` (two per node) and the two DP groups are the even and the odd ranks, each spanning all 4 nodes. With `tp_size=1` every helper in the module is a no-op and the code behaves like the DDP baseline.

### What is split

`apply_tensor_parallel(model)` replaces modules in place, after the full model is built and before the optimizer and DDP wrapper are created:

- every `TransformerEncoderLayer` and `TransformerDecoderLayer`: attention heads are divided across the group, `linear1` becomes `ColumnParallelLinear` and `linear2` becomes `RowParallelLinear`;
- attention output projections (`out_proj`) become `RowParallelLinear`;
- in the decoder, the eleven `sa_*_proj` / `ca_*_proj` projections become `ColumnParallelLinear`.

Everything else is replicated on every rank: polyline encoders, LayerNorms, the query and prediction heads, the losses.

### The two communication primitives

- `copy_to_tp_region(x)`: identity in the forward pass; in the backward pass it **all-reduces the gradient** over the TP group. Used where a replicated tensor enters split computation.
- `reduce_from_tp_region(x)`: all-reduces partial results in the forward pass; identity in the backward pass. Used inside `RowParallelLinear`.

Rules that must hold:

1. **A residual connection must use the original tensor, never the copied one.** The residual path carries a complete gradient on every rank; passing it through `copy_to_tp_region` would sum identical gradients and multiply them by `tp_size`.
2. **Every input to a `ColumnParallelLinear` must be copied exactly once.** Either the layer copies it itself (`input_is_copied=False`), or the caller copies it once and shares it between several projections (`input_is_copied=True`), which merges their backward all-reduces. The flags are set in `_shard_decoder_layer` / `_shard_encoder_layer` and must match the `forward` code of the layers.
3. **Only split modules copy.** `MultiheadAttentionLocal._proj_qkv` copies only when its own `tensor_parallel` attribute is set. Copying in an un-split module while TP is on doubles gradients.
4. In `TransformerDecoderLayer.forward`, `n_model` must stay the full width of `tgt`. Projection outputs are narrower under TP.

### Things outside the layers that TP depends on

- **Same model on every rank:** `sync_random_seed` seeds all ranks identically before the model is built, so the slices come from one consistent initialization. `set_dp_seed` then gives each DP replica its own dropout stream while keeping it identical inside a TP group.
- **Same data inside a TP group:** samplers use the data-parallel rank and size (`get_dp_rank`, `get_dp_world_size`), not the global ones.
- **DDP and SyncBatchNorm** use the DP group as their process group.
- **Evaluation** must not wrap a TP model in a world-wide DDP: DDP broadcasts rank 0's weights and would overwrite the other ranks' slices. `eval_utils.py` skips the wrap when TP is on, and result merging keeps one copy per TP group.
- **Gradient clipping** (`tensor_parallel.clip_grad_norm_`) sums the squared norms of split parameters over the TP group and counts replicated parameters once.
- **Checkpoints** store full, un-split weights (`gather_full_state_dict`), so they load with any `tp_size`. Optimizer state is stored per TP rank in `optimizer_state_tp` and is only reloaded when the saved and current `tp_size` match. Building a checkpoint is a collective operation: every rank of the first TP group must call `checkpoint_state`, which is why the save decisions made on rank 0 are broadcast with `broadcast_flag`.

### The correctness test

`tools/scripts/test_tensor_parallel.py` builds each transformer layer type twice (normal and split), runs one forward and backward pass, and compares outputs, input gradients, gathered parameter gradients, the gradient norm and a checkpoint round trip. It also prints the number of all-reduces per layer (currently 5 for the encoder layer and 10 for a decoder layer in the test).

- On GPUs: the command in step 6.
- Without GPUs: add `--cpu` (gloo backend, with a PyTorch stand-in for the two local-attention kernels). On Windows `torchrun` fails with a libuv error; start the processes by hand instead, one per rank, with `USE_LIBUV=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=<port> WORLD_SIZE=<n> RANK=<r> LOCAL_RANK=<r>` set for each.

### Known limits

- With `USE_LOCAL_ATTN: False` the encoder's global attention is not split, only its feed-forward block.
- Activations in the replicated parts are computed in full on every rank of a TP group, so TP saves less memory than the parameter split suggests.
- TP across nodes and `test.py --tp_size` have not been run on GPUs.
- `find_unused_parameters=True` is still set on the DDP wrapper.

### Problems already hit

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'easydict'` inside a job | Workers ran the module's Python instead of the venv's. The launchers (`slurm_train_4gpu.sh`, `slurm_train_16gpu.sh`) start workers through `python -m torch.distributed.run`; `MTR_ENV_SETUP` must point at the setup file. |
| The log says `data_parallel_size: 2` or `total_batch_size` is not 80 | The job ran on 1 node (4 GPUs) instead of 4. Use `slurm_train_16gpu.sh` with `--nodes=4 --gpus-per-node=4`. |
| Job fails after about a minute with "out of memory" | 24-layer model on 40 GB GPUs. Add `--constraint="gpu&hbm80g"`. |
| A debug job stays `PD (QOSMaxJobsPerUserLimit)` | The debug queue runs 2 jobs per user at a time. It starts when one finishes. |
| A job never starts and shows `(JobHeldUser)` | It was put on hold. `scontrol release <jobid>`. |
| `git clone` asks for a username | The repository is private; use the SSH URL after step 2. |
| `gcloud` says permission denied on the bucket | The signed-in Google account has not accepted the Waymo license. |
| Loss in the log jumps around | Each logged value is a single batch. Use the per-epoch mean from step 10. |
| A new run unexpectedly "resumes" | The `--extra_tag` was used before. Pick a new tag for a new run. |

## Open decisions for the team

1. One shared workload for DDP, PP and TP: model depth, data, global batch, GPU count, TF32, seed, epochs.
2. A TP benchmark in the DDP/PP protocol (two nodes, 8 GPUs, global batch 16, 256 scenarios), so the three methods share a table.
3. A capacity test: the largest batch plain DDP fits on one GPU against what TP fits.
4. Whether accuracy is required. If so, evaluate every method at the same epoch on the same validation split.
