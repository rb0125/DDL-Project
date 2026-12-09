# Tensor Parallelism Run Guide

How to run the tensor-parallel (TP) MTR training on NERSC Perlmutter, from a fresh account to collected results.

## The run

| | |
|---|---|
| Branch | `tensor-parallel` of `rb0125/DDL-Project` |
| Model | 24 encoder + 24 decoder layers: `tools/cfgs/waymo/mtr_24e24d_full.yaml` |
| Data | 20% of Waymo Motion v1.3.1, chosen the way the original MTR config does it: every 5th scenario of the full training set (97,399 of 486,995) |
| Epochs | 20 |
| GPUs | **4 nodes, 16 GPUs** (80 GB A100): 2-way tensor parallel × 8-way data parallel (DDP) |
| Global batch | 80 |
| Recorded production time and cost | Job `62822749` completed in 13 h 08 min 53 s and used 52.59 GPU node-hours |
| Validation predictions | Job `62932460` exported all 44,097 validation scenes from the epoch-20 checkpoint |

`--tp_size 2` splits every transformer layer over 2 GPUs. The 16 GPUs form 8 such pairs, and DDP averages gradients between the pairs automatically. There is no separate DDP flag.

The [production results](PRODUCTION_RESULTS.md) cover the complete training jobs and shared prediction files. Check the project's GPU balance in [Iris](https://iris.nersc.gov) before step 8.

## Rules

- Run everything on a Perlmutter **login node** unless a step says "on the GPU node".
- Paste **one block at a time** and wait for the prompt to return.
- Each step ends with a **Check**. Do not continue until it passes.

## Step 0: What you need

1. A NERSC account in project `m4431`. Find the GPU account name (it ends in `_g`):
   ```bash
   sacctmgr show assoc user=$USER format=account
   ```
2. Read access to the GitHub repository `rb0125/DDL-Project`.
3. A Google account that has accepted the **Motion** dataset license at https://waymo.com/open.

## Step 1: Setup file

Replace `m4431_g` if your GPU account is different.

```bash
cat > $SCRATCH/mtr_env.sh <<'EOF'
module load pytorch/2.6.0
source $SCRATCH/mtr-venv/bin/activate
export NERSC_ACCOUNT=m4431_g
export MTR_REPO=$SCRATCH/DDL-Project
export MTR_DATA=$SCRATCH/waymo_processed_full
export MTR_ENV_SETUP=$SCRATCH/mtr_env.sh
EOF
cat $SCRATCH/mtr_env.sh
```

**Check:** the six lines print.

## Step 2: GitHub access

```bash
ssh-keygen -t ed25519 -C "perlmutter" -f ~/.ssh/id_ed25519_github -N ""
printf 'Host github.com\n  IdentityFile ~/.ssh/id_ed25519_github\n' >> ~/.ssh/config && chmod 600 ~/.ssh/config
cat ~/.ssh/id_ed25519_github.pub
```

Copy the printed line (it starts with `ssh-ed25519`). Open https://github.com/settings/ssh/new, choose key type **Authentication Key**, paste it, save. Then:

```bash
ssh -T git@github.com
```

Type `yes` if asked to continue.

**Check:** `Hi <your-username>! You've successfully authenticated`.

## Step 3: Code and Python environment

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
ls -l data/waymo/cluster_64_center_dict.pkl tools/cfgs/waymo/mtr_24e24d_full.yaml tools/scripts/slurm_train_16gpu.sh
```

Ignore the "pytorch/2.6.0 is deprecated" message.

**Check:** `torch 2.6.0... OK` and all three files are listed.

## Step 4: Download the data

```bash
cd $HOME
curl -O https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz
tar -xzf google-cloud-cli-linux-x86_64.tar.gz
./google-cloud-sdk/install.sh --quiet --path-update true
source ~/.bashrc
gcloud auth login --no-launch-browser
```

Open the printed link in a browser, sign in with the Google account that accepted the Waymo license, and paste the code back. Then download the full dataset (about 470 GB, 5–15 minutes, the screen stays quiet while copying). All of it is needed, because the 20% is taken as every 5th scenario across the whole set:

```bash
B=gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
mkdir -p $SCRATCH/waymo_raw/scenario/training $SCRATCH/waymo_raw/scenario/validation
gcloud storage cp -n "$B/training/training.tfrecord-*-of-01000" $SCRATCH/waymo_raw/scenario/training/ 2>&1 | tail -2
gcloud storage cp -n "$B/validation/validation.tfrecord-*-of-00150" $SCRATCH/waymo_raw/scenario/validation/ 2>&1 | tail -2
echo "training files: $(ls $SCRATCH/waymo_raw/scenario/training | wc -l)   validation files: $(ls $SCRATCH/waymo_raw/scenario/validation | wc -l)"
```

**Check:** `training files: 1000   validation files: 150`. If the count is short, run the two `gcloud storage cp` lines again; `-n` skips files that are already there.

## Step 5: Preprocessing environment

```bash
module load conda
conda create -p $SCRATCH/waymo-env python=3.10 -y
conda activate $SCRATCH/waymo-env
pip install tensorflow==2.12.0 waymo-open-dataset-tf-2-12-0==1.6.4 tqdm
python -c "import tensorflow as tf; from waymo_open_dataset.protos import scenario_pb2; print('waymo OK', tf.__version__)"
conda deactivate
```

Ignore messages about CUDA drivers or TensorRT.

**Check:** `waymo OK 2.12.0`.

## Step 6: Preprocess the data and build the CUDA code (on a GPU node)

Get an interactive GPU node:

```bash
source $SCRATCH/mtr_env.sh
salloc --nodes=1 --constraint=gpu --gpus=4 --qos=interactive --time=01:30:00 --account=$NERSC_ACCOUNT
```

Wait for the prompt to show a node name such as `nid001234`. **On the GPU node**, preprocess (about 20 minutes, quiet until each progress bar finishes):

```bash
cd $SCRATCH/DDL-Project/mtr/datasets/waymo
CUDA_VISIBLE_DEVICES= $SCRATCH/waymo-env/bin/python -c "import sys; from data_preprocess import create_infos_from_protos as f; f(sys.argv[1], sys.argv[2], num_workers=48)" $SCRATCH/waymo_raw/scenario $SCRATCH/waymo_processed_full 2>&1 | grep -v "cuda\|CUDA\|Executor\|Placeholder\|NVRM\|GCC version\|nformation for host\|^\"$\|^\s*$"
echo "train: $(ls $SCRATCH/waymo_processed_full/processed_scenarios_training | wc -l)   val: $(ls $SCRATCH/waymo_processed_full/processed_scenarios_validation | wc -l)"
```

**Check:** `train: 486995   val: 44097`.

Still on the GPU node, build the CUDA extensions, then leave the node:

```bash
source $SCRATCH/mtr_env.sh
cd $MTR_REPO
TORCH_CUDA_ARCH_LIST=8.0 CC=gcc CXX=g++ python setup.py develop 2>&1 | tail -1
exit
```

**Check:** `Finished processing dependencies for MotionTransformer==...`, and the prompt is back on a login node.

## Step 7: Short test on 4 nodes (about 10 minutes)

The same setup as the real run, on a small sample of the data (every 125th scenario) for one epoch. It confirms that the 16-GPU job works and measures the step time.

```bash
source $SCRATCH/mtr_env.sh && cd $MTR_REPO && mkdir -p $SCRATCH/mtr_bench
JT=$(sbatch --parsable --account=$NERSC_ACCOUNT --qos=debug --time=00:20:00 --nodes=4 --gpus-per-node=4 --constraint="gpu&hbm80g" tools/scripts/slurm_train_16gpu.sh tools/cfgs/waymo/mtr_24e24d_full.yaml --tp_size 2 --tf32 --batch_size 80 --epochs 1 --workers 4 --extra_tag tp24_test16 --not_eval_with_train --skip_final_eval --benchmark_warmup_steps 5 --benchmark_output $SCRATCH/mtr_bench/tp24_test16.json --set DATA_CONFIG.DATA_ROOT $MTR_DATA DATA_CONFIG.SAMPLE_INTERVAL.train 125)
echo "test job: $JT"
squeue -j $JT -o "%.10i %.6D %.4t %R"
```

`NODES` must show `4`. When `squeue --me` no longer lists the job, check it (put the job number in the first line):

```bash
cd $SCRATCH/DDL-Project; JT=PUT_TEST_JOB
sacct -j $JT -X --format=JobID,State,Elapsed,NNodes
grep -ah "\[TP\]\|tensor_parallel_size\|total_batch_size" slurm-$JT.out | cut -c33-
grep -o '"average_optimizer_step_ms": [0-9.]*' $SCRATCH/mtr_bench/tp24_test16.json
grep -al "Traceback" slurm-$JT.out
```

**Check:**

- state `COMPLETED`, `NNodes` 4;
- `total_batch_size: 80` and `tensor_parallel_size: 2, data_parallel_size: 8`;
- `[TP] tp_size=2, dp_size=8: sharded 24 encoder layers and 48 decoder layers`;
- `average_optimizer_step_ms` around 1,700–2,100. The full run takes 24,360 × that ÷ 3,600,000 hours;
- the last command prints nothing.

If the job failed, do not go on. Send `tail -40 slurm-$JT.out` to the team.

## Step 8: Submit the run

```bash
source $SCRATCH/mtr_env.sh && cd $MTR_REPO && mkdir -p $SCRATCH/mtr_bench
J=$(sbatch --parsable --account=$NERSC_ACCOUNT --qos=regular --time=22:00:00 --nodes=4 --gpus-per-node=4 --constraint="gpu&hbm80g" tools/scripts/slurm_train_16gpu.sh tools/cfgs/waymo/mtr_24e24d_full.yaml --tp_size 2 --tf32 --batch_size 80 --epochs 20 --workers 8 --extra_tag tp24_20pct_e20 --not_eval_with_train --skip_final_eval --benchmark_warmup_steps 10 --benchmark_output $SCRATCH/mtr_bench/tp24_20pct_e20.json --set DATA_CONFIG.DATA_ROOT $MTR_DATA DATA_CONFIG.SAMPLE_INTERVAL.train 5)
echo "training job: $J"
scontrol update JobId=$J MailType=BEGIN,END,FAIL
squeue --me -o "%.10i %.12j %.6D %.4t %.10M %.20S %R"
```

**Check:** a job number prints and `NODES` shows **4**. Write the job number down. NERSC emails you when the job starts, ends or fails. It may wait in the queue for hours.

| Option | Meaning |
|---|---|
| `--nodes=4 --gpus-per-node=4` | 4 nodes with 4 GPUs each: 16 GPUs |
| `--constraint="gpu&hbm80g"` | 80 GB GPUs. This model runs out of memory on 40 GB GPUs. |
| `--qos=regular --time=22:00:00` | Regular queue, 22-hour limit for the production run |
| `--tp_size 2` | 2-way tensor parallelism; the remaining factor of 8 is DDP |
| `--tf32` | Faster matrix multiplication on A100s |
| `--batch_size 80` | Global batch: 10 scenarios per pair of GPUs |
| `--epochs 20` | 20 passes over the data |
| `--extra_tag tp24_20pct_e20` | Name of the output folder |
| `--not_eval_with_train --skip_final_eval` | No validation scoring during this run |
| `--benchmark_output ...` | Step time, throughput and GPU memory, written as JSON at the end |
| `--set DATA_CONFIG.DATA_ROOT ...` | Location of the processed data. `--set` must be last. |
| `DATA_CONFIG.SAMPLE_INTERVAL.train 5` | Train on every 5th scenario: the 20% subset, 97,399 scenarios. Without it the run would use 100% of the data and take five times as long. |

## Step 9: Monitor

Put the job number in the first line. Run any time:

```bash
cd $SCRATCH/DDL-Project; J=PUT_TRAINING_JOB
sacct -j $J -X --format=JobID,State,Start,Elapsed,NNodes
squeue -j $J -o "%.10i %.6D %.4t %.10M %.10L %.20S %R" 2>/dev/null
grep -a "epoch:" slurm-$J.out 2>/dev/null | tail -1 | grep -o "epoch: [^,]*\|cur_iter=[^,]*\|iter_cost=[^,]*\|time_cost(all): [^,]*"
ls output/waymo/mtr_24e24d_full/tp24_20pct_e20/ckpt/ 2>/dev/null | tail -3
grep -aq Traceback slurm-$J.out 2>/dev/null && echo "ERROR: run  tail -40 slurm-$J.out" || echo "no errors"
```

- `PENDING` means waiting in the queue; `RUNNING` means training.
- `epoch: 7/20` is the current epoch (counted from 0), `cur_iter=…/1218` the step in it. If the total is about 6,100 instead of 1,218, the sample-interval setting is missing: cancel the job and submit the step 8 command as written, `time_cost(all): spent/left` the time used and remaining.
- A checkpoint file appears after every finished epoch, about every 35–40 minutes.

If the job stops before epoch 20 (`TIMEOUT`, `FAILED`, `NODE_FAIL`), submit the step 8 command again unchanged. It continues from the last finished epoch.

## Step 10: Collect the results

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

**Check:** state `COMPLETED`, and `checkpoint_epoch_20.pth` is in the copied files.

Send the team: the job number, `average_optimizer_step_ms`, `training_throughput_scenarios_per_second`, the GPU memory figures, `Elapsed`, and the per-epoch mean loss. In the JSON, `physical_gpu_count` (16) is the number of GPUs; `gpu_count` (8) counts the GPU pairs.

## Step 11. Export validation predictions

The completed comparison used the complete, consolidated epoch-20 model weights. The TP training checkpoint can load those weights on each inference GPU with the evaluator's default TP size of 1. Sixteen workers partition the scenes and merge the predictions after inference.

```bash
source "$SCRATCH/mtr_env.sh"
cd "$MTR_REPO"
CKPT="$MTR_REPO/output/waymo/mtr_24e24d_full/tp24_20pct_e20/ckpt/checkpoint_epoch_20.pth"
sbatch --account "$NERSC_ACCOUNT" \
  tools/scripts/slurm_export_predictions.sh tools/cfgs/waymo/mtr_24e24d_full.yaml \
  "$CKPT" "$MTR_DATA" epoch20_tp
```

The launcher also runs with `bash` inside a four-node interactive allocation started from the repository root. It prints the location of the merged `result.pkl`. The completed TP prediction export is `/global/cfs/cdirs/m4431/mtr_visualization/tp_epoch20_result.pkl`. Pick scenes shared with the DDP and PP exports for plotting.

To compute official Waymo metrics, use the Waymo TensorFlow environment on a CPU compute allocation. Set `PREDICTIONS` to a trusted local or team prediction file.

```bash
CUDA_VISIBLE_DEVICES='' "$SCRATCH/waymo-env/bin/python" mtr/datasets/waymo/waymo_eval.py \
  --pred_infos "$PREDICTIONS"
```

## If something goes wrong

| Symptom | Fix |
|---|---|
| `git clone` asks for a username | Use the SSH URL after finishing step 2. |
| `gcloud` says permission denied | The signed-in Google account has not accepted the Waymo license. |
| `gcloud` says reauthentication required | Run `gcloud auth login --no-launch-browser` again. |
| `No module named 'easydict'` in a job | `MTR_ENV_SETUP` is not set. Run `source $SCRATCH/mtr_env.sh` and submit again. |
| Job fails quickly with "out of memory" | It ran on 40 GB GPUs. Keep `--constraint="gpu&hbm80g"`. |
| Log says `data_parallel_size: 2`, or `total_batch_size` is not 80 | It ran on 1 node. Use `slurm_train_16gpu.sh` with `--nodes=4 --gpus-per-node=4`. |
| Job stays `PD` with `(QOSMaxJobsPerUserLimit)` | The debug queue runs 2 of your jobs at a time. It starts when one ends. |
| A new run unexpectedly continues an old one | The `--extra_tag` was used before. Choose a new tag. |
