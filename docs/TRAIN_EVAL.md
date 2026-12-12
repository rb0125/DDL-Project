## Training 
For example, train with 8 GPUs: 
```
cd tools

bash scripts/dist_train.sh 8 --cfg_file cfgs/waymo/mtr+100_percent_data.yaml --batch_size 80 --epochs 30 --extra_tag my_first_exp
```
Actually, during the training process, the evaluation results will be logged to the log file under `output/waymo/mtr+100_percent_data/my_first_exp/log_train_xxxx.txt`

## Testing
For example, test with 8 GPUs: 
```
cd tools
bash scripts/dist_test.sh 8 --cfg_file cfgs/waymo/mtr+100_percent_data.yaml --ckpt ../output/waymo/mtr+100_percent_data/my_first_exp/ckpt/checkpoint_epoch_30.pth --extra_tag my_first_exp --batch_size 80 
```

## Tensor Parallelism
Training and testing also support Megatron-style tensor (intra-layer) parallelism via `--tp_size`.
Every transformer encoder/decoder layer is split across `tp_size` GPUs:
- attention heads are divided among the GPUs: the Q/K/V projections are column-parallel and the output projection is row-parallel.
- each FFN is split the same way: `linear1` is column-parallel and `linear2` is row-parallel.

This needs two all-reduces per layer in the forward pass and two in the backward pass. The remaining `world_size / tp_size` factor is ordinary data parallelism (DDP), so the two combine into 2-D parallelism.
The implementation lives in `mtr/utils/tensor_parallel.py`.

```
cd tools
# pure tensor parallelism on 2 GPUs (both GPUs process the same batch)
bash scripts/torchrun_train.sh 2 --cfg_file cfgs/waymo/mtr+20_percent_data.yaml --tp_size 2 --batch_size 10 --extra_tag tp2

# 8 GPUs = 4 data-parallel replicas x 2-way tensor parallelism; --batch_size is the global batch (split over the 4 replicas)
bash scripts/torchrun_train.sh 8 --cfg_file cfgs/waymo/mtr+100_percent_data.yaml --tp_size 2 --batch_size 40 --extra_tag tp2_dp4

# check that TP layers match the un-sharded layers (outputs, input grads, parameter grads)
torchrun --nproc_per_node=2 scripts/test_tensor_parallel.py
```
Notes:
- `NUM_ATTN_HEAD` and the model widths must be divisible by `tp_size`.
- Checkpoints always store the full, un-sharded weights. Any checkpoint can therefore be evaluated or fine-tuned with any `tp_size`, including 1.
- Resuming the optimizer state requires the same `tp_size` it was saved with. Otherwise only the weights are loaded.
- With `USE_LOCAL_ATTN: False`, the encoder's global attention is not sharded; only its FFN is.
- Projections that read the same tensor share one gradient all-reduce (for example the q/k/v content projections of `tgt`). Per layer that leaves 4–5 all-reduces in the encoder and about 10 in the decoder, down from 6 and 15.
- `--tf32` enables TF32 matmul on A100s (faster, slightly lower precision). Use the same setting for every method being compared.
