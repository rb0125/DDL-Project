# Slide information for scaling Motion Transformer

## Main findings

- We trained a 247.2 million parameter Motion Transformer (MTR) with 24 encoder and 24 decoder layers using two forms of model parallelism. Both production runs completed 20 epochs on four Perlmutter nodes.
- The tensor-parallel (TP) run finished **4 h 12 min 35 s sooner** and used **16.84 fewer GPU node-hours** than the pipeline-parallel (PP) run under the configurations we ran.
- In the separate matched eight-GPU benchmarks, PP reduced peak allocated GPU memory by **28.8%** at standard depth and **31.2%** at scaled depth. DDP completed steps faster in those benchmarks.
- Both epoch-20 checkpoints produced forecasts on all **44,097 Waymo validation scenes**. Aggregate Waymo accuracy scores are still pending.

[Production run report](https://github.com/rb0125/DDL-Project/blob/20e0aa1/docs/PRODUCTION_RESULTS.md) · [Matched DDP and PP benchmarks](https://github.com/rb0125/DDL-Project/blob/20e0aa1/README.md#matched-comparisons-on-256-scenarios)

## Background and experimental setup

MTR predicts future trajectories for road users from their observed motion and map context. The visualization uses one second of observed motion and an eight-second forecast, with 80 future samples at 10 Hz and six candidate trajectories per target. Our systems question was whether a deeper MTR can train within the available GPU memory and allocation, and how the parallelization choices affect training time and memory. [MTR configuration](https://github.com/rb0125/DDL-Project/blob/20e0aa1/tools/cfgs/waymo/mtr_24e24d_full.yaml) · [Visualization guide](https://github.com/rb0125/DDL-Project/blob/8cc30ee/visualization/README.md)

| Setting | PP and TP production runs |
|---|---|
| Dataset | Waymo Open Motion Dataset v1.3.1 Scenario format |
| Training scenes | 97,399, selected by taking every fifth entry from the full training index before object-type filtering |
| Prepared full training split | 486,995 eligible scenes |
| Evaluation split | All 44,097 processed validation scenes, sample interval 1 |
| Model | 24 encoder layers, 24 decoder layers, 247,226,824 parameters |
| Training schedule | 20 epochs, global batch of 80 scenes, eight data-parallel replicas |
| Optimizer | AdamW, starting learning rate 0.0001, weight decay 0.01, configured gradient norm clip of 1,000 |
| Hardware | Four NERSC Perlmutter nodes, four NVIDIA A100 80 GB GPUs per node |
| Scheduler | Slurm, regular queue, 22-hour requested wall-time cap |

The standard six-encoder, six-decoder model had 65,781,334 parameters in the matched benchmark. The scaled model had about 3.76 times as many parameters. The final presentation outline lists a standard-depth DDP baseline on eight GPUs across two nodes, with a runtime of 2 h 52 min 7 s. That runtime comes from the outline. Confirm its job record, epoch count, and data settings before putting it in a common utilization or throughput chart. Use **20 epochs** for the PP and TP production slides. [PP handoff](https://github.com/rb0125/DDL-Project/blob/20e0aa1/docs/PP_HANDOFF.md) · [TP handoff](https://github.com/rb0125/DDL-Project/blob/ace5da0/docs/TP_HANDOFF.md) · [DDP run and sample visualizations](https://github.com/rb0125/DDL-Project/tree/481e04b)

## Parallelism methodology

| Method | How training work is divided |
|---|---|
| DDP | Every GPU holds a full model and handles a different part of the batch. Gradients synchronize across the data-parallel group. |
| PP | Each replica uses two GPUs. One runs the context encoder and one runs the motion decoder and loss. Activations cross the stage boundary during the forward pass, and their gradients cross back during the backward pass. |
| TP | Each replica uses two GPUs that split computation within sharded attention and feed-forward layers. Partial results are combined with collectives. |

PP and TP both used eight data-parallel replicas made up of GPU pairs. PP divided the ten local scenes per replica into two microbatches of five, ran their forward passes, and backpropagated in reverse order before one optimizer update. Corresponding stages averaged their gradients across replicas. TP processed ten scenes per pair for each full optimizer step. PP dropped the final 39 scenes of the shuffled epoch to keep batch size fixed. TP used sampler padding and a final global batch of 40. [PP design and runner](https://github.com/rb0125/DDL-Project/blob/20e0aa1/README.md#pipeline-design) · [TP implementation](https://github.com/rb0125/DDL-Project/blob/ace5da0/mtr/utils/tensor_parallel.py)

## Production training and GPU usage

| Measure | PP | TP |
|---|---:|---:|
| Slurm job | `62821892` | `62822749` |
| Completed epochs | 20 | 20 |
| Steps per epoch | 1,217 | 1,218 |
| Total optimizer steps | 24,340 | 24,360 |
| Slurm wall time | 17 h 21 min 28 s | 13 h 8 min 53 s |
| Mean Slurm wall time per epoch | 52 min 4 s | 39 min 27 s |
| GPU-hours | **277.72** | **210.37** |
| Charged GPU node-hours | **69.43** | **52.59** |
| TF32 for CUDA matrix multiplication | Off after startup qualification | On |
| Final checkpoint | `checkpoints/step-024340/` | `ckpt/checkpoint_epoch_20.pth` |

GPU-hours equal Slurm elapsed hours multiplied by 16 GPUs. At the regular rate, GPU node-hours equal elapsed hours multiplied by four nodes. Combined production training cost **488.09 GPU-hours** and **122.02 GPU node-hours**. These totals cover the two production training allocations, including their startup and checkpoint time. The validation allocation and development jobs have separate Slurm records. [PP Slurm record](https://github.com/rb0125/DDL-Project/blob/20e0aa1/results/production/slurm-62821892.tsv) · [TP Slurm record](https://github.com/rb0125/DDL-Project/blob/ace5da0/results/production/slurm-62822749.tsv)

**Timing details.** The PP log reported **2.553 s/step** over the last 250 steps through step 24,250, including data loading and any interval checkpoints. The TP benchmark reported a mean optimizer step of **1.934 s** after ten warmup steps, **41.34 scenarios/s** over those timed steps, and **46.82 GiB** peak allocated memory among its reported ranks. Use the full Slurm wall times for the production comparison. [PP training log](https://github.com/rb0125/DDL-Project/blob/20e0aa1/results/production/train-62821892.log) · [TP benchmark JSON](https://github.com/rb0125/DDL-Project/blob/ace5da0/results/production/production.json)

**Comparison limits.** PP and TP shared the model depth, training scene selection, and nominal global batch. Their precision, BatchNorm, data loading, and final-batch policy differed. The production time gap describes these two run configurations. The separate matched benchmark supports the PP memory comparison. The standard-depth DDP baseline uses a different model and GPU count. [Production comparison details](https://github.com/rb0125/DDL-Project/blob/20e0aa1/docs/PRODUCTION_RESULTS.md#training-results)

## Matched DDP and PP benchmarks

Each comparison used eight GPUs across two nodes, a global batch of 16, a 256-scene subset, 10 warmup steps, and 50 measured steps. DDP and PP ran the same ordered batches on the same nodes within each job. Peak values are allocated GPU memory in GiB.

| Model | Slurm job | DDP ms/step | PP ms/step | DDP peak GiB | PP peak GiB | PP memory reduction |
|---|---|---:|---:|---:|---:|---:|
| Standard, 6 encoder and 6 decoder layers | `62295218` | 307.87 | 404.33 | 5.63 | 4.01 | 28.8% |
| Scaled, 24 encoder and 24 decoder layers | `62294886` | 1,046.84 | 1,439.24 | 18.07 | 12.43 | 31.2% |

Both schemes fit the scaled model at global batch 16 in these tests. The matched results support a memory and speed trade-off for that workload. [Benchmark method and evidence](https://github.com/rb0125/DDL-Project/blob/20e0aa1/README.md#matched-comparisons-on-256-scenarios) · [Benchmark visualization data](https://github.com/rb0125/DDL-Project/blob/8cc30ee/visualization/benchmark_standard_mtr.json)

## Validation and visualization

Allocation `62932460` used 16 inference workers and evaluated the epoch-20 PP and TP checkpoints consecutively. Each worker loaded the complete model. PP first assembled its encoder and decoder checkpoint shards. Both checkpoints loaded strictly, and merging restored dataset order and removed distributed sampler padding. Each export contains **44,097 distinct scenes**. [Validation workflow](https://github.com/rb0125/DDL-Project/blob/20e0aa1/docs/PRODUCTION_RESULTS.md#validation-prediction-exports)

| Export | Time from model ready to file saved | Shared filename |
|---|---:|---|
| PP epoch 20 | 4 min 54 s | `pp_epoch20_result.pkl` |
| TP epoch 20 | 4 min 46 s | `tp_epoch20_result.pkl` |

The prediction files are about **1.52 GB each** and are available to project members in `/global/cfs/cdirs/m4431/mtr_visualization/`. For a side-by-side plot, match the same `scenario_id` and `object_id`, show the same ground-truth trajectory and observed history, and display the highest-scoring forecast for each model. The visualization script's top-1 ADE and FDE apply to the selected scene. Report Waymo aggregate minADE, minFDE, miss rate, and mAP after scoring the full exports with the same settings. [PP export log](https://github.com/rb0125/DDL-Project/blob/20e0aa1/results/production/validation-pp-62932460.log) · [TP export log](https://github.com/rb0125/DDL-Project/blob/ace5da0/results/production/validation-tp-62932460.log) · [Visualization commands](https://github.com/rb0125/DDL-Project/blob/8cc30ee/visualization/COMMANDS.md)

## Engineering constraints and checks

- **Training budget.** The 16-GPU full-data PP pilot measured about 2.85–2.88 s/step. With 6,087 steps per full-data epoch, that projected roughly 97 hours on four nodes for 20 epochs. The production PP and TP jobs used every fifth training scene to bring the run within the project budget. [Full-data pilot and production handoff](https://github.com/rb0125/DDL-Project/blob/20e0aa1/docs/PP_HANDOFF.md#work-and-evidence)
- **Data preparation.** Processing used 1,000 training shards and 150 validation shards. Successful continuation job `62714136` finished in **28 min 59 s** and reused completed shard markers. [Preprocessing workflow](https://github.com/rb0125/DDL-Project/blob/20e0aa1/README.md#full-waymo-motion-dataset)
- **Software stack.** Training used the Perlmutter PyTorch 2.6.0 module, Python 3.12, CUDA 12.4, and compiled MTR KNN and attention extensions. Waymo preprocessing used a separate Python 3.10 and TensorFlow 2.12 environment. [Environment setup](https://github.com/rb0125/DDL-Project/blob/20e0aa1/README.md#perlmutter-setup)
- **Correctness and recovery.** Two-GPU PP parity checked 699 gradient tensors and 719 parameter updates. The 16-GPU pilot resumed from step 20 and finished at 40. The production PP run verified matching stage parameters across replicas and retained complete checkpoints. [PP evidence and handoff](https://github.com/rb0125/DDL-Project/blob/20e0aa1/docs/PP_HANDOFF.md#work-and-evidence)
- **Precision.** PP's startup check selected CUDA matmul TF32 off after the sampled post-clipping gradients exceeded its tolerance. TP's production benchmark records TF32 on. Include the different settings with the wall-time comparison. [PP startup log](https://github.com/rb0125/DDL-Project/blob/20e0aa1/results/production/train-62821892.log) · [TP benchmark JSON](https://github.com/rb0125/DDL-Project/blob/ace5da0/results/production/production.json)

## Suggested slide placement

| Slide | Content to lift from this summary |
|---|---|
| 3–4, scaling and setup | 65.8M to 247.2M parameters in the matched configs. Use 20 epochs, 97,399 training scenes, and global batch 80 for the scaled production runs. |
| 5, DDP baseline | Keep the standard-depth 8-GPU baseline and the matched DDP measurements distinct. Cite the original job for any baseline wall time or utilization figure. |
| 6–7, PP and TP | Show the two GPUs within one replica, then label the eight data-parallel replicas. Use the actual training setup and per-run results. |
| 8–9, visualizations and metrics | Match the same scene and road user across runs. Report predictions covering 44,097 validation scenes per model and label aggregate scoring as pending. |
| 10, GPU usage | Use 277.72 and 210.37 GPU-hours for PP and TP. If showing allocation charges, use 69.43 and 52.59 GPU node-hours with that unit in the header. |
| 11, challenges | Explain the separate software environments, checkpoint recovery, and the measured memory and timing trade-off. |
