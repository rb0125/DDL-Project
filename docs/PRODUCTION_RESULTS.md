# MTR production training and validation exports

## Workload

Both runs used the 247.2M-parameter MTR configuration with 24 encoder and 24 decoder layers on 16 A100 80 GB GPUs across four NERSC Perlmutter nodes. The global batch was 80 and both runs completed 20 epochs.

The prepared Waymo Open Motion Dataset v1.3.1 had 486,995 eligible training scenes and 44,097 validation scenes. The production training runs selected every fifth entry from the full training index before object-type filtering, yielding 97,399 eligible scenes. Validation used the complete labeled validation index with a test sample interval of 1. The project uses the Scenario protobuf release and the Waymo Dataset License Agreement for Non-Commercial Use. [Waymo Open Dataset terms](https://waymo.com/open/terms/)

## Training results

| | Pipeline parallelism (PP) | Tensor parallelism (TP) |
|---|---:|---:|
| Slurm job | `62821892` | `62822749` |
| Training layout | 2 stages × 8 data-parallel replicas | TP size 2 × 8 data-parallel replicas |
| CUDA matmul TF32 | Off after startup qualification | On |
| Total optimizer steps | 24,340 | 24,360 |
| Slurm wall time | 17 h 21 min 28 s | 13 h 08 min 53 s |
| Mean wall time per epoch | 52 min 04 s | 39 min 27 s |
| Charged GPU node-hours | 69.43 | 52.59 |
| Final checkpoint | `checkpoints/step-024340/` | `ckpt/checkpoint_epoch_20.pth` |
| Slurm result | `COMPLETED`, exit `0:0` | `COMPLETED`, exit `0:0` |

Charges are four nodes times the Slurm allocation elapsed time at the regular rate. The combined training cost was 122.02 GPU node-hours. TP finished 4 h 12 min 35 s sooner and used 16.84 fewer GPU node-hours in these runs.

PP used two microbatches of five scenes per replica and dropped the 39-scene remainder each epoch. TP used ten scenes per pair and kept a final global batch of 40 with sampler padding. PP used local BatchNorm and synchronous scenario reads; TP used SyncBatchNorm within its data-parallel group and eight loader workers per process. The precision, normalization, loading and final-batch differences make the wall-time comparison specific to these configurations.

PP verified identical parameters across matching stages and wrote the final checkpoint with all eight encoder and decoder replica pairs. TP wrote a consolidated model state with the optimizer state retained per TP rank. PP recorded progress and rolling throughput in its Slurm log. TP also wrote a benchmark JSON with step timing and memory. Use Slurm elapsed time for the table above.

## Validation prediction exports

Interactive allocation `62932460` evaluated the two epoch-20 checkpoints consecutively. The job used the PP checkout at `316db12` with the distributed export fixes, now available on both branches. Sixteen GPU workers split the validation scenes for each checkpoint, and one worker merged the results in dataset order and removed padding from distributed sampling. Both checkpoints loaded strictly with 3,038 model entries. Each merged export contains all 44,097 validation scenes.

| Checkpoint | Time from model ready through prediction file saved | Shared artifact |
|---|---:|---|
| PP epoch 20 | 4 min 54 s | `pp_epoch20_result.pkl` |
| TP epoch 20 | 4 min 46 s | `tp_epoch20_result.pkl` |

Group members can access both files in `/global/cfs/cdirs/m4431/mtr_visualization/` on Perlmutter. The training and prediction binaries are stored on Perlmutter. GitHub contains the code, configurations, commands, and summarized results.

Each prediction file contains the scenario ID, road-user ID and type, six candidate eight-second trajectories, confidence scores, and the ground-truth track. For a side-by-side figure with the DDP export, join records by `(scenario_id, object_id)` and display the same observed history and ground truth. The team's plotting tools are on the [visualizations branch](https://github.com/rb0125/DDL-Project/tree/visualizations/visualization).

The jobs produced full-validation predictions for plotting and scoring. Aggregate Waymo minADE, minFDE, miss rate and mAP have yet to be recorded for these checkpoints. Score both files with the same Waymo evaluator and metric settings before comparing prediction quality.

## Recover the run records

The original Perlmutter logs are included with personal paths shortened and terminal formatting normalized.

- [Complete training log](../results/production/train-62822749.log)
- [Complete validation export log](../results/production/validation-tp-62932460.log)
- [Original TP benchmark JSON](../results/production/production.json)

The repository includes selected Perlmutter output from the original runs. These records are excerpts from the terminal transcripts, with personal Scratch paths shortened to `$SCRATCH`.

- [Training log tail](../results/production/train-62822749.tail.txt)
- [Slurm accounting fields](../results/production/slurm-62822749.tsv)
- [Validation prediction export log](../results/production/validation-tp-62932460.tail.txt)

```bash
sacct -X -j 62821892,62822749,62932460 --format=JobID,State,Elapsed,NNodes,ExitCode
```

The original PP run is in `$SCRATCH/mtr_pp16_production_every5`. The TP run is under `output/waymo/mtr_24e24d_full/tp24_20pct_e20` in the original TP checkout, with the production Slurm log and benchmark JSON in `$SCRATCH/mtr_tp_results`. The inference logs are in `$SCRATCH/mtr_epoch20_inference`. Here `$SCRATCH` refers to the original submitter's workspace.
