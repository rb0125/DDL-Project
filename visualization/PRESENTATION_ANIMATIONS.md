# Presentation animations

The main sequence is **how one training step runs**, then **top-1 forecasts on the same scene**. The six-mode clips explain why MTR offers several candidate futures. Use the single-model clip for that explanation and the three-panel clip for a closer comparison of candidate ranks.

## Reproduce the clips

Run from the repository root with NumPy, Matplotlib and FFmpeg installed.

```sh
mkdir -p visualization/outputs
python3 visualization/animate_training.py visualization/outputs/training_parallelism.mp4

python3 visualization/make_intersection_demo.py visualization/outputs/intersection_demo.json
python3 visualization/animate_predictions.py visualization/outputs/intersection_demo.json visualization/outputs/intersection_top1.mp4
python3 visualization/animate_modes.py visualization/outputs/intersection_demo.json visualization/outputs/six_modes_single.mp4 --model ddp
python3 visualization/animate_modes.py visualization/outputs/intersection_demo.json visualization/outputs/six_modes_comparison.mp4
```

Use a real scene JSON from the [Waymo export workflow](README.md) in either trajectory renderer. For a single-model clip, choose `--model ddp`, `--model pp`, or `--model tp`. Three-panel mode uses the same target, time axis and camera in every panel. It shows all exported candidates and their scores in descending rank. The highest score sets rank 1 within each run. Scores are candidate-ranking weights. Aggregate model quality requires validation metrics.

## Suggested narration

- **Training diagram.** “DDP replicates the whole model. Pipeline parallelism splits encoder and decoder work across GPUs within each replica. Tensor parallelism splits work inside a layer. In all three cases, corresponding parameters synchronize gradients across data-parallel replicas.” The diagram is a conceptual step with illustrative GPU counts and timing.
- **Top-1 trajectory comparison.** “Each color is the forecast that its checkpoint ranked first for this same vehicle and time. Green is where it traveled.” The supplied intersection paths and scores are synthetic.
- **Six-mode explanation.** “The bold path is the model's first choice. The other paths are additional candidates. When the recorded path appears in green, compare it with the top-ranked path and with the other candidates.” On the synthetic DDP example the first-ranked path goes straight and the recorded path turns.

Summarize actual throughput, step time, peak GPU memory, and validation scores separately once the run measurements are available.

## Expanded presentation set

The updated training diagram shows representative replicas in supported eight-GPU layouts. The PP handoff documents a separate 16-GPU production configuration. The GPU timeline depicts the repository's two-microbatch fill-drain order with illustrative band widths. It uses no profiler measurements.

```sh
python3 visualization/animate_training.py visualization/outputs/training_parallelism_8gpu.mp4
python3 visualization/animate_predictions.py visualization/outputs/intersection_demo.json \
  visualization/outputs/prediction_error.mp4 --error-graph
python3 visualization/animate_systems.py timeline visualization/outputs/gpu_execution_timeline.mp4
python3 visualization/animate_systems.py race visualization/outputs/throughput_race.mp4 \
  --benchmark visualization/benchmark_standard_mtr.json
```

The race uses the **standard MTR** DDP and PP measurements reported in `docs/PP_HANDOFF.md` at `origin/pipeline-parallel` revision `316db12`, job 62295218. The handoff reports 50 measured steps after 10 warmup steps, on the same nodes at global batch 16. Rates are derived as 16 scenarios divided by the reported mean step time. Bars show average-rate counts over a common 10-second interval within the measured windows. Peak memory is the highest peak allocated memory across ranks. The underlying reports are not currently available in this checkout, and the clip labels the matched TP result as unavailable. Supply a verified matched JSON in the same format to add TP. Use one timing scope, workload, and hardware allocation for the comparison.

### Replace the forecast demos with real data

Run the exporter with a prepared Waymo validation sample and the target object's ID. Add one repeatable `--pred MODEL=PATH` for each available artifact.

```sh
python3 visualization/export_scenario.py \
  --sample /shared/validation/sample_e2a794bc786ffacd.pkl --target-id OBJECT_ID \
  --pred ddp=/shared/ddp/result.pkl --include-surroundings \
  --output visualization/outputs/real_scene.json
python3 visualization/animate_predictions.py visualization/outputs/real_scene.json \
  visualization/outputs/real_top1.mp4
python3 visualization/animate_predictions.py visualization/outputs/real_scene.json \
  visualization/outputs/real_error.mp4 --error-graph
python3 visualization/animate_modes.py visualization/outputs/real_scene.json \
  visualization/outputs/real_modes.mp4 --model ddp
```

Use `--include-surroundings` to draw nearby recorded vehicle tracks as muted markers. The error graph shows the per-sample Euclidean distance in scene meters where both trajectories are valid. The cursor shares the vehicle animation clock. Synthetic previews use synthetic paths for both the markers and the error curves.
