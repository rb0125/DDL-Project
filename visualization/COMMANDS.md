# Visualization commands

Run these commands from the `DDL-Project` repository root. Use trusted team artifacts when loading pickle files. Generated files go under `visualization/outputs/`, which Git ignores.

## Set up and render a quick demo

Run in your Python environment with FFmpeg on `PATH`. Pillow is needed only for GIF export.

```sh
python3 -m pip install numpy matplotlib pillow
ffmpeg -version
mkdir -p visualization/outputs
python3 visualization/animate_predictions.py visualization/demo_scene.json visualization/outputs/demo.mp4
```

## Add real DDP, PP, or TP predictions

Ask for one prepared Waymo validation sample, a vehicle object ID from that scenario's prediction targets, and each model's matching full-rate `result.pkl`. Export the **same scene and vehicle** for all methods. Start with the predictions you have and repeat the export when more arrive.

Replace the first three values with your paths and object ID. The example uses DDP first. If your first artifact is from another model, change the name in the `--pred` argument to `pp` or `tp`.

```sh
sample=/path/to/validation/sample_SCENARIO.pkl
target=123
ddp_result=/path/to/ddp/result.pkl
out=visualization/outputs

python3 visualization/export_scenario.py \
  --sample "$sample" --target-id "$target" --include-surroundings \
  --pred "ddp=$ddp_result" \
  --output "$out/scene.json"
```

Add `--pred pp=/path/to/pp/result.pkl` and/or `--pred tp=/path/to/tp/result.pkl` to that same command when those artifacts arrive. Omit all `--pred` flags for a ground-truth-only export. If a teammate sent an exported scene JSON, add `--merge /path/to/their_scene.json` instead. Use repeatable `--provenance MODEL=/path/to/run.json` flags to attach run metadata.

If you have a sample but need the eligible vehicle IDs, list them with this command after setting `sample` above.

```sh
python3 - "$sample" <<'PY'
import pickle
import sys

with open(sys.argv[1], "rb") as stream:
    scene = pickle.load(stream)
tracks = scene["track_infos"]
current = scene["current_time_index"]
for index in scene["tracks_to_predict"]["track_index"]:
    if tracks["object_type"][index] == "TYPE_VEHICLE" and tracks["trajs"][index, current, -1] > 0:
        print(tracks["object_id"][index])
PY
```

## Render the forecast clips

The first two commands draw every method available in the export. In the third command, choose an available `--model ddp`, `--model pp`, or `--model tp`. Use `--model all` for the side-by-side six-mode view.

```sh
out=visualization/outputs
python3 visualization/animate_predictions.py "$out/scene.json" "$out/real_top1.mp4"
python3 visualization/animate_predictions.py "$out/scene.json" "$out/real_error.mp4" --error-graph
python3 visualization/animate_modes.py "$out/scene.json" "$out/real_modes.mp4" --model ddp
```

For a synthetic preview of those three clips, first generate the intersection fixture and use `intersection_demo.json` as the input JSON. Use filenames such as `intersection_top1.mp4` to keep the previews easy to distinguish from real results.

```sh
python3 visualization/make_intersection_demo.py visualization/outputs/intersection_demo.json
```

## Render the systems clips

```sh
out=visualization/outputs
python3 visualization/animate_training.py "$out/training_parallelism_8gpu.mp4"
python3 visualization/animate_systems.py timeline "$out/gpu_execution_timeline.mp4"
python3 visualization/animate_systems.py race "$out/throughput_race.mp4" \
  --benchmark visualization/benchmark_standard_mtr.json
```

The training diagram and GPU timeline illustrate how the implementations work. The bundled race uses a documented matched DDP/PP benchmark and marks TP as unavailable. To add a matched TP result, make a separate copy of the benchmark JSON, fill in measured `step_ms` and `peak_allocated_gib` under `runs.tp`, update the source, and pass that copy to `--benchmark`. Use the same workload, hardware, timing scope, and memory definition for all runs.
