# MTR presentation visualizations

Start with [copy-paste commands](COMMANDS.md) to render a demo or plug in a teammate's DDP, PP, or TP output. See [presentation notes](PRESENTATION_ANIMATIONS.md) for the suggested clip order, narration, and benchmark provenance. Look in `visualization/outputs/` for locally rendered clips. On a fresh clone, use the commands to generate them.

| File | What it does |
|---|---|
| [export_scenario.py](export_scenario.py) | Exports the shared Waymo scene, target, and whichever model predictions are available. |
| [animate_predictions.py](animate_predictions.py) | Renders the top-ranked forecasts, with an optional synchronized error graph. |
| [animate_modes.py](animate_modes.py) | Renders ranked candidates for one model or compares all three side by side. |
| [animate_training.py](animate_training.py) | Animates how DDP, PP + DDP, and TP + DDP organize one training step. |
| [animate_systems.py](animate_systems.py) | Renders the conceptual GPU timeline and the measured throughput comparison. |
| [benchmark_standard_mtr.json](benchmark_standard_mtr.json) | Contains the documented matched DDP/PP benchmark used by the throughput clip. |
| [demo_scene.json](demo_scene.json) and [make_intersection_demo.py](make_intersection_demo.py) | Provide synthetic inputs for previewing the forecast clips. |
| [trajectory_schema.py](trajectory_schema.py) | Validates and merges scene and prediction exports. |

## Timeline and colors

The animation shows one second of observed motion and eight seconds of forecast. It uses a fixed top-down camera in Waymo scene meters. Ground truth is green, DDP is blue, PP + DDP is orange, and TP + DDP is purple. Every run uses its highest-scoring retained mode. Each trace starts at the observed endpoint, and its first source forecast sample is at +0.1 s.

## Render on a laptop

Run these commands from the repository root. Install Python packages in your environment and make FFmpeg available on PATH for MP4. GIF export uses Pillow.

```sh
python3 -m pip install numpy matplotlib pillow
mkdir -p visualization/outputs
python3 visualization/animate_predictions.py visualization/demo_scene.json visualization/outputs/demo.mp4
```

Use a `.gif` output path and optionally `--fps 12` for a smaller preview. MP4 is 1920×1080 H.264 with a 0.65-second prediction pause and a 2.5-second final hold by default. Pass `--help` for playback options. The supplied demo scene and all of its forecasts are synthetic.

## Export a real validation target

Use the prepared `sample_<scenario_id>.pkl` from Waymo Motion v1.3.1 and the actual Waymo object ID of a vehicle in `tracks_to_predict`. Each `--pred` is optional. Missing runs appear as unavailable. Load pickle artifacts only from trusted sources.

```sh
python3 visualization/export_scenario.py \
  --sample /shared/validation/sample_SCENARIO.pkl --target-id 123 \
  --pred ddp=/shared/ddp/result.pkl \
  --pred pp=/shared/pp/result.pkl \
  --output visualization/outputs/scene.json
python3 visualization/animate_predictions.py visualization/outputs/scene.json visualization/outputs/scene.mp4 --metrics
```

The branch evaluator writes the pre-metrics `result.pkl` with all 80 forecasts at 10 Hz in scene coordinates. Use the full-rate artifact. Each teammate can instead export independently with the same sample and target, then pass their exported JSON using repeatable `--merge` arguments to the exporter. In a merge, conflicting model entries or mismatched target, frame, observations or timestamps are rejected. Attach run metadata using, for example, `--provenance ddp=/shared/ddp/run.json`. Record the checkpoint ID, Git revision, resolved config and overrides, epoch, optimizer step and checkpoint selection rule, data version and splits, effective global batch, precision and evaluation settings.

## Export from a DDP checkpoint

This path needs a GPU environment with the repository's PyTorch and compiled CUDA ops, the intention-point file, and the prepared validation split with its infos pickle. Use an explicitly approved GPU allocation. The exporter uses the exact model configuration with strict loading and runs a forward pass on only the chosen scenario. Paths below are placeholders. Place `--set` last.

```sh
python3 visualization/export_scenario.py \
  --sample /shared/waymo/processed_scenarios_validation/sample_SCENARIO.pkl \
  --target-id 123 --ddp-ckpt /shared/checkpoint.pth \
  --cfg-file tools/cfgs/waymo/mrt+100_percent_data.yaml \
  --output visualization/outputs/ddp.json \
  --set DATA_CONFIG.DATA_ROOT /shared/waymo
```

For PP, the pipeline branch's `tools/export_pipeline_checkpoint.py` assembles a replica's stages. Evaluate that checkpoint with the PP branch's exact YAML and its `--strict-ckpt --predictions-only` flags to obtain `result.pkl`. For TP, the branch saves a full model state and supports running its evaluator with `--tp_size 1`. Both branches can supply their artifacts through the same `--pred` interface.

## JSON contract

Schema version 1 holds one scenario and target, identified by `scenario_id` and `target_object_id`. The `frame` declares the XY coordinate system and current pose. Times in `history`, `ground_truth`, and each prediction mode are relative to the source current timestep. Each track carries `time_s`, `xy_m`, and boolean `valid` arrays. Use null XY for invalid samples. History and ground truth may include measured heading. Map polylines retain per-feature IDs and types.

Each of `models.ddp`, `models.pp`, and `models.tp` has status `available` or `unavailable`. Available entries have `modes`, equally ordered `scores`, `score_type` and `provenance`. The MTR score is the softmax weight retained after mode selection. Display uses the first maximum if scores tie. Interpolation is linear between adjacent valid points for playback only. Top-1 ADE uses valid common future samples in meters, and 8-second FDE requires a valid endpoint. Both are per-scene display metrics. Waymo aggregate metrics use a separate evaluation procedure.

Use comparable checkpoints and settings before attributing differences to parallelism. In particular, the documented PP production architecture is deeper than the DDP defaults. For unmatched runs, describe the animation as example forecasts from the checkpoints used.
