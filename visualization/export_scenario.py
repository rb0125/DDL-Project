"""Export a prepared Waymo validation scenario and optional MTR forecasts."""

import argparse
import json
import logging
from pathlib import Path
import pickle
import sys

import numpy as np

from trajectory_schema import FRAME, MODELS, merge, read_scene, write_scene


def load_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def track_record(track, times):
    valid = track[:, -1] > 0
    return {
        "time_s": times,
        "xy_m": [point.tolist() if keep else None for point, keep in zip(track[:, :2], valid)],
        "valid": valid.tolist(),
        "heading_rad": [float(value) if keep else None for value, keep in zip(track[:, 6], valid)],
    }


def extract_scene(sample, target_id, dataset_version, include_surroundings=False):
    tracks = sample["track_infos"]
    ids = [int(value) for value in tracks["object_id"]]
    index = ids.index(target_id)
    if index not in sample["tracks_to_predict"]["track_index"]:
        raise ValueError("Object is not a scenario prediction target")
    if tracks["object_type"][index] != "TYPE_VEHICLE":
        raise ValueError("Select a vehicle target")
    track = np.asarray(tracks["trajs"][index])
    current = sample["current_time_index"]
    timestamps = np.asarray(sample["timestamps_seconds"], dtype=float)
    if (current != 10 or timestamps.shape != (91,) or track.shape != (91, 10)
            or not np.allclose(np.diff(timestamps), 0.1, atol=1e-4, rtol=0)):
        raise ValueError("Expected the repository's 91-sample, 10 Hz Waymo validation window")
    times = np.round(timestamps - timestamps[current], 6).tolist()
    map_data = sample["map_infos"]
    points = np.asarray(map_data["all_polylines"])
    features = []
    for kind in ("lane", "road_line", "road_edge", "crosswalk", "speed_bump"):
        for feature in map_data.get(kind, []):
            start, stop = feature["polyline_index"]
            if stop > start:
                features.append({
                    "id": int(feature["id"]), "kind": kind,
                    "xy_m": points[start:stop, :2].tolist(),
                })
    scene = {
        "schema_version": 1,
        "is_demo": False,
        "scenario_id": str(sample["scenario_id"]),
        "target_object_id": target_id,
        "dataset_version": dataset_version,
        "split": "validation",
        "frame": {"name": FRAME, "origin_xy_m": track[current, :2].tolist(),
                  "heading_rad": float(track[current, 6])},
        "vehicle_size_m": track[current, 3:5].tolist(),
        "history": track_record(track[:current + 1], times[:current + 1]),
        "ground_truth": track_record(track[current + 1:], times[current + 1:]),
        "map": features,
        "models": {name: {"status": "unavailable"} for name in MODELS},
    }
    if include_surroundings:
        scene["surrounding_vehicles"] = [
            track_record(np.asarray(states), times)
            for other, (kind, states) in enumerate(zip(tracks["object_type"], tracks["trajs"]))
            if other != index and kind == "TYPE_VEHICLE" and np.any(states[:, -1] > 0)
        ]
    return scene, track


def select_record(records, scene):
    matches = [
        record for group in records
        for record in ([group] if isinstance(group, dict) else group)
        if str(record["scenario_id"]) == scene["scenario_id"]
        and int(record["object_id"]) == scene["target_object_id"]
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching prediction record, found {len(matches)}")
    return matches[0]


def prediction_entry(record, track, times, provenance):
    gt = np.asarray(record["gt_trajs"])
    if gt.shape != track.shape:
        raise ValueError("Prediction artifact has a different ground-truth shape")
    valid = track[:, -1] > 0
    if (not np.array_equal(gt[:, -1] > 0, valid)
            or not np.allclose(gt[valid, :2], track[valid, :2], rtol=0, atol=1e-4)
            or not np.isclose(gt[10, 6], track[10, 6], rtol=0, atol=1e-4)):
        raise ValueError("Prediction artifact ground truth disagrees with the prepared scene")
    modes = np.asarray(record["pred_trajs"])
    scores = np.asarray(record["pred_scores"])
    if modes.ndim != 3 or modes.shape[1:] != (len(times), 2):
        raise ValueError("Expected scene-frame MTR predictions at all 80 future samples")
    return {
        "status": "available", "score_type": "mtr_retained_softmax",
        "scores": scores.tolist(),
        "provenance": provenance,
        "modes": [{"xy_m": mode.tolist(), "time_s": times, "valid": [True] * len(times)}
                  for mode in modes],
    }


def infer_ddp(args, scene):
    import torch

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from mtr.config import cfg, cfg_from_list, cfg_from_yaml_file
    from mtr.datasets.waymo.waymo_dataset import WaymoDataset
    from mtr.models.model import MotionTransformer

    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.set:
        cfg_from_list(args.set, cfg)
    dataset = WaymoDataset(cfg.DATA_CONFIG, training=False, logger=logging.getLogger(__name__))
    indices = [i for i, info in enumerate(dataset.infos)
               if str(info["scenario_id"]) == scene["scenario_id"]]
    if len(indices) != 1:
        raise ValueError("Configured validation split must contain the scenario exactly once")
    configured_sample = dataset.data_path / f"sample_{scene['scenario_id']}.pkl"
    if configured_sample.resolve() != args.sample.resolve():
        raise ValueError("--sample must be the same prepared file used by the model config")

    checkpoint = torch.load(args.ddp_ckpt, map_location="cpu", weights_only=True)
    model = MotionTransformer(cfg.MODEL)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.cuda().eval()
    with torch.inference_mode():
        batch = dataset.collate_batch([dataset[indices[0]]])
        records = dataset.generate_prediction_dicts(model(batch))
    return records, {
        "checkpoint": args.ddp_ckpt.name, "config_file": str(args.cfg_file),
        "config_overrides": args.set or [],
        "epoch": checkpoint.get("epoch"), "optimizer_step": checkpoint.get("it"),
    }


def assignments(items):
    result = {}
    for item in items:
        name, sep, path = item.partition("=")
        if name not in MODELS or not sep or not path or name in result:
            raise ValueError("Expected unique MODEL=PATH entries using ddp, pp or tp")
        result[name] = Path(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="Trusted validation sample pickle")
    parser.add_argument("--target-id", type=int, required=True, help="Waymo object ID")
    parser.add_argument("--dataset-version", default="1.3.1")
    parser.add_argument("--include-surroundings", action="store_true", help="Export nearby vehicle tracks")
    parser.add_argument("--pred", action="append", default=[], metavar="MODEL=RESULT_PKL")
    parser.add_argument("--provenance", action="append", default=[], metavar="MODEL=JSON")
    parser.add_argument("--merge", action="append", default=[], type=Path)
    parser.add_argument("--ddp-ckpt", type=Path, help="Run single-scene CUDA inference")
    parser.add_argument("--cfg-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", nargs=argparse.REMAINDER, help="MTR config overrides, last")
    args = parser.parse_args()
    try:
        artifacts = assignments(args.pred)
        metadata = assignments(args.provenance)
        if args.ddp_ckpt and (not args.cfg_file or "ddp" in artifacts):
            raise ValueError("--ddp-ckpt requires --cfg-file and replaces --pred ddp=...")
        scene, track = extract_scene(load_pickle(args.sample), args.target_id, args.dataset_version,
                                     args.include_surroundings)
        times = scene["ground_truth"]["time_s"]
        for name, path in artifacts.items():
            record = select_record(load_pickle(path), scene)
            scene["models"][name] = prediction_entry(record, track, times, {"artifact": path.name})
        if args.ddp_ckpt:
            records, provenance = infer_ddp(args, scene)
            scene["models"]["ddp"] = prediction_entry(select_record(records, scene), track, times, provenance)
        for name, path in metadata.items():
            prediction = scene["models"][name]
            if prediction["status"] != "available":
                raise ValueError(f"No local prediction for provenance entry {name}")
            prediction["provenance"].update(json.loads(path.read_text()))
        for path in args.merge:
            merge(scene, read_scene(path))
        write_scene(args.output, scene)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
