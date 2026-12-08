"""Versioned JSON contract shared by the exporter and renderer."""

import json
from pathlib import Path

import numpy as np

MODELS = ("ddp", "pp", "tp")
FRAME = "waymo_scene_xy_m"


def check_track(track, times):
    if track["time_s"] != times:
        raise ValueError("Track timestamps differ from the scenario time grid")
    valid = track["valid"]
    if len(valid) != len(times) or any(type(value) is not bool for value in valid):
        raise ValueError("Each sample requires a boolean validity value")
    if len(track["xy_m"]) != len(times):
        raise ValueError("Expected one XY pair per sample")
    for point, keep in zip(track["xy_m"], valid):
        if keep and (np.shape(point) != (2,) or not np.isfinite(point).all()):
            raise ValueError("A valid sample requires finite XY")
        if not keep and point is not None:
            raise ValueError("An invalid sample must have null XY")


def validate(scene):
    if scene["schema_version"] != 1 or type(scene["is_demo"]) is not bool:
        raise ValueError("Unsupported scene schema")
    frame = scene["frame"]
    expected = "synthetic_xy_m" if scene["is_demo"] else FRAME
    if frame["name"] != expected or not np.isfinite(frame["heading_rad"]):
        raise ValueError("Invalid scene frame")
    history, future = scene["history"], scene["ground_truth"]
    past, ahead = history["time_s"], future["time_s"]
    times = np.asarray(past + ahead, dtype=float)
    if (len(past) < 2 or not ahead or past[-1] != 0 or
            not np.isfinite(times).all() or not np.all(np.diff(times) > 0)):
        raise ValueError("Expected increasing times and a history endpoint at t=0")
    check_track(history, past)
    check_track(future, ahead)
    for vehicle in scene.get("surrounding_vehicles", []):
        check_track(vehicle, past + ahead)
    if not history["valid"][-1] or history["xy_m"][-1] != frame["origin_xy_m"]:
        raise ValueError("Current pose must match the valid history endpoint")
    for feature in scene["map"]:
        points = np.asarray(feature["xy_m"])
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Expected finite map XY vertices")
    if set(scene["models"]) != set(MODELS):
        raise ValueError("Expected DDP, PP and TP model entries")
    for prediction in scene["models"].values():
        if prediction["status"] == "unavailable":
            continue
        if prediction["status"] != "available" or not prediction["score_type"]:
            raise ValueError("Invalid prediction status or score semantics")
        modes, scores = prediction["modes"], np.asarray(prediction["scores"])
        if not modes or scores.shape != (len(modes),) or not np.isfinite(scores).all():
            raise ValueError("Each candidate requires one finite score")
        for mode in modes:
            check_track(mode, ahead)
    return scene


def read_scene(path):
    return validate(json.loads(Path(path).read_text()))


def merge(scene, incoming):
    keys = ("scenario_id", "target_object_id", "dataset_version", "split",
            "is_demo", "frame", "history", "ground_truth")
    if any(scene[key] != incoming[key] for key in keys):
        raise ValueError("Exports must describe the same target, frame and time grid")
    for name in MODELS:
        current, other = scene["models"][name], incoming["models"][name]
        if other["status"] == "unavailable":
            continue
        if current["status"] == "available" and current != other:
            raise ValueError(f"Conflicting exports for {name}")
        scene["models"][name] = other
    return validate(scene)


def write_scene(path, scene):
    payload = json.dumps(validate(scene), allow_nan=False, separators=(",", ":"))
    Path(path).write_text(payload + "\n")
