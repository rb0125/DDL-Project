"""Generate a synthetic intersection with six candidates per illustrative model."""

import argparse
import math
from pathlib import Path

from trajectory_schema import write_scene


def record(times, curve):
    return {"time_s": times, "xy_m": [[round(value, 5) for value in curve(t)] for t in times],
            "valid": [True] * len(times)}


def straight(t, speed=5.2, offset=0):
    return (1.8 + offset * min(1, t / 8) ** 2, -17 + speed * t)


def turn(t, direction, speed, radius):
    distance = speed * t
    entrance = 17 - radius
    if distance <= entrance:
        return (1.8, -17 + distance)
    angle = min(math.pi / 2, (distance - entrance) / radius)
    extension = max(0, distance - entrance - radius * math.pi / 2)
    return (1.8 + direction * (radius * (1 - math.cos(angle)) + extension),
            -radius + radius * math.sin(angle))


def scene():
    past = [round(index / 10, 1) for index in range(-10, 1)]
    future = [round(index / 10, 1) for index in range(1, 81)]
    roads = []

    def feature(kind, points):
        roads.append({"kind": kind, "id": len(roads), "xy_m": points})

    for sign in (-1, 1):
        feature("road_edge", [[sign * 6, -60], [sign * 6, -6], [sign * 60, -6]])
        feature("road_edge", [[sign * 6, 60], [sign * 6, 6], [sign * 60, 6]])
        for coordinate in range(8, 60, 5):
            feature("road_line", [[0, sign * coordinate], [0, sign * (coordinate + 2)]])
            feature("road_line", [[sign * coordinate, 0], [sign * (coordinate + 2), 0]])
        feature("crosswalk", [[-5.8, sign * 7], [5.8, sign * 7],
                              [5.8, sign * 9], [-5.8, sign * 9]])
        feature("crosswalk", [[sign * 7, -5.8], [sign * 9, -5.8],
                              [sign * 9, 5.8], [sign * 7, 5.8]])
    for offset in (-3.5, 3.5):
        for start, end in ((-60, -10), (10, 60)):
            feature("lane", [[offset, start], [offset, end]])
            feature("lane", [[start, offset], [end, offset]])

    models = {}
    for index, (name, scores) in enumerate((
        ("ddp", [0.38, 0.25, 0.15, 0.10, 0.07, 0.04]),
        ("pp", [0.30, 0.35, 0.14, 0.10, 0.06, 0.03]),
        ("tp", [0.32, 0.23, 0.27, 0.08, 0.05, 0.04]),
    )):
        curves = (
            lambda t: straight(t, 5.25 - 0.11 * index, 0.6 * index),
            lambda t: turn(t, -1, 5.0 + 0.12 * index, 5.4 + 0.25 * index),
            lambda t: turn(t, 1, 4.6 + 0.2 * index, 7.1),
            lambda t: straight(t, 3.1 + 0.1 * index, -3.8),
            lambda t: turn(t, -1, 3.8 + 0.1 * index, 7.8),
            lambda t: straight(t, 4.7, 1.4 + 0.45 * index),
        )
        models[name] = {
            "status": "available", "score_type": "synthetic",
            "scores": scores, "modes": [record(future, curve) for curve in curves],
            "provenance": {"source": "synthetic demonstration"},
        }
    return {
        "schema_version": 1, "is_demo": True, "scenario_id": "synthetic-intersection",
        "target_object_id": 1, "dataset_version": "synthetic", "split": "demo",
        "frame": {"name": "synthetic_xy_m", "origin_xy_m": [1.8, -17],
                  "heading_rad": math.pi / 2},
        "vehicle_size_m": [4.5, 1.85],
        "history": record(past, lambda t: straight(t)),
        "ground_truth": record(future, lambda t: turn(t, -1, 5.14, 5.72)),
        "map": roads, "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_scene(parser.parse_args().output, scene())
