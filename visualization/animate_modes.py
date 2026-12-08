"""Show ranked MTR candidates before revealing the recorded future."""

import argparse
from pathlib import Path

from animate_predictions import BACKGROUND, COLORS, LABELS, animation, plt, samples, trail_at
from matplotlib.collections import LineCollection
import numpy as np

from trajectory_schema import MODELS, read_scene


def render(scene, models, output, fps):
    origin = np.asarray(scene["frame"]["origin_xy_m"])
    history_t, history = samples(scene["history"])
    truth_t, truth = samples(scene["ground_truth"])
    history -= origin
    truth -= origin
    candidates = {}
    for model in models:
        prediction = scene["models"][model]
        if prediction["status"] == "available":
            scores = np.asarray(prediction["scores"])
            order = np.argsort(-scores, kind="stable")
            candidates[model] = [(scores[index], *samples(prediction["modes"][index]))
                                 for index in order]

    all_points = [history, truth]
    all_points.extend(xy - origin for modes in candidates.values() for _, _, xy in modes)
    radius = np.maximum(np.nanmax(np.abs(np.vstack(all_points)), axis=0) + 5, 15)
    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    fig.text(0.052, 0.923, "One vehicle, multiple possible futures", color="white", fontsize=31, weight="bold")
    fig.text(0.948, 0.938, "SYNTHETIC DEMO" if scene["is_demo"] else "WAYMO VALIDATION",
             color="#ffce8a" if scene["is_demo"] else "#a5b9d0", ha="right", fontsize=13, weight="bold")
    phase_label = fig.text(0.053, 0.85, "", color="#d7e5f4", fontsize=17)
    clock = fig.text(0.948, 0.85, "", color="#d7e5f4", fontsize=15, ha="right")
    legend = fig.text(0.052, 0.074, "", color="#bed0e2", fontsize=13)
    legend.set_text("Bold path  ·  rank 1      Fainter paths  ·  other ranked candidates      Green  ·  ground truth")
    fig.text(0.052, 0.039, "Scores rank candidates within each run.", color="#96aabd", fontsize=11)

    roads = {}
    for feature in scene["map"]:
        points = np.asarray(feature["xy_m"]) - origin
        kind = feature["kind"]
        if kind in ("crosswalk", "speed_bump"):
            points = np.vstack((points, points[0]))
        roads.setdefault(kind, []).append(points)

    slots = [0.052] if len(models) == 1 else [0.049, 0.353, 0.657]
    width = 0.66 if len(models) == 1 else 0.293
    panel_aspect = (16 * width) / (9 * 0.558)
    radius = np.maximum(radius, [radius[1] * panel_aspect, radius[0] / panel_aspect])
    artists = []
    for model, x in zip(models, slots):
        color = COLORS[model]
        fig.text(x, 0.787, LABELS[model], color=color, fontsize=19, weight="bold")
        ax = fig.add_axes([x, 0.20, width, 0.558], facecolor="#162230")
        ax.set(xlim=(-radius[0], radius[0]), ylim=(-radius[1], radius[1]), xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_color("#354759")
        for kind, paths in roads.items():
            color_map = {"road_edge": "#73869a", "road_line": "#526577", "lane": "#34485b"}
            ax.add_collection(LineCollection(paths, colors=color_map.get(kind, "#455e73"),
                                             linewidths=1.15 if kind == "road_edge" else 0.8, zorder=1))
        ax.plot(0, 0, "+", color="#dae5f0", ms=10, zorder=3)
        observed, = ax.plot([], [], color=COLORS["observed"], lw=2.7, zorder=5)
        observed_dot, = ax.plot([], [], "o", color=COLORS["observed"], ms=6, zorder=6)
        actual, = ax.plot([], [], color=COLORS["truth"], lw=2.5, ls="--", zorder=7)
        endpoint, = ax.plot([], [], "*", color=COLORS["truth"], ms=13, zorder=8)
        modes = candidates.get(model, [])
        paths = []
        badges = []
        for index, (score, times, xy) in enumerate(modes):
            strength = 1 if index == 0 else max(0.30, 0.63 - 0.065 * (index - 1))
            line, = ax.plot([], [], lw=3 if index == 0 else 1.6, color=color,
                            alpha=strength, zorder=6 if index == 0 else 4)
            dot, = ax.plot([], [], "o", color=color, alpha=strength, ms=6 if index == 0 else 4,
                           zorder=6 if index == 0 else 4)
            paths.append((np.r_[0, times], np.vstack(([0, 0], xy - origin)), line, dot))
            if len(models) == 1:
                badge = fig.text(0.759, 0.689 - 0.068 * index, f"#{index + 1}     {score:.3f}",
                                 color=color if index == 0 else "#a9bacd", fontsize=17,
                                 weight="bold" if index == 0 else "normal")
                badges.append(badge)
        if not modes:
            ax.text(0.5, 0.92, "Predictions unavailable", color="#d5dfeb",
                    transform=ax.transAxes, ha="center", fontsize=13)
        if len(models) > 1 and modes:
            score_summary = "    ".join(f"#{i+1} {score:.3f}" for i, (score, *_) in enumerate(modes))
            if len(modes) > 3:
                parts = score_summary.split("    ")
                score_summary = "    ".join(parts[:3]) + "\n" + "    ".join(parts[3:])
            badges.append(fig.text(x, 0.135, score_summary, color=color, fontsize=12, linespacing=1.5))
        elif modes:
            badges.append(fig.text(0.759, 0.754, "Candidate scores", color="#f2f5fb", fontsize=17, weight="bold"))
        artists.append((observed, observed_dot, actual, endpoint, paths, badges))

    truth_path = np.vstack(([0, 0], truth))
    horizon = truth_t[-1]

    def update(frame):
        phase, time = frame
        phase_label.set_text(("Observed history", "Prediction starts", "Candidate futures",
                              "Ground truth revealed")[phase])
        clock.set_text(f"{time:+.1f} s from prediction start")
        for observed, observed_dot, actual, endpoint, paths, badges in artists:
            past, point = trail_at(history_t, history, min(time, 0))
            observed.set_data(past[:, 0], past[:, 1])
            if phase == 0 and point is not None and np.isfinite(point).all():
                observed_dot.set_data([point[0]], [point[1]])
            else:
                observed_dot.set_data([], [])
            for times, xy, line, dot in paths:
                if phase >= 1:
                    path, point = trail_at(times, xy, time)
                    line.set_data(path[:, 0], path[:, 1])
                    if point is not None and np.isfinite(point).all():
                        dot.set_data([point[0]], [point[1]])
                    else:
                        dot.set_data([], [])
                else:
                    line.set_data([], [])
                    dot.set_data([], [])
            for badge in badges:
                badge.set_visible(phase >= 1)
            if phase == 3:
                actual.set_data(truth_path[:, 0], truth_path[:, 1])
                if np.isfinite(truth[-1]).all():
                    endpoint.set_data([truth[-1, 0]], [truth[-1, 1]])
            else:
                actual.set_data([], [])
                endpoint.set_data([], [])

    frames = [(0, t) for t in np.linspace(history_t[0], 0, fps, endpoint=False)]
    frames += [(1, 0)] * round(fps * 0.65)
    frames += [(2, t) for t in np.linspace(0, horizon, round(fps * horizon) + 1)[1:]]
    frames += [(3, horizon)] * (3 * fps)
    movie = animation.FuncAnimation(fig, update, frames=frames, cache_frame_data=False)
    movie.save(output, writer=animation.FFMpegWriter(
        fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]),
        dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    if args.fps < 2 or args.output.suffix.lower() != ".mp4":
        parser.error("Use FPS of at least 2 and an .mp4 output")
    render(read_scene(args.scene), MODELS if args.model == "all" else (args.model,), args.output, args.fps)


if __name__ == "__main__":
    main()
