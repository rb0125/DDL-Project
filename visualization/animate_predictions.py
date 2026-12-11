"""Render a trajectory comparison to H.264 MP4 or a GIF preview."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import animation, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
import numpy as np

from trajectory_schema import MODELS, read_scene

COLORS = {"observed": "#f2f5fb", "truth": "#55e6a5", "ddp": "#75b7ff",
          "pp": "#ffae63", "tp": "#cb9aff"}
LABELS = {"truth": "Ground truth", "ddp": "DDP", "pp": "PP + DDP", "tp": "TP + DDP"}
BACKGROUND = "#101823"


def samples(record):
    points = np.asarray([p if p is not None else [np.nan, np.nan] for p in record["xy_m"]])
    return np.asarray(record["time_s"]), points


def trail_at(times, points, time):
    count = np.searchsorted(times, time, side="right")
    trail = points[:count]
    if not 0 < count < len(times) or time == times[count - 1]:
        marker = trail[-1] if count and time == times[count - 1] else None
        return trail, marker
    fraction = (time - times[count - 1]) / (times[count] - times[count - 1])
    marker = points[count - 1] + fraction * (points[count] - points[count - 1])
    return np.vstack((trail, marker)), marker


def select_tracks(scene):
    tracks = {"truth": scene["ground_truth"]}
    for name in MODELS:
        prediction = scene["models"][name]
        if prediction["status"] == "available":
            tracks[name] = prediction["modes"][int(np.argmax(prediction["scores"]))]
    return tracks


def metric_text(record, truth):
    if record is None:
        return "Unavailable"
    _, pred = samples(record)
    _, actual = samples(truth)
    errors = np.linalg.norm(pred - actual, axis=1)
    valid = np.isfinite(errors)
    if not valid.any():
        return "ADE —   ·   FDE —"
    fde = f"{errors[-1]:.2f} m" if valid[-1] else "—"
    return f"ADE {errors[valid].mean():.2f} m   ·   FDE {fde}"


def render(scene, output, fps, speed, boundary_hold, final_hold, metrics, error_graph=False):
    if output.suffix.lower() not in (".mp4", ".gif"):
        raise ValueError("Output must end in .mp4 or .gif")
    origin = np.asarray(scene["frame"]["origin_xy_m"])
    history_t, history_xy = samples(scene["history"])
    tracks = select_tracks(scene)
    futures = {}
    for name, record in tracks.items():
        times, xy = samples(record)
        futures[name] = np.r_[0, times], np.vstack((origin, xy)) - origin
    history_xy -= origin
    first = history_t[0]
    last = futures["truth"][0][-1]

    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    map_width = 0.61 if error_graph else 0.665
    ax = fig.add_axes([0.052, 0.173, map_width, 0.685], facecolor="#141f2c")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#324254")
    ax.set_aspect("equal", adjustable="box")
    all_points = np.vstack([history_xy] + [xy for _, xy in futures.values()])
    radius = np.maximum(np.nanmax(np.abs(all_points), axis=0) + 9, [22, 15])
    panel_aspect = (16 * map_width) / (9 * 0.685)
    radius = np.maximum(radius, [radius[1] * panel_aspect, radius[0] / panel_aspect])
    ax.set_xlim(-radius[0], radius[0])
    ax.set_ylim(-radius[1], radius[1])
    styles = {"lane": ("#344657", 0.8), "road_line": ("#526071", 0.9),
              "road_edge": ("#697a89", 1.35), "crosswalk": ("#415568", 1),
              "speed_bump": ("#415568", 1)}
    for kind, (color, width) in styles.items():
        paths = []
        for feature in scene["map"]:
            if feature["kind"] != kind:
                continue
            xy = np.asarray(feature["xy_m"]) - origin
            if kind in ("crosswalk", "speed_bump"):
                xy = np.vstack((xy, xy[0]))
            paths.append(xy)
        ax.add_collection(LineCollection(paths, colors=color, linewidths=width, zorder=1))

    fig.text(0.052, 0.93, "MTR trajectory comparison", color="#f2f5fb", fontsize=31, weight="bold")
    badge = "SYNTHETIC DEMO" if scene["is_demo"] else "WAYMO VALIDATION"
    fig.text(0.948, 0.94, badge, color="#ffce8a" if scene["is_demo"] else "#94a9c0",
             fontsize=14, weight="bold", ha="right")
    ax.plot(0, 0, marker="+", color="#a0b2c4", markersize=13, zorder=2)
    bar_start = -0.86 * radius[0]
    bar_y = -0.83 * radius[1]
    bar_length = 10 if radius[0] < 85 else 20
    ax.plot([bar_start, bar_start + bar_length], [bar_y, bar_y], color="#9daec0", lw=1.5)
    ax.text(bar_start, bar_y + 1, f"{bar_length} m", color="#a9b9ca", fontsize=10)

    sidebar = 0.70 if error_graph else 0.754
    phase = fig.text(sidebar, 0.808, "", color="#f2f5fb", fontsize=20, weight="bold")
    detail = fig.text(sidebar, 0.765, "", color="#abbdd0", fontsize=12)
    stat_labels = {}
    for index, (name, label) in enumerate(LABELS.items()):
        y = (0.704 - index * 0.041) if error_graph else (0.657 - index * 0.092)
        color = COLORS[name] if name in tracks else "#8997a9"
        fig.text(sidebar, y, "●", color=color, fontsize=15)
        fig.text(sidebar + 0.025, y, label, color=color, fontsize=16, weight="bold")
        subtitle = "Recorded motion" if name == "truth" else "Highest-scoring mode"
        if name not in tracks:
            subtitle = "Unavailable"
        if error_graph:
            if name not in tracks:
                fig.text(sidebar + 0.155, y, "Unavailable", color="#a9b9ca", fontsize=10)
        else:
            stat_labels[name] = fig.text(sidebar + 0.025, y - 0.034, subtitle, color="#a9b9ca", fontsize=12)

    errors = {}
    if error_graph:
        graph = fig.add_axes([0.718, 0.24, 0.23, 0.25], facecolor="#141f2c")
        graph.set_title("Displacement error", loc="left", color="#f2f5fb", fontsize=14, pad=10)
        graph.set(xlim=(0, last), xlabel="Seconds into forecast", ylabel="Meters")
        graph.tick_params(colors="#a9b9ca", labelsize=10)
        graph.xaxis.label.set_color("#a9b9ca")
        graph.yaxis.label.set_color("#a9b9ca")
        for spine in graph.spines.values():
            spine.set_color("#324254")
        graph.grid(alpha=0.18)
        grid, actual = samples(scene["ground_truth"])
        maximum = 1.0
        for name in MODELS:
            if name not in tracks:
                continue
            _, predicted = samples(tracks[name])
            values = np.linalg.norm(predicted - actual, axis=1)
            if np.isfinite(values).any():
                maximum = max(maximum, np.nanmax(values))
            curve, = graph.plot([], [], color=COLORS[name], lw=2.2)
            errors[name] = (grid, values, curve)
        graph.set_ylim(0, maximum * 1.12)
        cursor = graph.axvline(0, color="#deebf8", lw=1, ls="--")
        if not errors:
            graph.text(0.5, 0.5, "Prediction outputs unavailable", transform=graph.transAxes,
                       ha="center", color="#a9b9ca", fontsize=11)
        if scene["is_demo"]:
            fig.text(0.718, 0.168, "Errors computed from synthetic paths", color="#ffce8a", fontsize=10)

    timeline = fig.add_axes([0.052, 0.082, 0.896, 0.015], facecolor="#2d3e50")
    timeline.set(xlim=(first, last), ylim=(0, 1))
    timeline.set_axis_off()
    timeline.axhspan(0, 1, color="#2d3e50")
    timeline.axvspan(first, 0, color="#516376")
    progress, = timeline.plot([], [], color="#f2f5fb", lw=5, solid_capstyle="butt")
    timeline.axvline(0, color="#9fb3c9", lw=1.5)
    fig.text(0.052, 0.049, "0 s", color="#a9b9ca", fontsize=12)
    fig.text(0.052 + 0.896 * (-first / (last - first)), 0.049,
             f"{-first:g} s · Forecast begins", color="#a9b9ca", fontsize=12, ha="center")
    fig.text(0.948, 0.049, f"{last - first:g} s", color="#a9b9ca", fontsize=12, ha="right")
    clock = fig.text(0.948, 0.126, "", color="#dbe6f1", fontsize=13, ha="right")

    neighbors = []
    for record in scene.get("surrounding_vehicles", []):
        times, points = samples(record)
        marker, = ax.plot([], [], "o", color="#8292a3", alpha=0.55, ms=4, zorder=3)
        neighbors.append((times, points - origin, marker))

    lines = {}
    vehicles = {}
    for name in ("observed", *tracks):
        color = COLORS[name]
        lines[name], = ax.plot([], [], lw=2.6, color=color, zorder=4, alpha=0.87)
        if name in ("observed", "truth"):
            shape = Polygon(np.zeros((4, 2)), closed=True, facecolor=color, edgecolor=BACKGROUND,
                            linewidth=1.3, zorder=7)
            shape.set_visible(False)
            ax.add_patch(shape)
            vehicles[name] = shape
        else:
            vehicles[name], = ax.plot([], [], marker="o", markersize=7, linestyle="none",
                                      color=color, markeredgecolor=BACKGROUND, zorder=8)
    size = np.asarray(scene.get("vehicle_size_m", [4.5, 1.8]))
    corners = np.asarray([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]) * size

    def draw(name, time, times, xy, heading=None):
        path, point = trail_at(times, xy, time)
        lines[name].set_data(path[:, 0], path[:, 1])
        vehicle = vehicles[name]
        visible = point is not None and np.isfinite(point).all()
        if name in ("observed", "truth"):
            vehicle.set_visible(visible)
            if visible:
                angle = scene["frame"]["heading_rad"]
                if heading is not None:
                    index = max(0, np.searchsorted(times, time, side="right") - 1)
                    if heading[index] is not None:
                        angle = heading[index]
                c, s = np.cos(angle), np.sin(angle)
                vehicle.set_xy(corners @ np.asarray([[c, s], [-s, c]]) + point)
        else:
            if visible:
                vehicle.set_data([point[0]], [point[1]])
            else:
                vehicle.set_data([], [])

    def update(state):
        time, phase_name = state
        phase.set_text(phase_name)
        detail.set_text({
            "Observed history": "Motion available to the model",
            "Prediction starts": "Forecasts start at the current pose",
            "Predicted future": "Forecasts and recorded motion",
            "Final comparison": "Trajectories at the end of the forecast",
        }[phase_name])
        clock.set_text(f"{time - first:.1f} s  /  {last - first:g} s")
        progress.set_data([first, time], [0.5, 0.5])
        draw("observed", min(time, 0), history_t, history_xy, scene["history"].get("heading_rad"))
        if phase_name != "Observed history":
            vehicles["observed"].set_visible(False)
            for name, (times, xy) in futures.items():
                heading = tracks[name].get("heading_rad")
                if heading is not None:
                    heading = [scene["frame"]["heading_rad"], *heading]
                draw(name, time, times, xy, heading)
        for times, points, marker in neighbors:
            _, point = trail_at(times, points, time)
            if point is not None and np.isfinite(point).all():
                marker.set_data([point[0]], [point[1]])
            else:
                marker.set_data([], [])
        if error_graph:
            cursor.set_xdata([max(0, time)] * 2)
            for grid, values, curve in errors.values():
                count = np.searchsorted(grid, time + 1e-9, side="right")
                curve.set_data(grid[:count], values[:count])
        if phase_name == "Final comparison" and metrics and not error_graph and not scene["is_demo"]:
            for name in MODELS:
                stat_labels[name].set_text(metric_text(tracks.get(name), scene["ground_truth"]))

    past_count = max(2, round(-first * fps / speed))
    future_count = max(2, round(last * fps / speed))
    frames = [(t, "Observed history") for t in np.linspace(first, 0, past_count, endpoint=False)]
    frames += [(0, "Prediction starts")] * max(1, round(boundary_hold * fps))
    frames += [(t, "Predicted future") for t in np.linspace(0, last, future_count + 1)[1:]]
    frames += [(last, "Final comparison")] * max(1, round(final_hold * fps))
    movie = animation.FuncAnimation(fig, update, frames=frames, interval=1000 / fps,
                                    repeat=False, cache_frame_data=False)
    if output.suffix.lower() == ".mp4":
        if not animation.writers.is_available("ffmpeg"):
            raise ValueError("FFmpeg must be installed and on PATH for MP4 export")
        writer = animation.FFMpegWriter(fps=fps, codec="libx264",
                                        extra_args=["-pix_fmt", "yuv420p", "-crf", "18",
                                                    "-movflags", "+faststart"])
        dpi = 120
    else:
        writer = animation.PillowWriter(fps=fps)
        dpi = 60
    movie.save(output, writer=writer, dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--boundary-hold", type=float, default=0.65)
    parser.add_argument("--final-hold", type=float, default=2.5)
    parser.add_argument("--metrics", action="store_true")
    parser.add_argument("--error-graph", action="store_true", help="Show synchronized per-sample errors")
    args = parser.parse_args()
    if args.fps < 1 or not np.isfinite([args.speed, args.boundary_hold, args.final_hold]).all() or (
            args.speed <= 0 or min(args.boundary_hold, args.final_hold) < 0):
        parser.error("Use positive FPS and speed and nonnegative hold times")
    try:
        render(read_scene(args.scene), args.output, args.fps, args.speed,
               args.boundary_hold, args.final_hold, args.metrics, args.error_graph)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
