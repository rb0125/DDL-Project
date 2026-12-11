"""Render a conceptual GPU schedule or a race from a matched benchmark report."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from animate_predictions import BACKGROUND, COLORS, LABELS, animation, plt
from trajectory_schema import MODELS

FPS = 24
TEXT = "#e8f1fa"
MUTED = "#a9bacd"
GPU_COLORS = {"Forward": "#67b6f6", "Backward": "#b59af5", "Communication": "#ffbc73", "Idle": "#28384a"}


def heading(title, badge, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    fig.text(0.055, 0.91, title, color=TEXT, fontsize=34, weight="bold")
    fig.text(0.947, 0.927, badge, color="#ffce8a", fontsize=13, weight="bold", ha="right")
    fig.text(0.055, 0.842, subtitle, color=MUTED, fontsize=15)
    return fig


def save(fig, update, output, frames):
    movie = animation.FuncAnimation(fig, update, frames=frames, cache_frame_data=False)
    writer = animation.FFMpegWriter(
        fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"])
    movie.save(output, writer=writer, dpi=120)
    plt.close(fig)


def race(report, output):
    batch = report["global_batch"]
    steps = report["measured_steps"]
    runs = report["runs"]
    if set(runs) != set(MODELS):
        raise ValueError("Expected ddp, pp and tp keys with null for unavailable runs")
    available = {name: row for name, row in runs.items() if row is not None}
    if not available or min(batch, steps) <= 0:
        raise ValueError("Expected a measured run, positive batch and step count")
    for row in available.values():
        if not np.isfinite(row["step_ms"]) or row["step_ms"] <= 0:
            raise ValueError("Expected positive measured mean step times")
    rates = {name: batch / (row["step_ms"] / 1000) for name, row in available.items()}
    window = min(steps * row["step_ms"] / 1000 for row in available.values())
    duration = min(10.0, window)
    fig = heading("Training throughput", "MATCHED BENCHMARK", report["title"])
    details = (f"{report['workload']}   ·   Global batch {batch}   ·   "
               f"{report['warmup_steps']} warmup steps   ·   {steps} measured steps")
    fig.text(0.055, 0.784, details, color=MUTED, fontsize=13)
    clock = fig.text(0.947, 0.748, "", color=TEXT, ha="right", fontsize=17, weight="bold")
    axis = fig.add_axes([0.216, 0.20, 0.674, 0.52], facecolor=BACKGROUND)
    width = max(rates.values()) * duration
    axis.set(xlim=(0, width * 1.14), ylim=(-0.55, 2.55), yticks=[])
    axis.spines[:].set_visible(False)
    axis.tick_params(axis="x", colors=MUTED, labelsize=12)
    axis.grid(axis="x", color="#3a4d5f", alpha=0.6)
    axis.set_xlabel("Scenarios processed at mean step rate", color=MUTED, fontsize=14)
    bars, counts = {}, {}
    for y, name in zip((2, 1, 0), MODELS):
        axis.text(-0.03, y, LABELS[name], transform=axis.get_yaxis_transform(),
                  ha="right", va="center", color=COLORS[name], fontsize=18, weight="bold")
        if name not in available:
            axis.text(0, y, "Matched result unavailable", color=MUTED, va="center", fontsize=14)
            continue
        row = available[name]
        bars[name] = axis.barh(y, 0, height=0.33, color=COLORS[name], zorder=3)[0]
        counts[name] = axis.text(0, y, "", va="center", color=TEXT, fontsize=13, weight="bold")
        memory = row.get("peak_allocated_gib")
        memory_label = f"   ·   {memory:.2f} GiB peak allocated" if memory is not None else ""
        axis.text(0, y - 0.30, f"{rates[name]:.1f} scenarios/s   ·   {row['step_ms']:.2f} ms/step{memory_label}",
                  color=MUTED, fontsize=12, va="center")
    fig.text(0.055, 0.085, "Rates derived from reported mean step times. Bars illustrate the average over a common interval.",
             color=MUTED, fontsize=12)
    fig.text(0.055, 0.043, report["source"], color=MUTED, fontsize=11)

    def update(seconds):
        clock.set_text(f"Shared interval   {seconds:4.1f} / {duration:g} s")
        for name, bar in bars.items():
            count = rates[name] * seconds
            bar.set_width(count)
            counts[name].set_x(count + width * 0.016)
            counts[name].set_text(f"{count:,.0f}")

    save(fig, update, output, [*np.linspace(0, duration, 7 * FPS), *([duration] * (3 * FPS))])


def event(start, stop, kind, label):
    return start, stop, kind, label


def schedule():
    # Conceptual equal slots depict ordering, plus distinct transfer slots.
    ddp = [event(0, 3, "Forward", "Full model"), event(3, 7, "Backward", "Gradients"),
           event(5.1, 7.5, "Communication", "DP buckets")]
    tp = [event(0, 3, "Forward", "Layer shards"), event(3, 7, "Backward", "Shard gradients"),
          event(1.3, 2.1, "Communication", "TP"), event(3.9, 4.7, "Communication", "TP"),
          event(5.4, 7.5, "Communication", "DP buckets")]
    encoder = [event(0, 1, "Forward", "F1"), event(1, 1.3, "Communication", "A1"),
               event(1.3, 2.3, "Forward", "F2"), event(2.6, 2.9, "Communication", "A2"),
               event(4.9, 5.2, "Communication", "G2"), event(5.2, 6.2, "Backward", "B2"),
               event(6.2, 6.5, "Communication", "G1"), event(6.5, 7.5, "Backward", "B1"),
               event(7.5, 8.3, "Communication", "DP")]
    decoder = [event(1, 1.3, "Communication", "A1"), event(1.3, 2.6, "Forward", "F1"),
               event(2.6, 2.9, "Communication", "A2"), event(2.9, 3.9, "Forward", "F2"),
               event(3.9, 4.9, "Backward", "B2"), event(4.9, 5.2, "Communication", "G2"),
               event(5.2, 6.2, "Backward", "B1"), event(6.2, 6.5, "Communication", "G1"),
               event(7.5, 8.3, "Communication", "DP")]
    return [
        ("DDP · 8 full-model replicas", [("GPU 0 · one replica", ddp)]),
        ("PP + DDP · 4 pipeline replicas", [("GPU 0 · encoder", encoder), ("GPU 1 · decoder", decoder)]),
        ("TP + DDP · 4 two-way replicas", [("GPU 0 · shard 0", tp), ("GPU 1 · shard 1", tp)]),
    ]


def timeline(output):
    fig = heading("Inside a GPU training step", "CONCEPTUAL SCHEDULE",
                  "Eight-GPU layouts shown through representative ranks")
    end = 8.3
    cursor_artists, spans = [], []
    for (title, rows), y in zip(schedule(), (0.635, 0.386, 0.137)):
        fig.text(0.055, y + 0.151, title, color=TEXT, fontsize=17, weight="bold")
        ax = fig.add_axes([0.225, y, 0.722, 0.126], facecolor=BACKGROUND)
        ax.set(xlim=(0, end), ylim=(0, len(rows)), xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        for index, (label, events) in enumerate(rows):
            base = len(rows) - index - 0.88
            ax.text(-0.022, base + 0.35, label, transform=ax.get_yaxis_transform(),
                    va="center", ha="right", color=MUTED, fontsize=13)
            ax.add_patch(Rectangle((0, base), end, 0.67, color=GPU_COLORS["Idle"]))
            for start, stop, kind, name in events:
                height = 0.19 if kind == "Communication" else 0.43
                bottom = base if kind == "Communication" else base + 0.23
                patch = Rectangle((start, bottom), 0, height, color=GPU_COLORS[kind], lw=0)
                ax.add_patch(patch)
                label_y = bottom + height / 2
                if kind == "Communication" and (stop - start) < 0.6:
                    text = None
                else:
                    text = ax.text((start + stop) / 2, label_y, name, color="#101823",
                                   fontsize=8 if kind == "Communication" else 10,
                                   ha="center", va="center", weight="bold", visible=False)
                spans.append((start, stop, patch, text))
        cursor_artists.append(ax.axvline(0, color=TEXT, linewidth=1.4))
    for index, (key, color) in enumerate(GPU_COLORS.items()):
        fig.text(0.055 + index * 0.19, 0.082, f"■  {key}", color=color if key != "Idle" else MUTED,
                 fontsize=13, weight="bold")
    fig.text(0.055, 0.039, "PP uses fill-drain: forward F1 → F2, backward B2 → B1. Band widths are illustrative.",
             color=MUTED, fontsize=12)

    def update(time):
        for cursor in cursor_artists:
            cursor.set_xdata([time, time])
        for start, stop, patch, label in spans:
            patch.set_width(max(0, min(time, stop) - start))
            if label is not None:
                label.set_visible(time >= stop)

    save(fig, update, output, [*np.linspace(0, end, 9 * FPS), *([end] * (3 * FPS))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("timeline", "race"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmark", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("Output must end in .mp4")
    if args.kind == "timeline":
        timeline(args.output)
    elif args.benchmark:
        race(json.loads(args.benchmark.read_text()), args.output)
    else:
        parser.error("The race requires a matched --benchmark JSON")


if __name__ == "__main__":
    main()
