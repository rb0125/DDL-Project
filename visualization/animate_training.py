"""Animate one conceptual training step for DDP, PP + DDP and TP + DDP."""

import argparse
from pathlib import Path

from animate_predictions import BACKGROUND, COLORS, animation, plt
from matplotlib.patches import FancyBboxPatch

PHASES = [
    ("Distribute the batch", "Each data-parallel replica receives different scenarios."),
    ("Forward pass", "Pipeline stages hand off activations. Tensor shards combine partial results inside a layer."),
    ("Backward pass", "DDP synchronizes gradient buckets during backward. PP stages return activation gradients."),
    ("Synchronize and update", "Finish data-parallel gradient synchronization before the optimizer step."),
]
HEADINGS = ("DDP", "PP + DDP", "TP + DDP")
METHODS = ("ddp", "pp", "tp")
LAYOUTS = (("Full model",), ("Encoder", "Decoder"), ("Layer shard 0", "Layer shard 1"))
INPUT_COLORS = ("#78e0cf", "#f8ce81")
CAPTIONS = (
    ("One full model per GPU", "Microbatches share the two stages", "Peers share the same replica input"),
    ("Each GPU runs the full model", "Encoder → decoder activations", "Collectives combine layer results"),
    ("Compute gradients and reduce buckets", "Decoder → encoder gradients", "Shards cooperate in backward"),
    ("Finish gradient bucket reductions", "All-reduce corresponding stages", "Finish corresponding shard reductions"),
)


def box(ax, x, y, w, h, edge, fill, text, fontsize=12):
    tile = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.023",
                          ec=edge, fc=fill, lw=1.4, zorder=2)
    ax.add_patch(tile)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color="#f2f5fb", fontsize=fontsize, zorder=3)


def panel(ax, method, phase, progress):
    ax.clear()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    color = COLORS[METHODS[method]]
    box(ax, 0.02, 0.015, 0.96, 0.935, "#33465a", "#162231", "")
    ax.text(0.08, 0.86, HEADINGS[method], color=color, fontsize=23, weight="bold")
    groups = (
        "8 replicas  ·  DP group 0–7",
        "4 replicas  ·  stage DP groups even / odd",
        "4 replicas  ·  TP pairs  ·  shard DP groups even / odd",
    )
    ax.text(0.08, 0.807, groups[method], color="#abc0d5", fontsize=9)
    labels = LAYOUTS[method]
    centers = [0.50] if method == 0 else [0.29, 0.71]
    for replica, y in enumerate((0.61, 0.31)):
        batch_color = INPUT_COLORS[replica]
        ax.text(0.085, y + 0.132, f"Replica {replica + 1}   ·   Batch {'AB'[replica]}",
                color=batch_color, fontsize=12)
        width = 0.66 if method == 0 else 0.33
        for gpu, (x, label) in enumerate(zip(centers, labels)):
            edge = color if phase != 0 else "#52677b"
            index = replica if method == 0 else replica * 2 + gpu
            separator = "   ·   " if method == 0 else "\n"
            box(ax, x - width / 2, y, width, 0.105, edge, "#25394c",
                f"GPU {index}{separator}{label}", 11 if method else 12)
        if phase == 0:
            # Two dots represent microbatches of the same replica input.
            dots = 2 if method == 1 else 1
            for dot in range(dots):
                x = 0.10 + (0.73 if method == 2 else centers[0] - 0.10) * progress - dot * 0.048
                ax.plot(x, y - 0.04, "o", color=batch_color, ms=7)
        if phase in (1, 2):
            if method == 0:
                ax.plot(0.22 + 0.56 * progress, y - 0.045, "o", color=batch_color, ms=7)
            else:
                direction = -1 if phase == 2 and method == 1 else 1
                x = 0.29 + 0.42 * (progress if direction == 1 else 1 - progress)
                ax.annotate("", xy=(0.72 if direction == 1 else 0.28, y - 0.047),
                            xytext=(0.28 if direction == 1 else 0.72, y - 0.047),
                            arrowprops=dict(arrowstyle="<->" if method == 2 else "->", color=color))
                ax.plot(x, y - 0.047, "o", color=batch_color, ms=7)
                if method == 1:
                    second = max(0, progress - 0.25)
                    ax.plot(0.29 + 0.42 * (second if direction == 1 else 1 - second),
                            y - 0.047, "o", color=batch_color, ms=5, alpha=0.65)
                else:
                    ax.plot(1 - x, y - 0.047, "o", color=batch_color, ms=7)
    if phase == 3 or (phase == 2 and method in (0, 2) and progress > 0.45):
        for x in centers:
            ax.annotate("", xy=(x, 0.595), xytext=(x, 0.43),
                        arrowprops=dict(arrowstyle="<->", color=color, lw=2))
            ax.plot(x, 0.43 + 0.165 * progress, "o", ms=7, color=color)
    ax.text(0.50, 0.115, CAPTIONS[phase][method], color="#d9e5f0",
            ha="center", fontsize=11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("Output must end in .mp4")
    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    fig.text(0.055, 0.91, "How one training step runs", color="white", fontsize=33, weight="bold")
    fig.text(0.945, 0.92, "EIGHT-GPU CONFIGURATIONS", color="#9bb1c8", ha="right", fontsize=12)
    heading = fig.text(0.055, 0.815, "", color="#f2f5fb", fontsize=22, weight="bold")
    detail = fig.text(0.055, 0.773, "", color="#bdcddd", fontsize=13)
    axes = [fig.add_axes([0.047 + i * 0.308, 0.13, 0.29, 0.60]) for i in range(3)]
    footer = []
    for index, (label, _) in enumerate(PHASES):
        footer.append(fig.text(0.055 + index * 0.23, 0.084, label, fontsize=13, weight="bold"))
    fig.text(0.055, 0.036, "Two representative replicas per method · PP production uses 16 GPUs · Timing is conceptual",
             color="#9bb1c8", fontsize=11)

    def update(frame):
        phase, progress = frame
        heading.set_text(PHASES[phase][0])
        detail.set_text(PHASES[phase][1])
        for index, text in enumerate(footer):
            text.set_color("#f2f5fb" if index == phase else "#74879c")
        for method, ax in enumerate(axes):
            panel(ax, method, phase, progress)

    fps = 24
    frames = [(phase, min(1.0, tick / 46)) for phase in range(4) for tick in range(60)]
    frames.extend([(3, 1.0)] * 36)
    movie = animation.FuncAnimation(fig, update, frames=frames, cache_frame_data=False)
    movie.save(args.output, writer=animation.FFMpegWriter(
        fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]),
        dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
