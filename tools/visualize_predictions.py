"""Plot MTR predicted trajectories from an eval result.pkl over the scenario map.

Run on a compute node (loading result.pkl takes several GB of RAM):
    python tools/visualize_predictions.py --result OUTPUT/eval/.../result.pkl \
        --data_dir data/waymo/processed_scenarios_validation --out_dir OUTPUT/viz
"""
import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

CURRENT_IDX = 10  # 1.1 s of history at 10 Hz; predictions cover the next 8 s
TYPE_COLOR = {'TYPE_VEHICLE': '#1f77b4', 'TYPE_PEDESTRIAN': '#d62728', 'TYPE_CYCLIST': '#2ca02c'}
MAP_STYLE = {
    'lane': dict(color='#b0b0b0', lw=0.6, ls='-'),
    'road_line': dict(color='#c8c8c8', lw=0.6, ls='--'),
    'road_edge': dict(color='#404040', lw=1.0, ls='-'),
    'crosswalk': dict(color='#e0c060', lw=0.8, ls='-'),
}


def draw_map(ax, map_infos):
    polylines = map_infos['all_polylines']
    for key, style in MAP_STYLE.items():
        for feat in map_infos.get(key, []):
            s, e = feat['polyline_index']
            pts = polylines[s:e, :2]
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], zorder=1, **style)


def draw_agents(ax, trajs, highlight):
    """trajs: (num_objects, 91, 10) = x, y, z, l, w, h, heading, vx, vy, valid."""
    for i, tr in enumerate(trajs):
        cur = tr[CURRENT_IDX]
        if cur[9] <= 0:
            continue
        x, y, l, w, yaw = cur[0], cur[1], cur[3], cur[4], cur[6]
        rect = Rectangle((-l / 2, -w / 2), l, w, transform=Affine2D().rotate(yaw).translate(x, y) + ax.transData,
                         facecolor='#ff7f0e' if i in highlight else '#d9d9d9',
                         edgecolor='black', lw=0.4, zorder=3)
        ax.add_patch(rect)


def plot_scene(scene_preds, sample, out_path, top_k):
    fig, ax = plt.subplots(figsize=(9, 9))
    draw_map(ax, sample['map_infos'])
    highlight = {int(p['track_index_to_predict']) for p in scene_preds}
    draw_agents(ax, sample['track_infos']['trajs'], highlight)

    focus = []
    for p in scene_preds:
        gt = p['gt_trajs']
        valid = gt[:, 9] > 0
        hist = gt[:CURRENT_IDX + 1][valid[:CURRENT_IDX + 1]]
        fut = gt[CURRENT_IDX + 1:][valid[CURRENT_IDX + 1:]]
        ax.plot(hist[:, 0], hist[:, 1], color='black', lw=1.5, zorder=5)
        if len(fut):
            ax.plot(fut[:, 0], fut[:, 1], color='black', lw=1.5, ls=(0, (2, 1.5)), zorder=6)
            ax.scatter(fut[-1, 0], fut[-1, 1], marker='*', s=90, color='black', zorder=7)
        scores = p['pred_scores']
        order = np.argsort(-scores)[:top_k]
        color = TYPE_COLOR.get(p['object_type'], 'purple')
        for rank, m in enumerate(order):
            tr = p['pred_trajs'][m]
            alpha = 0.25 + 0.75 * scores[m] / scores[order[0]]
            ax.plot(tr[:, 0], tr[:, 1], color=color, lw=2.2 if rank == 0 else 1.2, alpha=alpha, zorder=4)
            ax.scatter(tr[-1, 0], tr[-1, 1], s=14, color=color, alpha=alpha, zorder=4)
        focus.append(np.concatenate([hist[:, :2], fut[:, :2], p['pred_trajs'][order].reshape(-1, 2)]))

    pts = np.concatenate(focus)
    lo, hi = pts.min(0), pts.max(0)
    c, half = (lo + hi) / 2, max((hi - lo).max() / 2 + 15, 30)
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    types = sorted({p['object_type'].replace('TYPE_', '').lower() for p in scene_preds})
    ax.set_title(f"scenario {scene_preds[0]['scenario_id']}  |  {len(scene_preds)} agent(s): {', '.join(types)}\n"
                 f"black: history / ground-truth future (★ = GT endpoint); colour: top-{top_k} predicted modes "
                 f"(opacity ∝ score)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', required=True)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--num_scenes', type=int, default=12)
    ap.add_argument('--top_k', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.result, 'rb') as f:
        pred_dicts = pickle.load(f)
    print(f'loaded {len(pred_dicts)} scenes', flush=True)

    # Pick a random sample, but make sure each agent type appears.
    rng = np.random.default_rng(args.seed)
    chosen = []
    for t in TYPE_COLOR:
        cands = [i for i, s in enumerate(pred_dicts) if any(p['object_type'] == t for p in s)]
        chosen += list(rng.choice(cands, size=min(2, len(cands)), replace=False))
    rest = [i for i in rng.permutation(len(pred_dicts)) if i not in chosen]
    chosen += rest[:max(0, args.num_scenes - len(chosen))]

    for n, idx in enumerate(chosen):
        scene = pred_dicts[idx]
        sid = scene[0]['scenario_id']
        with open(Path(args.data_dir) / f'sample_{sid}.pkl', 'rb') as f:
            sample = pickle.load(f)
        out = out_dir / f'{n:02d}_{sid}.png'
        plot_scene(scene, sample, out, args.top_k)
        print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
