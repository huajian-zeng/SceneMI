#!/usr/bin/env python3
"""
Visualize and compare our reconstructed GRAB representation vs. the released (author) data.
Plots show trajectories with color fading from light (early) to dark (late).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_and_clip(ours_path: Path, ref_path: Path, max_frames: int):
    """Load sequences; clip each independently to max_frames."""
    ours = np.load(ours_path)
    ref = np.load(ref_path)
    ours = ours[:max_frames] if max_frames else ours
    ref = ref[:max_frames] if max_frames else ref
    return ours, ref


def plot_traj(ax, data, title, annotate_stride=10):
    """3D scatter of left/right wrists and object over time."""
    if data.size == 0:
        ax.set_title(f"{title} (empty)")
        ax.axis("off")
        return

    # coordinate axes at origin
    axis_len = 0.2
    ax.plot([0, axis_len], [0, 0], [0, 0], color="r", linewidth=2, label="X")
    ax.plot([0, 0], [0, axis_len], [0, 0], color="g", linewidth=2, label="Y")
    ax.plot([0, 0], [0, 0], [0, axis_len], color="b", linewidth=2, label="Z")

    t = np.linspace(0.0, 1.0, data.shape[0])
    cmap = plt.cm.plasma

    left = data[:, :3]
    right = data[:, 3:6]
    obj = data[:, 108:111]

    ax.scatter(left[:, 0], left[:, 1], left[:, 2], c=t, cmap=cmap, s=8, alpha=0.9, label="left wrist")
    ax.scatter(right[:, 0], right[:, 1], right[:, 2], c=t, cmap=cmap, s=8, alpha=0.9, marker="^", label="right wrist")
    ax.scatter(obj[:, 0], obj[:, 1], obj[:, 2], c=t, cmap=cmap, s=10, alpha=0.9, marker="s", label="object")

    # start/end markers
    ax.scatter(left[0, 0], left[0, 1], left[0, 2], c="lime", s=40, edgecolors="k", label="left start")
    ax.scatter(left[-1, 0], left[-1, 1], left[-1, 2], c="red", s=40, edgecolors="k", label="left end")

    ax.scatter(right[0, 0], right[0, 1], right[0, 2], c="cyan", s=40, edgecolors="k", label="right start")
    ax.scatter(right[-1, 0], right[-1, 1], right[-1, 2], c="darkorange", s=40, edgecolors="k", label="right end")

    ax.scatter(obj[0, 0], obj[0, 1], obj[0, 2], c="lime", s=55, edgecolors="k", marker="s", label="obj start")
    ax.scatter(obj[-1, 0], obj[-1, 1], obj[-1, 2], c="red", s=55, edgecolors="k", marker="s", label="obj end")

    # annotate some frame indices
    stride = max(1, annotate_stride)
    ids = list(range(0, data.shape[0], stride))
    if data.shape[0] - 1 not in ids:
        ids.append(data.shape[0] - 1)
    for i in ids:
        ax.text(left[i, 0], left[i, 1], left[i, 2], f"{i}", color="k", fontsize=7)

    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="upper right", fontsize=8)


def plot_errors(ax, ours, ref, label, idx_slice):
    if ours.size == 0 or ref.size == 0:
        ax.set_title(f"{label} L2 error (empty)")
        ax.axis("off")
        return
    n = min(len(ours), len(ref))
    err = np.linalg.norm(ours[:n, idx_slice] - ref[:n, idx_slice], axis=1)
    ax.plot(err, color="tab:red", linewidth=1.5)
    ax.set_title(f"{label} L2 error")
    ax.set_xlabel("frame")
    ax.set_ylabel("meters")
    ax.grid(True, linestyle="--", alpha=0.4)


def make_fig(segment_name: str, ours: np.ndarray, ref: np.ndarray, annotate_stride: int):
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[2, 1.2])

    ax_ours = fig.add_subplot(gs[0, 0], projection="3d")
    ax_ref = fig.add_subplot(gs[0, 1], projection="3d")
    ax_dummy = fig.add_subplot(gs[0, 2])
    ax_dummy.axis("off")
    ax_dummy.text(0.05, 0.5, "Color: time (light → dark)\nNumbers: frame index", fontsize=12)

    plot_traj(ax_ours, ours, f"Ours ({segment_name})", annotate_stride=annotate_stride)
    plot_traj(ax_ref, ref, f"Author ({segment_name})", annotate_stride=annotate_stride)

    n_err = min(len(ours), len(ref))
    ours_err = ours[:n_err]
    ref_err = ref[:n_err]

    ax_err_wrist = fig.add_subplot(gs[1, 0])
    plot_errors(ax_err_wrist, ours_err, ref_err, "Left wrist", slice(0, 3))

    ax_err_wristr = fig.add_subplot(gs[1, 1])
    plot_errors(ax_err_wristr, ours_err, ref_err, "Right wrist", slice(3, 6))

    ax_err_obj = fig.add_subplot(gs[1, 2])
    plot_errors(ax_err_obj, ours_err, ref_err, "Object", slice(108, 111))

    fig.suptitle(f"GRAB comparison - {segment_name}", fontsize=14)
    fig.tight_layout()
    return fig


def main(args: argparse.Namespace):
    ours_full, ref_full = load_and_clip(Path(args.ours), Path(args.ref), args.max_frames)

    grasp_len = args.grasp_len
    ours_grasp = ours_full[:grasp_len]
    ref_grasp = ref_full[:grasp_len]
    ours_inter = ours_full[grasp_len:]
    ref_inter = ref_full[grasp_len:]

    fig_full = make_fig("full", ours_full, ref_full, args.annotate_stride)
    fig_grasp = make_fig("grasp", ours_grasp, ref_grasp, args.annotate_stride)
    fig_inter = make_fig("interaction", ours_inter, ref_inter, args.annotate_stride)

    if args.save:
        base = Path(args.save)
        fig_full.savefig(base.with_name(base.stem + "_full" + base.suffix), dpi=200)
        fig_grasp.savefig(base.with_name(base.stem + "_grasp" + base.suffix), dpi=200)
        fig_inter.savefig(base.with_name(base.stem + "_interaction" + base.suffix), dpi=200)
        print("Saved:", base.with_name(base.stem + "_full" + base.suffix),
              base.with_name(base.stem + "_grasp" + base.suffix),
              base.with_name(base.stem + "_interaction" + base.suffix))
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize and compare GRAB representations.")
    parser.add_argument("--ours", type=str, required=True, help="Path to our reconstructed .npy sequence")
    parser.add_argument("--ref", type=str, required=True, help="Path to reference (author) .npy sequence")
    parser.add_argument("--max_frames", type=int, default=200, help="Maximum frames to load for plotting")
    parser.add_argument("--grasp_len", type=int, default=50, help="Frames belonging to grasp stage")
    parser.add_argument("--annotate_stride", type=int, default=10, help="Annotate every N frames in 3D plot")
    parser.add_argument("--save", type=str, default="", help="Optional path to save the figure instead of showing")
    main(parser.parse_args())
