#!/usr/bin/env python3
"""
Visualize a preprocessed EgoDex sequence (DiffH2O-style .npy).
Shows 3D wrist trajectories (optional object) for full, grasp, and interaction segments.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parent.parent / "ml-egodex"
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from simple_dataset import SimpleDataset
from utils.data_utils import convert_to_camera_frame
from utils.draw_utils import draw_line_sequence, map_fingers_to_colors
from utils.skeleton_tfs import (
    LEFT_FINGERS,
    LEFT_INDEX,
    LEFT_LITTLE,
    LEFT_MIDDLE,
    LEFT_RING,
    LEFT_THUMB,
    RIGHT_FINGERS,
    RIGHT_INDEX,
    RIGHT_LITTLE,
    RIGHT_MIDDLE,
    RIGHT_RING,
    RIGHT_THUMB,
)


QUERY_TFS = RIGHT_FINGERS + ["rightHand", "rightForearm"] + LEFT_FINGERS + ["leftHand", "leftForearm"]


def get_action_metadata(seq_path: Path) -> tuple[str | None, list[str]]:
    """Fetch a human-readable action description and objects from the original HDF5 attrs."""
    meta_path = seq_path.parent.parent / "separating_idcs" / f"{seq_path.stem}.json"
    if not meta_path.exists():
        return None, []

    try:
        with meta_path.open("r") as f:
            meta = json.load(f)
        hdf5_path = Path(meta.get("hdf5_path", ""))
    except Exception:
        return None, []

    if not hdf5_path.exists():
        return None, []

    desc_val: str | None = None
    obj_list: list[str] = []

    try:
        with h5py.File(hdf5_path, "r") as root:
            for key in ("description", "llm_description", "llm_description2"):
                if key in root.attrs:
                    desc = root.attrs[key]
                    if desc is not None:
                        desc_str = str(desc)
                        if desc_str.lower() != "none" and desc_str.strip():
                            desc_val = desc_str
                            break

            if "llm_objects" in root.attrs:
                objs = root.attrs["llm_objects"]
                # llm_objects may be numpy array of dtype object
                if objs is not None:
                    obj_list = [str(o) for o in objs if str(o).lower() != "none" and str(o).strip()]
    except Exception:
        return desc_val, obj_list

    return desc_val, obj_list


def plot_traj(ax, data, title, annotate_stride=10, show_object=True, head_data=None, force_object=False):
    """3D scatter of left/right wrists (+object if available) over time."""
    if data.size == 0:
        ax.set_title(f"{title} (empty)")
        ax.axis("off")
        return

    # Draw coordinate axes at origin
    axis_len = 0.2
    ax.plot([0, axis_len], [0, 0], [0, 0], color="r", linewidth=2, label="X")
    ax.plot([0, 0], [0, axis_len], [0, 0], color="g", linewidth=2, label="Y")
    ax.plot([0, 0], [0, 0], [0, axis_len], color="b", linewidth=2, label="Z")

    t = np.linspace(0.0, 1.0, data.shape[0])
    cmap = plt.cm.plasma

    left = data[:, :3]
    right = data[:, 3:6]
    obj = data[:, 108:111] if data.shape[1] >= 111 else None

    ax.scatter(left[:, 0], left[:, 1], left[:, 2], c=t, cmap=cmap, s=8, alpha=0.9, label="left wrist")
    ax.scatter(right[:, 0], right[:, 1], right[:, 2], c=t, cmap=cmap, s=8, alpha=0.9, marker="^", label="right wrist")

    # Add head visualization if data is available
    if head_data is not None and len(head_data) > 0:
        # Ensure head_data matches the length of data
        if len(head_data) == len(data):
            ax.scatter(head_data[:, 0], head_data[:, 1], head_data[:, 2], c=t, cmap=cmap, s=12, alpha=0.9, marker="o", label="head")
            ax.scatter(head_data[0, 0], head_data[0, 1], head_data[0, 2], c="yellow", s=50, edgecolors="k", marker="o", label="head start")
            ax.scatter(head_data[-1, 0], head_data[-1, 1], head_data[-1, 2], c="purple", s=50, edgecolors="k", marker="o", label="head end")

    if show_object and obj is not None and (force_object or not np.allclose(obj, 0.0)):
        ax.scatter(obj[:, 0], obj[:, 1], obj[:, 2], c=t, cmap=cmap, s=10, alpha=0.9, marker="s", label="object")
        ax.scatter(obj[0, 0], obj[0, 1], obj[0, 2], c="lime", s=55, edgecolors="k", marker="s", label="obj start")
        ax.scatter(obj[-1, 0], obj[-1, 1], obj[-1, 2], c="red", s=55, edgecolors="k", marker="s", label="obj end")

    ax.scatter(left[0, 0], left[0, 1], left[0, 2], c="lime", s=40, edgecolors="k", label="left start")
    ax.scatter(left[-1, 0], left[-1, 1], left[-1, 2], c="red", s=40, edgecolors="k", label="left end")

    ax.scatter(right[0, 0], right[0, 1], right[0, 2], c="cyan", s=40, edgecolors="k", label="right start")
    ax.scatter(right[-1, 0], right[-1, 1], right[-1, 2], c="darkorange", s=40, edgecolors="k", label="right end")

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


def make_fig(
    data: np.ndarray,
    grasp_len: int,
    annotate_stride: int,
    show_object: bool,
    head_data: np.ndarray = None,
    action_desc: str | None = None,
    action_objects: list[str] | None = None,
    force_object: bool = False,
):
    grasp_len = min(grasp_len, len(data))
    grasp = data[:grasp_len]
    interaction = data[grasp_len:]

    # Split head data if available
    head_grasp = head_data[:grasp_len] if head_data is not None else None
    head_inter = head_data[grasp_len:] if head_data is not None else None

    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3)
    ax_full = fig.add_subplot(gs[0, 0], projection="3d")
    ax_grasp = fig.add_subplot(gs[0, 1], projection="3d")
    ax_inter = fig.add_subplot(gs[0, 2], projection="3d")

    plot_traj(ax_full, data, "Full", annotate_stride, show_object, head_data, force_object)
    plot_traj(ax_grasp, grasp, f"Grasp (0-{grasp_len})", annotate_stride, show_object, head_grasp, force_object)
    plot_traj(ax_inter, interaction, "Interaction", annotate_stride, show_object, head_inter, force_object)

    title = "EgoDex preprocessed trajectory"
    obj_str = ""
    if action_objects:
        obj_str = f" [objects: {', '.join(action_objects)}]"
    if action_desc:
        title = f"{title}: {action_desc}{obj_str}"
    elif obj_str:
        title = f"{title}{obj_str}"
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig


def _finger_dicts():
    right_dict = {
        "index": RIGHT_INDEX,
        "thumb": RIGHT_THUMB,
        "middle": RIGHT_MIDDLE,
        "ring": RIGHT_RING,
        "little": RIGHT_LITTLE,
    }
    left_dict = {
        "index": LEFT_INDEX,
        "thumb": LEFT_THUMB,
        "middle": LEFT_MIDDLE,
        "ring": LEFT_RING,
        "little": LEFT_LITTLE,
    }
    return right_dict, left_dict


def _draw_hand(hand_dict, tfs_in_cam, tf2idx, cam_img, cam_int, right=True):
    for finger in ["little", "ring", "middle", "index", "thumb"]:
        points = [tfs_in_cam[tf2idx["rightHand" if right else "leftHand"], :3, -1]]
        for tfname in hand_dict[finger]:
            points.append(tfs_in_cam[tf2idx[tfname], :3, -1])
        draw_line_sequence(points, cam_img, cam_int, color=map_fingers_to_colors([finger])[0].tolist())

    if right:
        forearm_points = [tfs_in_cam[tf2idx["rightForearm"], :3, -1], tfs_in_cam[tf2idx["rightHand"], :3, -1]]
    else:
        forearm_points = [tfs_in_cam[tf2idx["leftForearm"], :3, -1], tfs_in_cam[tf2idx["leftHand"], :3, -1]]
    draw_line_sequence(forearm_points, cam_img, cam_int, color=map_fingers_to_colors(["middle"])[0].tolist())


def render_transition_frame(data_root: Path, seq_path: Path, frame_idx: int, original_frame_idx: int = None) -> np.ndarray:
    """Render 2D reprojection using SimpleDataset (no direct hdf5 handling).

    Args:
        data_root: Root directory of raw EgoDex data
        seq_path: Path to the preprocessed .npy sequence
        frame_idx: Frame index in downsampled sequence (for display only)
        original_frame_idx: Frame index in original 30fps video (if None, uses frame_idx)
    """
    dataset = SimpleDataset(str(data_root), query_tfs=QUERY_TFS)
    # direct lookup using stored path
    sep_dir = seq_path.parent.parent / "separating_idcs"
    meta_path = sep_dir / f"{seq_path.stem}.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta file for {seq_path.stem}: {meta_path}")
    with meta_path.open("r") as f:
        meta = json.load(f)
    target_h5 = Path(meta["hdf5_path"])

    try:
        episode_idx = dataset.dataset_path_list.index(str(target_h5))
    except ValueError:
        raise FileNotFoundError(f"{target_h5} not found under dataset paths; ensure data_root matches preprocessing")

    start = 0 if episode_idx == 0 else dataset.cumulative_len[episode_idx - 1]
    actual_frame = original_frame_idx if original_frame_idx is not None else frame_idx
    frame_in_episode = min(actual_frame, dataset.episode_len[episode_idx] - 1)
    global_idx = start + frame_in_episode

    tfs, cam_ext, cam_int, cam_img, _, _ = dataset[global_idx]
    cam_img = cam_img.detach().cpu().numpy().transpose(1, 2, 0)

    tfs_in_cam = convert_to_camera_frame(tfs, cam_ext)
    tf2idx = {k: i for i, k in enumerate(QUERY_TFS)}
    right_dict, left_dict = _finger_dicts()
    _draw_hand(right_dict, tfs_in_cam, tf2idx, cam_img, cam_int, right=True)
    _draw_hand(left_dict, tfs_in_cam, tf2idx, cam_img, cam_int, right=False)
    return cam_img


def load_head_trajectory(seq_path: Path, target_fps: float = 20.0, source_fps: float = 30.0) -> np.ndarray:
    """Load head trajectory from the original HDF5 file.

    Args:
        seq_path: Path to the preprocessed .npy sequence
        target_fps: Target frame rate (after downsampling)
        source_fps: Source frame rate (original video)

    Returns:
        Head trajectory array (T, 3) or None if not available
    """
    # Get the meta file with HDF5 path
    sep_dir = seq_path.parent.parent / "separating_idcs"
    meta_path = sep_dir / f"{seq_path.stem}.json"

    if not meta_path.exists():
        print(f"Warning: Meta file not found for {seq_path.stem}")
        return None

    with meta_path.open("r") as f:
        meta = json.load(f)

    hdf5_path = Path(meta["hdf5_path"])

    if not hdf5_path.exists():
        print(f"Warning: HDF5 file not found: {hdf5_path}")
        return None

    try:
        with h5py.File(hdf5_path, "r") as root:
            # Try neck4 first (closest to head), fallback to neck1 if not available
            head_key = None
            for neck_joint in ["neck4", "neck3", "neck2", "neck1"]:
                if f"/transforms/{neck_joint}" in root:
                    head_key = f"/transforms/{neck_joint}"
                    print(f"Using {neck_joint} as head position")
                    break

            if head_key is None:
                print("Warning: No neck joints found in HDF5")
                return None

            head_tf = root[head_key][:]

        # Extract position (translation part of 4x4 transform)
        head_pos = head_tf[:, :3, 3]

        # Downsample to match preprocessing
        n_frames = head_pos.shape[0]
        step = max(1, int(round(source_fps / target_fps)))
        idcs = np.arange(0, n_frames, step)
        head_pos = head_pos[idcs]

        return head_pos

    except Exception as e:
        print(f"Warning: Failed to load head trajectory: {e}")
        return None


def main(args: argparse.Namespace):
    seq_path = Path(args.seq)
    seq = np.load(seq_path)
    if args.max_frames and args.max_frames > 0:
        seq = seq[: args.max_frames]

    # Load head trajectory if requested
    head_data = None
    if args.show_head:
        head_data = load_head_trajectory(seq_path)
        if head_data is not None and args.max_frames and args.max_frames > 0:
            head_data = head_data[: args.max_frames]

    action_desc, action_objects = get_action_metadata(seq_path)

    fig = make_fig(
        seq,
        args.grasp_len,
        args.annotate_stride,
        not args.hide_object,
        head_data,
        action_desc,
        action_objects,
        args.force_object,
    )

    trans_img = None
    trans_info = ""
    if args.data_root:
        frame_idx = args.transition_idx
        original_frame_idx = None

        if frame_idx < 0:
            egodex_root = seq_path.parent.parent
            meta_file = egodex_root / "separating_idcs" / f"{seq_path.stem}.json"
            log_file = egodex_root / "preprocess_log.json"
            step = 1
            meta = {}
            if meta_file.exists():
                with meta_file.open("r") as f:
                    meta = json.load(f)
                # Prefer stored downsample_step if present (e.g., object-centric outputs)
                if "downsample_step" in meta:
                    try:
                        step = max(1, int(meta["downsample_step"]))
                    except Exception:
                        step = 1
            if step == 1 and log_file.exists():
                with open(log_file, "r") as f:
                    log = json.load(f)
                target_fps = log.get("target_fps", 20.0)
                source_fps = log.get("source_fps", 30.0)
                step = max(1, int(round(source_fps / target_fps)))

            if meta:
                transition_downsampled = int(meta.get("transition_idx", max(args.grasp_len - 1, 0)))
                frame_idx = transition_downsampled
                original_frame_idx = transition_downsampled * step
                trans_info = f" (original frame {original_frame_idx}, downsampled frame {transition_downsampled}, step={step})"
            else:
                frame_idx = max(args.grasp_len - 1, 0)
                trans_info = " (fallback: grasp_len-1, no per-sequence separating_idcs meta found)"

        trans_img = render_transition_frame(Path(args.data_root), seq_path, frame_idx, original_frame_idx)

    trans_fig = None
    if trans_img is not None:
        trans_fig = plt.figure(figsize=(8, 6))
        plt.imshow(trans_img.astype(np.uint8))
        trans_title = f"Transition frame{trans_info}"
        obj_str = ""
        if action_objects:
            obj_str = f" [objects: {', '.join(action_objects)}]"
        if action_desc:
            trans_title = f"{trans_title}\n{action_desc}{obj_str}"
        elif obj_str:
            trans_title = f"{trans_title}\n{obj_str}"
        plt.title(trans_title)
        plt.axis("off")

    if args.save:
        out_path = Path(args.save)
        fig.savefig(out_path, dpi=200)
        print("Saved figure to", out_path)
        if trans_fig is not None:
            trans_out = out_path.with_name(out_path.stem + "_transition" + out_path.suffix)
            trans_fig.savefig(trans_out, dpi=200)
            print("Saved transition frame to", trans_out)
        elif not args.data_root:
            print("Note: no 2D transition overlay saved (provide --data_root to enable).")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a preprocessed EgoDex .npy sequence.")
    parser.add_argument("--seq", type=str, required=True, help="Path to EgoDex .npy (DiffH2O-style).")
    parser.add_argument("--max_frames", type=int, default=200, help="Max frames to visualize (0 = all).")
    parser.add_argument("--grasp_len", type=int, default=50, help="Frames in grasp stage (for splitting).")
    parser.add_argument("--annotate_stride", type=int, default=10, help="Annotate every N frames in 3D plots.")
    parser.add_argument("--hide_object", action="store_true", help="Do not plot object trajectory.")
    parser.add_argument("--force_object", action="store_true", help="Plot object even if zeros (object-centric origin).")
    parser.add_argument("--show_head", action="store_true", help="Show head/neck trajectory from original HDF5 file.")
    parser.add_argument("--data_root", type=str, default="", help="Root of raw EgoDex data for 2D overlay via SimpleDataset.")
    parser.add_argument("--transition_idx", type=int, default=-1, help="Frame index for 2D overlay; default uses grasp_len-1.")
    parser.add_argument("--save", type=str, default="", help="Optional path to save figure; if empty, shows window.")
    main(parser.parse_args())
