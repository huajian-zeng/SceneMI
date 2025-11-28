"""Extract metadata from EgoDex HDF5 files and detect transition frames.

This script:
- Loads EgoDex HDF5 files and detects transition frames using wrist-speed analysis
- Saves metadata JSON files to separating_idcs/
- Saves transition frame images to transition_frames/

The transition detection is based on:
- Wrist-speed minima (see Sec. 3.2 & App. A.1.2 of Li & Guo)
- Direction change detection for sharp wrist turns

Example:
  python prepare/extract_metadata.py \
    --data_root /mnt/ssd/egodex/test \
    --out_root dataset/EGODEX_HANDS \
    --max_sequences 1

  # Process a single file
  python prepare/extract_metadata.py \
    --single_hdf5 /mnt/ssd/egodex/test/basic_pick_place/0.hdf5 \
    --out_root dataset/EGODEX_HANDS
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


def _attr_to_str(val) -> str:
    """Safely convert an HDF5 attribute to a clean string."""
    if val is None:
        return ""
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    try:
        if isinstance(val, np.ndarray) and val.size == 1:
            return _attr_to_str(val.item())
    except Exception:
        pass
    try:
        s = str(val)
    except Exception:
        return ""
    s = s.strip()
    return "" if s.lower() == "none" else s


def extract_action_metadata(root: h5py.File) -> Dict[str, object]:
    """Read descriptions and object hints from EgoDex attrs."""
    desc = _attr_to_str(root.attrs.get("description", ""))
    llm_desc = _attr_to_str(root.attrs.get("llm_description", ""))
    llm_desc2 = _attr_to_str(root.attrs.get("llm_description2", ""))
    which_llm = _attr_to_str(root.attrs.get("which_llm_description", ""))
    object_attr = _attr_to_str(root.attrs.get("object", ""))

    obj_list: List[str] = []
    if "llm_objects" in root.attrs:
        try:
            obj_attr = root.attrs["llm_objects"]
            obj_list = [_attr_to_str(o) for o in obj_attr if _attr_to_str(o)]
        except Exception:
            obj_list = []
    if not obj_list and object_attr:
        obj_list = [object_attr]

    return {
        "description": desc,
        "llm_description": llm_desc,
        "llm_description2": llm_desc2,
        "which_llm_description": which_llm,
        "llm_objects": obj_list,
        "object_attr": object_attr,
    }


def save_transition_frame(mp4_path: Path, frame_idx: int, out_path: Path) -> Tuple[bool, int]:
    """Save a single RGB frame from the MP4; returns success flag and actual frame index used."""
    try:
        import cv2
    except ImportError:
        print("[WARN] OpenCV not installed; skipping transition frame save.")
        return False, frame_idx

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        print(f"[WARN] Could not open video {mp4_path}")
        return False, frame_idx

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print(f"[WARN] Video {mp4_path} has no frames")
        cap.release()
        return False, frame_idx

    target_idx = min(max(frame_idx, 0), total_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        print(f"[WARN] Failed to read frame {target_idx} from {mp4_path}")
        return False, target_idx

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    return True, target_idx


def gaussian_kernel1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    """Create a 1D Gaussian kernel."""
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def smooth_traj(traj: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smooth a T x 3 trajectory."""
    kernel = gaussian_kernel1d(sigma)
    pad = len(kernel) // 2
    padded = np.pad(traj, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(traj)
    for d in range(traj.shape[1]):
        out[:, d] = np.convolve(padded[:, d], kernel, mode="valid")
    return out


def wrist_speed(traj: np.ndarray, fps: float, sigma: float = 2.0) -> np.ndarray:
    """Return per-frame wrist speed magnitude (m/s)."""
    traj_smooth = smooth_traj(traj, sigma)
    if len(traj_smooth) < 2:
        return np.zeros(len(traj_smooth), dtype=np.float64)
    diff = np.diff(traj_smooth, axis=0)
    speed = np.linalg.norm(diff, axis=1) * fps
    return np.concatenate([[0.0], speed])


def local_minima(speed: np.ndarray, half_window: int) -> List[int]:
    """Detect local minima with a centered window."""
    idxs: List[int] = []
    if len(speed) == 0:
        return idxs
    half_window = max(1, half_window)
    for i in range(half_window, len(speed) - half_window):
        window = speed[i - half_window : i + half_window + 1]
        if window.argmin() == half_window:
            idxs.append(i)
    return idxs


def detect_transition_by_wrist_speed(
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    fps: float,
    sigma: float,
    window_sec: float,
    move_thresh: float,
    angle_thresh_deg: float,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Return transition index using wrist-speed minima."""
    left_speed = wrist_speed(left_pos, fps, sigma)
    right_speed = wrist_speed(right_pos, fps, sigma)
    max_speed = np.maximum(left_speed, right_speed)

    start_move = np.argmax(max_speed > move_thresh)
    if max_speed[start_move] <= move_thresh:
        start_move = 0

    half_window = int(round(window_sec * fps / 2.0))
    mins_left = local_minima(left_speed, half_window)
    mins_right = local_minima(right_speed, half_window)
    candidates = sorted(set(mins_left + mins_right))
    candidates = [i for i in candidates if i >= max(start_move, half_window)]

    print("Wrist speed minima candidates:", candidates)

    def dir_change_idx(pos):
        pos_smooth = smooth_traj(pos, sigma)
        vel = np.diff(pos_smooth, axis=0)
        norms = np.linalg.norm(vel, axis=1)
        valid = norms[:-1] > move_thresh
        v1 = vel[:-1][valid]
        v2 = vel[1:][valid]
        if len(v1) == 0:
            return []
        dot = np.sum(v1 * v2, axis=1)
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8
        cos = np.clip(dot / denom, -1.0, 1.0)
        ang = np.degrees(np.arccos(cos))
        base_indices = np.nonzero(valid)[0]
        hits = base_indices[np.where(ang >= angle_thresh_deg)[0]] + 1
        return hits.tolist()

    cand_dir = sorted(set(dir_change_idx(left_pos) + dir_change_idx(right_pos)))
    cand_dir = [i for i in cand_dir if i >= start_move]

    print("Direction-change candidates:", cand_dir)

    candidates = sorted(set(candidates + cand_dir))

    if candidates:
        transition = candidates[0]
    else:
        transition = int(max(start_move, len(max_speed) * 0.3))

    transition = min(max(transition, 0), len(max_speed) - 1)
    return transition, left_speed, right_speed


def process_hdf5_metadata(
    hdf5_path: Path,
    source_fps: float,
    target_fps: float,
    gaussian_sigma: float,
    window_sec: float,
    move_thresh: float,
    angle_thresh_deg: float,
) -> Dict[str, object]:
    """Extract metadata and detect transition from a single HDF5 file."""
    with h5py.File(hdf5_path, "r") as root:
        left_tf = root["/transforms/leftHand"][:]
        right_tf = root["/transforms/rightHand"][:]
        meta_info = extract_action_metadata(root)

    n_frames = left_tf.shape[0]
    step = max(1, int(round(source_fps / target_fps)))
    idcs = np.arange(0, n_frames, step)

    left_tf = left_tf[idcs]
    right_tf = right_tf[idcs]

    left_pos = left_tf[:, :3, 3]
    right_pos = right_tf[:, :3, 3]

    transition_idx, _, _ = detect_transition_by_wrist_speed(
        left_pos,
        right_pos,
        fps=target_fps,
        sigma=gaussian_sigma,
        window_sec=window_sec,
        move_thresh=move_thresh,
        angle_thresh_deg=angle_thresh_deg,
    )
    end_idx = len(left_pos)

    seq_id = f"{hdf5_path.parent.name}_{hdf5_path.stem}"

    meta = {
        "transition_idx": int(transition_idx),
        "end_idx": int(end_idx),
        "hdf5_path": str(hdf5_path),
        "downsample_step": int(step),
        "transition_frame_idx": int(transition_idx * step),
        "sequence_name": seq_id,
        "sequence": hdf5_path.parent.name,
        "sequence_index": hdf5_path.stem,
        **meta_info,
    }

    return meta


def list_hdf5(data_root: Path) -> List[Path]:
    out: List[Path] = []
    for r, _, files in os.walk(data_root):
        for fn in files:
            if fn.endswith(".hdf5"):
                out.append(Path(r) / fn)
    return sorted(out)


def main(args: argparse.Namespace):
    out_root = Path(args.out_root)
    sep_dir = out_root / "separating_idcs"
    trans_dir = out_root / "transition_frames"
    sep_dir.mkdir(parents=True, exist_ok=True)
    trans_dir.mkdir(parents=True, exist_ok=True)

    if args.single_hdf5:
        seq_paths = [Path(args.single_hdf5)]
        print(f"Processing single file: {seq_paths[0]}")
    else:
        seq_paths = list_hdf5(Path(args.data_root))
        if args.max_sequences > 0:
            seq_paths = seq_paths[: args.max_sequences]
        print(f"Found {len(seq_paths)} hdf5 files to process")

    processed = []

    for h5_path in seq_paths:
        try:
            meta = process_hdf5_metadata(
                h5_path,
                source_fps=args.source_fps,
                target_fps=args.target_fps,
                gaussian_sigma=args.gaussian_sigma,
                window_sec=args.window_sec,
                move_thresh=args.move_thresh,
                angle_thresh_deg=args.angle_thresh_deg,
            )
        except Exception as exc:
            print(f"[WARN] Skipping {h5_path}: {exc}")
            continue

        seq_id = meta["sequence_name"]

        mp4_path = h5_path.with_suffix(".mp4")
        if mp4_path.exists():
            frame_out = trans_dir / f"{seq_id}.png"
            success, actual_idx = save_transition_frame(mp4_path, meta["transition_frame_idx"], frame_out)
            if success:
                meta["transition_frame_idx"] = int(actual_idx)
                meta["transition_frame_path"] = str(frame_out)
        else:
            print(f"[WARN] Missing paired MP4 for {h5_path}")

        json_path = sep_dir / f"{seq_id}.json"
        with json_path.open("w") as f:
            json.dump(meta, f, indent=2)

        processed.append(seq_id)
        print(
            f"Processed {seq_id}: transition_idx={meta['transition_idx']} "
            f"end_idx={meta['end_idx']} transition_frame={meta['transition_frame_idx']}"
        )

    stats = {
        "num_sequences": len(processed),
        "source_fps": args.source_fps,
        "target_fps": args.target_fps,
        "gaussian_sigma": args.gaussian_sigma,
        "window_sec": args.window_sec,
        "move_thresh": args.move_thresh,
        "angle_thresh_deg": args.angle_thresh_deg,
        "sequences": processed,
    }
    with (out_root / "extract_metadata_log.json").open("w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved {len(processed)} metadata files to {sep_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract metadata and detect transition frames from EgoDex HDF5")
    parser.add_argument("--data_root", type=str, default="/mnt/ssd/DataSpace/Public/egodex/test", help="Root containing EgoDex split")
    parser.add_argument("--out_root", type=str, default="dataset/EGODEX_HANDS", help="Output root directory")
    parser.add_argument("--source_fps", type=float, default=30.0, help="Source frame rate (EgoDex videos)")
    parser.add_argument("--target_fps", type=float, default=20.0, help="Downsampled frame rate")
    parser.add_argument("--gaussian_sigma", type=float, default=2.0, help="Gaussian smoothing (frames) for wrist speed")
    parser.add_argument("--window_sec", type=float, default=1.0, help="Window size (seconds) for speed-minimum search")
    parser.add_argument("--move_thresh", type=float, default=0.02, help="Motion start threshold (m/s) on wrist speed")
    parser.add_argument("--angle_thresh_deg", type=float, default=30.0, help="Direction change threshold (deg)")
    parser.add_argument("--max_sequences", type=int, default=0, help="Process only this many files (0 = all)")
    parser.add_argument("--single_hdf5", type=str, default="", help="Process only this HDF5 file path")
    main(parser.parse_args())
