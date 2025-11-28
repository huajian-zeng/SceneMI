"""Preprocess EgoDex data into a DiffH2O-style representation.

Differences vs. GRAB:
- EgoDex provides egocentric ARKit poses (no object mesh / MANO PCA hand poses).
- Transition between grasp and interaction is determined by wrist-speed minima
  (see Sec. 3.2 & App. A.1.2 of Li & Guo *Scalable VLA Model Pretraining for Robotics*).

This script:
- Loads EgoDex HDF5 files (paired with MP4) from a split root (e.g., /mnt/ssd/egodex/test).
- Downsamples frames, anchors positions at the detected transition, and saves
  DiffH2O-style .npy sequences in grasp/interaction/full folders.
- Fills unavailable GRAB fields (hand PCA, contacts, object pose) with zeros/identity.

Running a quick example on a single test clip:
  python prepare/preprocess_egodex.py \\
    --data_root /mnt/ssd/egodex/test \\
    --out_root dataset/EGODEX_HANDS \\
    --max_sequences 1

Notes:
- Transition is the first wrist-speed minimum (over a 0.5 s window) after motion starts.
- Grasp stage is interpolated to 50 frames (like GRAB) with rotation interpolation.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R

torch.set_grad_enabled(False)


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
        import cv2  # lazy import to avoid hard dependency if unused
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
    cv2.imwrite(str(out_path), frame)  # frame is BGR; imwrite expects BGR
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
    # add direction-change candidates (sharp wrist turn)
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
        base_indices = np.nonzero(valid)[0]  # offset into vel[:-1]
        hits = base_indices[np.where(ang >= angle_thresh_deg)[0]] + 1  # point to the second velocity segment
        return hits.tolist()

    cand_dir = sorted(set(dir_change_idx(left_pos) + dir_change_idx(right_pos)))
    cand_dir = [i for i in cand_dir if i >= start_move]

    print("Direction-change candidates:", cand_dir)

    candidates = sorted(set(candidates + cand_dir))

    if candidates:
        transition = candidates[0]
    else:
        # fallback: earliest index after motion start or middle of the clip
        transition = int(max(start_move, len(max_speed) * 0.3))

    transition = min(max(transition, 0), len(max_speed) - 1)
    return transition, left_speed, right_speed


def interpolate_rot6d(rot6d: np.ndarray, new_idx: np.ndarray, orig_idx: np.ndarray) -> np.ndarray:
    """Interpolate a sequence of 6D rotations via axis-angle."""
    mats = rotation_6d_to_matrix(torch.tensor(rot6d, dtype=torch.float32)).cpu().numpy()
    rotvec = R.from_matrix(mats).as_rotvec()
    interp = np.stack([np.interp(new_idx, orig_idx, rotvec[:, i]) for i in range(3)], axis=1)
    mats_interp = R.from_rotvec(interp).as_matrix()
    return matrix_to_rotation_6d(torch.tensor(mats_interp, dtype=torch.float32)).cpu().numpy()


def interpolate_grasp(data: np.ndarray, seq_len: int = 50) -> np.ndarray:
    """Interpolate grasp stage to a fixed length (linear + rotation-aware)."""
    if len(data) == 0:
        raise ValueError("Cannot interpolate an empty grasp sequence")

    if data.shape[0] > seq_len:
        moved_l = np.linalg.norm(data[:1, :3] - data[:, :3], axis=-1) > 0.1
        moved_r = np.linalg.norm(data[:1, 3:6] - data[:, 3:6], axis=-1) > 0.1
        active = np.where(moved_l | moved_r)[0]
        if active.size:
            start = max(int(active[0]) - 5, 0)
            data = data[start:]

    orig_idx = np.linspace(0, data.shape[0] - 1, num=data.shape[0])
    new_idx = np.linspace(0, data.shape[0] - 1, num=seq_len)

    flat = data.reshape(data.shape[0], -1)
    interp_flat = np.stack([np.interp(new_idx, orig_idx, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    out = interp_flat.reshape(seq_len, data.shape[1])

    # replace wrist rotations with rotation-aware interpolation
    out[:, 30:36] = interpolate_rot6d(data[:, 30:36], new_idx, orig_idx)
    out[:, 60:66] = interpolate_rot6d(data[:, 60:66], new_idx, orig_idx)
    out[:, 111:117] = interpolate_rot6d(data[:, 111:117], new_idx, orig_idx)
    return out.astype(np.float32)


def process_episode(
    hdf5_path: Path,
    args: argparse.Namespace,
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int, Dict[str, object]]:
    """Process a single EgoDex episode and return data + metadata."""
    with h5py.File(hdf5_path, "r") as root:
        left_tf = root["/transforms/leftHand"][:]
        right_tf = root["/transforms/rightHand"][:]
        meta_info = extract_action_metadata(root)

    n_frames = left_tf.shape[0]
    step = max(1, int(round(args.source_fps / args.target_fps)))
    idcs = np.arange(0, n_frames, step)

    left_tf = left_tf[idcs]
    right_tf = right_tf[idcs]

    left_pos = left_tf[:, :3, 3]
    right_pos = right_tf[:, :3, 3]
    left_rot6d = matrix_to_rotation_6d(torch.tensor(left_tf[:, :3, :3], dtype=torch.float32)).cpu().numpy()
    right_rot6d = matrix_to_rotation_6d(torch.tensor(right_tf[:, :3, :3], dtype=torch.float32)).cpu().numpy()

    transition_idx, _, _ = detect_transition_by_wrist_speed(
        left_pos,
        right_pos,
        fps=args.target_fps,
        sigma=args.gaussian_sigma,
        window_sec=args.window_sec,
        move_thresh=args.move_thresh,
        angle_thresh_deg=args.angle_thresh_deg,
    )
    end_idx = len(left_pos)

    anchor = (left_pos[transition_idx] + right_pos[transition_idx]) / 2.0
    left_rel = left_pos - anchor
    right_rel = right_pos - anchor

    data = np.zeros((len(left_pos), 117), dtype=np.float32)
    data[:, :3] = left_rel
    data[:, 3:6] = right_rel
    data[:, 30:36] = left_rot6d
    data[:, 60:66] = right_rot6d

    ident6d = matrix_to_rotation_6d(torch.eye(3).unsqueeze(0)).cpu().numpy().reshape(-1)
    data[:, 111:117] = ident6d

    grasp_seq = data[:transition_idx] if transition_idx > 0 else data[:1]
    grasp_interp = interpolate_grasp(grasp_seq, seq_len=args.grasp_len)
    inter_seq = data[transition_idx:end_idx]
    full_seq = np.concatenate([grasp_interp, inter_seq], axis=0)

    seq_id = f"{hdf5_path.parent.name}_{hdf5_path.stem}"
    meta_info.update(
        {
            "downsample_step": int(step),
            "transition_frame_idx": int(transition_idx * step),
            "sequence_name": seq_id,
            "sequence": hdf5_path.parent.name,
            "sequence_index": hdf5_path.stem,
        }
    )
    return seq_id, full_seq, grasp_interp, inter_seq, transition_idx, end_idx, meta_info


def list_hdf5(data_root: Path) -> List[Path]:
    out: List[Path] = []
    for r, _, files in os.walk(data_root):
        for fn in files:
            if fn.endswith(".hdf5"):
                out.append(Path(r) / fn)
    return sorted(out)


def main(args: argparse.Namespace):
    out_root = Path(args.out_root)
    full_dir = out_root / "diffh2o_representation_full"
    grasp_dir = out_root / "diffh2o_representation_grasp"
    inter_dir = out_root / "diffh2o_representation_interaction"
    sep_dir = out_root / "separating_idcs"
    trans_dir = out_root / "transition_frames"
    for d in [full_dir, grasp_dir, inter_dir]:
        d.mkdir(parents=True, exist_ok=True)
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

    separating = []

    for h5_path in seq_paths:
        try:
            seq_id, full_seq, grasp_seq_interp, inter_seq, transition_idx, end_idx, meta_info = process_episode(
                h5_path, args
            )
        except Exception as exc:
            print(f"[WARN] Skipping {h5_path}: {exc}")
            continue

        np.save(full_dir / f"{seq_id}.npy", full_seq)
        np.save(grasp_dir / f"{seq_id}.npy", grasp_seq_interp)
        np.save(inter_dir / f"{seq_id}.npy", inter_seq)
        meta = {
            "transition_idx": int(transition_idx),
            "end_idx": int(end_idx),
            "hdf5_path": str(h5_path),
            **meta_info,
        }

        # Save transition RGB frame for reference
        mp4_path = h5_path.with_suffix(".mp4")
        if mp4_path.exists():
            frame_out = trans_dir / f"{seq_id}.png"
            success, actual_idx = save_transition_frame(mp4_path, meta["transition_frame_idx"], frame_out)
            if success:
                meta["transition_frame_idx"] = int(actual_idx)
                meta["transition_frame_path"] = str(frame_out)
        else:
            print(f"[WARN] Missing paired MP4 for {h5_path}")

        with (sep_dir / f"{seq_id}.json").open("w") as f:
            json.dump(meta, f, indent=2)

        separating.append([transition_idx, end_idx])
        print(
            f"Processed {seq_id}: full {len(full_seq)} | grasp {len(grasp_seq_interp)} | "
            f"inter {len(inter_seq)} | transition {transition_idx}"
        )

    stats = {
        "num_sequences": len(separating),
        "grasp_len": args.grasp_len,
        "source_fps": args.source_fps,
        "target_fps": args.target_fps,
        "gaussian_sigma": args.gaussian_sigma,
        "window_sec": args.window_sec,
        "move_thresh": args.move_thresh,
        "angle_thresh_deg": args.angle_thresh_deg,
    }
    with (out_root / "preprocess_log.json").open("w") as f:
        json.dump(stats, f, indent=2)
    print("Saved separating indices and stats to", out_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess EgoDex into DiffH2O-style representation")
    parser.add_argument("--data_root", type=str, default="/mnt/ssd/egodex/test", help="Root containing EgoDex split")
    parser.add_argument("--out_root", type=str, default="dataset/EGODEX_HANDS", help="Output root directory")
    parser.add_argument("--source_fps", type=float, default=30.0, help="Source frame rate (EgoDex videos)")
    parser.add_argument("--target_fps", type=float, default=20.0, help="Downsampled frame rate")
    parser.add_argument("--grasp_len", type=int, default=50, help="Target length for grasp interpolation")
    parser.add_argument("--gaussian_sigma", type=float, default=2.0, help="Gaussian smoothing (frames) for wrist speed")
    parser.add_argument("--window_sec", type=float, default=1.0, help="Window size (seconds) for speed-minimum search")
    parser.add_argument("--move_thresh", type=float, default=0.02, help="Motion start threshold (m/s) on wrist speed")
    parser.add_argument("--angle_thresh_deg", type=float, default=30.0, help="Direction change threshold (deg) to flag transition")
    parser.add_argument("--max_sequences", type=int, default=1, help="Process only this many files (0 = all)")
    parser.add_argument("--single_hdf5", type=str, default="", help="Process only this HDF5 file path")
    main(parser.parse_args())
