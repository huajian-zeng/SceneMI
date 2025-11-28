#!/usr/bin/env python3
"""
Compute metric depth for EgoDex frames with Depth-Anything-3, then lift masked regions
to camera-frame point clouds.

Default behavior:
- Discover 8 segmentation masks produced by run_sam3_seg.py (0 -> transition range).
- Skip frames without usable masks (empty masks are ignored).
- Read RGB frames + ARKit intrinsics/extrinsics from the paired HDF5/MP4.
- Run Depth-Anything-3 with provided intrinsics/extrinsics for metric depth.
- Project masked pixels to a camera-frame point cloud and save per-frame + merged results.
- (Optional) With --save_pointmaps, also export dense pointmaps (HxWx3) using provided
  intrinsics (ARKit by default) for SAM-3D pointmap inference.

Example:
  python prepare/run_depthanything_pointcloud.py \\
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \\
    --mask_dir dataset/EGODEX_HANDS/transition_frames \\
    --out_dir dataset/EGODEX_HANDS/depthanything

Notes:
- Use a DA3 model with metric capability (e.g., da3metric-large or da3nested-giant-large).
  If you need DA3's native GS head, set --infer_gs and consume prediction.gaussians separately.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
import torch

try:
    import cv2  # type: ignore
except ImportError as exc:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore
    _cv2_err = exc
else:
    _cv2_err = None

ROOT = Path(__file__).resolve().parents[1]
DA3_DIR = ROOT / "prepare" / "Depth-Anything-3"
DA3_SRC = DA3_DIR / "src"
if DA3_SRC.exists() and str(DA3_SRC) not in sys.path:
    sys.path.append(str(DA3_SRC))

try:
    from depth_anything_3.api import DepthAnything3
except Exception as exc:  # pragma: no cover - import guard
    DepthAnything3 = None  # type: ignore
    _da3_err = exc
else:
    _da3_err = None

torch.set_grad_enabled(False)


def _load_meta(meta_path: Path) -> dict:
    with meta_path.open("r") as f:
        return json.load(f)


def _get_transition_frame_idx(meta: dict) -> int | None:
    """Return transition frame index in original fps (non-downsampled)."""
    idx = meta.get("transition_frame_idx")
    if idx is not None:
        try:
            return int(idx)
        except Exception:
            return None
    ds_idx = meta.get("transition_idx")
    step = int(meta.get("downsample_step", 1))
    if ds_idx is not None:
        try:
            return int(ds_idx) * step
        except Exception:
            return None
    return None


def _discover_mask_indices(mask_dir: Path, seq_id: str) -> List[int]:
    """Find frame indices from mask filenames like {seq_id}_frame00012_mask.png."""
    pattern = re.compile(rf"{re.escape(seq_id)}_frame(\d+)_mask\.png$")
    indices: List[int] = []
    for path in sorted(mask_dir.glob(f"{seq_id}_frame*_mask.png")):
        m = pattern.search(path.name)
        if m:
            indices.append(int(m.group(1)))
    return sorted(set(indices))


def _load_masks(
    mask_dir: Path, seq_id: str, frame_indices: Sequence[int], skip_empty: bool = False
) -> Tuple[Dict[int, np.ndarray], List[int]]:
    """Load binary masks; optionally skip empty ones and report skipped indices."""
    masks: Dict[int, np.ndarray] = {}
    skipped: List[int] = []
    for idx in frame_indices:
        mask_path = mask_dir / f"{seq_id}_frame{idx:05d}_mask.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask for frame {idx}: {mask_path}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask {mask_path}")
        mask_bin = (mask > 127).astype(np.uint8)
        if skip_empty and mask_bin.sum() == 0:
            skipped.append(idx)
            continue
        masks[idx] = mask_bin
    return masks, skipped


def _load_frames(mp4_path: Path, frame_indices: Sequence[int]) -> Dict[int, np.ndarray]:
    if cv2 is None:  # pragma: no cover
        raise ImportError(f"OpenCV not installed: {_cv2_err}")
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {mp4_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: Dict[int, np.ndarray] = {}
    for idx in sorted(set(frame_indices)):
        target_idx = min(max(idx, 0), max(total - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {target_idx} from {mp4_path}")
        frames[idx] = frame
    cap.release()
    return frames


def _load_camera(h5_path: Path, frame_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as root:
        cam_ext_all = np.asarray(root["/transforms/camera"], dtype=np.float32)
        cam_int = np.asarray(root["/camera/intrinsic"], dtype=np.float32)
    max_idx = cam_ext_all.shape[0] - 1
    extrinsics = []
    for idx in frame_indices:
        if idx < 0 or idx > max_idx:
            raise IndexError(f"Frame index {idx} out of bounds for camera extrinsics (max {max_idx})")
        extrinsics.append(cam_ext_all[idx])
    return np.stack(extrinsics), cam_int


def _depth_to_points(
    depth: np.ndarray, mask: np.ndarray, intr: np.ndarray, frame_bgr: np.ndarray | None = None
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Project masked depth pixels to camera frame, optionally carrying RGB colors."""
    h, w = depth.shape
    mask_bool = mask.astype(bool)
    ys, xs = np.nonzero(mask_bool)
    if ys.size == 0:
        return np.empty((0, 3), dtype=np.float32), None if frame_bgr is None else np.empty((0, 3), dtype=np.uint8)
    z = depth[ys, xs]
    valid = np.isfinite(z) & (z > 0)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32), None if frame_bgr is None else np.empty((0, 3), dtype=np.uint8)
    xs = xs[valid].astype(np.float32)
    ys = ys[valid].astype(np.float32)
    z = z[valid].astype(np.float32)
    fx, fy = intr[0, 0], intr[1, 1]
    cx, cy = intr[0, 2], intr[1, 2]
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    pts = np.stack([x, y, z], axis=1)
    if frame_bgr is None:
        return pts, None
    colors = frame_bgr[ys.astype(int), xs.astype(int)][:, ::-1].copy()  # BGR -> RGB
    return pts, colors


def _scale_intrinsics(intr: np.ndarray, src_hw: tuple[int, int], tgt_hw: tuple[int, int]) -> np.ndarray:
    """Scale intrinsics from a source resolution to a target resolution."""
    sy = tgt_hw[0] / src_hw[0]
    sx = tgt_hw[1] / src_hw[1]
    intr_scaled = intr.copy()
    intr_scaled[0, 0] *= sx
    intr_scaled[1, 1] *= sy
    intr_scaled[0, 2] *= sx
    intr_scaled[1, 2] *= sy
    return intr_scaled


def _depth_to_pointmap_dense(depth: np.ndarray, intr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Back-project a depth map to an HxWx3 pointmap in camera frame, masking invalid pixels."""
    h, w = depth.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth.astype(np.float32)
    pointmap = np.empty((h, w, 3), dtype=np.float32)
    pointmap[..., 2] = z
    pointmap[..., 0] = (xs - intr[0, 2]) * z / intr[0, 0]
    pointmap[..., 1] = (ys - intr[1, 2]) * z / intr[1, 1]
    invalid = ~np.isfinite(z) | (z <= 0)
    if mask is not None:
        invalid |= mask.astype(bool) == 0
    pointmap[invalid] = np.nan
    return pointmap


def _save_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """Save point cloud to ASCII PLY."""
    n = points.shape[0]
    has_color = colors is not None and colors.shape[0] == n
    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_color:
        header.extend(["property uchar red", "property uchar green", "property uchar blue"])
    header.append("end_header")
    with path.open("w") as f:
        f.write("\n".join(header) + "\n")
        if n == 0:
            return
        if has_color:
            for (x, y, z), (r, g, b) in zip(points, colors):
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        else:
            for x, y, z in points:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def _cam_to_world(points_cam: np.ndarray, ext_w2c: np.ndarray) -> np.ndarray:
    """Transform camera-frame points to world frame using w2c extrinsics."""
    if points_cam.size == 0:
        return points_cam
    if ext_w2c.shape == (3, 4):
        ext = np.eye(4, dtype=ext_w2c.dtype)
        ext[:3, :4] = ext_w2c
        ext_w2c = ext
    c2w = np.linalg.inv(ext_w2c)
    homo = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1), dtype=points_cam.dtype)], axis=1)
    world = (c2w @ homo.T).T
    return world[:, :3]


def _cam_to_ref_cam(points_cam: np.ndarray, ext_src_w2c: np.ndarray, ext_ref_w2c: np.ndarray) -> np.ndarray:
    """Map points from source camera frame to a reference camera frame."""
    if points_cam.size == 0:
        return points_cam
    if ext_src_w2c.shape == (3, 4):
        ext_src = np.eye(4, dtype=ext_src_w2c.dtype)
        ext_src[:3, :4] = ext_src_w2c
    else:
        ext_src = ext_src_w2c
    if ext_ref_w2c.shape == (3, 4):
        ext_ref = np.eye(4, dtype=ext_ref_w2c.dtype)
        ext_ref[:3, :4] = ext_ref_w2c
    else:
        ext_ref = ext_ref_w2c
    # cam_src -> world -> cam_ref
    c2w = np.linalg.inv(ext_src)
    homo = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1), dtype=points_cam.dtype)], axis=1)
    world = (c2w @ homo.T).T
    ref = (ext_ref @ world.T).T
    return ref[:, :3]


def _ensure_da3_available() -> None:
    if DepthAnything3 is None:  # pragma: no cover
        raise ImportError(f"Depth-Anything-3 not available: {_da3_err}")


def _sample_indices(transition_idx: int | None, num_frames: int) -> List[int]:
    if transition_idx is None:
        return [0]
    lin = np.linspace(0, transition_idx, num=num_frames)
    out: List[int] = []
    for f in lin:
        fi = int(round(float(f)))
        if fi not in out:
            out.append(fi)
    return out or [0]


def main(args: argparse.Namespace) -> None:
    if cv2 is None:  # pragma: no cover
        raise ImportError(f"OpenCV not installed: {_cv2_err}")
    _ensure_da3_available()

    meta_path = Path(args.meta_json)
    meta = _load_meta(meta_path)
    seq_id = meta_path.stem
    transition_frame_idx = _get_transition_frame_idx(meta)
    h5_path = Path(meta.get("hdf5_path", ""))
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 path missing or invalid in meta: {h5_path}")
    mp4_path = h5_path.with_suffix(".mp4")
    if not mp4_path.exists():
        raise FileNotFoundError(f"Paired MP4 not found: {mp4_path}")

    mask_dir = Path(args.mask_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_indices = _discover_mask_indices(mask_dir, seq_id)
    if not mask_indices:
        candidates = _sample_indices(transition_frame_idx, args.num_frames)
        print(
            f"No masks found in {mask_dir} for seq_id={seq_id}; "
            f"skipping Depth-Anything inference. Candidate indices (0->transition): {candidates}"
        )
        return

    masks, empty_masks = _load_masks(mask_dir, seq_id, mask_indices, skip_empty=True)
    if empty_masks:
        print(f"Skipped {len(empty_masks)} mask(s) with no foreground: {empty_masks}")
    mask_indices = sorted(masks.keys())
    if not mask_indices:
        print(f"No usable masks left after filtering for seq_id={seq_id}; skipping Depth-Anything inference.")
        return

    frames_bgr = _load_frames(mp4_path, mask_indices)
    cam_ext_world, cam_int = _load_camera(h5_path, mask_indices)

    images_rgb: List[np.ndarray] = []
    extrinsics_w2c: List[np.ndarray] = []
    intrinsics: List[np.ndarray] = []
    for cam_ext, idx in zip(cam_ext_world, mask_indices):
        frame = frames_bgr[idx]
        images_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        extrinsics_w2c.append(np.linalg.inv(cam_ext))
        intrinsics.append(cam_int)

    extrinsics_arr = np.stack(extrinsics_w2c).astype(np.float32)
    intrinsics_arr = np.stack(intrinsics).astype(np.float32)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = DepthAnything3.from_pretrained(args.model_name)
    model = model.to(device=device)

    glb_dir = out_dir / "glb" if args.export_glb else None
    prediction = model.inference(
        image=images_rgb,
        extrinsics=extrinsics_arr,
        intrinsics=intrinsics_arr,
        align_to_input_ext_scale=True,
        infer_gs=args.infer_gs,
        process_res=args.process_res,
        process_res_method=args.process_res_method,
        export_dir=str(glb_dir) if glb_dir is not None else None,
        export_format="glb" if glb_dir is not None else "mini_npz",
    )

    depths = prediction.depth  # (N, H, W)
    intrinsics_proc = prediction.intrinsics if prediction.intrinsics is not None else intrinsics_arr
    intrinsics_proc_path = None
    if args.save_pointmaps:
        intrinsics_proc_path = out_dir / f"{seq_id}_intrinsics_proc.npy"
        np.save(intrinsics_proc_path, intrinsics_proc.astype(np.float32))

    merged_points_cam_ref: List[np.ndarray] = []
    merged_points: List[np.ndarray] = []
    merged_points_world: List[np.ndarray] = []
    merged_colors: List[np.ndarray] = []
    saved_depths: List[str] = []
    saved_pcs: List[str] = []
    saved_pointmaps: List[str] = []

    for i, frame_idx in enumerate(mask_indices):
        depth = depths[i]
        H, W = depth.shape
        mask_resized = cv2.resize(masks[frame_idx], (W, H), interpolation=cv2.INTER_NEAREST)
        pts, cols = _depth_to_points(depth, mask_resized, intrinsics_proc[i], frame_bgr=frames_bgr[frame_idx])
        pts_world = _cam_to_world(pts, extrinsics_arr[i])
        pts_cam_ref = _cam_to_ref_cam(pts, ext_src_w2c=extrinsics_arr[i], ext_ref_w2c=extrinsics_arr[0])

        depth_path = out_dir / f"{seq_id}_frame{frame_idx:05d}_depth.npy"
        pc_path = out_dir / f"{seq_id}_frame{frame_idx:05d}_pc_cam.npy"
        pc_world_path = out_dir / f"{seq_id}_frame{frame_idx:05d}_pc_world.npy"
        mask_proc_path = out_dir / f"{seq_id}_frame{frame_idx:05d}_mask_proc.png"

        np.save(depth_path, depth.astype(np.float32))
        np.save(pc_path, pts.astype(np.float32))
        np.save(pc_world_path, pts_world.astype(np.float32))
        cv2.imwrite(str(mask_proc_path), (mask_resized > 0).astype(np.uint8) * 255)

        if args.save_pointmaps:
            if args.pointmap_intrinsics_source == "prediction":
                intr_for_pm = intrinsics_proc[i]
            else:
                intr_for_pm = _scale_intrinsics(
                    intrinsics_arr[i],
                    src_hw=frames_bgr[frame_idx].shape[:2],
                    tgt_hw=depth.shape,
                )
            pointmap = _depth_to_pointmap_dense(
                depth,
                intr_for_pm,
                mask=mask_resized if args.mask_pointmaps else None,
            )
            pointmap_path = out_dir / f"{seq_id}_frame{frame_idx:05d}_pointmap.npy"
            np.save(pointmap_path, pointmap.astype(np.float32))
            saved_pointmaps.append(str(pointmap_path))

        merged_points.append(pts)
        merged_points_cam_ref.append(pts_cam_ref)
        merged_points_world.append(pts_world)
        if cols is not None and cols.shape[0] == pts.shape[0]:
            merged_colors.append(cols)
        saved_depths.append(str(depth_path))
        saved_pcs.append(str(pc_path))

    if merged_points:
        all_points = np.concatenate(merged_points, axis=0) if len(merged_points) > 1 else merged_points[0]
        merged_path = out_dir / f"{seq_id}_pc_cam_all.npy"
        np.save(merged_path, all_points.astype(np.float32))
        all_colors = (
            np.concatenate(merged_colors, axis=0) if merged_colors and len(merged_colors) > 1 else (merged_colors[0] if merged_colors else None)
        )
        ply_path = out_dir / f"{seq_id}_pc_cam_all.ply"
        _save_ply(ply_path, all_points, all_colors)

        all_points_cam_ref = (
            np.concatenate(merged_points_cam_ref, axis=0) if len(merged_points_cam_ref) > 1 else merged_points_cam_ref[0]
        )
        merged_path_cam_ref = out_dir / f"{seq_id}_pc_cam0_all.npy"
        np.save(merged_path_cam_ref, all_points_cam_ref.astype(np.float32))
        ply_path_cam_ref = out_dir / f"{seq_id}_pc_cam0_all.ply"
        _save_ply(ply_path_cam_ref, all_points_cam_ref, all_colors)

        all_points_world = (
            np.concatenate(merged_points_world, axis=0) if len(merged_points_world) > 1 else merged_points_world[0]
        )
        merged_world_path = out_dir / f"{seq_id}_pc_world_all.npy"
        np.save(merged_world_path, all_points_world.astype(np.float32))
        ply_world_path = out_dir / f"{seq_id}_pc_world_all.ply"
        _save_ply(ply_world_path, all_points_world, all_colors)
    else:
        merged_path = None
        ply_path = None
        merged_path_cam_ref = None
        ply_path_cam_ref = None
        merged_world_path = None
        ply_world_path = None

    sf = getattr(prediction, "scale_factor", None)
    if isinstance(sf, torch.Tensor):
        sf_val = float(sf.detach().cpu().item())
    elif sf is None:
        sf_val = None
    else:
        sf_val = float(sf)

    summary = {
        "seq_id": seq_id,
        "mask_dir": str(mask_dir),
        "out_dir": str(out_dir),
        "glb_dir": str(glb_dir) if glb_dir is not None else None,
        "model_name": args.model_name,
        "device": str(device),
        "transition_frame_idx": transition_frame_idx,
        "frame_indices": mask_indices,
        "is_metric": bool(getattr(prediction, "is_metric", 0)),
        "scale_factor": sf_val,
        "depth_paths": saved_depths,
        "pc_paths": saved_pcs,
        "merged_pc": str(merged_path) if merged_path else None,
        "merged_pc_ply": str(ply_path) if ply_path else None,
        "merged_pc_cam0": str(merged_path_cam_ref) if merged_path_cam_ref else None,
        "merged_pc_cam0_ply": str(ply_path_cam_ref) if ply_path_cam_ref else None,
        "merged_pc_world": str(merged_world_path) if merged_world_path else None,
        "merged_pc_world_ply": str(ply_world_path) if ply_world_path else None,
        "pointmap_paths": saved_pointmaps or None,
        "pointmap_intrinsics_source": args.pointmap_intrinsics_source,
        "intrinsics_proc_path": str(intrinsics_proc_path) if intrinsics_proc_path else None,
        "mask_pointmaps": bool(args.mask_pointmaps),
        "skipped_empty_mask_indices": empty_masks or None,
    }
    with (out_dir / f"{seq_id}_depthanything_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Processed seq {seq_id} with Depth-Anything-3 ({args.model_name}) on device={device}")
    print(f"Frames: {mask_indices} (transition={transition_frame_idx})")
    print(f"Depth saved: {len(saved_depths)} files -> e.g., {saved_depths[0] if saved_depths else 'N/A'}")
    print(f"Point clouds saved: {len(saved_pcs)} files -> e.g., {saved_pcs[0] if saved_pcs else 'N/A'}")
    if saved_pointmaps:
        print(f"Pointmaps saved: {len(saved_pointmaps)} files -> e.g., {saved_pointmaps[0]}")
    if merged_path:
        print(f"Merged point cloud (npy): {merged_path}")
    if ply_path:
        print(f"Merged point cloud (ply): {ply_path}")
    if merged_path_cam_ref:
        print(f"Merged point cloud (cam0-aligned npy): {merged_path_cam_ref}")
    if ply_path_cam_ref:
        print(f"Merged point cloud (cam0-aligned ply): {ply_path_cam_ref}")
    if merged_world_path:
        print(f"Merged point cloud world (npy): {merged_world_path}")
    if ply_world_path:
        print(f"Merged point cloud world (ply): {ply_world_path}")
    if glb_dir:
        print(f"Depth-Anything glb (with camera wireframes): {glb_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Use Depth-Anything-3 to get metric depth for segmented EgoDex frames and lift to camera-frame point clouds."
    )
    parser.add_argument(
        "--meta_json",
        type=str,
        required=True,
        help="Path to separating_idcs JSON (e.g., dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json)",
    )
    parser.add_argument(
        "--mask_dir",
        type=str,
        default="dataset/EGODEX_HANDS/transition_frames",
        help="Directory containing run_sam3_seg.py outputs (*_frameXXXXX_mask.png)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="dataset/EGODEX_HANDS/depthanything",
        help="Directory to save depth maps, processed masks, and point clouds",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="depth-anything/DA3NESTED-GIANT-LARGE",
        help="Depth-Anything-3 model name or local path (default: depth-anything/DA3NESTED-GIANT-LARGE; also supports depth-anything/DA3Metric-Large)",
    )
    parser.add_argument(
        "--process_res",
        type=int,
        default=504,
        help="Processing resolution passed to DA3 (matches default upper_bound_resize)",
    )
    parser.add_argument(
        "--process_res_method",
        type=str,
        default="upper_bound_resize",
        choices=["upper_bound_resize", "lower_bound_resize"],
        help="Resize strategy for DA3 preprocessing (crop variants not supported for mask alignment).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=8,
        help="Only used if masks are missing; samples this many frames from 0->transition.",
    )
    parser.add_argument(
        "--export_glb",
        action="store_true",
        default="True",
        help="Export DA3 glb with camera wireframes (saved to <out_dir>/glb).",
    )
    parser.add_argument(
        "--infer_gs",
        action="store_true",
        help="Also run DA3 Gaussian branch (kept inside prediction; this script does not save them).",
    )
    parser.add_argument(
        "--save_pointmaps",
        action="store_true",
        help="Save dense HxWx3 pointmaps (camera frame) alongside depth/point clouds (useful for SAM-3D pointmap inference).",
    )
    parser.add_argument(
        "--pointmap_intrinsics_source",
        type=str,
        default="prediction",
        choices=["prediction", "input"],
        help="Intrinsics used when backprojecting depth to pointmaps: 'prediction' uses DA3 outputs; 'input' uses ARKit intrinsics scaled to depth resolution.",
    )
    parser.add_argument(
        "--no_mask_pointmaps",
        action="store_false",
        dest="mask_pointmaps",
        help="Keep pointmap values outside the resized mask instead of setting them to NaN.",
    )
    parser.set_defaults(mask_pointmaps=True)
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Torch device for DA3 (default: auto-detect CUDA else CPU).",
    )
    main(parser.parse_args())
