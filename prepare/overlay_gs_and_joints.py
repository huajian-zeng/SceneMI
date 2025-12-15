#!/usr/bin/env python3
"""
Merge SAM-3D Gaussian splats with ml-egodex finger joints and export aligned PLY files.

Coordinate systems:
- SAM-3D Gaussian: Needs x *= -1, y *= -1 to convert to ARKit camera coords
- EgoDex joints:   ARKit world coords
- cam_ext:         ARKit camera pose (camera -> world); invert for world -> camera

Alignment pipeline:
- Camera coords: Gaussian (x*=-1, y*=-1) + Joints (via convert_to_camera_frame)
- World coords:  Gaussian (x*=-1, y*=-1, then cam_ext) + Joints (already in world)

Output files (saved under <out_dir>/<seq_id>):
- {seq_id}_gs_world.ply:              Gaussian only in world coords
- {seq_id}_mesh_world.ply:            Mesh transformed to ARKit world coords
- {seq_id}_cloud_mesh_joint_world.ply: DepthAnything world cloud + mesh + joints in world coords
- {seq_id}_mesh_joint_cam.ply:        Mesh + joints aligned in ARKit camera coords

Example:
  python prepare/overlay_gs_and_joints.py \
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --gaussian_ply dataset/EGODEX_HANDS/meshes/basic_pick_place_0_gs.ply \
    --out_dir dataset/EGODEX_HANDS/meshes
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import h5py

from plyfile import PlyData

# ml-egodex utilities (kept under prepare/ml-egodex)
ROOT = Path(__file__).resolve().parents[1]
ML_EGODEX_ROOT = ROOT / "ml-egodex"

if str(ML_EGODEX_ROOT) not in sys.path:
    sys.path.append(str(ML_EGODEX_ROOT))

from utils.data_utils import convert_to_camera_frame  # type: ignore
from utils.skeleton_tfs import LEFT_ARM, LEFT_FINGERS, RIGHT_ARM, RIGHT_FINGERS, NECK  # type: ignore

QUERY_TFS = LEFT_ARM + LEFT_FINGERS + RIGHT_ARM + RIGHT_FINGERS + NECK


def load_meta(meta_path: Path) -> dict:
    with meta_path.open("r") as f:
        return json.load(f)


def resolve_seq_name(meta: dict, meta_path: Path, override: str = "") -> str:
    candidates = [
        override,
        meta.get("sequence_name"),
        meta.get("sequence"),
        meta.get("seq_name"),
        meta.get("seq_id"),
    ]
    for cand in candidates:
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return meta_path.stem


def load_gaussian_xyz(ply_path: Path) -> np.ndarray:
    if not ply_path.exists():
        raise FileNotFoundError(f"Gaussian PLY not found: {ply_path}")
    data = PlyData.read(str(ply_path))
    vert = data["vertex"]
    return np.stack([np.asarray(vert["x"]), np.asarray(vert["y"]), np.asarray(vert["z"])], axis=1)


def load_xyz_from_ply(ply_path: Path) -> np.ndarray:
    if not ply_path.exists():
        raise FileNotFoundError(f"PLY not found: {ply_path}")
    data = PlyData.read(str(ply_path))
    vert = data["vertex"]
    return np.stack([np.asarray(vert["x"]), np.asarray(vert["y"]), np.asarray(vert["z"])], axis=1)


def load_mesh_vertices(ply_path: Path) -> tuple[np.ndarray, PlyData]:
    """
    Load a mesh PLY and return both vertex positions and the PlyData object.
    """
    if not ply_path.exists():
        raise FileNotFoundError(f"Mesh PLY not found: {ply_path}")
    ply = PlyData.read(str(ply_path))
    vert = ply["vertex"]
    xyz = np.stack([np.asarray(vert["x"]), np.asarray(vert["y"]), np.asarray(vert["z"])], axis=1)
    return xyz, ply


def save_mesh_with_vertices(ply: PlyData, xyz: np.ndarray, out_path: Path) -> None:
    """
    Overwrite vertex coordinates in a PlyData object and write it out.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected xyz shape (N, 3); got {xyz.shape}")
    vertex_data = ply["vertex"].data
    if len(vertex_data) != xyz.shape[0]:
        raise ValueError(f"Vertex count mismatch: ply has {len(vertex_data)}, xyz has {xyz.shape[0]}")

    coords = xyz.astype(vertex_data["x"].dtype, copy=False)
    vertex_data["x"] = coords[:, 0]
    vertex_data["y"] = coords[:, 1]
    vertex_data["z"] = coords[:, 2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ply.write(str(out_path))


def load_joints(h5_path: Path, frame_idx: int, tf_names: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 path missing: {h5_path}")
    tf_list = list(tf_names)
    with h5py.File(h5_path, "r") as root:
        cam_ext = np.array(root["/transforms/camera"][frame_idx])
        tfs = np.zeros((len(tf_list), 4, 4), dtype=np.float32)
        for i, name in enumerate(tf_list):
            tfs[i] = root[f"/transforms/{name}"][frame_idx]

    print(f"\n[DEBUG] Camera extrinsics (camera->world pose):")
    print(f"  Translation: {cam_ext[:3, 3]}")
    print(f"  Rotation matrix:\n{cam_ext[:3, :3]}")

    # HDF5 transforms are expressed in world (ARKit) frame already
    joints_world = tfs[:, :3, 3]
    joints_cam = convert_to_camera_frame(tfs, cam_ext)

    print(f"\n[DEBUG] First joint transformation:")
    print(f"  World position: {joints_world[0]}")
    print(f"  Camera position: {joints_cam[0, :3, 3]}")

    return joints_cam, joints_world, cam_ext


def joint_colors(tf_names: Iterable[str]) -> np.ndarray:
    cols = []
    for name in tf_names:
        n = name.lower()
        if "little" in n:
            cols.append([0, 152, 191])
        elif "ring" in n:
            cols.append([173, 255, 47])
        elif "middle" in n:
            cols.append([230, 245, 250])
        elif "index" in n:
            cols.append([255, 99, 71])
        elif "thumb" in n:
            cols.append([238, 130, 238])
        else:
            cols.append([255, 0, 0])
    return np.array(cols, dtype=np.uint8)


def save_combined_ply(
    out_path: Path,
    gs_xyz: np.ndarray,
    joints_xyz: np.ndarray,
    joint_cols: np.ndarray,
    scene_xyz: Optional[np.ndarray] = None,
    scene_col: tuple[int, int, int] = (160, 160, 160),
    gs_col: tuple[int, int, int] = (255, 255, 0),
) -> None:
    pts = []
    cols = []
    if scene_xyz is not None and scene_xyz.size:
        pts.append(scene_xyz)
        cols.append(np.tile(np.array(scene_col, dtype=np.uint8), (scene_xyz.shape[0], 1)))
    if gs_xyz.size:
        pts.append(gs_xyz)
        cols.append(np.tile(np.array(gs_col, dtype=np.uint8), (gs_xyz.shape[0], 1)))
    if joints_xyz.size:
        pts.append(joints_xyz)
        cols.append(joint_cols)

    if pts:
        pts_all = np.concatenate(pts, axis=0)
        cols_all = np.concatenate(cols, axis=0)
    else:
        pts_all = np.zeros((0, 3), dtype=np.float32)
        cols_all = np.zeros((0, 3), dtype=np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {pts_all.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts_all, cols_all):
            f.write(f"{float(x)} {float(y)} {float(z)} {int(r)} {int(g)} {int(b)}\n")


def cam_to_world(points_cam: np.ndarray, cam_ext: np.ndarray) -> np.ndarray:
    if points_cam.size == 0:
        return points_cam
    homo = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1), dtype=points_cam.dtype)], axis=1)
    # cam_ext is camera -> world
    world = (cam_ext @ homo.T).T
    return world[:, :3]


def analyze_camera_frame(cam_ext: np.ndarray) -> None:
    """
    Analyze camera extrinsics to understand coordinate system orientation.
    """
    print(f"\n[DEBUG] Camera Frame Analysis:")

    # Camera position in world frame
    cam_pos_world = cam_ext[:3, 3]
    print(f"  Camera position (world): {cam_pos_world}")

    # Camera axes in world frame (columns of rotation matrix)
    x_axis = cam_ext[:3, 0]
    y_axis = cam_ext[:3, 1]
    z_axis = cam_ext[:3, 2]

    print(f"  Camera X-axis (right) in world: {x_axis}")
    print(f"  Camera Y-axis (up) in world: {y_axis}")
    print(f"  Camera Z-axis (backward) in world: {z_axis}")

    # Check if camera is looking down (negative Y component of forward direction)
    forward_dir = -z_axis  # Forward is -Z in ARKit
    print(f"  Camera forward direction: {forward_dir}")
    print(f"  Camera pitch (looking down if negative Y): {forward_dir[1]:.4f}")


def gs_to_arkit_cam(points: np.ndarray) -> np.ndarray:
    """
    Convert Gaussian from SAM-3D output to ARKit camera coordinates.

    Transformation: negate X and Y axes (x *= -1, y *= -1)
    """
    if points.size == 0:
        return points
    result = points.copy()
    result[:, 0] *= -1  # X
    result[:, 1] *= -1  # Y
    return result


def gs_to_world(gs_xyz: np.ndarray, cam_ext: np.ndarray) -> np.ndarray:
    """
    Convert Gaussian from SAM-3D output to ARKit world coords.

    Pipeline: SAM-3D -> ARKit cam (negate X,Y) -> ARKit world (via camera pose)
    """
    if gs_xyz.size == 0:
        return gs_xyz
    # Step 1: SAM-3D -> ARKit camera (negate X and Y)
    gs_arkit_cam = gs_to_arkit_cam(gs_xyz)
    # Step 2: ARKit camera -> ARKit world (using cam_ext: camera -> world)
    gs_world = cam_to_world(gs_arkit_cam, cam_ext)
    return gs_world


def main(args: argparse.Namespace) -> None:
    meta_path = Path(args.meta_json)
    meta = load_meta(meta_path)
    seq_id = resolve_seq_name(meta, meta_path, args.seq_name)
    base_out_dir = Path(args.out_dir)
    out_dir = base_out_dir / seq_id

    h5_path = Path(meta.get("hdf5_path", ""))
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 path missing or invalid in meta: {h5_path}")

    if args.use_transition_frame:
        frame_idx = meta.get("transition_frame_idx")
        if frame_idx is None:
            step = int(meta.get("downsample_step", 1))
            frame_idx = int(meta.get("transition_idx", 0) * step)
    elif args.frame_idx is not None:
        frame_idx = args.frame_idx
    else:
        frame_idx = 0

    joints_cam, joints_world, cam_ext = load_joints(h5_path, frame_idx, QUERY_TFS)
    joint_xyz_cam = joints_cam[:, :3, 3]
    joint_cols = joint_colors(QUERY_TFS)

    analyze_camera_frame(cam_ext)

    print(f"\n[Joints - ARKit camera coordinates]")
    print(f"  Total joints: {len(joint_xyz_cam)}")
    print(f"  Camera coords mean: {joint_xyz_cam.mean(axis=0)}")

    print(f"\n[Joints - ARKit world coordinates]")
    print(f"  Total joints: {len(joints_world)}")
    print(f"  World coords mean: {joints_world.mean(axis=0)}")

    def _prefer_seq_dir(path_str: str) -> Path:
        """Try seq-specific path first, else fall back to base_out_dir."""
        candidate = out_dir / path_str
        fallback = base_out_dir / path_str
        return candidate if candidate.exists() else fallback

    gs_ply_path = Path(args.gaussian_ply) if args.gaussian_ply else _prefer_seq_dir(f"{seq_id}_gs.ply")
    gs_xyz_raw = load_gaussian_xyz(gs_ply_path)
    scene_xyz = None  # DepthAnything merged world cloud
    if args.scene_ply:
        scene_xyz = load_xyz_from_ply(Path(args.scene_ply))
    else:
        scene_default = _prefer_seq_dir(f"{seq_id}_pc_world_all.ply")
        if scene_default.exists():
            scene_xyz = load_xyz_from_ply(scene_default)

    print(f"\n[Gaussian Splat - Raw SAM-3D output]")
    print(f"  Points: {len(gs_xyz_raw)}")
    print(f"  Mean: {gs_xyz_raw.mean(axis=0)}")

    # Convert Gaussian to ARKit camera coords (negate X and Y)
    gs_xyz_cam = gs_to_arkit_cam(gs_xyz_raw)

    # Convert Gaussian to world coordinates
    gs_xyz_world = gs_to_world(gs_xyz_raw, cam_ext)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional: load mesh_zup_cam and apply the same transforms as Gaussians
    mesh_xyz_world = np.zeros((0, 3), dtype=np.float32)
    mesh_ply_path = Path(args.mesh_ply) if args.mesh_ply else _prefer_seq_dir(f"{seq_id}_mesh_zup_cam.ply")
    if mesh_ply_path.exists():
        mesh_xyz_raw, mesh_ply = load_mesh_vertices(mesh_ply_path)

        mesh_xyz_cam = gs_to_arkit_cam(mesh_xyz_raw)
        print(f"\n[Mesh - ARKit camera coordinates (after x*=-1, y*=-1)]")

        mesh_xyz_world = gs_to_world(mesh_xyz_raw, cam_ext)


        mesh_world_ply = out_dir / f"{seq_id}_mesh_world.ply"
        save_mesh_with_vertices(mesh_ply, mesh_xyz_world, mesh_world_ply)
        print(f"Saved mesh (world coords) to {mesh_world_ply}")
    else:
        print(f"[INFO] Mesh PLY not found; skipping mesh transform: {mesh_ply_path}")

    # Save Gaussian splats only in ARKit world coordinates
    gs_world_only_ply = out_dir / f"{seq_id}_gs_world.ply"
    save_combined_ply(gs_world_only_ply, gs_xyz_world, np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8))
    print(f"Saved Gaussian splats only (world coords) to {gs_world_only_ply}")

    if mesh_ply is not None:
        mesh_world_ply = out_dir / f"{seq_id}_mesh_world.ply"
        save_mesh_with_vertices(mesh_ply, mesh_xyz_world, mesh_world_ply)
        print(f"Saved mesh (world coords) to {mesh_world_ply}")

        mesh_joint_cam_ply = out_dir / f"{seq_id}_mesh_joint_cam.ply"
        save_combined_ply(mesh_joint_cam_ply, mesh_xyz_cam, joint_xyz_cam, joint_cols)
        print(f"Saved mesh + joints (camera coords) to {mesh_joint_cam_ply}")

        cloud_mesh_joint_world_ply = out_dir / f"{seq_id}_cloud_mesh_joint_world.ply"
        save_combined_ply(
            cloud_mesh_joint_world_ply,
            mesh_xyz_world,
            joints_world,
            joint_cols,
            scene_xyz,
            scene_col=(160, 160, 160),
            gs_col=(255, 255, 0),
        )
        print(f"Saved DepthAnything cloud + mesh + joints (world coords) to {cloud_mesh_joint_world_ply}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Gaussian splats and ml-egodex joints into a single PLY.")
    parser.add_argument(
        "--meta_json",
        type=str,
        required=True,
        help="Path to separating_idcs JSON (e.g., dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json)",
    )
    parser.add_argument(
        "--seq_name",
        type=str,
        default="",
        help="Override sequence name used for saving outputs; defaults to meta['sequence_name'] or the meta filename stem.",
    )
    parser.add_argument(
        "--gaussian_ply",
        type=str,
        default="",
        help="Path to Gaussian PLY. Defaults to <out_dir>/<seq_id>_gs.ply.",
    )
    parser.add_argument(
        "--scene_ply",
        type=str,
        default="",
        help="Optional path to scene PLY (world coords, e.g., DepthAnything merged point cloud).",
    )
    parser.add_argument(
        "--mesh_ply",
        type=str,
        default="",
        help="Optional path to mesh PLY in camera coords (e.g., *_mesh_zup_cam.ply). Defaults to <out_dir>/<seq_id>_mesh_zup_cam.ply.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="dataset/EGODEX_HANDS/meshes",
        help="Directory to write combined PLY.",
    )
    parser.add_argument(
        "--frame_idx",
        type=int,
        default=None,
        help="Explicit frame index into the source HDF5/MP4; defaults to 0 (first frame).",
    )
    parser.add_argument(
        "--use_transition_frame",
        action="store_true",
        help="Use transition frame from meta instead of the first frame (legacy behavior).",
    )
    main(parser.parse_args())
