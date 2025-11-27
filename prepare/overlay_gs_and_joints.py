#!/usr/bin/env python3
"""
Merge SAM-3D Gaussian splats with ml-egodex finger joints and export aligned PLY files.

Coordinate systems:
- SAM-3D Gaussian: Needs x *= -1, y *= -1 to convert to ARKit camera coords
- EgoDex joints:   ARKit world coords
- cam_ext:         ARKit world -> ARKit camera transform

Alignment pipeline:
- Camera coords: Gaussian (x*=-1, y*=-1) + Joints (via convert_to_camera_frame)
- World coords:  Gaussian (x*=-1, y*=-1, then inv(cam_ext)) + Joints (already in world)

Output files:
- {seq_id}_gs_joints_cam.ply:   Gaussian + joints aligned in camera coords
- {seq_id}_gs_joints_world.ply: Gaussian + joints aligned in world coords
- {seq_id}_joints_cam.ply:      Joints only in camera coords
- {seq_id}_joints_world.ply:    Joints only in world coords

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


def load_glb_scene_world(glb_path: Path) -> np.ndarray:
    """Load DA3-exported glb scene and return vertices in ARKit world frame."""
    try:
        import trimesh  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError(f"trimesh is required to load GLB: {exc}") from exc
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB not found: {glb_path}")
    scene = trimesh.load(glb_path, force="scene")
    A = scene.metadata.get("hf_alignment", None)
    if A is None:
        A = np.eye(4, dtype=np.float32)
    A_inv = np.linalg.inv(np.asarray(A, dtype=np.float32))

    pts = []
    for geom in scene.geometry.values():
        if not hasattr(geom, "vertices"):
            continue
        v = np.asarray(geom.vertices, dtype=np.float32)
        if v.size == 0:
            continue
        homo = np.concatenate([v, np.ones((v.shape[0], 1), dtype=np.float32)], axis=1)
        v_world = (A_inv @ homo.T).T[:, :3]
        pts.append(v_world)
    if pts:
        return np.concatenate(pts, axis=0)
    return np.zeros((0, 3), dtype=np.float32)


def load_joints(h5_path: Path, frame_idx: int, tf_names: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 path missing: {h5_path}")
    tf_list = list(tf_names)
    with h5py.File(h5_path, "r") as root:
        cam_ext = np.array(root["/transforms/camera"][frame_idx])
        tfs = np.zeros((len(tf_list), 4, 4), dtype=np.float32)
        for i, name in enumerate(tf_list):
            tfs[i] = root[f"/transforms/{name}"][frame_idx]

    print(f"\n[DEBUG] Camera extrinsics (world->camera):")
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


def save_scene_gs_joints_world(
    out_path: Path,
    scene_xyz: Optional[np.ndarray],
    gs_xyz: np.ndarray,
    joints_xyz: np.ndarray,
    joint_cols: np.ndarray,
) -> None:
    """
    Save a world-frame PLY containing scene (e.g., depth point cloud), Gaussian splats, and joints.
    Colors:
      - scene: gray
      - gs: yellow
      - joints: per-joint colors from joint_cols
    """
    pts_list = []
    col_list = []
    if scene_xyz is not None and scene_xyz.size:
        pts_list.append(scene_xyz)
        col_list.append(np.tile(np.array([160, 160, 160], dtype=np.uint8), (scene_xyz.shape[0], 1)))
    if gs_xyz.size:
        pts_list.append(gs_xyz)
        col_list.append(np.tile(np.array([255, 255, 0], dtype=np.uint8), (gs_xyz.shape[0], 1)))
    if joints_xyz.size:
        pts_list.append(joints_xyz)
        col_list.append(joint_cols)

    if pts_list:
        pts = np.concatenate(pts_list, axis=0)
        cols = np.concatenate(col_list, axis=0)
    else:
        pts = np.zeros((0, 3), dtype=np.float32)
        cols = np.zeros((0, 3), dtype=np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts, cols):
            f.write(f"{float(x)} {float(y)} {float(z)} {int(r)} {int(g)} {int(b)}\n")


def cam_to_world(points_cam: np.ndarray, cam_ext: np.ndarray) -> np.ndarray:
    if points_cam.size == 0:
        return points_cam
    homo = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1), dtype=points_cam.dtype)], axis=1)
    # cam_ext is world->camera; invert to map camera -> world
    world = (np.linalg.inv(cam_ext) @ homo.T).T
    return world[:, :3]


def analyze_camera_frame(cam_ext: np.ndarray) -> None:
    """
    Analyze camera extrinsics to understand coordinate system orientation.
    """
    print(f"\n[DEBUG] Camera Frame Analysis:")

    # Camera position in world frame
    cam_pos_world = cam_ext[:3, 3]
    print(f"  Camera position (world): {cam_pos_world}")

    # Camera axes in world frame (columns of rotation matrix after inversion)
    cam_to_world = np.linalg.inv(cam_ext)
    x_axis = cam_to_world[:3, 0]
    y_axis = cam_to_world[:3, 1]
    z_axis = cam_to_world[:3, 2]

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

    Pipeline: SAM-3D -> ARKit cam (negate X,Y) -> ARKit world
    """
    if gs_xyz.size == 0:
        return gs_xyz
    # Step 1: SAM-3D -> ARKit camera (negate X and Y)
    gs_arkit_cam = gs_to_arkit_cam(gs_xyz)
    # Step 2: ARKit camera -> ARKit world (using inv(cam_ext))
    gs_world = cam_to_world(gs_arkit_cam, cam_ext)
    return gs_world


def main(args: argparse.Namespace) -> None:
    meta_path = Path(args.meta_json)
    meta = load_meta(meta_path)
    seq_id = meta_path.stem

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

    gs_ply_path = Path(args.gaussian_ply) if args.gaussian_ply else Path(args.out_dir) / f"{seq_id}_gs.ply"
    gs_xyz_raw = load_gaussian_xyz(gs_ply_path)
    scene_xyz = None  # DepthAnything merged world cloud
    if args.scene_ply:
        scene_xyz = load_xyz_from_ply(Path(args.scene_ply))
    glb_scene_xyz = None  # DA3 glb scene (world after undoing alignment)
    if args.glb_scene:
        glb_scene_xyz = load_glb_scene_world(Path(args.glb_scene))

    print(f"\n[Gaussian Splat - Raw SAM-3D output]")
    print(f"  Points: {len(gs_xyz_raw)}")
    print(f"  Mean: {gs_xyz_raw.mean(axis=0)}")

    # Convert Gaussian to ARKit camera coords (negate X and Y)
    gs_xyz_cam = gs_to_arkit_cam(gs_xyz_raw)

    print(f"\n[Gaussian Splat - ARKit camera coordinates (after x*=-1, y*=-1)]")
    print(f"  Mean: {gs_xyz_cam.mean(axis=0)}")

    print(f"\n[Comparison in Camera Coordinates]")
    print(f"  Joints mean: {joint_xyz_cam.mean(axis=0)}")
    print(f"  GS mean:     {gs_xyz_cam.mean(axis=0)}")
    print(f"  Distance:    {np.linalg.norm(joint_xyz_cam.mean(axis=0) - gs_xyz_cam.mean(axis=0)):.4f}")

    # Convert Gaussian to world coordinates
    gs_xyz_world = gs_to_world(gs_xyz_raw, cam_ext)

    print(f"\n[Gaussian Splat - ARKit world coordinates (after conversion)]")
    print(f"  Mean: {gs_xyz_world.mean(axis=0)}")

    print(f"\n[Comparison in World Coordinates]")
    print(f"  Joints mean: {joints_world.mean(axis=0)}")
    print(f"  GS mean:     {gs_xyz_world.mean(axis=0)}")
    print(f"  Distance:    {np.linalg.norm(joints_world.mean(axis=0) - gs_xyz_world.mean(axis=0)):.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save camera coordinate PLY (aligned)
    cam_ply = out_dir / f"{seq_id}_gs_joints_cam.ply"
    save_combined_ply(cam_ply, gs_xyz_cam, joint_xyz_cam, joint_cols)
    print(f"\nSaved aligned Gaussian+joint PLY (ARKit camera coords) to {cam_ply}")

    # Object-level: GS + joints + DepthAnything object cloud (world)
    world_ply = out_dir / f"{seq_id}_object_gs_joints_world.ply"
    save_combined_ply(world_ply, gs_xyz_world, joints_world, joint_cols, scene_xyz)
    print(f"Saved object_gs_joints_world PLY to {world_ply}")

    # Scene-level: GS + joints + DA3 glb scene (world after alignment inversion)
    if glb_scene_xyz is not None:
        scene_world_ply = out_dir / f"{seq_id}_scene_gs_joints_world.ply"
        save_combined_ply(scene_world_ply, gs_xyz_world, joints_world, joint_cols, glb_scene_xyz)
        print(f"Saved scene_gs_joints_world PLY (with DA3 glb scene) to {scene_world_ply}")

    # Save raw joints only (world coords)
    joints_world_only_ply = out_dir / f"{seq_id}_joints_world.ply"
    save_combined_ply(joints_world_only_ply, np.zeros((0, 3)), joints_world, joint_cols)
    print(f"Saved raw joints (world coords) to {joints_world_only_ply}")

    # Save raw joints only (camera coords)
    joints_cam_only_ply = out_dir / f"{seq_id}_joints_cam.ply"
    save_combined_ply(joints_cam_only_ply, np.zeros((0, 3)), joint_xyz_cam, joint_cols)
    print(f"Saved raw joints (camera coords) to {joints_cam_only_ply}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Gaussian splats and ml-egodex joints into a single PLY.")
    parser.add_argument(
        "--meta_json",
        type=str,
        required=True,
        help="Path to separating_idcs JSON (e.g., dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json)",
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
        "--glb_scene",
        type=str,
        default="",
        help="Optional path to Depth-Anything glb/scene.glb; its alignment will be inverted to ARKit world before merging.",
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
