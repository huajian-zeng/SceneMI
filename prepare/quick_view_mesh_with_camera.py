#!/usr/bin/env python3
"""
Quickly visualize a camera-frame mesh with the EgoDex camera pose and optionally compare with SAM-3D predicted pose.

Example:
  python prepare/quick_view_mesh_with_camera.py \
    --mesh dataset/EGODEX_HANDS/meshes/basic_pick_place_0.ply \
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --frame_idx 0 \
    --predicted_pose dataset/EGODEX_HANDS/meshes/basic_pick_place_0_predicted_pose.json
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import trimesh


def load_meta(meta_path: Path) -> dict:
    with meta_path.open("r") as f:
        return json.load(f)


def load_cam_ext(h5_path: Path, frame_idx: int) -> np.ndarray:
    with h5py.File(h5_path, "r") as root:
        return root["/transforms/camera"][frame_idx]


def load_predicted_pose(pose_path: Path) -> dict:
    """Load predicted pose from JSON file."""
    with pose_path.open("r") as f:
        return json.load(f)


def predicted_pose_to_matrix(pose_data: dict) -> np.ndarray:
    """Convert predicted pose (translation, rotation, scale) to 4x4 transformation matrix."""
    # Initialize identity matrix
    matrix = np.eye(4)

    # Apply rotation if present
    if "rotation_matrix" in pose_data:
        matrix[:3, :3] = np.array(pose_data["rotation_matrix"])
    elif "rotation_quaternion" in pose_data:
        # Convert quaternion to rotation matrix if needed
        # Note: This is a simplified conversion, may need adjustment based on quaternion format
        quat = np.array(pose_data["rotation_quaternion"])
        # Assuming quaternion is in [w, x, y, z] format
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]
        matrix[:3, :3] = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
        ])

    # Apply scale if present (multiply rotation matrix)
    if "scale" in pose_data:
        scale = np.array(pose_data["scale"])
        if scale.shape == ():  # scalar
            scale = np.array([scale, scale, scale])
        elif len(scale) == 1:  # single value array
            scale = np.array([scale[0], scale[0], scale[0]])
        elif len(scale) == 3:  # per-axis scale
            pass
        matrix[:3, :3] *= scale.reshape(3, 1)

    # Apply translation
    if "translation" in pose_data:
        matrix[:3, 3] = np.array(pose_data["translation"])

    return matrix


def cam_axes_mesh(cam_ext: np.ndarray, scale: float = 0.1, color_scheme: str = "original") -> trimesh.Trimesh:
    """
    Create camera axes visualization.
    color_scheme: "original" (red/green/blue) or "predicted" (magenta/yellow/cyan)
    """
    origin = cam_ext[:3, 3]
    R = cam_ext[:3, :3]
    axes = R * scale + origin[:, None]

    # Create 3 line segments for X, Y, Z axes
    segments = []
    colors = []

    if color_scheme == "predicted":
        # Use different colors for predicted pose
        # X-axis (magenta)
        segments.append(trimesh.path.entities.Line([0, 1]))
        colors.append([255, 0, 255, 255])

        # Y-axis (yellow)
        segments.append(trimesh.path.entities.Line([2, 3]))
        colors.append([255, 255, 0, 255])

        # Z-axis (cyan)
        segments.append(trimesh.path.entities.Line([4, 5]))
        colors.append([0, 255, 255, 255])
    else:
        # Original colors
        # X-axis (red)
        segments.append(trimesh.path.entities.Line([0, 1]))
        colors.append([255, 0, 0, 255])

        # Y-axis (green)
        segments.append(trimesh.path.entities.Line([2, 3]))
        colors.append([0, 255, 0, 255])

        # Z-axis (blue)
        segments.append(trimesh.path.entities.Line([4, 5]))
        colors.append([0, 0, 255, 255])

    # All vertices
    verts = np.array([origin, axes[:, 0], origin, axes[:, 1], origin, axes[:, 2]])

    # Create path with proper entities and colors
    seg = trimesh.path.Path3D(entities=segments, vertices=verts)
    seg.colors = np.array(colors, dtype=np.uint8)
    return seg


def main(args: argparse.Namespace) -> None:
    mesh = trimesh.load(args.mesh, process=False)
    meta = load_meta(Path(args.meta_json))
    h5_path = Path(meta.get("hdf5_path", ""))
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 path missing or invalid: {h5_path}")
    frame_idx = args.frame_idx
    if frame_idx is None:
        step = int(meta.get("downsample_step", 1))
        frame_idx = int(meta.get("transition_idx", 0) * step)

    # Load original camera extrinsics
    cam_ext = load_cam_ext(h5_path, frame_idx)
    axes_original = cam_axes_mesh(cam_ext, scale=args.axis_scale, color_scheme="original")

    # Create scene
    scene = trimesh.Scene()
    scene.add_geometry(mesh)
    scene.add_geometry(axes_original)

    # Load and display predicted pose if provided
    if args.predicted_pose:
        pose_path = Path(args.predicted_pose)
        if pose_path.exists():
            print(f"\nLoading predicted pose from: {pose_path}")
            pose_data = load_predicted_pose(pose_path)

            # Convert predicted pose to matrix
            pred_matrix = predicted_pose_to_matrix(pose_data)
            axes_predicted = cam_axes_mesh(pred_matrix, scale=args.axis_scale, color_scheme="predicted")
            scene.add_geometry(axes_predicted)

            # Print pose comparison
            print("\n=== Camera Pose Comparison ===")
            print("\nOriginal Camera Extrinsics (from HDF5):")
            print(f"  Translation: {cam_ext[:3, 3]}")
            print(f"  Rotation matrix:\n{cam_ext[:3, :3]}")

            print("\nPredicted Pose (from SAM-3D):")
            if "translation" in pose_data:
                print(f"  Translation: {pose_data['translation']}")
            if "rotation_quaternion" in pose_data:
                print(f"  Rotation (quaternion): {pose_data['rotation_quaternion']}")
            if "scale" in pose_data:
                print(f"  Scale: {pose_data['scale']}")
            print(f"  Converted matrix:\n{pred_matrix}")

            # Calculate difference
            trans_diff = np.linalg.norm(cam_ext[:3, 3] - pred_matrix[:3, 3])
            print(f"\n  Translation difference (L2 norm): {trans_diff:.4f}")

            # Rotation difference (using Frobenius norm)
            rot_diff = np.linalg.norm(cam_ext[:3, :3] - pred_matrix[:3, :3], 'fro')
            print(f"  Rotation difference (Frobenius norm): {rot_diff:.4f}")

            print("\n=== Visualization Legend ===")
            print("  Original pose: Red(X) / Green(Y) / Blue(Z)")
            print("  Predicted pose: Magenta(X) / Yellow(Y) / Cyan(Z)")
        else:
            print(f"[WARN] Predicted pose file not found: {pose_path}")
    else:
        print("\nShowing original camera pose only.")
        print("  Original pose: Red(X) / Green(Y) / Blue(Z)")
        print("\nTip: Use --predicted_pose to compare with SAM-3D prediction")

    scene.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick trimesh viewer for camera-frame mesh + camera axes with optional SAM-3D pose comparison.")
    parser.add_argument("--mesh", type=str, required=True, help="Mesh path (camera-frame).")
    parser.add_argument(
        "--meta_json",
        type=str,
        required=True,
        help="Meta JSON with hdf5_path (e.g., dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json)",
    )
    parser.add_argument("--frame_idx", type=int, default=None, help="Frame index (defaults to transition_idx * step).")
    parser.add_argument("--axis_scale", type=float, default=0.1, help="Scale for camera axes visualization.")
    parser.add_argument(
        "--predicted_pose",
        type=str,
        default=None,
        help="Optional: Path to SAM-3D predicted pose JSON (e.g., dataset/EGODEX_HANDS/meshes/basic_pick_place_0_predicted_pose.json)",
    )
    main(parser.parse_args())
