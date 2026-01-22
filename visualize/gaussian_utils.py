"""
Utilities for loading and transforming Gaussian splat data.

This module provides functions to:
- Load Gaussian parameters from PLY files (3DGS format)
- Apply coordinate transforms (HOT3D -> GRAB)
- Center Gaussians with anchor positions
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

try:
    import plyfile
    HAS_PLYFILE = True
except ImportError:
    HAS_PLYFILE = False

from visualize.scene_utils import (
    get_recording_id_from_seq_name,
    load_anchor,
    SCENE_DATA_ROOT,
    ANCHORS_ROOT,
)


@dataclass
class GaussianSplatData:
    """Container for Gaussian splat parameters."""
    means: torch.Tensor      # [N, 3] positions
    quats: torch.Tensor      # [N, 4] rotations (wxyz)
    scales: torch.Tensor     # [N, 3] scales (already exp'd)
    opacities: torch.Tensor  # [N] opacities (already sigmoid'd)
    colors: torch.Tensor     # [N, K, 3] SH coefficients or [N, 3] RGB
    sh_degree: Optional[int] # SH degree (None if using RGB)


def check_gaussian_dependencies():
    """Check that required dependencies are available."""
    if not HAS_PLYFILE:
        raise ImportError("plyfile is required for Gaussian loading. Install with: pip install plyfile")
    try:
        import gsplat
    except ImportError:
        raise ImportError("gsplat is required for Gaussian rendering. Install with: pip install gsplat")
    try:
        import nerfview
    except ImportError:
        raise ImportError("nerfview is required for Gaussian viewing. Install with: pip install nerfview")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Gaussian rendering")


def get_hot3d_to_grab_transform() -> Tuple[np.ndarray, np.ndarray]:
    """Get transform matrices for HOT3D -> GRAB coordinate conversion.

    HOT3D -> GRAB: 90 deg CCW around Z axis
    Transform: (X, Y, Z) -> (-Y, X, Z)

    Returns:
        R: 3x3 rotation matrix for positions
        q: Quaternion (wxyz) for rotating Gaussian orientations
    """
    # Rotation matrix: 90 deg CCW around Z
    R = np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1],
    ], dtype=np.float32)

    # Quaternion for 90 deg CCW around Z: cos(45), 0, 0, sin(45) in wxyz
    q = np.array([0.7071068, 0, 0, 0.7071068], dtype=np.float32)

    return R, q


def get_yup_to_zup_transform() -> Tuple[np.ndarray, np.ndarray]:
    """Get transform matrices for Y-up to Z-up coordinate conversion.

    Used for PLY files exported from SuperSplat or other Y-up viewers.
    Transform: (X, Y, Z)_Yup -> (X, Z, -Y)_Zup
    This is equivalent to rotating -90 degrees around the X axis.

    Returns:
        R: 3x3 rotation matrix for positions
        q: Quaternion (wxyz) for rotating Gaussian orientations
    """
    # Rotation matrix: -90 deg around X (Y-up to Z-up)
    # [1,  0,  0]
    # [0,  0, -1]  (Y -> -Z, but we want Y -> Z_new which is old Z)
    # [0,  1,  0]  (Z -> Y_new which is old -Y)
    # Actually: (x, y, z) -> (x, z, -y)
    R = np.array([
        [1,  0,  0],
        [0,  0,  1],
        [0, -1,  0],
    ], dtype=np.float32)

    # Quaternion for -90 deg around X: cos(-45), sin(-45), 0, 0 in wxyz
    # = cos(45), -sin(45), 0, 0
    q = np.array([0.7071068, -0.7071068, 0, 0], dtype=np.float32)

    return R, q


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply quaternion q1 with batch of quaternions q2.

    Args:
        q1: Single quaternion (4,) in wxyz format
        q2: Batch of quaternions (N, 4) in wxyz format

    Returns:
        Result quaternions (N, 4) in wxyz format
    """
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.stack([w, x, y, z], axis=1)


def load_gaussian_ply(ply_path: str, max_splats: Optional[int] = None) -> dict:
    """Load Gaussian parameters from a PLY file.

    Args:
        ply_path: Path to the PLY file
        max_splats: Maximum number of splats to load (None for all)

    Returns:
        Dictionary with keys: means, quats, scales, opacities, colors, sh_degree
    """
    if not HAS_PLYFILE:
        raise ImportError("plyfile is required. Install with: pip install plyfile")

    print(f"Loading Gaussian PLY: {ply_path}")
    ply_data = plyfile.PlyData.read(ply_path)
    vertex = ply_data["vertex"]

    n_vertices = len(vertex["x"])
    print(f"PLY contains {n_vertices} Gaussians")

    # Subsample if needed
    if max_splats is not None and n_vertices > max_splats:
        print(f"Subsampling to {max_splats} Gaussians")
        indices = np.random.choice(n_vertices, max_splats, replace=False)
        indices = np.sort(indices)
    else:
        indices = np.arange(n_vertices)

    # Extract positions
    means = np.stack([
        vertex["x"][indices],
        vertex["y"][indices],
        vertex["z"][indices],
    ], axis=-1).astype(np.float32)

    # Extract quaternions (wxyz format in PLY)
    quats = np.stack([
        vertex["rot_0"][indices],
        vertex["rot_1"][indices],
        vertex["rot_2"][indices],
        vertex["rot_3"][indices],
    ], axis=-1).astype(np.float32)

    # Extract scales (stored as log-scale in PLY)
    scales = np.stack([
        vertex["scale_0"][indices],
        vertex["scale_1"][indices],
        vertex["scale_2"][indices],
    ], axis=-1).astype(np.float32)

    # Extract opacity (stored as logit in PLY)
    opacities = vertex["opacity"][indices].astype(np.float32)

    # Extract spherical harmonics
    # DC component
    features_dc = np.stack([
        vertex["f_dc_0"][indices],
        vertex["f_dc_1"][indices],
        vertex["f_dc_2"][indices],
    ], axis=-1).astype(np.float32)

    # Rest components (determine SH degree from available fields)
    num_rest = len([k for k in vertex.data.dtype.names if k.startswith("f_rest_")]) // 3

    if num_rest > 0:
        features_rest = []
        for i in range(num_rest):
            f_rest_i = np.stack([
                vertex[f"f_rest_{j * num_rest + i}"][indices]
                for j in range(3)
            ], axis=-1).astype(np.float32)
            features_rest.append(f_rest_i)
        features_rest = np.stack(features_rest, axis=1)  # [N, num_rest, 3]
        colors = np.concatenate([features_dc[:, None, :], features_rest], axis=1)
    else:
        colors = features_dc[:, None, :]

    sh_degree = int(math.sqrt(colors.shape[1]) - 1)

    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "sh_degree": sh_degree,
    }


def transform_gaussians_hot3d_to_grab(
    means: np.ndarray,
    quats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply HOT3D -> GRAB coordinate transform to Gaussian parameters.

    Args:
        means: Gaussian positions [N, 3]
        quats: Gaussian quaternions [N, 4] in wxyz format

    Returns:
        Transformed (means, quats)
    """
    R, q_transform = get_hot3d_to_grab_transform()

    # Transform positions
    means_transformed = means @ R.T

    # Transform quaternions: q_new = q_transform * q_old
    quats_transformed = quaternion_multiply(q_transform, quats)

    return means_transformed, quats_transformed


def transform_gaussians_yup_to_zup(
    means: np.ndarray,
    quats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Y-up to Z-up coordinate transform to Gaussian parameters.

    Used for PLY files exported from SuperSplat or other Y-up coordinate viewers.

    Args:
        means: Gaussian positions [N, 3]
        quats: Gaussian quaternions [N, 4] in wxyz format

    Returns:
        Transformed (means, quats)
    """
    R, q_transform = get_yup_to_zup_transform()

    # Transform positions
    means_transformed = means @ R.T

    # Transform quaternions: q_new = q_transform * q_old
    quats_transformed = quaternion_multiply(q_transform, quats)

    return means_transformed, quats_transformed


def get_gaussian_ply_path(
    seq_name: str,
    scene_data_root: str = SCENE_DATA_ROOT,
    prefer_downsampled: bool = True,
) -> Path:
    """Auto-detect Gaussian PLY path for a sequence.

    Args:
        seq_name: Sequence name (e.g., 'P0001_10a27bf7_cellphone_000')
        scene_data_root: Root directory for scene data
        prefer_downsampled: If True, prefer smaller PLY files for faster loading

    Returns:
        Path to the PLY file
    """
    recording_id = get_recording_id_from_seq_name(seq_name)
    base_dir = Path(scene_data_root) / recording_id / 'gaussian_generation' / 'point_cloud' / 'iteration_30000'

    if prefer_downsampled:
        # Try downsampled versions first
        for suffix in ['_50000.ply', '_10000.ply']:
            downsampled = base_dir / f'point_cloud{suffix}'
            if downsampled.exists():
                return downsampled

    # Fall back to full PLY
    full_ply = base_dir / 'point_cloud.ply'
    if full_ply.exists():
        return full_ply

    raise FileNotFoundError(f"No Gaussian PLY found in {base_dir}")


def load_gaussian_splats(
    ply_path: str,
    device: str = "cuda:0",
    max_splats: Optional[int] = None,
) -> GaussianSplatData:
    """Load Gaussian splats from PLY file to GPU tensors.

    Args:
        ply_path: Path to PLY file
        device: Target device (e.g., 'cuda:0')
        max_splats: Maximum number of splats to load

    Returns:
        GaussianSplatData with all parameters on device
    """
    data = load_gaussian_ply(ply_path, max_splats)

    # Convert to tensors
    means = torch.from_numpy(data["means"]).to(device)
    quats = torch.from_numpy(data["quats"]).to(device)
    scales = torch.from_numpy(data["scales"]).to(device)
    opacities = torch.from_numpy(data["opacities"]).to(device)
    colors = torch.from_numpy(data["colors"]).to(device)

    # Normalize quaternions
    quats = quats / quats.norm(dim=-1, keepdim=True)

    # Apply activations (stored as raw values in PLY)
    scales = torch.exp(scales)
    opacities = torch.sigmoid(opacities)

    return GaussianSplatData(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        sh_degree=data["sh_degree"],
    )


def load_gaussian_splats_aligned(
    seq_name: str,
    scene_data_root: str = SCENE_DATA_ROOT,
    anchors_root: str = ANCHORS_ROOT,
    device: str = "cuda:0",
    max_splats: Optional[int] = 500000,
    gaussian_ply_path: Optional[str] = None,
    apply_transform: bool = True,
    apply_anchor: bool = True,
    yup_to_zup: bool = False,
) -> GaussianSplatData:
    """Load Gaussian splats with coordinate transform and anchor centering.

    This is the main entry point for loading Gaussians for visualization.
    It handles:
    1. Loading PLY file (auto-detect if path not provided)
    2. Optional Y-up to Z-up pre-transform (for SuperSplat exports)
    3. HOT3D -> GRAB coordinate transform
    4. Anchor centering (same as point cloud visualization)

    Args:
        seq_name: Sequence name (e.g., 'P0001_10a27bf7_cellphone_000')
        scene_data_root: Root directory for scene data
        anchors_root: Root directory for anchor files
        device: Target device
        max_splats: Maximum splats to load (None for all)
        gaussian_ply_path: Explicit PLY path (auto-detect if None)
        apply_transform: Apply HOT3D -> GRAB coordinate transform
        apply_anchor: Apply anchor centering
        yup_to_zup: Apply Y-up to Z-up pre-transform (for SuperSplat exports)

    Returns:
        GaussianSplatData ready for rendering
    """
    # Get PLY path
    if gaussian_ply_path is None:
        ply_path = get_gaussian_ply_path(seq_name, scene_data_root)
    else:
        ply_path = Path(gaussian_ply_path)

    print(f"Loading Gaussians from: {ply_path}")

    # Load raw data
    data = load_gaussian_ply(str(ply_path), max_splats)
    means = data["means"]
    quats = data["quats"]

    # Apply Y-up to Z-up pre-transform if needed (for SuperSplat exports)
    if yup_to_zup:
        print("Applying Y-up to Z-up coordinate transform")
        means, quats = transform_gaussians_yup_to_zup(means, quats)

    # Apply coordinate transform
    if apply_transform:
        print("Applying HOT3D -> GRAB coordinate transform")
        means, quats = transform_gaussians_hot3d_to_grab(means, quats)

    # Apply anchor centering
    if apply_anchor:
        try:
            anchor = load_anchor(seq_name, anchors_root)
            if anchor is not None:
                print(f"Applying anchor centering: {anchor}")
                means = means - anchor
            else:
                print("Warning: No anchor found, scene may not be aligned")
        except Exception as e:
            print(f"Warning: Could not load anchor - {e}")

    # Convert to tensors on device
    means = torch.from_numpy(means).to(device)
    quats = torch.from_numpy(quats).to(device)
    scales = torch.from_numpy(data["scales"]).to(device)
    opacities = torch.from_numpy(data["opacities"]).to(device)
    colors = torch.from_numpy(data["colors"]).to(device)

    # Normalize and activate
    quats = quats / quats.norm(dim=-1, keepdim=True)
    scales = torch.exp(scales)
    opacities = torch.sigmoid(opacities)

    print(f"Loaded {means.shape[0]} Gaussians (SH degree: {data['sh_degree']})")

    return GaussianSplatData(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        sh_degree=data["sh_degree"],
    )
