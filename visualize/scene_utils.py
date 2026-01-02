"""Scene point cloud loading and PCA coloring utilities for HOT3D visualization."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    from plyfile import PlyData
    HAS_PLYFILE = True
except ImportError:
    HAS_PLYFILE = False

try:
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

SCENE_DATA_ROOT = '/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed'
ANCHORS_ROOT = 'dataset/HOT3D_HANDS/anchors'


def load_anchor(seq_name: str, anchors_root: str = ANCHORS_ROOT) -> Optional[np.ndarray]:
    """Load anchor position for a HOT3D sequence.

    The anchor is the object position at the transition point, used to center
    the motion data. Scene point cloud must be centered with the same anchor.

    Args:
        seq_name: Full sequence name (e.g., 'P0001_10a27bf7_cellphone_000')
        anchors_root: Root directory for anchor files

    Returns:
        anchor: [3,] position array, or None if not found
    """
    anchor_path = Path(anchors_root) / f'{seq_name}.npy'
    if anchor_path.exists():
        return np.load(str(anchor_path)).astype(np.float32)
    return None


def compute_pca_colors(
    features: np.ndarray,
    n_components: int = 3,
    pca_params: Optional[dict] = None,
) -> np.ndarray:
    """Compute PCA-based RGB colors for point cloud features.

    Args:
        features: [N, D] feature array (D=768 for langfeat)
        n_components: Number of PCA components (3 for RGB)
        pca_params: Optional pre-computed PCA parameters {mean, components}

    Returns:
        colors: [N, 3] RGB colors in range [0, 1]
    """
    if not HAS_SKLEARN:
        raise ImportError("scikit-learn is required for PCA. Install with: pip install scikit-learn")

    if pca_params is not None:
        # Use pre-computed PCA
        features_centered = features - pca_params['mean']
        pca_features = features_centered @ pca_params['components'].T
    else:
        # Fit PCA on current features
        features_normalized = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
        pca = PCA(n_components=n_components)
        pca_features = pca.fit_transform(features_normalized)

    # Normalize to [0, 1] for RGB
    pca_min = pca_features.min(axis=0, keepdims=True)
    pca_max = pca_features.max(axis=0, keepdims=True)
    colors = (pca_features - pca_min) / (pca_max - pca_min + 1e-8)

    return colors.astype(np.float32)


def load_scene_points(
    recording_id: str,
    scene_data_root: str = SCENE_DATA_ROOT,
    max_points: int = 50000,
    pca_params: Optional[dict] = None,
    return_features: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load scene point cloud and compute PCA colors.

    Args:
        recording_id: Recording ID (e.g., 'P0001_10a27bf7')
        scene_data_root: Root directory for scene data
        max_points: Maximum number of points to load
        pca_params: Optional pre-computed PCA parameters
        return_features: If True, also return raw features

    Returns:
        points: [N, 3] XYZ coordinates
        colors: [N, 3] RGB colors from PCA (range [0, 1])
        features (optional): [N, 768] raw features if return_features=True
    """
    if not HAS_PLYFILE:
        raise ImportError("plyfile is required. Install with: pip install plyfile")

    seq_path = Path(scene_data_root) / recording_id

    # Load point cloud
    ply_path = seq_path / 'gaussian_generation' / 'point_cloud' / 'iteration_30000' / 'point_cloud.ply'
    if not ply_path.exists():
        raise FileNotFoundError(f"Point cloud not found: {ply_path}")

    plydata = PlyData.read(str(ply_path))
    vertex = plydata['vertex']
    points = np.stack([vertex['x'], vertex['y'], vertex['z']], axis=-1).astype(np.float32)

    # Load features
    feat_path = seq_path / 'scene_features' / 'point_cloud' / 'pred_langfeat.npy'
    if not feat_path.exists():
        raise FileNotFoundError(f"Features not found: {feat_path}")

    features = np.load(str(feat_path)).astype(np.float32)

    # Verify shapes match
    if points.shape[0] != features.shape[0]:
        print(f"Warning: Point cloud ({points.shape[0]}) and features ({features.shape[0]}) size mismatch")
        min_n = min(points.shape[0], features.shape[0])
        points = points[:min_n]
        features = features[:min_n]

    # Subsample if needed
    if len(points) > max_points:
        indices = np.random.choice(len(points), max_points, replace=False)
        points = points[indices]
        features = features[indices]

    # Compute PCA colors
    colors = compute_pca_colors(features, pca_params=pca_params)

    if return_features:
        return points, colors, features
    return points, colors


def get_recording_id_from_seq_name(seq_name: str) -> str:
    """Extract recording ID from HOT3D sequence name.

    Args:
        seq_name: e.g., 'P0001_10a27bf7_cellphone_000'

    Returns:
        recording_id: e.g., 'P0001_10a27bf7'
    """
    parts = seq_name.split('_')
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return seq_name


def get_hot3d_to_grab_transform() -> np.ndarray:
    """HOT3D -> GRAB coordinate transform.

    This is the INVERSE of what was applied during preprocessing.
    Preprocessing used: (X, Y, Z) -> (-Y, X, Z) (90 deg CCW around Z)
    So we need the same transform for scene points.
    """
    # Same as COORD_TRANSFORM in process_hot3d_dataset.py
    R_z_ccw_90 = np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1],
    ], dtype=np.float32)
    return R_z_ccw_90


def load_scene_points_aligned(
    seq_name: str,
    scene_data_root: str = SCENE_DATA_ROOT,
    anchors_root: str = ANCHORS_ROOT,
    max_points: int = 50000,
    pca_params: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Load scene point cloud aligned with motion data.

    This function:
    1. Loads the scene point cloud
    2. Applies the HOT3D -> GRAB coordinate transform
    3. Centers using the sequence anchor (object position at transition)

    Args:
        seq_name: Full sequence name (e.g., 'P0001_10a27bf7_cellphone_000')
        scene_data_root: Root directory for scene data
        anchors_root: Root directory for anchor files
        max_points: Maximum number of points to load
        pca_params: Optional pre-computed PCA parameters

    Returns:
        points: [N, 3] XYZ coordinates (transformed and centered)
        colors: [N, 3] RGB colors from PCA (range [0, 1])
        has_anchor: True if anchor was loaded and applied
    """
    # Extract recording_id from seq_name
    recording_id = get_recording_id_from_seq_name(seq_name)

    # Load scene points
    points, colors = load_scene_points(
        recording_id,
        scene_data_root=scene_data_root,
        max_points=max_points,
        pca_params=pca_params,
    )

    # Apply coordinate transform (HOT3D -> GRAB)
    transform = get_hot3d_to_grab_transform()
    points = points @ transform.T

    # Load and apply anchor centering
    anchor = load_anchor(seq_name, anchors_root=anchors_root)
    if anchor is not None:
        points = points - anchor
        return points, colors, True
    else:
        return points, colors, False
