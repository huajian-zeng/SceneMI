"""Pre-compute local (anchor-centered) scene point clouds for faster training.

This script creates pre-processed scene data with trajectory-aware filtering:
1. For each scene, load raw HOT3D hand/object trajectories (world coordinates)
2. Filter scene points within a radius of any trajectory point
3. Randomly sample from filtered points
4. Apply anchor centering per interaction
5. (Optional) Generate occupancy grid for ViT-based global scene encoding (SceneMI style)

Usage:
    python -m prepare.precompute_local_scenes \
        --raw_root /mnt/ssd/DataSpace/Public/hot3d_data \
        --scene_data_root /mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed \
        --data_root dataset/HOT3D_HANDS \
        --num_points 5000 \
        --filter_radius 0.5 \
        --use_fp16 \
        --generate_occ_map

After preprocessing, add --use_precomputed_local_scenes to training command.
For occupancy maps, add --use_scene_global to training command.
"""

import argparse
import json
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

from plyfile import PlyData

# Add hot3d to path (same as preprocess_hot3d.py)
HOT3D_PATH = Path('/home/huajianzeng/project/scene/reference_project/hot3d/hot3d')
sys.path.insert(0, str(HOT3D_PATH))

from dataset_api import Hot3dDataProvider
from data_loaders.loader_object_library import load_object_library
from data_loaders.loader_hand_poses import Handedness
from data_loaders.mano_layer import MANOHandModel
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions

# Coordinate transform to align with motion data (same as in process_hot3d_dataset.py)
COORD_TRANSFORM = np.array([
    [0, -1, 0],
    [1, 0, 0],
    [0, 0, 1]
], dtype=np.float32)


def transform_position(pos: np.ndarray) -> np.ndarray:
    """Transform position(s) by the coordinate transformation matrix."""
    if pos.ndim == 1:
        return COORD_TRANSFORM @ pos
    elif pos.ndim == 2:
        return pos @ COORD_TRANSFORM.T
    else:
        raise ValueError(f"Unsupported position shape: {pos.shape}")


def load_anchor(anchor_dir: Path, data_id: str) -> Optional[np.ndarray]:
    """Load anchor position for a specific interaction."""
    anchor_path = anchor_dir / f'{data_id}.npy'
    if anchor_path.exists():
        return np.load(str(anchor_path)).astype(np.float32)
    return None


def load_annotations(annotation_path: Path) -> Dict:
    """Load preprocessed annotations."""
    annotations_dir = annotation_path / 'annotations'
    json_files = [f for f in annotations_dir.glob('*.json') if not f.name.endswith('.bak')]
    if not json_files:
        return None
    with open(json_files[0], 'r') as f:
        return json.load(f)


def load_raw_scene(scene_path: Path, downsample: int = 0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load raw scene point cloud and features.

    Returns:
        xyz: [N, 3] point positions (with COORD_TRANSFORM applied)
        features: [N, 768] language features
    """
    if downsample > 0:
        ply_path = scene_path / 'gaussian_generation' / 'point_cloud' / 'iteration_30000' / f'point_cloud_{downsample}.ply'
        feat_path = scene_path / 'scene_features' / 'point_cloud' / f'pred_langfeat_{downsample}.npy'
    else:
        ply_path = scene_path / 'gaussian_generation' / 'point_cloud' / 'iteration_30000' / 'point_cloud.ply'
        feat_path = scene_path / 'scene_features' / 'point_cloud' / 'pred_langfeat.npy'

    if not ply_path.exists() or not feat_path.exists():
        return None, None

    # Load point cloud
    plydata = PlyData.read(str(ply_path))
    xyz = np.stack([
        np.asarray(plydata['vertex']['x']),
        np.asarray(plydata['vertex']['y']),
        np.asarray(plydata['vertex']['z'])
    ], axis=-1).astype(np.float32)

    # Load features
    features = np.load(str(feat_path)).astype(np.float32)

    # Verify shapes
    if xyz.shape[0] != features.shape[0]:
        min_n = min(xyz.shape[0], features.shape[0])
        xyz = xyz[:min_n]
        features = features[:min_n]

    # Apply coordinate transform to match motion data
    xyz = xyz @ COORD_TRANSFORM.T

    return xyz, features


def get_trajectory_from_hot3d(
    data_provider,  # Hot3dDataProvider
    interaction: Dict,
    source_fps: float = 30.0,
    target_fps: float = 20.0,
) -> np.ndarray:
    """Extract trajectory points from HOT3D data provider.

    Returns:
        positions: [N, 3] array of all trajectory points in transformed world coordinates
    """
    object_id = interaction['object_id']
    start_ts = interaction['start_timestamp_ns']
    end_ts = interaction['end_timestamp_ns']

    device_provider = data_provider.device_data_provider
    all_timestamps = device_provider.get_sequence_timestamps()

    valid_ts = [ts for ts in all_timestamps if start_ts <= ts <= end_ts]
    step = max(1, int(round(source_fps / target_fps)))
    valid_ts = valid_ts[::step]

    if len(valid_ts) < 2:
        return np.zeros((0, 3), dtype=np.float32)

    all_positions = []

    for ts in valid_ts:
        # Get hand positions
        mano_provider = data_provider.mano_hand_data_provider
        if mano_provider is not None:
            hand_data_dt = mano_provider.get_pose_at_timestamp(
                timestamp_ns=ts,
                time_query_options=TimeQueryOptions.CLOSEST,
                time_domain=TimeDomain.TIME_CODE
            )
            if hand_data_dt is not None:
                hand_collection = hand_data_dt.pose3d_collection
                # Left hand
                if Handedness.Left in hand_collection.poses:
                    hand_pose = hand_collection.poses[Handedness.Left]
                    if hand_pose.wrist_pose is not None:
                        wrist_mat = hand_pose.wrist_pose.to_matrix()
                        wrist_pos = np.array(wrist_mat[:3, 3], dtype=np.float32)
                        wrist_pos = transform_position(wrist_pos)
                        all_positions.append(wrist_pos)
                # Right hand
                if Handedness.Right in hand_collection.poses:
                    hand_pose = hand_collection.poses[Handedness.Right]
                    if hand_pose.wrist_pose is not None:
                        wrist_mat = hand_pose.wrist_pose.to_matrix()
                        wrist_pos = np.array(wrist_mat[:3, 3], dtype=np.float32)
                        wrist_pos = transform_position(wrist_pos)
                        all_positions.append(wrist_pos)

        # Get object position
        pose_provider = data_provider.object_pose_data_provider
        coll_dt = pose_provider.get_pose_at_timestamp(
            timestamp_ns=ts,
            time_query_options=TimeQueryOptions.CLOSEST,
            time_domain=TimeDomain.TIME_CODE
        )
        if coll_dt is not None:
            coll = coll_dt.pose3d_collection
            if object_id in coll.poses:
                se3 = coll.poses[object_id].T_world_object
                if se3 is not None:
                    obj_pos = np.asarray(se3.translation()).reshape(-1).astype(np.float32)
                    obj_pos = transform_position(obj_pos)
                    all_positions.append(obj_pos)

    if len(all_positions) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    return np.stack(all_positions, axis=0)


def filter_points_by_trajectory(
    xyz: np.ndarray,
    features: np.ndarray,
    trajectory_points: np.ndarray,
    radius: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter scene points that are within radius of any trajectory point.

    Uses KDTree for efficient nearest neighbor queries.

    Returns:
        filtered_xyz: [M, 3] filtered points
        filtered_features: [M, 768] filtered features
        mask: [N] boolean mask of selected points
    """
    from scipy.spatial import cKDTree

    N = xyz.shape[0]
    T = trajectory_points.shape[0]

    if T == 0:
        return xyz, features, np.ones(N, dtype=bool)

    # Build KDTree from trajectory points (much smaller set)
    tree = cKDTree(trajectory_points)

    # Query all scene points for nearest trajectory point
    distances, _ = tree.query(xyz, k=1, workers=-1)

    # Create mask for points within radius
    mask = distances < radius

    filtered_xyz = xyz[mask]
    filtered_features = features[mask]

    return filtered_xyz, filtered_features, mask


def voxelize_point_cloud(
    xyz: np.ndarray,
    grid_res_xy: int = 48,
    grid_res_z: int = 24,
    grid_range_xy: float = 2.0,
    grid_range_z_min: float = -0.5,
    grid_range_z_max: float = 1.5,
    min_points_per_voxel: int = 1,
) -> np.ndarray:
    """Convert point cloud to occupancy grid (SceneMI style).

    Creates a 3D occupancy grid where each voxel is marked as occupied
    if there are at least min_points_per_voxel points within it.

    Args:
        xyz: [N, 3] point cloud coordinates (anchor-centered)
        grid_res_xy: Resolution in X and Y dimensions (default: 48)
        grid_res_z: Resolution in Z (height) dimension (default: 24)
        grid_range_xy: Range in X/Y: [-grid_range_xy, grid_range_xy] (default: 2.0m)
        grid_range_z_min: Min Z range (default: -0.5m, below table)
        grid_range_z_max: Max Z range (default: 1.5m, above table)
        min_points_per_voxel: Minimum points required to mark voxel as occupied (default: 1)
                              Higher values filter out noise from egocentric video point clouds.
                              Recommended: 3-5 for noisy point clouds.

    Returns:
        occ_map: [grid_res_z, grid_res_xy, grid_res_xy] occupancy grid
                 Shape follows SceneMI convention: [Z, Y, X] -> [C, H, W] for ViT

    Note:
        - SceneMI uses [48, 24, 48] (X, Y, Z) then permutes to [24, 48, 48] (Z, X, Y)
        - We use Z as channels (height layers), XY as spatial dimensions
        - This allows using 2D ViT with Z-slices as input channels
    """
    # Filter out padding points (zeros)
    valid_mask = np.abs(xyz).sum(axis=-1) > 1e-6
    xyz_valid = xyz[valid_mask]

    if xyz_valid.shape[0] == 0:
        # Return empty occupancy grid
        return np.zeros((grid_res_z, grid_res_xy, grid_res_xy), dtype=np.float32)

    # Normalize coordinates to [0, 1]
    x_norm = (xyz_valid[:, 0] + grid_range_xy) / (2 * grid_range_xy)
    y_norm = (xyz_valid[:, 1] + grid_range_xy) / (2 * grid_range_xy)
    z_norm = (xyz_valid[:, 2] - grid_range_z_min) / (grid_range_z_max - grid_range_z_min)

    # Convert to grid indices
    ix = (x_norm * grid_res_xy).astype(np.int32)
    iy = (y_norm * grid_res_xy).astype(np.int32)
    iz = (z_norm * grid_res_z).astype(np.int32)

    # Clamp to valid range
    ix = np.clip(ix, 0, grid_res_xy - 1)
    iy = np.clip(iy, 0, grid_res_xy - 1)
    iz = np.clip(iz, 0, grid_res_z - 1)

    # Create occupancy grid [Z, Y, X] - Z as channels for ViT
    occ_map = np.zeros((grid_res_z, grid_res_xy, grid_res_xy), dtype=np.float32)

    if min_points_per_voxel <= 1:
        # Simple case: mark occupied if any point falls in voxel
        occ_map[iz, iy, ix] = 1.0
    else:
        # Density-based filtering: count points per voxel
        # Use np.add.at for counting (handles duplicate indices)
        np.add.at(occ_map, (iz, iy, ix), 1.0)
        # Threshold: only mark as occupied if >= min_points
        occ_map = (occ_map >= min_points_per_voxel).astype(np.float32)

    return occ_map


def process_scene(
    seq_name: str,
    data_ids: List[str],
    raw_root: Path,
    scene_data_root: Path,
    annotation_root: Path,
    anchor_dir: Path,
    output_dir: Path,
    num_points: int,
    filter_radius: float,
    use_fp16: bool,
    scene_downsample: int,
    object_library,
    mano_hand_model,
    generate_occ_map: bool = False,
    occ_output_dir: Optional[Path] = None,
    grid_res_xy: int = 48,
    grid_res_z: int = 24,
    grid_range_xy: float = 2.0,
    grid_range_z_min: float = -0.5,
    grid_range_z_max: float = 1.5,
    min_points_per_voxel: int = 1,
) -> Dict[str, str]:
    """Process all interactions in a scene.

    For each interaction:
    1. Load its trajectory from HOT3D
    2. Filter scene points within radius of that trajectory
    3. Sample and apply anchor centering
    4. (Optional) Generate occupancy grid for ViT-based scene encoding
    """
    results = {}

    # Load raw scene
    scene_path = scene_data_root / seq_name
    xyz, features = load_raw_scene(scene_path, scene_downsample)
    if xyz is None:
        for data_id in data_ids:
            results[data_id] = f"Failed: scene not found for {seq_name}"
        return results

    print(f"  Scene {seq_name}: {xyz.shape[0]} points")

    # Load annotations
    annotation_path = annotation_root / seq_name
    annotations = load_annotations(annotation_path)
    if annotations is None:
        for data_id in data_ids:
            results[data_id] = f"Failed: annotations not found for {seq_name}"
        return results

    # Build interaction_id to interaction mapping
    interaction_map = {}
    for interaction in annotations.get('interactions', []):
        interaction_id = interaction['interaction_id']
        interaction_map[interaction_id] = interaction

    # Initialize HOT3D data provider
    raw_path = raw_root / seq_name
    if not raw_path.exists():
        for data_id in data_ids:
            results[data_id] = f"Failed: raw data not found for {seq_name}"
        return results

    try:
        data_provider = Hot3dDataProvider(
            sequence_folder=str(raw_path),
            object_library=object_library,
            mano_hand_model=mano_hand_model,
            fail_on_missing_data=False,
        )
    except Exception as e:
        for data_id in data_ids:
            results[data_id] = f"Failed: data provider error: {e}"
        return results

    # Process each interaction separately
    for data_id in data_ids:
        output_path = output_dir / f'{data_id}.npz'
        occ_output_path = occ_output_dir / f'{data_id}.npy' if (generate_occ_map and occ_output_dir) else None

        # Check what needs to be generated
        need_local_scene = not output_path.exists()
        need_occ_map = occ_output_path is not None and not occ_output_path.exists()

        # Skip if both already exist
        if not need_local_scene and not need_occ_map:
            results[data_id] = "Skipped: exists"
            continue

        # Parse interaction_id from data_id (e.g., P0001_abc123_object_000 -> object_000)
        parts = data_id.split('_')
        if len(parts) >= 4:
            interaction_id = '_'.join(parts[2:])
        else:
            results[data_id] = f"Failed: invalid data_id format"
            continue

        if interaction_id not in interaction_map:
            results[data_id] = f"Failed: interaction not found in annotations"
            continue

        anchor = load_anchor(anchor_dir, data_id)
        if anchor is None:
            results[data_id] = f"Failed: anchor not found"
            continue

        interaction = interaction_map[interaction_id]

        # Get trajectory from HOT3D for THIS interaction only
        try:
            traj_points = get_trajectory_from_hot3d(data_provider, interaction)
        except Exception as e:
            results[data_id] = f"Failed: trajectory extraction error: {e}"
            continue

        if traj_points.shape[0] == 0:
            results[data_id] = f"Failed: no trajectory points extracted"
            continue

        # Filter scene points by THIS interaction's trajectory
        filtered_xyz, filtered_features, mask = filter_points_by_trajectory(
            xyz, features, traj_points, radius=filter_radius
        )
        print(f"    {data_id}: {traj_points.shape[0]} traj pts -> {filtered_xyz.shape[0]} filtered pts")

        if filtered_xyz.shape[0] == 0:
            results[data_id] = f"Failed: no points within {filter_radius}m of trajectory"
            continue

        # Sample points if needed
        n_filtered = filtered_xyz.shape[0]
        if n_filtered > num_points:
            indices = np.random.choice(n_filtered, num_points, replace=False)
            sampled_xyz = filtered_xyz[indices]
            sampled_features = filtered_features[indices]
        elif n_filtered < num_points:
            # Pad with zeros if not enough points
            pad_n = num_points - n_filtered
            sampled_xyz = np.concatenate([
                filtered_xyz,
                np.zeros((pad_n, 3), dtype=np.float32)
            ], axis=0)
            sampled_features = np.concatenate([
                filtered_features,
                np.zeros((pad_n, filtered_features.shape[1]), dtype=np.float32)
            ], axis=0)
        else:
            sampled_xyz = filtered_xyz.copy()
            sampled_features = filtered_features.copy()

        # Apply anchor centering (final step)
        xyz_centered = sampled_xyz - anchor

        # Save point cloud (only if needed)
        if need_local_scene:
            if use_fp16:
                np.savez_compressed(
                    output_path,
                    xyz=xyz_centered.astype(np.float32),
                    features=sampled_features.astype(np.float16)
                )
            else:
                np.savez_compressed(
                    output_path,
                    xyz=xyz_centered.astype(np.float32),
                    features=sampled_features.astype(np.float32)
                )

        # Generate and save occupancy map (SceneMI style, only if needed)
        if need_occ_map:
            # Use the full filtered points for better occupancy coverage
            # (not the downsampled version)
            filtered_xyz_centered = filtered_xyz - anchor
            occ_map = voxelize_point_cloud(
                filtered_xyz_centered,
                grid_res_xy=grid_res_xy,
                grid_res_z=grid_res_z,
                grid_range_xy=grid_range_xy,
                grid_range_z_min=grid_range_z_min,
                grid_range_z_max=grid_range_z_max,
                min_points_per_voxel=min_points_per_voxel,
            )
            # Normalize to [-1, 1] like SceneMI
            occ_map_normalized = occ_map * 2.0 - 1.0
            np.save(occ_output_path, occ_map_normalized.astype(np.float32))

        results[data_id] = "Processed"

    return results


def main():
    parser = argparse.ArgumentParser(description="Pre-compute local scene point clouds with trajectory filtering")
    parser.add_argument('--raw_root', type=str, default='/mnt/ssd/DataSpace/Public/hot3d_data',
                        help='Root directory of raw HOT3D data')
    parser.add_argument('--scene_data_root', type=str, required=True,
                        help='Root directory of HOT3D preprocessed data (with gaussian_generation)')
    parser.add_argument('--annotation_root', type=str, default=None,
                        help='Root directory of annotations (default: same as scene_data_root)')
    parser.add_argument('--data_root', type=str, default='dataset/HOT3D_HANDS',
                        help='Root directory containing anchors and splits')
    parser.add_argument('--assets_dir', type=str, default='/mnt/ssd/DataSpace/Public/hot3d_data/assets',
                        help='Path to HOT3D object assets')
    parser.add_argument('--mano_root', type=str, default='../aitviewer/data/smplx/mano',
                        help='MANO model root directory')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: data_root/local_scenes_<num_points>)')
    parser.add_argument('--num_points', type=int, default=5000,
                        help='Number of scene points to sample per interaction')
    parser.add_argument('--filter_radius', type=float, default=0.5,
                        help='Filter radius in meters (keep points within this distance of trajectory)')
    parser.add_argument('--scene_downsample', type=int, default=0,
                        help='Use pre-downsampled scene files (0 = use original)')
    parser.add_argument('--use_fp16', action='store_true',
                        help='Save features as float16 to reduce file size')
    parser.add_argument('--max_sequences', type=int, default=0,
                        help='Maximum number of sequences to process (0 = all)')
    # Occupancy map generation options (SceneMI style)
    parser.add_argument('--generate_occ_map', action='store_true',
                        help='Generate occupancy maps for ViT-based global scene encoding')
    parser.add_argument('--occ_output_dir', type=str, default=None,
                        help='Output directory for occupancy maps (default: data_root/occ_maps_<res>)')
    parser.add_argument('--grid_res_xy', type=int, default=48,
                        help='Occupancy grid resolution in X/Y (default: 48)')
    parser.add_argument('--grid_res_z', type=int, default=24,
                        help='Occupancy grid resolution in Z/height (default: 24)')
    parser.add_argument('--grid_range_xy', type=float, default=2.0,
                        help='Occupancy grid range in X/Y: [-range, range] meters (default: 2.0)')
    parser.add_argument('--grid_range_z_min', type=float, default=-0.5,
                        help='Occupancy grid min Z range in meters (default: -0.5)')
    parser.add_argument('--grid_range_z_max', type=float, default=1.5,
                        help='Occupancy grid max Z range in meters (default: 1.5)')
    parser.add_argument('--min_points_per_voxel', type=int, default=200,
                        help='Minimum points per voxel to mark as occupied (default: 3). '
                             'Higher values filter out noise from egocentric video point clouds.')
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    scene_data_root = Path(args.scene_data_root)
    annotation_root = Path(args.annotation_root) if args.annotation_root else scene_data_root
    data_root = Path(args.data_root)
    anchor_dir = data_root / 'anchors'

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = data_root / f'local_scenes_{args.num_points}'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Occupancy map output directory
    occ_output_dir = None
    if args.generate_occ_map:
        if args.occ_output_dir:
            occ_output_dir = Path(args.occ_output_dir)
        else:
            occ_output_dir = data_root / f'occ_maps_{args.grid_res_xy}x{args.grid_res_z}'
        occ_output_dir.mkdir(parents=True, exist_ok=True)

    # Load MANO model and object library
    print("Loading MANO model...")
    mano_root = Path(args.mano_root).resolve()
    mano_hand_model = MANOHandModel(str(mano_root), joint_mapper=None)

    print("Loading object library...")
    object_library = load_object_library(args.assets_dir)

    # Collect all data_ids and group by seq_name
    all_data_ids = set()
    for split_file in ['train_objects_unseen.txt', 'val_objects_unseen.txt', 'test_objects_unseen.txt',
                       'train.txt', 'val.txt', 'test.txt']:
        split_path = data_root / split_file
        if split_path.exists():
            with open(split_path, 'r') as f:
                for line in f:
                    data_id = line.strip()
                    if data_id:
                        all_data_ids.add(data_id)

    # Group by seq_name (first two parts of data_id)
    seq_to_data_ids: Dict[str, List[str]] = defaultdict(list)
    for data_id in all_data_ids:
        parts = data_id.split('_')
        if len(parts) >= 2:
            seq_name = f"{parts[0]}_{parts[1]}"
            seq_to_data_ids[seq_name].append(data_id)

    print(f"Found {len(all_data_ids)} data_ids across {len(seq_to_data_ids)} scenes")
    print(f"Output directory: {output_dir}")
    print(f"Filter radius: {args.filter_radius}m")
    print(f"Target points per interaction: {args.num_points}")
    print(f"Using {'fp16' if args.use_fp16 else 'fp32'} for features")
    if args.generate_occ_map:
        print(f"Generating occupancy maps: {occ_output_dir}")
        print(f"  Grid resolution: {args.grid_res_xy}x{args.grid_res_xy}x{args.grid_res_z} (XY x Z)")
        print(f"  Grid range XY: [-{args.grid_range_xy}m, {args.grid_range_xy}m]")
        print(f"  Grid range Z: [{args.grid_range_z_min}m, {args.grid_range_z_max}m]")
        print(f"  Min points per voxel: {args.min_points_per_voxel} (noise filtering)")
    print()

    # Process each scene
    all_results = {}
    seq_names = sorted(seq_to_data_ids.keys())
    if args.max_sequences > 0:
        seq_names = seq_names[:args.max_sequences]
        print(f"Processing only first {args.max_sequences} sequences")
    for seq_name in tqdm(seq_names, desc="Processing scenes"):
        data_ids = seq_to_data_ids[seq_name]
        results = process_scene(
            seq_name=seq_name,
            data_ids=data_ids,
            raw_root=raw_root,
            scene_data_root=scene_data_root,
            annotation_root=annotation_root,
            anchor_dir=anchor_dir,
            output_dir=output_dir,
            num_points=args.num_points,
            filter_radius=args.filter_radius,
            use_fp16=args.use_fp16,
            scene_downsample=args.scene_downsample,
            object_library=object_library,
            mano_hand_model=mano_hand_model,
            # Occupancy map generation
            generate_occ_map=args.generate_occ_map,
            occ_output_dir=occ_output_dir,
            grid_res_xy=args.grid_res_xy,
            grid_res_z=args.grid_res_z,
            grid_range_xy=args.grid_range_xy,
            grid_range_z_min=args.grid_range_z_min,
            grid_range_z_max=args.grid_range_z_max,
            min_points_per_voxel=args.min_points_per_voxel,
        )
        all_results.update(results)

    # Summary
    processed = sum(1 for r in all_results.values() if r == "Processed")
    skipped = sum(1 for r in all_results.values() if r.startswith("Skipped"))
    failed = sum(1 for r in all_results.values() if r.startswith("Failed"))

    print(f"\nSummary:")
    print(f"  Processed: {processed}")
    print(f"  Skipped: {skipped}")
    print(f"  Failed: {failed}")

    # Print failed items
    failed_items = [(k, v) for k, v in all_results.items() if v.startswith("Failed")]
    if failed_items:
        print(f"\nFailed items:")
        for data_id, reason in failed_items[:20]:
            print(f"  {data_id}: {reason}")
        if len(failed_items) > 20:
            print(f"  ... and {len(failed_items) - 20} more")


if __name__ == '__main__':
    main()
