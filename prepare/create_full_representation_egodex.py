"""
Create corrected diffh2o_representation_full for EgoDex with object tracking.

This script:
1. Loads existing diffh2o_representation_full
2. Replaces first 50 frames with corrected grasp representation
3. Computes relative pose between object and active hand at grasp moment (frame 49)
4. Tracks object trajectory after grasp (object moves with hand)
5. Detects placement by movement direction change
6. Truncates sequence at placement
7. Saves as *_corrected.npy

Placement detection:
- After grasp, hand picks up object and moves in one direction
- When movement direction reverses (angle > threshold), that's placement
- Sequence is truncated at that point

Key differences from original full representation:
- Object is NOT static after grasp
- Object follows hand using relative transform
- Sequence is truncated at placement (not end of recording)

Usage:
    python -m prepare.create_full_representation_egodex \
        --egodex_root /mnt/ssd1/huajianzeng/egodex_processed/part2 \
        --task basic_pick_place

Requirements:
    - Run postprocess_grasp_alignment.py first to get corrected grasp (*_corrected.npy)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import trimesh
from pytorch3d.transforms import (
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from tqdm import tqdm

# Import coordinate transform
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from prepare.preprocess_egodex import (
    EGODEX_TO_GRAB_TRANSFORM,
    transform_points,
)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Convert 6D rotation to 3x3 matrix."""
    return rotation_6d_to_matrix(
        torch.tensor(rot6d, dtype=torch.float32).view(-1, 6)
    ).numpy()


def matrix_to_rot6d(mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 matrix to 6D rotation."""
    return matrix_to_rotation_6d(
        torch.tensor(mat, dtype=torch.float32).view(-1, 3, 3)
    ).numpy().reshape(-1, 6)


def compute_relative_pose(
    hand_pos: np.ndarray,
    hand_rot6d: np.ndarray,
    obj_pos: np.ndarray,
    obj_rot6d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute relative pose of object w.r.t. hand.

    Returns:
        rel_pos: (3,) relative position in hand frame
        rel_rot: (3, 3) relative rotation matrix
    """
    hand_rot = rot6d_to_matrix(hand_rot6d)[0]  # (3, 3)
    obj_rot = rot6d_to_matrix(obj_rot6d)[0]  # (3, 3)

    # Relative position in hand frame
    pos_diff = obj_pos - hand_pos
    rel_pos = hand_rot.T @ pos_diff

    # Relative rotation: R_rel = R_hand^T @ R_obj
    rel_rot = hand_rot.T @ obj_rot

    return rel_pos, rel_rot


def apply_relative_pose(
    hand_pos: np.ndarray,
    hand_rot6d: np.ndarray,
    rel_pos: np.ndarray,
    rel_rot: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply relative pose to get object pose from hand pose.

    Returns:
        obj_pos: (3,) object position in world frame
        obj_rot6d: (6,) object rotation in 6D representation
    """
    hand_rot = rot6d_to_matrix(hand_rot6d)[0]  # (3, 3)

    # Object position in world frame
    obj_pos = hand_pos + hand_rot @ rel_pos

    # Object rotation in world frame: R_obj = R_hand @ R_rel
    obj_rot = hand_rot @ rel_rot

    obj_rot6d = matrix_to_rot6d(obj_rot)[0]

    return obj_pos, obj_rot6d


def determine_active_hand(grasp_data: np.ndarray) -> bool:
    """
    Determine which hand is grasping based on displacement during grasp.

    Returns:
        is_right: True if right hand is active
    """
    # Compare hand displacements during grasp sequence
    left_transl = grasp_data[:, 0:3]
    right_transl = grasp_data[:, 3:6]

    left_disp = np.sum(np.linalg.norm(np.diff(left_transl, axis=0), axis=1))
    right_disp = np.sum(np.linalg.norm(np.diff(right_transl, axis=0), axis=1))

    return right_disp > left_disp


def compute_object_sdf_tracked(
    left_joints_pos: np.ndarray,
    right_joints_pos: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    obj_positions: np.ndarray,
    obj_rotations: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute SDF from hand joints to moving object.

    Args:
        left_joints_pos: (T, 21, 3) left hand joint positions
        right_joints_pos: (T, 21, 3) right hand joint positions
        obj_mesh: Object mesh centered at origin
        obj_positions: (T, 3) object positions
        obj_rotations: (T, 3, 3) object rotation matrices

    Returns:
        sdf_left: (T, 21) unsigned distances for left hand
        sdf_right: (T, 21) unsigned distances for right hand
    """
    T = len(obj_positions)
    J = 21

    sdf_left = np.zeros((T, J), dtype=np.float32)
    sdf_right = np.zeros((T, J), dtype=np.float32)

    # Try Open3D for fast computation
    try:
        import open3d as o3d

        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(np.asarray(obj_mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(obj_mesh.faces, dtype=np.int64)),
        )
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)

        for t in range(T):
            # Transform joints to object frame
            left_obj = (left_joints_pos[t] - obj_positions[t]) @ obj_rotations[t].T
            right_obj = (right_joints_pos[t] - obj_positions[t]) @ obj_rotations[t].T

            d_left = scene.compute_distance(o3d.core.Tensor(left_obj.astype(np.float32)))
            d_right = scene.compute_distance(o3d.core.Tensor(right_obj.astype(np.float32)))

            sdf_left[t] = d_left.numpy()
            sdf_right[t] = d_right.numpy()

        return sdf_left, sdf_right

    except Exception:
        pass

    # Fallback to trimesh
    pq = trimesh.proximity.ProximityQuery(obj_mesh)
    for t in range(T):
        left_obj = (left_joints_pos[t] - obj_positions[t]) @ obj_rotations[t].T
        right_obj = (right_joints_pos[t] - obj_positions[t]) @ obj_rotations[t].T

        sdf_left[t] = np.abs(pq.signed_distance(left_obj.astype(np.float32)))
        sdf_right[t] = np.abs(pq.signed_distance(right_obj.astype(np.float32)))

    return sdf_left, sdf_right


def get_mano_joint_positions(
    data: np.ndarray,
    mano_root: Path,
    is_right: bool,
) -> np.ndarray:
    """
    Get MANO joint positions from representation data.

    Args:
        data: (T, 117) representation
        mano_root: Path to MANO model
        is_right: Whether to get right hand joints

    Returns:
        joints: (T, 21, 3) joint positions (16 MANO joints + 5 fingertips)
    """
    import smplx
    from scipy.spatial.transform import Rotation as R

    T = len(data)

    if is_right:
        transl = data[:, 3:6]
        pose = data[:, 36:60]
        rot6d = data[:, 60:66]
    else:
        transl = data[:, 0:3]
        pose = data[:, 6:30]
        rot6d = data[:, 30:36]

    # Convert 6D rotation to axis-angle
    rot_mats = rot6d_to_matrix(rot6d)  # (T, 3, 3)
    orient = np.array([R.from_matrix(m).as_rotvec() for m in rot_mats])  # (T, 3)

    # Suppress smplx warnings
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        mano = smplx.create(
            str(mano_root),
            model_type='mano',
            is_rhand=is_right,
            use_pca=True,
            num_pca_comps=24,
            flat_hand_mean=True,
            batch_size=T,
        )

    with torch.no_grad():
        output = mano(
            hand_pose=torch.tensor(pose, dtype=torch.float32),
            global_orient=torch.tensor(orient, dtype=torch.float32),
            transl=torch.tensor(transl, dtype=torch.float32),
        )

    joints = output.joints.numpy()  # (T, 16, 3)
    verts = output.vertices.numpy()  # (T, 778, 3)

    # Add fingertip positions from vertices
    fingertip_ids = [333, 444, 555, 672, 745]  # index, middle, pinky, ring, thumb
    fingertips = verts[:, fingertip_ids, :]  # (T, 5, 3)

    # Concatenate: 16 joints + 5 fingertips = 21 joints
    all_joints = np.concatenate([joints, fingertips], axis=1)  # (T, 21, 3)

    return all_joints


def load_object_mesh(
    mesh_dir: Path,
    category: str,
    index: str,
) -> Tuple[trimesh.Trimesh, np.ndarray]:
    """
    Load object mesh for SDF computation.

    Returns:
        mesh: Trimesh centered at origin (in GRAB coordinates)
        centroid: Original centroid position
    """
    mesh_path = mesh_dir / category / f"{index}_mesh_world.ply"

    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")

    mesh = trimesh.load(mesh_path, process=False)

    # Transform to GRAB coordinate system
    mesh.vertices = transform_points(np.asarray(mesh.vertices), EGODEX_TO_GRAB_TRANSFORM)

    centroid = mesh.centroid.copy()
    mesh.vertices = mesh.vertices - centroid

    return mesh, centroid


def detect_placement(
    positions: np.ndarray,
    window: int = 10,
    angle_thresh: float = 90.0,
    min_lift_height: float = 0.03,
    z_return_thresh: float = 0.03,
    min_displacement: float = 0.02,
) -> int:
    """
    Detect placement moment in pick-and-place motion.

    The object should:
    1. First be lifted up (Z increases by min_lift_height)
    2. Then placed down (direction reverses)
    3. Final Z should be close to starting Z (within z_return_thresh)

    Args:
        positions: (T, 3) object positions
        window: Number of frames to compute velocity direction
        angle_thresh: Angle threshold in degrees for direction reversal
        min_lift_height: Minimum Z increase to consider object has been lifted
        z_return_thresh: Maximum Z difference from start to consider as placed
        min_displacement: Minimum displacement per window to consider valid direction

    Returns:
        Frame index where placement is detected, or len(positions) if not found
    """
    T = len(positions)
    if T < 2 * window + 1:
        return T

    start_z = positions[0, 2]
    max_z = start_z
    max_z_frame = 0
    lifted = False

    # Phase 1: Detect lifting (Z increases significantly)
    for t in range(T):
        z = positions[t, 2]
        if z > max_z:
            max_z = z
            max_z_frame = t

        # Check if object has been lifted enough
        if max_z - start_z >= min_lift_height:
            lifted = True
            break

    if not lifted:
        return T  # Object was never lifted

    # Phase 2: After lifting, find when object returns to starting height
    # and direction reverses (placement moment)
    search_start = max(max_z_frame, window)

    for t in range(search_start, T - window):
        current_z = positions[t, 2]

        # Check if Z has returned close to starting height
        z_diff = abs(current_z - start_z)
        if z_diff > z_return_thresh:
            continue  # Object not yet at placement height

        # Check for direction reversal
        dir_prev = positions[t] - positions[t - window]
        dir_next = positions[t + window] - positions[t]

        norm_prev = np.linalg.norm(dir_prev)
        norm_next = np.linalg.norm(dir_next)

        if norm_prev < min_displacement or norm_next < min_displacement:
            # Low movement - could be placement
            # Check if we're close to starting height
            if z_diff <= z_return_thresh:
                return t
            continue

        # Normalize and compute angle
        dir_prev = dir_prev / norm_prev
        dir_next = dir_next / norm_next
        cos_angle = np.clip(np.dot(dir_prev, dir_next), -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))

        # Direction reversal at placement height
        if angle > angle_thresh:
            return t

    # Fallback: find frame where Z is closest to start after max_z
    best_frame = T
    best_z_diff = float('inf')
    for t in range(max_z_frame, T):
        z_diff = abs(positions[t, 2] - start_z)
        if z_diff < best_z_diff:
            best_z_diff = z_diff
            best_frame = t

    if best_z_diff <= z_return_thresh:
        return best_frame

    return T


def process_sequence(
    full_data: np.ndarray,
    grasp_data: np.ndarray,
    obj_mesh: Optional[trimesh.Trimesh],
    mano_root: Optional[Path],
    grasp_len: int = 50,
    recompute_sdf: bool = True,
    angle_thresh: float = 120.0,
) -> Tuple[np.ndarray, int]:
    """
    Process a single sequence to create corrected full representation.

    Placement detection: After grasp, the hand moves object in one direction.
    When the movement direction reverses (angle > threshold), that's placement.

    Args:
        full_data: (T, 117) original full representation
        grasp_data: (50, 117) corrected grasp representation
        obj_mesh: Object mesh centered at origin (optional, for SDF recomputation)
        mano_root: Path to MANO model (optional, for SDF recomputation)
        grasp_len: Length of grasp phase (should be 50)
        recompute_sdf: Whether to recompute SDF with tracked object
        angle_thresh: Angle threshold in degrees for detecting direction change

    Returns:
        corrected: Corrected full representation with object tracking
        placement_idx: Detected placement frame index
    """
    T_full = len(full_data)
    T_grasp = len(grasp_data)

    # Determine active hand from grasp data
    is_right = determine_active_hand(grasp_data)

    # Get object pose at grasp moment (last frame of grasp, frame 49)
    grasp_frame = T_grasp - 1
    obj_pos_grasp = grasp_data[grasp_frame, 108:111].copy()
    obj_rot6d_grasp = grasp_data[grasp_frame, 111:117].copy()

    # Get hand pose at grasp moment
    if is_right:
        hand_pos_grasp = grasp_data[grasp_frame, 3:6]
        hand_rot6d_grasp = grasp_data[grasp_frame, 60:66]
    else:
        hand_pos_grasp = grasp_data[grasp_frame, 0:3]
        hand_rot6d_grasp = grasp_data[grasp_frame, 30:36]

    # Compute relative pose at grasp
    rel_pos, rel_rot = compute_relative_pose(
        hand_pos_grasp, hand_rot6d_grasp,
        obj_pos_grasp, obj_rot6d_grasp
    )

    # Compute hand position offset for BOTH hands between grasp_data and full_data
    # This is needed because grasp_data has corrected hand alignment
    left_offset = grasp_data[grasp_frame, 0:3] - full_data[grasp_frame, 0:3]
    right_offset = grasp_data[grasp_frame, 3:6] - full_data[grasp_frame, 3:6]

    # Get grasping hand's pose (PCA) at grasp frame - to maintain during interaction
    if is_right:
        grasp_hand_pca = grasp_data[grasp_frame, 36:60].copy()  # Right hand PCA
        grasp_hand_rot6d = grasp_data[grasp_frame, 60:66].copy()  # Right hand rotation
    else:
        grasp_hand_pca = grasp_data[grasp_frame, 6:30].copy()  # Left hand PCA
        grasp_hand_rot6d = grasp_data[grasp_frame, 30:36].copy()  # Left hand rotation

    # First pass: track all object positions
    T_inter_max = T_full - T_grasp

    obj_positions_all = []
    obj_rot6ds_all = []
    obj_rotations_all = []

    for t in range(T_inter_max):
        frame_idx = T_grasp + t

        # Use active hand position with offset, keep grasp rotation for object tracking
        if is_right:
            hand_pos = full_data[frame_idx, 3:6].copy() + right_offset
            # Use grasp rotation to maintain consistent relative pose
            hand_rot6d = grasp_hand_rot6d
        else:
            hand_pos = full_data[frame_idx, 0:3].copy() + left_offset
            hand_rot6d = grasp_hand_rot6d

        obj_pos, obj_rot6d = apply_relative_pose(
            hand_pos, hand_rot6d, rel_pos, rel_rot
        )

        obj_positions_all.append(obj_pos)
        obj_rot6ds_all.append(obj_rot6d)
        obj_rotations_all.append(rot6d_to_matrix(obj_rot6d)[0])

    # Detect placement: object must be lifted, then return to starting height
    if len(obj_positions_all) > 0:
        obj_positions_arr = np.array(obj_positions_all)
        # Find placement point (relative to interaction phase start)
        rel_placement = detect_placement(
            obj_positions_arr,
            window=10,  # 0.5 sec at 20fps
            angle_thresh=angle_thresh,
            min_lift_height=0.03,  # Must lift at least 3cm
            z_return_thresh=0.03,  # Final Z within 3cm of start
        )
        placement_idx = T_grasp + rel_placement
    else:
        placement_idx = T_full

    # Truncate at placement
    end_frame = min(placement_idx + 1, T_full)  # +1 to include placement frame

    # Create corrected data
    corrected = full_data[:end_frame].copy()

    # Replace first 50 frames with corrected grasp
    corrected[:T_grasp] = grasp_data

    # Apply tracked object poses
    T_inter = end_frame - T_grasp
    if T_inter <= 0:
        return corrected, placement_idx

    obj_positions = np.array(obj_positions_all[:T_inter])
    obj_rot6ds = np.array(obj_rot6ds_all[:T_inter])
    obj_rotations = np.array(obj_rotations_all[:T_inter])

    for t in range(T_inter):
        frame_idx = T_grasp + t

        # Apply offset to BOTH hands' positions for continuity
        corrected[frame_idx, 0:3] = full_data[frame_idx, 0:3] + left_offset
        corrected[frame_idx, 3:6] = full_data[frame_idx, 3:6] + right_offset

        # Keep grasping hand's pose (PCA) and rotation from grasp frame
        # This maintains the finger configuration that contacts the object
        if is_right:
            corrected[frame_idx, 36:60] = grasp_hand_pca  # Right hand PCA
            corrected[frame_idx, 60:66] = grasp_hand_rot6d  # Right hand rotation
        else:
            corrected[frame_idx, 6:30] = grasp_hand_pca  # Left hand PCA
            corrected[frame_idx, 30:36] = grasp_hand_rot6d  # Left hand rotation

        # Update object pose
        corrected[frame_idx, 108:111] = obj_positions[t]
        corrected[frame_idx, 111:117] = obj_rot6ds[t]

    # Recompute SDF if requested and mesh is available
    if recompute_sdf and obj_mesh is not None and mano_root is not None:
        # Get hand joint positions for interaction phase
        inter_data = corrected[T_grasp:end_frame]

        left_joints = get_mano_joint_positions(inter_data, mano_root, is_right=False)
        right_joints = get_mano_joint_positions(inter_data, mano_root, is_right=True)

        # Compute SDF with tracked object
        sdf_left, sdf_right = compute_object_sdf_tracked(
            left_joints, right_joints,
            obj_mesh, obj_positions, obj_rotations
        )

        # Update SDF in corrected data
        corrected[T_grasp:end_frame, 66:87] = sdf_left
        corrected[T_grasp:end_frame, 87:108] = sdf_right

    return corrected, placement_idx


@dataclass
class WorkerArgs:
    """Arguments for parallel worker."""
    full_path: Path
    grasp_dir: Path
    mesh_dir: Path
    output_path: Path
    task: str
    mano_root: Optional[Path]
    grasp_len: int
    recompute_sdf: bool
    angle_thresh: float


def process_single_sequence(args: WorkerArgs) -> dict:
    """
    Worker function to process a single sequence.
    Returns a dict with status and info.
    """
    result = {
        "index": args.full_path.stem,
        "status": "error",
        "message": "",
    }

    try:
        index = args.full_path.stem

        # Load full representation
        full_data = np.load(args.full_path)

        # Load grasp representation (prefer corrected)
        grasp_corrected_path = args.grasp_dir / f"{index}_corrected.npy"
        grasp_orig_path = args.grasp_dir / f"{index}.npy"

        if grasp_corrected_path.exists():
            grasp_data = np.load(grasp_corrected_path)
        elif grasp_orig_path.exists():
            grasp_data = np.load(grasp_orig_path)
            result["used_original_grasp"] = True
        else:
            result["status"] = "no_grasp"
            return result

        # Load mesh for SDF computation (optional)
        obj_mesh = None
        if args.recompute_sdf:
            try:
                obj_mesh, _ = load_object_mesh(args.mesh_dir.parent, args.task, index)
            except FileNotFoundError:
                result["no_mesh"] = True

        # Process sequence
        corrected, placement_idx = process_sequence(
            full_data=full_data,
            grasp_data=grasp_data,
            obj_mesh=obj_mesh,
            mano_root=args.mano_root,
            grasp_len=args.grasp_len,
            recompute_sdf=args.recompute_sdf and obj_mesh is not None,
            angle_thresh=args.angle_thresh,
        )

        # Save corrected
        np.save(args.output_path, corrected)

        result["status"] = "success"
        result["orig_len"] = len(full_data)
        result["corrected_len"] = len(corrected)
        result["placement_idx"] = placement_idx

    except Exception as e:
        result["status"] = "error"
        result["message"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Create corrected full representation with object tracking for EgoDex"
    )
    parser.add_argument(
        "--egodex_root", type=str, required=True,
        help="Root of preprocessed EgoDex data"
    )
    parser.add_argument(
        "--task", type=str, default="basic_pick_place",
        help="Task name to process"
    )
    parser.add_argument(
        "--mano_root", type=str, default="../aitviewer/data/smplx",
        help="Path to MANO model"
    )
    parser.add_argument(
        "--grasp_len", type=int, default=50,
        help="Length of grasp phase"
    )
    parser.add_argument(
        "--recompute_sdf", action="store_true", default=True,
        help="Recompute SDF with tracked object (requires mesh and MANO)"
    )
    parser.add_argument(
        "--no_recompute_sdf", action="store_false", dest="recompute_sdf",
        help="Skip SDF recomputation (faster but less accurate)"
    )
    parser.add_argument(
        "--max_sequences", type=int, default=0,
        help="Maximum sequences to process (0 = all)"
    )
    parser.add_argument(
        "--skip_existing", action="store_true", default=False,
        help="Skip sequences that already have corrected files"
    )
    parser.add_argument(
        "--angle_thresh", type=float, default=90.0,
        help="Angle threshold (degrees) for detecting direction change at placement"
    )
    parser.add_argument(
        "--num_workers", type=int, default=1,
        help="Number of parallel workers (default: 1, sequential)"
    )

    args = parser.parse_args()

    egodex_root = Path(args.egodex_root)
    task = args.task

    # Directories
    full_dir = egodex_root / "diffh2o_representation_full" / task
    grasp_dir = egodex_root / "diffh2o_representation_grasp" / task
    mesh_dir = egodex_root / "meshes_pointmap" / task
    sep_dir = egodex_root / "separating_idcs" / task

    mano_root = Path(args.mano_root) if args.recompute_sdf else None

    # Check directories exist
    if not full_dir.exists():
        print(f"[ERROR] Full representation directory not found: {full_dir}")
        return

    if not grasp_dir.exists():
        print(f"[ERROR] Grasp representation directory not found: {grasp_dir}")
        return

    # Find all sequences (based on full representation files, exclude _corrected)
    full_files = sorted([
        f for f in full_dir.glob("*.npy")
        if not f.stem.endswith("_corrected")
    ])

    if args.max_sequences > 0:
        full_files = full_files[:args.max_sequences]

    print(f"Found {len(full_files)} sequences to process")
    print(f"Recompute SDF: {args.recompute_sdf}")
    print(f"Num workers: {args.num_workers}")

    stats = {
        "success": 0,
        "no_grasp": 0,
        "no_corrected_grasp": 0,
        "no_meta": 0,
        "no_mesh": 0,
        "skipped": 0,
        "error": 0,
    }

    # Build task list
    tasks = []
    for full_file in full_files:
        index = full_file.stem
        corrected_path = full_dir / f"{index}_corrected.npy"

        if args.skip_existing and corrected_path.exists():
            stats["skipped"] += 1
            continue

        tasks.append(WorkerArgs(
            full_path=full_file,
            grasp_dir=grasp_dir,
            mesh_dir=mesh_dir,
            output_path=corrected_path,
            task=task,
            mano_root=mano_root,
            grasp_len=args.grasp_len,
            recompute_sdf=args.recompute_sdf,
            angle_thresh=args.angle_thresh,
        ))

    print(f"Tasks to process: {len(tasks)} (skipped {stats['skipped']} existing)")

    if args.num_workers > 1:
        # Parallel processing
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {executor.submit(process_single_sequence, t): t for t in tasks}

            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                result = future.result()
                if result["status"] == "success":
                    stats["success"] += 1
                    if result.get("used_original_grasp"):
                        stats["no_corrected_grasp"] += 1
                    if result.get("no_mesh"):
                        stats["no_mesh"] += 1
                elif result["status"] == "no_grasp":
                    stats["no_grasp"] += 1
                else:
                    stats["error"] += 1
                    print(f"  [ERROR] {result['index']}: {result['message']}")
    else:
        # Sequential processing
        for task_args in tqdm(tasks, desc="Processing"):
            result = process_single_sequence(task_args)

            if result["status"] == "success":
                stats["success"] += 1
                if result.get("used_original_grasp"):
                    stats["no_corrected_grasp"] += 1
                if result.get("no_mesh"):
                    stats["no_mesh"] += 1

                if stats["success"] <= 5 or stats["success"] % 50 == 0:
                    print(
                        f"  {task_args.full_path.stem}: "
                        f"orig_len={result['orig_len']}, "
                        f"corrected_len={result['corrected_len']}, "
                        f"placement_idx={result['placement_idx']}"
                    )
            elif result["status"] == "no_grasp":
                stats["no_grasp"] += 1
            else:
                stats["error"] += 1
                print(f"  [ERROR] {result['index']}: {result['message']}")

    # Print summary
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Success: {stats['success']}")
    print(f"  No grasp file: {stats['no_grasp']}")
    print(f"  No corrected grasp (used original): {stats['no_corrected_grasp']}")
    print(f"  No metadata: {stats['no_meta']}")
    print(f"  No mesh (skipped SDF): {stats['no_mesh']}")
    print(f"  Skipped (existing): {stats['skipped']}")
    print(f"  Errors: {stats['error']}")
    print(f"\nOutput saved to: {full_dir}/*_corrected.npy")

    # Save processing log
    log = {
        "task": task,
        "grasp_len": args.grasp_len,
        "recompute_sdf": args.recompute_sdf,
        "stats": stats,
    }
    log_path = egodex_root / f"create_full_corrected_{task}_log.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()