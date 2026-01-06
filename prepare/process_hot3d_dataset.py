#!/usr/bin/env python3
"""
Batch HOT3D to DiffH2O Processing Pipeline.

This script processes an entire HOT3D dataset directory into DiffH2O-compatible
117D motion representations. All models are loaded once at startup for efficient
batch processing.

Usage:
  # Process a single sequence (for testing)
  python prepare/process_hot3d_dataset.py \
    --single_sequence P0001_4bf4e21a \
    --raw_root /mnt/ssd/DataSpace/Public/hot3d_data \
    --annotation_root /mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed \
    --out_root dataset/HOT3D_HANDS

  # Process entire dataset
  python prepare/process_hot3d_dataset.py \
    --raw_root /mnt/ssd/DataSpace/Public/hot3d_data \
    --annotation_root /mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed \
    --out_root dataset/HOT3D_HANDS

  # Process with specific sequence pattern
  python prepare/process_hot3d_dataset.py \
    --raw_root /mnt/ssd/DataSpace/Public/hot3d_data \
    --annotation_root /mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed \
    --out_root dataset/HOT3D_HANDS \
    --sequence_pattern "P0001*"

Output Structure (following DiffH2O conventions):
  dataset/HOT3D_HANDS/
    diffh2o_representation_full/     # Full 117D sequences
    diffh2o_representation_grasp/    # Grasp phase (50 frames, interpolated)
    diffh2o_representation_interaction/  # Interaction phase
    texts_detailed/                  # Text descriptions
    preprocess_log.json              # Processing metadata
"""

import argparse
import json
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import trimesh
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# Add hot3d to path
HOT3D_PATH = Path('/home/huajianzeng/project/scene/reference_project/hot3d/hot3d')
sys.path.insert(0, str(HOT3D_PATH))

try:
    from dataset_api import Hot3dDataProvider
    from data_loaders.loader_object_library import load_object_library
    from data_loaders.loader_hand_poses import Handedness
    from data_loaders.mano_layer import MANOHandModel
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
except ImportError as e:
    print(f"[ERROR] Failed to import hot3d modules: {e}")
    print("Please ensure hot3d is installed and HOT3D_PATH is correct")
    sys.exit(1)

try:
    import spacy
except ImportError:
    spacy = None
    print("[WARN] spacy not installed, text processing will be limited")


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PipelineConfig:
    """Configuration for the HOT3D processing pipeline."""
    # Paths
    raw_root: Path = Path("/mnt/ssd/DataSpace/Public/hot3d_data")
    annotation_root: Path = Path("/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed")
    out_root: Path = Path("dataset/HOT3D_HANDS")
    assets_dir: Path = Path("/mnt/ssd/DataSpace/Public/hot3d_data/assets")
    mano_root: Path = Path("../aitviewer/data/smplx/mano")

    # Processing parameters
    source_fps: float = 30.0
    target_fps: float = 20.0
    grasp_len: int = 50

    # Processing options
    single_sequence: Optional[str] = None
    sequence_pattern: str = ""
    max_sequences: int = 0
    skip_existing: bool = True
    verbose: bool = True


# =============================================================================
# Coordinate Transformations (from preprocess_hot3d.py)
# =============================================================================

# Coordinate transformation: rotate world coordinates 90 degrees clockwise around Z axis
COORD_TRANSFORM = np.array([
    [ 0,  -1,  0],
    [1,  0,  0],
    [ 0,  0,  1]
], dtype=np.float32)


def transform_position(pos: np.ndarray) -> np.ndarray:
    """Transform position(s) by the coordinate transformation matrix."""
    if pos.ndim == 1:
        return COORD_TRANSFORM @ pos
    elif pos.ndim == 2:
        return pos @ COORD_TRANSFORM.T
    elif pos.ndim == 3:
        return np.einsum('...j,ij->...i', pos, COORD_TRANSFORM)
    else:
        raise ValueError(f"Unsupported position shape: {pos.shape}")


def transform_rotation(rot: np.ndarray) -> np.ndarray:
    """Transform rotation matrix to new coordinate system."""
    if rot.ndim == 2:
        return COORD_TRANSFORM @ rot
    elif rot.ndim == 3:
        return np.einsum('ij,tjk->tik', COORD_TRANSFORM, rot)
    else:
        raise ValueError(f"Unsupported rotation shape: {rot.shape}")


def get_object_scale(object_id: str) -> float:
    """Returns scale factor to convert GLB mesh to meters."""
    if object_id == "111305855142671":
        return 1.0
    return 0.001


# =============================================================================
# Interpolation for Missing Frames
# =============================================================================

def interpolate_missing_positions(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate missing position data using linear interpolation.

    Args:
        data: (T, 3) or (T, N, 3) position array
        valid: (T,) boolean array indicating valid frames

    Returns:
        Interpolated data with same shape
    """
    if valid.all():
        return data

    if not valid.any():
        # All frames invalid, return zeros
        return data

    T = len(valid)
    valid_indices = np.where(valid)[0]

    if data.ndim == 2:
        # (T, 3) case
        result = data.copy()
        for dim in range(data.shape[1]):
            result[:, dim] = np.interp(
                np.arange(T),
                valid_indices,
                data[valid_indices, dim]
            )
        return result

    elif data.ndim == 3:
        # (T, N, 3) case - e.g., joints
        result = data.copy()
        for j in range(data.shape[1]):
            for dim in range(data.shape[2]):
                result[:, j, dim] = np.interp(
                    np.arange(T),
                    valid_indices,
                    data[valid_indices, j, dim]
                )
        return result

    return data


def interpolate_missing_rotations(rotations: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate missing rotation matrices using SLERP-like interpolation.

    Args:
        rotations: (T, 3, 3) rotation matrices
        valid: (T,) boolean array indicating valid frames

    Returns:
        Interpolated rotation matrices
    """
    if valid.all():
        return rotations

    if not valid.any():
        return rotations

    T = len(valid)
    valid_indices = np.where(valid)[0]

    # Convert to axis-angle for interpolation
    rotvecs = np.zeros((T, 3), dtype=np.float32)
    for t in valid_indices:
        rotvecs[t] = R.from_matrix(rotations[t]).as_rotvec()

    # Interpolate each axis-angle component
    for dim in range(3):
        rotvecs[:, dim] = np.interp(
            np.arange(T),
            valid_indices,
            rotvecs[valid_indices, dim]
        )

    # Convert back to rotation matrices
    result = np.zeros_like(rotations)
    for t in range(T):
        result[t] = R.from_rotvec(rotvecs[t]).as_matrix()

    return result


def interpolate_missing_poses(poses: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate missing PCA pose parameters.

    Args:
        poses: (T, N) PCA coefficients
        valid: (T,) boolean array indicating valid frames

    Returns:
        Interpolated pose parameters
    """
    if valid.all():
        return poses

    if not valid.any():
        return poses

    T = len(valid)
    valid_indices = np.where(valid)[0]

    result = poses.copy()
    for dim in range(poses.shape[1]):
        result[:, dim] = np.interp(
            np.arange(T),
            valid_indices,
            poses[valid_indices, dim]
        )

    return result


def interpolate_object_with_hand_constraint(
    obj_positions: np.ndarray,
    obj_rotations: np.ndarray,
    valid_obj: np.ndarray,
    hand_positions: np.ndarray,
    hand_rotations: np.ndarray,
    valid_hand: np.ndarray,
    transition_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate missing object poses using hand-object relative constraint.

    During interaction phase (after transition), when hand is holding the object,
    the relative transformation between hand and object should be stable.

    Strategy:
    1. Grasp phase (before transition): simple linear interpolation
    2. Interaction phase (after transition):
       - If object missing but hand valid: use relative transform from nearest valid frame
       - If both missing: linear interpolation

    Args:
        obj_positions: (T, 3) object positions
        obj_rotations: (T, 3, 3) object rotation matrices
        valid_obj: (T,) validity of object data
        hand_positions: (T, 3) hand (wrist) positions
        hand_rotations: (T, 3, 3) hand rotation matrices
        valid_hand: (T,) validity of hand data
        transition_idx: frame index where grasp transitions to interaction

    Returns:
        Interpolated (obj_positions, obj_rotations)
    """
    T = len(valid_obj)

    if valid_obj.all():
        return obj_positions, obj_rotations

    if not valid_obj.any():
        return obj_positions, obj_rotations

    result_pos = obj_positions.copy()
    result_rot = obj_rotations.copy()

    # Find frames where both hand and object are valid (for computing relative transform)
    both_valid = valid_obj & valid_hand

    # Grasp phase: simple interpolation (hand approaching object, no constraint)
    grasp_missing = ~valid_obj[:transition_idx]
    if grasp_missing.any() and valid_obj[:transition_idx].any():
        valid_indices = np.where(valid_obj[:transition_idx])[0]
        for dim in range(3):
            result_pos[:transition_idx, dim] = np.interp(
                np.arange(transition_idx),
                valid_indices,
                obj_positions[valid_indices, dim]
            )
        # Rotation interpolation for grasp phase
        rotvecs = np.zeros((transition_idx, 3), dtype=np.float32)
        for t in valid_indices:
            rotvecs[t] = R.from_matrix(obj_rotations[t]).as_rotvec()
        for dim in range(3):
            rotvecs[:, dim] = np.interp(
                np.arange(transition_idx),
                valid_indices,
                rotvecs[valid_indices, dim]
            )
        for t in range(transition_idx):
            if not valid_obj[t]:
                result_rot[t] = R.from_rotvec(rotvecs[t]).as_matrix()

    # Interaction phase: use hand-object relative constraint
    for t in range(transition_idx, T):
        if valid_obj[t]:
            continue  # Already valid

        if valid_hand[t] and both_valid[transition_idx:].any():
            # Find nearest frame where both are valid
            both_valid_indices = np.where(both_valid[transition_idx:])[0] + transition_idx
            nearest_ref = both_valid_indices[np.argmin(np.abs(both_valid_indices - t))]

            # Compute relative transform at reference frame: T_hand_to_obj
            # obj_pos = hand_pos + hand_rot @ rel_pos
            # obj_rot = hand_rot @ rel_rot
            ref_hand_pos = hand_positions[nearest_ref]
            ref_hand_rot = hand_rotations[nearest_ref]
            ref_obj_pos = obj_positions[nearest_ref]
            ref_obj_rot = obj_rotations[nearest_ref]

            # rel_pos = hand_rot.T @ (obj_pos - hand_pos)
            rel_pos = ref_hand_rot.T @ (ref_obj_pos - ref_hand_pos)
            # rel_rot = hand_rot.T @ obj_rot
            rel_rot = ref_hand_rot.T @ ref_obj_rot

            # Apply relative transform to current hand pose
            cur_hand_pos = hand_positions[t]
            cur_hand_rot = hand_rotations[t]

            result_pos[t] = cur_hand_pos + cur_hand_rot @ rel_pos
            result_rot[t] = cur_hand_rot @ rel_rot

        else:
            # Both missing or no reference: fall back to linear interpolation
            valid_indices = np.where(valid_obj[transition_idx:])[0] + transition_idx
            if len(valid_indices) > 0:
                nearest_idx = valid_indices[np.argmin(np.abs(valid_indices - t))]
                result_pos[t] = obj_positions[nearest_idx]
                result_rot[t] = obj_rotations[nearest_idx]

    return result_pos, result_rot


# =============================================================================
# Utility Functions (from preprocess_hot3d.py)
# =============================================================================

def load_mano_shape_params(filepath: Path) -> Optional[List[float]]:
    """Load MANO shape parameters (betas) from mano_hand_pose_trajectory.jsonl."""
    if not filepath.exists():
        return None

    betas = None
    with open(filepath, 'rb') as f:
        for line in f:
            hand_pose_instance = json.loads(line)
            for handedness in ['0', '1']:
                if (
                    handedness in hand_pose_instance.get('hand_poses', {})
                    and 'betas' in hand_pose_instance['hand_poses'][handedness]
                ):
                    betas = hand_pose_instance['hand_poses'][handedness]['betas']
                    break
            if betas is not None:
                break
    return betas


def axis_angle_to_6d(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle to 6D rotation representation."""
    mat = R.from_rotvec(rotvec).as_matrix()
    rot6d = matrix_to_rotation_6d(torch.tensor(mat, dtype=torch.float32).unsqueeze(0))
    return rot6d.squeeze(0).cpu().numpy()


def rotation_matrix_to_6d(rot_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to 6D rotation representation."""
    rot_6d = matrix_to_rotation_6d(torch.tensor(rot_mat, dtype=torch.float32).unsqueeze(0))
    return rot_6d.squeeze(0).cpu().numpy()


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

    out[:, 30:36] = interpolate_rot6d(data[:, 30:36], new_idx, orig_idx)
    out[:, 60:66] = interpolate_rot6d(data[:, 60:66], new_idx, orig_idx)
    out[:, 111:117] = interpolate_rot6d(data[:, 111:117], new_idx, orig_idx)
    return out.astype(np.float32)


def compute_sdf(
    joints: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    obj_positions: np.ndarray,
    obj_rotations: np.ndarray,
) -> np.ndarray:
    """Compute unsigned distance from joints to object surface."""
    T, J, _ = joints.shape

    joints_obj = np.matmul(
        joints - obj_positions[:, None, :],
        np.transpose(obj_rotations, (0, 2, 1))
    )
    flat = joints_obj.reshape(-1, 3).astype(np.float32)

    try:
        import open3d as o3d
        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(np.asarray(obj_mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(obj_mesh.faces, dtype=np.int64)),
        )
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)
        d = scene.compute_distance(o3d.core.Tensor(flat))
        return d.numpy().reshape(T, J)
    except Exception:
        pass

    pq = trimesh.proximity.ProximityQuery(obj_mesh)
    d_flat = np.abs(pq.signed_distance(flat))
    return d_flat.reshape(T, J)


def load_annotations(annotation_path: Path) -> Dict:
    """Load preprocessed annotations."""
    annotations_dir = annotation_path / 'annotations'
    json_files = [f for f in annotations_dir.glob('*.json') if not f.name.endswith('.bak')]
    if not json_files:
        raise FileNotFoundError(f'No annotation JSON found in {annotations_dir}')
    with open(json_files[0], 'r') as f:
        return json.load(f)


def create_pos_tagged_text(text: str, nlp) -> str:
    """Create POS-tagged version of text for diffh2o format."""
    doc = nlp(text.lower().strip())
    tagged = []
    for token in doc:
        tagged.append(f'{token.text}/{token.pos_}')
    return ' '.join(tagged)


def format_text_diffh2o(text: str, nlp) -> str:
    """Format text in diffh2o format: sentence#POS_tagged#0.0#0.0"""
    if not text:
        return "the person interacts with the object.#the/DET person/NOUN interacts/VERB with/ADP the/DET object/NOUN#0.0#0.0"
    text = text.strip().strip('"')
    if nlp is not None:
        pos_tagged = create_pos_tagged_text(text, nlp)
        return f"{text.lower()}#{pos_tagged}#0.0#0.0"
    else:
        return f"{text.lower()}#{text.lower()}#0.0#0.0"


# =============================================================================
# HOT3D Data Access Functions
# =============================================================================

def get_object_pose_at_timestamp(
    data_provider: Hot3dDataProvider,
    object_id: str,
    timestamp_ns: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Get object pose (position, rotation matrix) at a given timestamp."""
    pose_provider = data_provider.object_pose_data_provider
    coll_dt = pose_provider.get_pose_at_timestamp(
        timestamp_ns=timestamp_ns,
        time_query_options=TimeQueryOptions.CLOSEST,
        time_domain=TimeDomain.TIME_CODE
    )

    if coll_dt is None:
        return None

    coll = coll_dt.pose3d_collection
    if object_id not in coll.poses:
        return None

    se3 = coll.poses[object_id].T_world_object
    if se3 is None:
        return None

    position = np.asarray(se3.translation()).reshape(-1).astype(np.float32)
    rotation = np.asarray(se3.rotation().to_matrix()).astype(np.float32)

    position = transform_position(position)
    rotation = transform_rotation(rotation)

    return position, rotation


def get_hand_data_at_timestamp(
    data_provider: Hot3dDataProvider,
    timestamp_ns: int,
) -> Tuple[Optional[Dict], Optional[Dict]]:
    """Get hand poses at a given timestamp using HOT3D's ManoHandDataProvider."""
    mano_provider = data_provider.mano_hand_data_provider
    if mano_provider is None:
        return None, None

    hand_data_dt = mano_provider.get_pose_at_timestamp(
        timestamp_ns=timestamp_ns,
        time_query_options=TimeQueryOptions.CLOSEST,
        time_domain=TimeDomain.TIME_CODE
    )

    if hand_data_dt is None:
        return None, None

    hand_collection = hand_data_dt.pose3d_collection

    left_data = None
    right_data = None

    # Process left hand
    if Handedness.Left in hand_collection.poses:
        hand_pose = hand_collection.poses[Handedness.Left]
        if hand_pose.wrist_pose is not None:
            wrist_mat = hand_pose.wrist_pose.to_matrix()
            wrist_rot = np.array(wrist_mat[:3, :3], dtype=np.float32)
            wrist_pos = np.array(wrist_mat[:3, 3], dtype=np.float32)
            pose_pca = np.array(hand_pose.joint_angles, dtype=np.float32)

            landmarks = mano_provider.get_hand_landmarks(hand_pose)
            if landmarks is not None:
                landmarks = landmarks.squeeze(0).numpy().astype(np.float32)
            else:
                landmarks = np.zeros((21, 3), dtype=np.float32)

            wrist_pos = transform_position(wrist_pos)
            wrist_rot = transform_rotation(wrist_rot)
            landmarks = transform_position(landmarks)

            left_data = {
                'pose': pose_pca,
                'wrist_pos': wrist_pos,
                'wrist_rot': wrist_rot,
                'landmarks': landmarks,
            }

    # Process right hand
    if Handedness.Right in hand_collection.poses:
        hand_pose = hand_collection.poses[Handedness.Right]
        if hand_pose.wrist_pose is not None:
            wrist_mat = hand_pose.wrist_pose.to_matrix()
            wrist_rot = np.array(wrist_mat[:3, :3], dtype=np.float32)
            wrist_pos = np.array(wrist_mat[:3, 3], dtype=np.float32)
            pose_pca = np.array(hand_pose.joint_angles, dtype=np.float32)

            landmarks = mano_provider.get_hand_landmarks(hand_pose)
            if landmarks is not None:
                landmarks = landmarks.squeeze(0).numpy().astype(np.float32)
            else:
                landmarks = np.zeros((21, 3), dtype=np.float32)

            wrist_pos = transform_position(wrist_pos)
            wrist_rot = transform_rotation(wrist_rot)
            landmarks = transform_position(landmarks)

            right_data = {
                'pose': pose_pca,
                'wrist_pos': wrist_pos,
                'wrist_rot': wrist_rot,
                'landmarks': landmarks,
            }

    return left_data, right_data


# =============================================================================
# Interaction Processing
# =============================================================================

def process_interaction(
    interaction: Dict,
    data_provider: Hot3dDataProvider,
    obj_mesh: trimesh.Trimesh,
    grasp_len: int = 50,
    source_fps: float = 30.0,
    target_fps: float = 20.0,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, np.ndarray]:
    """Process a single interaction segment using hot3d API.

    Handles missing frames by detecting invalid data and interpolating.

    Returns:
        full_seq: Full 117D motion sequence
        grasp_seq: Grasp phase (interpolated to grasp_len)
        inter_seq: Interaction phase
        text: Action label text
        anchor: Anchor position (object position at transition, in transformed coords)
    """
    object_id = interaction['object_id']
    start_ts = interaction['start_timestamp_ns']
    end_ts = interaction['end_timestamp_ns']
    transition_sec = interaction['transition_sec']
    start_sec = interaction['start_sec']

    device_provider = data_provider.device_data_provider
    all_timestamps = device_provider.get_sequence_timestamps()

    valid_ts = [ts for ts in all_timestamps if start_ts <= ts <= end_ts]

    step = max(1, int(round(source_fps / target_fps)))
    valid_ts = valid_ts[::step]

    if len(valid_ts) < 2:
        raise ValueError(f'Not enough frames for interaction {interaction["interaction_id"]}: got {len(valid_ts)} frames')

    transition_offset_sec = transition_sec - start_sec
    transition_ts = start_ts + int(transition_offset_sec * 1e9)
    transition_idx = np.searchsorted(valid_ts, transition_ts)
    transition_idx = max(1, min(transition_idx, len(valid_ts) - 1))

    T = len(valid_ts)

    # Pre-allocate arrays
    left_transls = np.zeros((T, 3), dtype=np.float32)
    right_transls = np.zeros((T, 3), dtype=np.float32)
    left_poses = np.zeros((T, 15), dtype=np.float32)
    right_poses = np.zeros((T, 15), dtype=np.float32)
    left_orients = np.zeros((T, 3, 3), dtype=np.float32)
    right_orients = np.zeros((T, 3, 3), dtype=np.float32)
    left_joints = np.zeros((T, 21, 3), dtype=np.float32)
    right_joints = np.zeros((T, 21, 3), dtype=np.float32)
    obj_positions = np.zeros((T, 3), dtype=np.float32)
    obj_rotations = np.zeros((T, 3, 3), dtype=np.float32)

    # Validity tracking arrays
    valid_left = np.zeros(T, dtype=bool)
    valid_right = np.zeros(T, dtype=bool)
    valid_obj = np.zeros(T, dtype=bool)

    for t in range(T):
        left_orients[t] = np.eye(3)
        right_orients[t] = np.eye(3)
        obj_rotations[t] = np.eye(3)

    for t_idx, ts in enumerate(valid_ts):
        left_data, right_data = get_hand_data_at_timestamp(data_provider, ts)

        if left_data is not None:
            left_transls[t_idx] = left_data['wrist_pos']
            left_poses[t_idx] = left_data['pose']
            left_orients[t_idx] = left_data['wrist_rot']
            left_joints[t_idx] = left_data['landmarks']
            valid_left[t_idx] = True

        if right_data is not None:
            right_transls[t_idx] = right_data['wrist_pos']
            right_poses[t_idx] = right_data['pose']
            right_orients[t_idx] = right_data['wrist_rot']
            right_joints[t_idx] = right_data['landmarks']
            valid_right[t_idx] = True

        obj_result = get_object_pose_at_timestamp(data_provider, object_id, ts)
        if obj_result is not None:
            obj_positions[t_idx] = obj_result[0]
            obj_rotations[t_idx] = obj_result[1]
            valid_obj[t_idx] = True

    # Check minimum valid data
    num_valid_left = valid_left.sum()
    num_valid_right = valid_right.sum()
    num_valid_obj = valid_obj.sum()

    if num_valid_left == 0 and num_valid_right == 0:
        raise ValueError(f'No valid hand data found for interaction {interaction["interaction_id"]}')
    if num_valid_obj == 0:
        raise ValueError(f'No valid object data found for interaction {interaction["interaction_id"]}')

    # Report missing frames
    num_missing_left = T - num_valid_left
    num_missing_right = T - num_valid_right
    num_missing_obj = T - num_valid_obj

    if verbose and (num_missing_left > 0 or num_missing_right > 0 or num_missing_obj > 0):
        print(f'    Missing frames: left={num_missing_left}/{T}, right={num_missing_right}/{T}, obj={num_missing_obj}/{T}')

    # Interpolate missing hand frames (simple interpolation)
    if num_missing_left > 0 and num_valid_left > 0:
        left_transls = interpolate_missing_positions(left_transls, valid_left)
        left_poses = interpolate_missing_poses(left_poses, valid_left)
        left_orients = interpolate_missing_rotations(left_orients, valid_left)
        left_joints = interpolate_missing_positions(left_joints, valid_left)

    if num_missing_right > 0 and num_valid_right > 0:
        right_transls = interpolate_missing_positions(right_transls, valid_right)
        right_poses = interpolate_missing_poses(right_poses, valid_right)
        right_orients = interpolate_missing_rotations(right_orients, valid_right)
        right_joints = interpolate_missing_positions(right_joints, valid_right)

    # Interpolate missing object frames using hand-object relative constraint
    # Use the hand with more valid frames as the reference
    if num_missing_obj > 0 and num_valid_obj > 0:
        if num_valid_left >= num_valid_right and num_valid_left > 0:
            # Use left hand as reference
            obj_positions, obj_rotations = interpolate_object_with_hand_constraint(
                obj_positions, obj_rotations, valid_obj,
                left_transls, left_orients, valid_left,
                transition_idx,
            )
        elif num_valid_right > 0:
            # Use right hand as reference
            obj_positions, obj_rotations = interpolate_object_with_hand_constraint(
                obj_positions, obj_rotations, valid_obj,
                right_transls, right_orients, valid_right,
                transition_idx,
            )
        else:
            # No valid hand data, fall back to simple interpolation
            obj_positions = interpolate_missing_positions(obj_positions, valid_obj)
            obj_rotations = interpolate_missing_rotations(obj_rotations, valid_obj)

    # Ensure anchor position is from a valid frame
    if valid_obj[transition_idx]:
        anchor = obj_positions[transition_idx].copy()
    else:
        # Find nearest valid object frame to transition
        valid_obj_indices = np.where(valid_obj)[0]
        nearest_idx = valid_obj_indices[np.argmin(np.abs(valid_obj_indices - transition_idx))]
        anchor = obj_positions[nearest_idx].copy()

    sdf_left = compute_sdf(left_joints, obj_mesh, obj_positions, obj_rotations)
    sdf_right = compute_sdf(right_joints, obj_mesh, obj_positions, obj_rotations)

    # Build 117D representation
    data = np.zeros((T, 117), dtype=np.float32)

    data[:, 0:3] = left_transls - anchor
    data[:, 3:6] = right_transls - anchor
    data[:, 6:21] = left_poses
    data[:, 36:51] = right_poses

    for t in range(T):
        rotvec_left = R.from_matrix(left_orients[t]).as_rotvec()
        rotvec_right = R.from_matrix(right_orients[t]).as_rotvec()
        data[t, 30:36] = axis_angle_to_6d(rotvec_left)
        data[t, 60:66] = axis_angle_to_6d(rotvec_right)

    data[:, 66:87] = sdf_left
    data[:, 87:108] = sdf_right
    data[:, 108:111] = obj_positions - anchor

    for t in range(T):
        data[t, 111:117] = rotation_matrix_to_6d(obj_rotations[t])

    grasp_seq = data[:transition_idx] if transition_idx > 0 else data[:1]
    grasp_interp = interpolate_grasp(grasp_seq, seq_len=grasp_len)
    inter_seq = data[transition_idx:]
    full_seq = np.concatenate([grasp_interp, inter_seq], axis=0)

    text = interaction.get('action_label', '').strip().strip('"')

    return full_seq, grasp_interp, inter_seq, text, anchor


# =============================================================================
# Pipeline Class
# =============================================================================

class Hot3dPipeline:
    """Main processing pipeline for HOT3D to DiffH2O conversion."""

    def __init__(self, config: PipelineConfig):
        self.config = config

        # Output directories
        self.out_root = config.out_root
        self.full_dir = self.out_root / 'diffh2o_representation_full'
        self.grasp_dir = self.out_root / 'diffh2o_representation_grasp'
        self.inter_dir = self.out_root / 'diffh2o_representation_interaction'
        self.texts_dir = self.out_root / 'texts_detailed'
        self.anchors_dir = self.out_root / 'anchors'

        for d in [self.full_dir, self.grasp_dir, self.inter_dir, self.texts_dir, self.anchors_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Load spacy
        self.nlp = None
        if spacy is not None:
            try:
                self.nlp = spacy.load('en_core_web_sm')
                print('Loaded spacy model')
            except Exception as e:
                print(f'[WARN] Failed to load spacy: {e}')

        # Load MANO model
        print('Loading MANO model...')
        mano_root_abs = config.mano_root.resolve()
        self.mano_hand_model = MANOHandModel(str(mano_root_abs), joint_mapper=None)
        print(f'  MANO model loaded, N_LANDMARKS={self.mano_hand_model.N_LANDMARKS}')

        # Load object library
        print('Loading object library...')
        self.object_library = load_object_library(str(config.assets_dir))

        # Cache for loaded meshes
        self.object_meshes: Dict[str, trimesh.Trimesh] = {}

    def discover_sequences(self) -> List[Tuple[Path, Path]]:
        """Find all sequence directories with corresponding annotations."""
        if self.config.single_sequence:
            raw_path = self.config.raw_root / self.config.single_sequence
            ann_path = self.config.annotation_root / self.config.single_sequence
            if not raw_path.exists():
                raise FileNotFoundError(f"Single sequence not found: {raw_path}")
            if not ann_path.exists():
                raise FileNotFoundError(f"Annotation not found: {ann_path}")
            return [(raw_path, ann_path)]

        sequences = []
        for ann_dir in sorted(self.config.annotation_root.iterdir()):
            if not ann_dir.is_dir():
                continue

            seq_name = ann_dir.name

            # Check pattern filter
            if self.config.sequence_pattern:
                if not fnmatch(seq_name, self.config.sequence_pattern):
                    continue

            raw_path = self.config.raw_root / seq_name
            if not raw_path.exists():
                if self.config.verbose:
                    print(f'[WARN] Raw data not found for {seq_name}, skipping')
                continue

            # Check if annotations directory has JSON files
            ann_json_dir = ann_dir / 'annotations'
            if not ann_json_dir.exists():
                if self.config.verbose:
                    print(f'[WARN] No annotations directory for {seq_name}, skipping')
                continue

            json_files = list(ann_json_dir.glob('*.json'))
            if not json_files:
                if self.config.verbose:
                    print(f'[WARN] No annotation JSON for {seq_name}, skipping')
                continue

            sequences.append((raw_path, ann_dir))

        if self.config.max_sequences > 0:
            sequences = sequences[:self.config.max_sequences]

        return sequences

    def load_object_mesh(self, object_uid: str) -> Optional[trimesh.Trimesh]:
        """Load and cache object mesh."""
        if object_uid in self.object_meshes:
            return self.object_meshes[object_uid]

        mesh_path = self.config.assets_dir / f'{object_uid}.glb'
        if not mesh_path.exists():
            return None

        scene = trimesh.load(str(mesh_path))
        if isinstance(scene, trimesh.Scene):
            meshes = list(scene.geometry.values())
            mesh = trimesh.util.concatenate(meshes) if meshes else None
        else:
            mesh = scene

        if mesh is not None:
            scale = get_object_scale(object_uid)
            if scale != 1.0:
                mesh.apply_scale(scale)
            self.object_meshes[object_uid] = mesh

        return mesh

    def check_existing(self, seq_id: str) -> bool:
        """Check if sequence has already been processed."""
        if not self.config.skip_existing:
            return False
        full_path = self.full_dir / f'{seq_id}.npy'
        return full_path.exists()

    def process_sequence(self, raw_path: Path, annotation_path: Path) -> Dict[str, Any]:
        """Process a single HOT3D sequence."""
        seq_name = raw_path.name

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"Processing: {seq_name}")
            print(f"{'='*60}")

        # Load annotations
        annotations = load_annotations(annotation_path)
        interactions = annotations.get('interactions', [])

        if self.config.verbose:
            print(f'Found {len(interactions)} interactions')

        # Load metadata
        with open(raw_path / 'metadata.json', 'r') as f:
            metadata = json.load(f)
        object_uid_to_name = dict(zip(metadata['object_uids'], metadata['object_names']))

        # Load MANO betas
        mano_trajectory_path = raw_path / 'mano_hand_pose_trajectory.jsonl'
        betas = load_mano_shape_params(mano_trajectory_path)

        # Load object meshes for this sequence
        for obj_uid in metadata['object_uids']:
            mesh = self.load_object_mesh(obj_uid)
            if mesh is not None and self.config.verbose:
                obj_name = object_uid_to_name.get(obj_uid, "unknown")
                extents = mesh.extents
                print(f'  Loaded mesh for {obj_name} ({obj_uid}), '
                      f'extents=({extents[0]:.4f}, {extents[1]:.4f}, {extents[2]:.4f})m')

        # Initialize data provider
        data_provider = Hot3dDataProvider(
            sequence_folder=str(raw_path),
            object_library=self.object_library,
            mano_hand_model=self.mano_hand_model,
            fail_on_missing_data=False,
        )

        # Process each interaction
        processed = []
        failed = []

        for interaction in tqdm(interactions, desc=f'Processing {seq_name}', disable=not self.config.verbose):
            object_id = interaction['object_id']
            interaction_id = interaction['interaction_id']
            seq_id = f'{seq_name}_{interaction_id}'

            if self.check_existing(seq_id):
                if self.config.verbose:
                    print(f'  [SKIP] {seq_id} already exists')
                continue

            if object_id not in self.object_meshes:
                if self.config.verbose:
                    print(f'  [SKIP] {interaction_id}: no mesh for object {object_id}')
                failed.append(seq_id)
                continue

            try:
                full_seq, grasp_seq, inter_seq, text, anchor = process_interaction(
                    interaction,
                    data_provider,
                    self.object_meshes[object_id],
                    grasp_len=self.config.grasp_len,
                    source_fps=self.config.source_fps,
                    target_fps=self.config.target_fps,
                    verbose=self.config.verbose,
                )

                np.save(self.full_dir / f'{seq_id}.npy', full_seq)
                np.save(self.grasp_dir / f'{seq_id}.npy', grasp_seq)
                np.save(self.inter_dir / f'{seq_id}.npy', inter_seq)
                np.save(self.anchors_dir / f'{seq_id}.npy', anchor)

                formatted_text = format_text_diffh2o(text, self.nlp)
                with open(self.texts_dir / f'{seq_id}.txt', 'w') as f:
                    f.write(formatted_text)

                processed.append({
                    'seq_id': seq_id,
                    'object_uid': object_id,
                    'object_name': object_uid_to_name.get(object_id, 'unknown'),
                    'full_len': len(full_seq),
                    'grasp_len': len(grasp_seq),
                    'inter_len': len(inter_seq),
                    'text': text,
                    'anchor': anchor.tolist(),
                })

                if self.config.verbose:
                    print(f'  [OK] {seq_id}: full {len(full_seq)} | grasp {len(grasp_seq)} | inter {len(inter_seq)}')

            except Exception as e:
                if self.config.verbose:
                    print(f'  [ERROR] {interaction_id}: {e}')
                    traceback.print_exc()
                failed.append(seq_id)

        return {
            'seq_name': seq_name,
            'num_interactions': len(interactions),
            'num_processed': len(processed),
            'num_failed': len(failed),
            'mano_betas': betas,
            'processed': processed,
            'failed': failed,
        }

    def _save_status(
        self,
        status: str,
        total: int,
        processed: List[str],
        failed: List[str],
        skipped: List[str],
        start_time: float,
    ) -> Path:
        """Save current processing status to JSON."""
        import datetime

        elapsed = time.time() - start_time
        status_data = {
            "status": status,
            "timestamp": datetime.datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 2),
            "elapsed_human": str(datetime.timedelta(seconds=int(elapsed))),
            "raw_root": str(self.config.raw_root),
            "annotation_root": str(self.config.annotation_root),
            "out_root": str(self.config.out_root),
            "total_sequences": total,
            "num_processed": len(processed),
            "num_failed": len(failed),
            "num_skipped": len(skipped),
            "progress_percent": round((len(processed) + len(failed) + len(skipped)) / max(total, 1) * 100, 2),
            "processed": processed,
            "failed": failed,
            "skipped": skipped,
        }

        status_path = self.out_root / "pipeline_status.json"
        with status_path.open("w") as f:
            json.dump(status_data, f, indent=2)

        return status_path

    def run(self) -> Dict[str, Any]:
        """Run the full pipeline on all sequences."""
        sequences = self.discover_sequences()
        print(f"Found {len(sequences)} sequences to process")

        if not sequences:
            print("[WARN] No sequences found. Check raw_root, annotation_root, and sequence_pattern.")
            return {"processed": 0, "failed": 0, "skipped": 0}

        start_time = time.time()
        all_processed = []
        all_failed = []
        all_skipped = []
        interrupted = False

        # Signal handler for graceful interruption
        def signal_handler(_signum, _frame):
            nonlocal interrupted
            interrupted = True
            print("\n[INTERRUPT] Received signal, saving status and exiting...")

        original_sigint = signal.signal(signal.SIGINT, signal_handler)
        original_sigterm = signal.signal(signal.SIGTERM, signal_handler)

        # Save initial status
        total_sequences = len(sequences)
        self._save_status("running", total_sequences, all_processed, all_failed, all_skipped, start_time)

        try:
            for raw_path, ann_path in sequences:
                if interrupted:
                    break

                result = self.process_sequence(raw_path, ann_path)

                for p in result['processed']:
                    all_processed.append(p['seq_id'])
                all_failed.extend(result['failed'])

                # Update status periodically
                self._save_status("running", total_sequences, all_processed, all_failed, all_skipped, start_time)

            final_status = "completed" if not interrupted else "interrupted"

        except KeyboardInterrupt:
            final_status = "interrupted"
            print("\n[INTERRUPT] KeyboardInterrupt received")

        except Exception as e:
            final_status = "error"
            print(f"\n[ERROR] Pipeline error: {e}")
            if self.config.verbose:
                traceback.print_exc()

        finally:
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)

            status_path = self._save_status(
                final_status, total_sequences, all_processed, all_failed, all_skipped, start_time
            )

            elapsed = time.time() - start_time
            print(f"\nPipeline {final_status}:")
            print(f"  Total sequences: {total_sequences}")
            print(f"  Interactions processed: {len(all_processed)}")
            print(f"  Interactions failed: {len(all_failed)}")
            print(f"  Elapsed: {elapsed:.1f}s")
            print(f"  Status saved to: {status_path}")

        # Save final log
        downsample_step = max(1, int(round(self.config.source_fps / self.config.target_fps)))
        effective_fps = self.config.source_fps / downsample_step
        log = {
            'raw_root': str(self.config.raw_root),
            'annotation_root': str(self.config.annotation_root),
            'num_sequences': total_sequences,
            'num_interactions_processed': len(all_processed),
            'num_interactions_failed': len(all_failed),
            'grasp_len': self.config.grasp_len,
            'source_fps': self.config.source_fps,
            'target_fps': self.config.target_fps,
            'downsample_step': downsample_step,
            'effective_fps': effective_fps,
            'processed_ids': all_processed,
            'failed_ids': all_failed,
        }
        with open(self.out_root / 'preprocess_log.json', 'w') as f:
            json.dump(log, f, indent=2)

        return {
            "status": final_status,
            "processed": len(all_processed),
            "failed": len(all_failed),
            "skipped": len(all_skipped),
        }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Batch HOT3D to DiffH2O Processing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Path arguments
    parser.add_argument("--raw_root", type=str, default="/mnt/ssd/DataSpace/Public/hot3d_data",
                        help="Root directory containing raw HOT3D sequence data")
    parser.add_argument("--annotation_root", type=str, default="/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed",
                        help="Root directory containing preprocessed annotations")
    parser.add_argument("--out_root", type=str, default="dataset/HOT3D_HANDS",
                        help="Output root directory for DiffH2O representations")
    parser.add_argument("--assets_dir", type=str, default="/mnt/ssd/DataSpace/Public/hot3d_data/assets",
                        help="Path to HOT3D object assets (GLB meshes)")
    parser.add_argument("--mano_root", type=str, default="../aitviewer/data/smplx/mano",
                        help="MANO model root directory")

    # Processing parameters
    parser.add_argument("--source_fps", type=float, default=30.0,
                        help="Source frame rate of HOT3D Aria camera")
    parser.add_argument("--target_fps", type=float, default=20.0,
                        help="Target frame rate (effective_fps = source_fps / step)")
    parser.add_argument("--grasp_len", type=int, default=50,
                        help="Target length for grasp interpolation")

    # Processing options
    parser.add_argument("--single_sequence", type=str, default="",
                        help="Process a single sequence (e.g., P0001_4bf4e21a). Overrides discovery.")
    parser.add_argument("--sequence_pattern", type=str, default="",
                        help="Glob pattern to filter sequences (e.g., 'P0001*')")
    parser.add_argument("--max_sequences", type=int, default=0,
                        help="Maximum number of sequences to process (0 = all)")
    parser.add_argument("--no_skip_existing", action="store_true",
                        help="Reprocess sequences that already have outputs")
    parser.add_argument("--quiet", action="store_true",
                        help="Reduce output verbosity")

    args = parser.parse_args()

    config = PipelineConfig(
        raw_root=Path(args.raw_root),
        annotation_root=Path(args.annotation_root),
        out_root=Path(args.out_root),
        assets_dir=Path(args.assets_dir),
        mano_root=Path(args.mano_root),
        source_fps=args.source_fps,
        target_fps=args.target_fps,
        grasp_len=args.grasp_len,
        single_sequence=args.single_sequence if args.single_sequence else None,
        sequence_pattern=args.sequence_pattern,
        max_sequences=args.max_sequences,
        skip_existing=not args.no_skip_existing,
        verbose=not args.quiet,
    )

    print("HOT3D to DiffH2O Processing Pipeline")
    print("=" * 60)
    if config.single_sequence:
        print(f"Single sequence: {config.single_sequence}")
    else:
        print(f"Raw root: {config.raw_root}")
        print(f"Annotation root: {config.annotation_root}")
    if config.sequence_pattern:
        print(f"Sequence pattern: {config.sequence_pattern}")
    print(f"Output root: {config.out_root}")
    print(f"Source FPS: {config.source_fps}, Target FPS: {config.target_fps}")
    print("=" * 60)

    pipeline = Hot3dPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
