"""Preprocess HOT3D data into DiffH2O-style representation.

This script processes HOT3D data and converts it to diffh2o format using hot3d's official API.

Running example:
    python prepare/preprocess_hot3d.py \
        --raw_path /mnt/ssd/DataSpace/Public/hot3d_data/P0001_4bf4e21a \
        --annotation_path /mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed/P0001_4bf4e21a \
        --out_root dataset/HOT3D_HANDS

The 117D representation structure (matching diffh2o):
    0:3     - left hand position (3D)
    3:6     - right hand position (3D)
    6:30    - left PCA hand pose (24D, padded from 15D)
    30:36   - left global orientation (6D rotation)
    36:60   - right PCA hand pose (24D, padded from 15D)
    60:66   - right global orientation (6D rotation)
    66:87   - left SDF to object (21 joints)
    87:108  - right SDF to object (21 joints)
    108:111 - object position (3D)
    111:117 - object rotation (6D)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as R
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from tqdm import tqdm
import spacy

# Add hot3d to path
HOT3D_PATH = Path('/home/huajianzeng/project/scene/reference_project/hot3d/hot3d')
sys.path.insert(0, str(HOT3D_PATH))

from dataset_api import Hot3dDataProvider
from data_loaders.loader_object_library import load_object_library
from data_loaders.loader_hand_poses import Handedness
from data_loaders.mano_layer import MANOHandModel
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions


# Coordinate transformation: rotate world coordinates 90 degrees clockwise around Z axis
# This transforms: X -> -Y, Y -> X, Z -> Z
COORD_TRANSFORM = np.array([
    [ 0,  -1,  0],
    [1,  0,  0],
    [ 0,  0,  1]
], dtype=np.float32)


def transform_position(pos: np.ndarray) -> np.ndarray:
    """Transform position(s) by the coordinate transformation matrix.

    Args:
        pos: Position array of shape (3,) or (N, 3) or (T, J, 3)

    Returns:
        Transformed position(s) with same shape
    """
    if pos.ndim == 1:
        return COORD_TRANSFORM @ pos
    elif pos.ndim == 2:
        return pos @ COORD_TRANSFORM.T
    elif pos.ndim == 3:
        # (T, J, 3) -> apply to last axis
        return np.einsum('...j,ij->...i', pos, COORD_TRANSFORM)
    else:
        raise ValueError(f"Unsupported position shape: {pos.shape}")


def transform_rotation(rot: np.ndarray) -> np.ndarray:
    """Transform rotation matrix to new coordinate system.

    For a rotation R that transforms from local frame to world frame:
    v_world = R @ v_local

    When world frame changes by COORD_TRANSFORM:
    v_world_new = COORD_TRANSFORM @ v_world_old = COORD_TRANSFORM @ R_old @ v_local

    So: R_new = COORD_TRANSFORM @ R_old

    Args:
        rot: Rotation matrix of shape (3, 3) or (T, 3, 3)

    Returns:
        Transformed rotation matrix with same shape
    """
    if rot.ndim == 2:
        return COORD_TRANSFORM @ rot
    elif rot.ndim == 3:
        # (T, 3, 3) batch transform
        return np.einsum('ij,tjk->tik', COORD_TRANSFORM, rot)
    else:
        raise ValueError(f"Unsupported rotation shape: {rot.shape}")


def get_object_scale(object_id: str) -> float:
    """Returns scale factor to convert GLB mesh to meters.

    Most HOT3D object GLB files store vertices in millimeters.
    Only aria_small (111305855142671) is already in meters.

    Args:
        object_id: The object UID string

    Returns:
        Scale factor (0.001 for mm->m, 1.0 for already in meters)
    """
    # aria_small is already in meters
    if object_id == "111305855142671":
        return 1.0
    # All other objects are in millimeters
    return 0.001


def load_mano_shape_params(filepath: Path) -> Optional[List[float]]:
    """Load MANO shape parameters (betas) from mano_hand_pose_trajectory.jsonl.

    Same logic as HOT3D's loader_hand_poses.load_mano_shape_params().
    Betas are constant per-recording, so we just need to find the first one.

    Returns:
        10D betas list, or None if not found.
    """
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
        return data

    T = len(valid)
    valid_indices = np.where(valid)[0]

    if data.ndim == 2:
        result = data.copy()
        for dim in range(data.shape[1]):
            result[:, dim] = np.interp(
                np.arange(T),
                valid_indices,
                data[valid_indices, dim]
            )
        return result

    elif data.ndim == 3:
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
    """Interpolate missing rotation matrices using axis-angle interpolation.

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

    rotvecs = np.zeros((T, 3), dtype=np.float32)
    for t in valid_indices:
        rotvecs[t] = R.from_matrix(rotations[t]).as_rotvec()

    for dim in range(3):
        rotvecs[:, dim] = np.interp(
            np.arange(T),
            valid_indices,
            rotvecs[valid_indices, dim]
        )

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

    # Replace rotations with rotation-aware interpolation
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
    """Compute unsigned distance from joints to object surface.

    Uses batch processing with Open3D for efficiency (same as preprocess_grab.py).

    Args:
        joints: (T, J, 3) joint positions in world frame
        obj_mesh: Object mesh in its canonical frame
        obj_positions: (T, 3) object positions in world frame
        obj_rotations: (T, 3, 3) object rotation matrices

    Returns:
        sdf: (T, J) unsigned distances
    """
    T, J, _ = joints.shape

    # Batch transform all joints to object frame (vectorized)
    # joints: (T, J, 3), obj_positions: (T, 3) -> (T, 1, 3)
    # obj_rotations: (T, 3, 3) -> transpose to (T, 3, 3) for matmul
    joints_obj = np.matmul(
        joints - obj_positions[:, None, :],
        np.transpose(obj_rotations, (0, 2, 1))
    )
    flat = joints_obj.reshape(-1, 3).astype(np.float32)

    # Fast path: Open3D raycasting-based distance (CPU, efficient)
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

    # Fallback: trimesh (slower but always works)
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
    pos_tagged = create_pos_tagged_text(text, nlp)
    return f"{text.lower()}#{pos_tagged}#0.0#0.0"


def get_object_pose_at_timestamp(
    data_provider: Hot3dDataProvider,
    object_id: str,
    timestamp_ns: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Get object pose (position, rotation matrix) at a given timestamp.

    Returns:
        Tuple of (position (3,), rotation_matrix (3,3)) or None if not found
    """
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

    # Apply coordinate transformation
    position = transform_position(position)
    rotation = transform_rotation(rotation)

    return position, rotation


def get_hand_data_at_timestamp(
    data_provider: Hot3dDataProvider,
    timestamp_ns: int,
) -> Tuple[Optional[Dict], Optional[Dict]]:
    """Get hand poses at a given timestamp using HOT3D's ManoHandDataProvider.

    Returns:
        Tuple of (left_hand_data, right_hand_data) where each is a dict with:
        - 'pose': 15D PCA coefficients
        - 'wrist_pos': 3D translation
        - 'wrist_rot': 3x3 rotation matrix
        - 'landmarks': 21x3 joint positions (when using joint_mapper=None)
        Or None if hand not present
    """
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

            # Get 21 landmarks using HOT3D's MANO provider (with joint_mapper=None)
            landmarks = mano_provider.get_hand_landmarks(hand_pose)
            if landmarks is not None:
                landmarks = landmarks.squeeze(0).numpy().astype(np.float32)
            else:
                landmarks = np.zeros((21, 3), dtype=np.float32)

            # Apply coordinate transformation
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

            # Apply coordinate transformation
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


def process_interaction(
    interaction: Dict,
    data_provider: Hot3dDataProvider,
    obj_mesh: trimesh.Trimesh,
    grasp_len: int = 50,
    source_fps: float = 30.0,
    target_fps: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Process a single interaction segment using hot3d API.

    Returns:
        full_seq: (T, 117) full sequence
        grasp_seq: (grasp_len, 117) interpolated grasp sequence
        inter_seq: (T_inter, 117) interaction sequence
        text: action label text
    """
    object_id = interaction['object_id']
    start_ts = interaction['start_timestamp_ns']
    end_ts = interaction['end_timestamp_ns']
    transition_sec = interaction['transition_sec']
    start_sec = interaction['start_sec']

    # Get device timestamps (RGB frame timestamps) as the reference timeline
    device_provider = data_provider.device_data_provider
    all_timestamps = device_provider.get_sequence_timestamps()

    # Filter timestamps to interaction range
    valid_ts = [ts for ts in all_timestamps if start_ts <= ts <= end_ts]

    # Downsample to approximately target fps
    # With source_fps=30, target_fps=20: step=round(1.5)=2, effective_fps=30/2=15fps
    step = max(1, int(round(source_fps / target_fps)))
    effective_fps = source_fps / step
    valid_ts = valid_ts[::step]

    if len(valid_ts) < 2:
        raise ValueError(f'Not enough frames for interaction {interaction["interaction_id"]}: got {len(valid_ts)} frames (step={step}, effective_fps={effective_fps:.1f})')

    # Compute transition index based on seconds from start
    # transition_sec and start_sec are relative to sequence start, so we compute relative offset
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

    # Initialize rotations to identity
    for t in range(T):
        left_orients[t] = np.eye(3)
        right_orients[t] = np.eye(3)
        obj_rotations[t] = np.eye(3)

    # Extract data for each timestamp
    for t_idx, ts in enumerate(valid_ts):
        # Get hand data with 21 joints (using MANOHandModel with joint_mapper=None)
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

        # Get object pose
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

    # Report and interpolate missing frames
    num_missing_left = T - num_valid_left
    num_missing_right = T - num_valid_right
    num_missing_obj = T - num_valid_obj

    if num_missing_left > 0 or num_missing_right > 0 or num_missing_obj > 0:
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

    # Compute anchor (object position at transition, ensure valid)
    if valid_obj[transition_idx]:
        anchor = obj_positions[transition_idx].copy()
    else:
        valid_obj_indices = np.where(valid_obj)[0]
        nearest_idx = valid_obj_indices[np.argmin(np.abs(valid_obj_indices - transition_idx))]
        anchor = obj_positions[nearest_idx].copy()

    # Compute SDF
    sdf_left = compute_sdf(left_joints, obj_mesh, obj_positions, obj_rotations)
    sdf_right = compute_sdf(right_joints, obj_mesh, obj_positions, obj_rotations)

    # Build 117D representation
    data = np.zeros((T, 117), dtype=np.float32)

    # Positions (anchored)
    # NOTE: Using wrist_pos (transl) here. The offset between wrist_pos and landmark[0]
    # is ~10cm due to MANO shape parameters. Visualization must account for this.
    data[:, 0:3] = left_transls - anchor
    data[:, 3:6] = right_transls - anchor

    # PCA hand poses (15D -> 24D with padding, only fill first 15)
    data[:, 6:21] = left_poses
    data[:, 36:51] = right_poses

    # Global orientations (6D rotation)
    for t in range(T):
        # Convert rotation matrix to axis-angle then to 6D
        rotvec_left = R.from_matrix(left_orients[t]).as_rotvec()
        rotvec_right = R.from_matrix(right_orients[t]).as_rotvec()
        data[t, 30:36] = axis_angle_to_6d(rotvec_left)
        data[t, 60:66] = axis_angle_to_6d(rotvec_right)

    # SDF
    data[:, 66:87] = sdf_left
    data[:, 87:108] = sdf_right

    # Object pose (anchored)
    data[:, 108:111] = obj_positions - anchor
    for t in range(T):
        data[t, 111:117] = rotation_matrix_to_6d(obj_rotations[t])

    # Split into grasp and interaction
    grasp_seq = data[:transition_idx] if transition_idx > 0 else data[:1]
    grasp_interp = interpolate_grasp(grasp_seq, seq_len=grasp_len)
    inter_seq = data[transition_idx:]
    full_seq = np.concatenate([grasp_interp, inter_seq], axis=0)

    text = interaction.get('action_label', '').strip().strip('"')

    return full_seq, grasp_interp, inter_seq, text


def main(args: argparse.Namespace):
    raw_path = Path(args.raw_path)
    annotation_path = Path(args.annotation_path)
    out_root = Path(args.out_root)
    assets_dir = Path(args.assets_dir)
    mano_root = Path(args.mano_root)

    # Create output directories
    full_dir = out_root / 'diffh2o_representation_full'
    grasp_dir = out_root / 'diffh2o_representation_grasp'
    inter_dir = out_root / 'diffh2o_representation_interaction'
    texts_dir = out_root / 'texts_detailed'

    for d in [full_dir, grasp_dir, inter_dir, texts_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load spacy
    print('Loading spacy model...')
    nlp = spacy.load('en_core_web_sm')

    # Load MANO model with joint_mapper=None to get 21 joints (not 20)
    print('Loading MANO model...')
    mano_root_abs = mano_root.resolve()
    mano_hand_model = MANOHandModel(str(mano_root_abs), joint_mapper=None)
    print(f'  MANO model loaded, N_LANDMARKS={mano_hand_model.N_LANDMARKS}')

    # Load object library
    print('Loading object library...')
    object_library = load_object_library(str(assets_dir))

    # Initialize Hot3dDataProvider with our MANO model (joint_mapper=None for 21 joints)
    print('Initializing Hot3dDataProvider...')
    data_provider = Hot3dDataProvider(
        sequence_folder=str(raw_path),
        object_library=object_library,
        mano_hand_model=mano_hand_model,
        fail_on_missing_data=False,
    )

    # Load annotations
    print('Loading annotations...')
    annotations = load_annotations(annotation_path)
    interactions = annotations.get('interactions', [])
    print(f'Found {len(interactions)} interactions')

    # Load metadata for object names
    with open(raw_path / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    object_uid_to_name = dict(zip(metadata['object_uids'], metadata['object_names']))

    # Load MANO shape parameters (betas) from mano_hand_pose_trajectory.jsonl
    mano_trajectory_path = raw_path / 'mano_hand_pose_trajectory.jsonl'
    betas = load_mano_shape_params(mano_trajectory_path)
    if betas is not None:
        print(f'Loaded MANO shape params (betas): {len(betas)}D')
    else:
        print('No MANO shape params (betas) found in this recording')

    # Load object meshes
    print('Loading object meshes...')
    object_meshes = {}
    for obj_uid in metadata['object_uids']:
        mesh_path = assets_dir / f'{obj_uid}.glb'
        if mesh_path.exists():
            scene = trimesh.load(str(mesh_path))
            if isinstance(scene, trimesh.Scene):
                meshes = list(scene.geometry.values())
                mesh = trimesh.util.concatenate(meshes) if meshes else None
            else:
                mesh = scene
            if mesh is not None:
                # Apply scale to convert GLB units to meters
                # Most HOT3D objects are in mm, need to scale by 0.001
                scale = get_object_scale(obj_uid)
                if scale != 1.0:
                    mesh.apply_scale(scale)
                object_meshes[obj_uid] = mesh
                obj_name = object_uid_to_name.get(obj_uid, "unknown")
                extents = mesh.extents
                print(f'  Loaded mesh for {obj_name} ({obj_uid}), '
                      f'scale={scale}, extents=({extents[0]:.4f}, {extents[1]:.4f}, {extents[2]:.4f})m')

    # Process each interaction
    processed = []
    seq_name = raw_path.name

    for interaction in tqdm(interactions, desc='Processing interactions'):
        object_id = interaction['object_id']
        interaction_id = interaction['interaction_id']

        if object_id not in object_meshes:
            print(f'Skipping {interaction_id}: no mesh for object {object_id}')
            continue

        try:
            full_seq, grasp_seq, inter_seq, text = process_interaction(
                interaction,
                data_provider,
                object_meshes[object_id],
                grasp_len=args.grasp_len,
                source_fps=args.source_fps,
                target_fps=args.target_fps,
            )

            seq_id = f'{seq_name}_{interaction_id}'

            np.save(full_dir / f'{seq_id}.npy', full_seq)
            np.save(grasp_dir / f'{seq_id}.npy', grasp_seq)
            np.save(inter_dir / f'{seq_id}.npy', inter_seq)

            formatted_text = format_text_diffh2o(text, nlp)
            with open(texts_dir / f'{seq_id}.txt', 'w') as f:
                f.write(formatted_text)

            processed.append({
                'seq_id': seq_id,
                'object_uid': object_id,
                'object_name': object_uid_to_name.get(object_id, 'unknown'),
                'full_len': len(full_seq),
                'grasp_len': len(grasp_seq),
                'inter_len': len(inter_seq),
                'text': text,
            })

            print(f'Processed {seq_id}: full {len(full_seq)} | grasp {len(grasp_seq)} | inter {len(inter_seq)}')

        except Exception as e:
            print(f'Error processing {interaction_id}: {e}')
            import traceback
            traceback.print_exc()
            continue

    # Save log (including betas for MANO shape)
    downsample_step = max(1, int(round(args.source_fps / args.target_fps)))
    effective_fps = args.source_fps / downsample_step
    log = {
        'source_path': str(raw_path),
        'annotation_path': str(annotation_path),
        'num_processed': len(processed),
        'grasp_len': args.grasp_len,
        'source_fps': args.source_fps,
        'target_fps': args.target_fps,
        'downsample_step': downsample_step,
        'effective_fps': effective_fps,
        'mano_betas': betas,  # 10D shape params, or None if not available
        'sequences': processed,
    }
    with open(out_root / 'preprocess_log.json', 'w') as f:
        json.dump(log, f, indent=2)

    print(f'\nProcessed {len(processed)} interactions to {out_root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess HOT3D into DiffH2O format')
    parser.add_argument('--raw_path', type=str, required=True,
                        help='Path to raw HOT3D data')
    parser.add_argument('--annotation_path', type=str, required=True,
                        help='Path to preprocessed annotations')
    parser.add_argument('--out_root', type=str, default='dataset/HOT3D_HANDS',
                        help='Output root directory')
    parser.add_argument('--assets_dir', type=str,
                        default='/mnt/ssd/DataSpace/Public/hot3d_data/assets',
                        help='Path to HOT3D object assets')
    parser.add_argument('--mano_root', type=str,
                        default='../aitviewer/data/smplx/mano',
                        help='MANO model root')
    parser.add_argument('--grasp_len', type=int, default=50,
                        help='Target length for grasp interpolation')
    parser.add_argument('--source_fps', type=float, default=30.0,
                        help='Source frame rate of HOT3D Aria camera')
    parser.add_argument('--target_fps', type=float, default=20.0,
                        help='Target frame rate (with step=round(30/20)=2, effective_fps=15)')

    main(parser.parse_args())
