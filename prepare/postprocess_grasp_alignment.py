#!/usr/bin/env python3
"""
Post-process EgoDex grasp sequences to achieve valid grasps.

This script adjusts BOTH object position AND hand pose parameters to satisfy
grasp validity criteria:
- At least 3 fingertips in contact
- Thumb must be in contact
- At least 2 non-thumb fingers in contact

Constraints:
- Hand global position (translation) is NOT modified
- Hand pose (PCA coefficients) CAN be adjusted
- Object position CAN be adjusted
- Penetration should not increase

Usage:
    python prepare/postprocess_grasp_alignment.py \
        --input /path/to/diffh2o_representation_grasp/category/0.npy \
        --mesh /path/to/meshes_pointmap/category/0_mesh_world.ply \
        --mano_root ../aitviewer/data/smplx
"""

import argparse
import contextlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import trimesh
from pytorch3d.transforms import rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm


@contextlib.contextmanager
def suppress_stdout():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


# MANO fingertip vertex indices: [Index, Middle, Pinky, Ring, Thumb]
MANO_FINGERTIP_VERTICES = [333, 444, 555, 672, 745]
FINGERTIP_NAMES = ['Index', 'Middle', 'Pinky', 'Ring', 'Thumb']


def get_egodex_to_grab_transform() -> np.ndarray:
    """Get coordinate transformation from EgoDex to GRAB frame."""
    R_first = np.array([
        [1.0,  0.0,  0.0],
        [0.0,  0.0, -1.0],
        [0.0,  1.0,  0.0],
    ], dtype=np.float32)
    R_z_180 = np.array([
        [-1.0,  0.0,  0.0],
        [ 0.0, -1.0,  0.0],
        [ 0.0,  0.0,  1.0],
    ], dtype=np.float32)
    return R_z_180 @ R_first


EGODEX_TO_GRAB_TRANSFORM = get_egodex_to_grab_transform()


@dataclass
class GraspValidation:
    """Grasp validation result."""
    is_valid: bool = False
    contact_count: int = 0
    thumb_contact: bool = False
    other_finger_contacts: int = 0
    fingertip_sdf: np.ndarray = field(default_factory=lambda: np.zeros(5))
    reason: str = ""


@dataclass
class OptimizationResult:
    """Result of grasp optimization."""
    success: bool = False
    original_valid: bool = False
    final_valid: bool = False
    obj_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pose_delta: np.ndarray = field(default_factory=lambda: np.zeros(24))
    iterations: int = 0
    final_loss: float = float('inf')
    message: str = ""


class MANOForward:
    """MANO forward pass to get joint and fingertip positions."""

    def __init__(self, mano_root: Path, num_pca: int = 24, device: str = "cpu"):
        import smplx
        self.device = device
        self.num_pca = num_pca

        with suppress_stdout():
            self.mano_left = smplx.create(
                str(mano_root),
                model_type='mano',
                is_rhand=False,
                use_pca=True,
                num_pca_comps=num_pca,
                flat_hand_mean=True,
                batch_size=1,
            ).to(device)

            self.mano_right = smplx.create(
                str(mano_root),
                model_type='mano',
                is_rhand=True,
                use_pca=True,
                num_pca_comps=num_pca,
                flat_hand_mean=True,
                batch_size=1,
            ).to(device)

    def forward(
        self,
        hand_pose: np.ndarray,
        global_orient: np.ndarray,
        transl: np.ndarray,
        is_right: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward MANO to get joints, fingertips, and vertices."""
        mano = self.mano_right if is_right else self.mano_left

        with torch.no_grad():
            output = mano(
                hand_pose=torch.tensor(hand_pose, dtype=torch.float32, device=self.device).view(1, -1),
                global_orient=torch.tensor(global_orient, dtype=torch.float32, device=self.device).view(1, 3),
                transl=torch.tensor(transl, dtype=torch.float32, device=self.device).view(1, 3),
            )

        joints = output.joints[0].cpu().numpy()
        vertices = output.vertices[0].cpu().numpy()
        fingertips = vertices[MANO_FINGERTIP_VERTICES]

        return joints, fingertips, vertices

    def get_hand_data(
        self,
        transl: np.ndarray,
        pose: np.ndarray,
        rot6d: np.ndarray,
        is_right: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get joints, fingertips, vertices from hand parameters."""
        rot_mat = rotation_6d_to_matrix(torch.tensor(rot6d).view(1, 6))[0].numpy()
        orient = R.from_matrix(rot_mat).as_rotvec().astype(np.float32)
        return self.forward(pose, orient, transl, is_right)

    def get_hand_data_from_repr(
        self,
        data: np.ndarray,
        frame_idx: int,
        is_right: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get joints, fingertips, and vertices from 117D representation."""
        if is_right:
            transl = data[frame_idx, 3:6]
            pose = data[frame_idx, 36:60]
            rot6d = data[frame_idx, 60:66]
        else:
            transl = data[frame_idx, 0:3]
            pose = data[frame_idx, 6:30]
            rot6d = data[frame_idx, 30:36]

        return self.get_hand_data(transl, pose, rot6d, is_right)


def compute_signed_distance(points: np.ndarray, obj_mesh: trimesh.Trimesh) -> np.ndarray:
    """Compute signed distance from points to object surface.

    Positive = outside, Negative = inside.
    """
    pq = trimesh.proximity.ProximityQuery(obj_mesh)
    return pq.signed_distance(points)


def compute_unsigned_distance(points: np.ndarray, obj_mesh: trimesh.Trimesh) -> np.ndarray:
    """Compute unsigned distance from points to object surface.

    Uses Open3D RaycastingScene when available (faster), falls back to trimesh.
    """
    flat = points.reshape(-1, 3).astype(np.float32)

    try:
        import open3d as o3d
        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(np.asarray(obj_mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(obj_mesh.faces, dtype=np.int64)),
        )
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)
        d = scene.compute_distance(o3d.core.Tensor(flat))
        return d.numpy().reshape(points.shape[:-1])
    except Exception:
        pass

    pq = trimesh.proximity.ProximityQuery(obj_mesh)
    d_flat = np.abs(pq.signed_distance(flat))
    return d_flat.reshape(points.shape[:-1])


def find_closest_surface_points(
    points: np.ndarray,
    obj_mesh: trimesh.Trimesh
) -> Tuple[np.ndarray, np.ndarray]:
    """Find closest points on object surface for each query point.

    Returns:
        closest_points: (N, 3) closest points on surface
        distances: (N,) distances to surface
    """
    closest_points, distances, _ = obj_mesh.nearest.on_surface(points)
    return closest_points, distances


def validate_grasp(
    fingertip_sdf: np.ndarray,
    contact_threshold: float = 0.03,
    min_contacts: int = 3,
    min_other_fingers: int = 2,
    require_thumb: bool = True,
) -> GraspValidation:
    """
    Validate if grasp is effective.

    Args:
        fingertip_sdf: (5,) SDF values for fingertips [Index, Middle, Pinky, Ring, Thumb]
        contact_threshold: Distance threshold for contact (meters)
        min_contacts: Minimum number of fingertips in contact
        min_other_fingers: Minimum non-thumb fingers in contact
        require_thumb: Whether thumb contact is required
    """
    result = GraspValidation(fingertip_sdf=fingertip_sdf.copy())

    contact_mask = fingertip_sdf < contact_threshold
    result.contact_count = int(contact_mask.sum())
    result.thumb_contact = bool(contact_mask[4])  # Thumb is at index 4
    result.other_finger_contacts = int(contact_mask[:4].sum())

    cond1 = result.contact_count >= min_contacts
    cond2 = result.thumb_contact if require_thumb else True
    cond3 = result.other_finger_contacts >= min_other_fingers

    result.is_valid = cond1 and cond2 and cond3

    reasons = []
    if not cond1:
        reasons.append(f"contacts={result.contact_count}<{min_contacts}")
    if require_thumb and not cond2:
        reasons.append("no_thumb")
    if not cond3:
        reasons.append(f"other_fingers={result.other_finger_contacts}<{min_other_fingers}")

    result.reason = "; ".join(reasons) if reasons else "valid"
    return result


def compute_object_offset_iterative(
    fingertips: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    min_other_fingers: int = 2,
    thumb_weight: float = 2.0,
    other_weight: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-4,
    penetration_weight: float = 3.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Compute object offset using iterative optimization.

    Iteratively finds offset that minimizes weighted distance of selected fingers
    to object surface. Thumb has higher weight. Penalizes penetration.

    Args:
        fingertips: (5, 3) fingertip positions [Index, Middle, Pinky, Ring, Thumb]
        obj_mesh: Object mesh (centered at origin)
        min_other_fingers: Number of non-thumb fingers to include
        thumb_weight: Weight for thumb (higher = more priority)
        other_weight: Weight for other fingers
        max_iter: Maximum iterations
        tol: Convergence tolerance
        penetration_weight: Extra weight multiplier for penetrating fingers
        verbose: Print optimization progress

    Returns:
        obj_offset: (3,) object position offset
    """
    # Select fingers: thumb + closest non-thumb fingers
    thumb_pos = fingertips[4]

    # Find closest non-thumb fingers to object (initial)
    other_indices = np.array([0, 1, 2, 3])  # Index, Middle, Pinky, Ring
    other_pos = fingertips[other_indices]
    other_sdf = compute_unsigned_distance(other_pos, obj_mesh)
    sorted_idx = np.argsort(other_sdf)
    selected_other_idx = other_indices[sorted_idx[:min_other_fingers]]

    # Selected finger positions: thumb first, then others
    selected_pos = np.vstack([thumb_pos, fingertips[selected_other_idx]])  # (3, 3)

    # Base weights: thumb has higher weight
    base_weights = np.array([thumb_weight] + [other_weight] * min_other_fingers)

    if verbose:
        selected_names = ['Thumb'] + [FINGERTIP_NAMES[i] for i in selected_other_idx]
        print(f"    Selected fingers: {selected_names}")
        print(f"    Base weights: {base_weights}")

    # Iterative optimization
    offset = np.zeros(3, dtype=np.float32)

    for iter_idx in range(max_iter):
        # Compute finger positions relative to current offset
        relative_pos = selected_pos - offset

        # Find closest surface points and signed distances
        closest_points, _ = find_closest_surface_points(relative_pos, obj_mesh)
        signed_dists = compute_signed_distance(relative_pos, obj_mesh)

        # Compute offset needed for each finger: finger_pos - closest_point
        # Direction: from closest_point to finger_pos
        finger_offsets = selected_pos - closest_points  # (3, 3)

        # For penetrating fingers (signed_dist < 0), we need to push object away
        # The offset direction is correct (away from finger), but we increase weight
        penetrating = signed_dists < 0
        weights = base_weights.copy()
        weights[penetrating] *= penetration_weight
        weights = weights / weights.sum()  # Normalize

        # Weighted average of offsets
        new_offset = np.sum(finger_offsets * weights[:, None], axis=0)

        # Compute change
        delta = np.linalg.norm(new_offset - offset)

        if verbose and (iter_idx < 3 or iter_idx % 10 == 0 or delta < tol):
            dist_str = ", ".join([f"{d*100:.2f}" for d in signed_dists])
            pen_str = ", ".join(["P" if p else "." for p in penetrating])
            print(f"    Iter {iter_idx}: signed_dist (cm)=[{dist_str}], pen=[{pen_str}], delta={delta*100:.4f} cm")

        # Check convergence
        if delta < tol:
            if verbose:
                print(f"    Converged at iter {iter_idx}")
            break

        offset = new_offset.astype(np.float32)

    # Final check
    if verbose:
        final_pos = selected_pos - offset
        final_signed = compute_signed_distance(final_pos, obj_mesh)
        dist_str = ", ".join([f"{d*100:.2f}" for d in final_signed])
        pen_count = np.sum(final_signed < 0)
        print(f"    Final signed distances (cm): [{dist_str}], penetrations: {pen_count}")

    return offset


def align_object_to_grasp(
    data: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    mano_forward: MANOForward,
    frame_idx: int,
    is_right: bool,
    contact_threshold: float = 0.03,
    min_other_fingers: int = 2,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, OptimizationResult]:
    """
    Align object position to grasp using thumb-first strategy (no hand pose optimization).

    Strategy:
    1. Move object so thumb SDF = 0 (thumb is priority)
    2. Verify that at least 2 non-thumb fingers are also in contact

    Hand pose is NOT modified.

    Args:
        data: (T, 117) representation
        obj_mesh: Object mesh (centered at origin)
        mano_forward: MANO forward kinematics
        frame_idx: Frame to process
        is_right: Whether to use right hand
        contact_threshold: Distance for valid contact (meters)
        min_other_fingers: Minimum non-thumb fingers required for valid grasp

    Returns:
        obj_offset: (3,) object position offset
        pose_delta: (24,) always zeros (no pose change)
        result: OptimizationResult
    """
    result = OptimizationResult()

    # Extract current parameters
    if is_right:
        transl = data[frame_idx, 3:6].copy()
        pose = data[frame_idx, 36:60].copy()
        rot6d = data[frame_idx, 60:66].copy()
    else:
        transl = data[frame_idx, 0:3].copy()
        pose = data[frame_idx, 6:30].copy()
        rot6d = data[frame_idx, 30:36].copy()

    # Get hand joint positions
    joints, ft, _ = mano_forward.get_hand_data(transl, pose, rot6d, is_right)
    all_points = np.concatenate([joints, ft], axis=0)  # (21, 3)

    # Compute initial signed distance
    init_sdf_21 = compute_signed_distance(all_points, obj_mesh)
    init_ft_sdf = init_sdf_21[16:21]  # Fingertip signed distance

    # For validation, use absolute distance (unsigned)
    init_ft_unsigned = np.abs(init_ft_sdf)

    # Validate initial grasp
    init_valid = validate_grasp(init_ft_unsigned, contact_threshold)
    result.original_valid = init_valid.is_valid

    if verbose:
        print(f"  Initial fingertip signed dist (cm): {[f'{s*100:.1f}' for s in init_ft_sdf]}")
        print(f"  Initial fingertip unsigned dist (cm): {[f'{s*100:.1f}' for s in init_ft_unsigned]}")
        print(f"  Initial validation: {init_valid.reason}")

    if init_valid.is_valid:
        result.success = True
        result.final_valid = True
        result.message = "Already valid"
        return np.zeros(3), np.zeros(24), result

    # Compute object offset using iterative optimization
    obj_offset = compute_object_offset_iterative(
        ft, obj_mesh, min_other_fingers=min_other_fingers, verbose=verbose
    )

    if verbose:
        print(f"  Object offset (cm): {obj_offset * 100}")

    # Verify final grasp by computing SDF in new object frame
    # Moving object by offset = moving hand by -offset in object frame
    points_in_obj_frame = all_points - obj_offset
    final_sdf_21 = compute_signed_distance(points_in_obj_frame, obj_mesh)
    final_ft_sdf = final_sdf_21[16:21]
    final_ft_unsigned = np.abs(final_ft_sdf)

    final_valid = validate_grasp(final_ft_unsigned, contact_threshold)

    result.obj_offset = obj_offset
    result.pose_delta = np.zeros(24, dtype=np.float32)
    result.final_valid = final_valid.is_valid
    result.success = final_valid.is_valid
    result.iterations = 0
    result.final_loss = 0.0

    if verbose:
        print(f"  Final fingertip signed dist (cm): {[f'{s*100:.1f}' for s in final_ft_sdf]}")
        print(f"  Final fingertip unsigned dist (cm): {[f'{s*100:.1f}' for s in final_ft_unsigned]}")
        print(f"  Final validation: {final_valid.reason}")

    if final_valid.is_valid:
        result.message = "Alignment successful"
    else:
        result.message = f"Alignment incomplete: {final_valid.reason}"

    return obj_offset, np.zeros(24, dtype=np.float32), result


def apply_correction(
    data: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    mano_forward: MANOForward,
    obj_offset: np.ndarray,
    pose_delta: np.ndarray,
    is_right: bool,
    transition_frame: int = 49,
    verbose: bool = False,
) -> np.ndarray:
    """
    Apply correction to the entire sequence.

    Strategy:
    - Object offset is applied to all frames (object moves)
    - Pose delta is interpolated: 0 at frame 0, full at transition frame

    Optimization:
    - Pre-compute all joint positions from original data
    - Apply offset directly to positions (no need to re-run MANO since pose unchanged)
    - Batch compute SDF for all points at once
    """
    T = data.shape[0]
    corrected = data.copy()

    # Apply object offset to all frames
    # Since object is at origin, we adjust hand positions relative to new object position
    # This is equivalent to moving the object by -offset
    # But we keep object at origin and move hands by +offset
    corrected[:, 0:3] -= obj_offset  # Left hand
    corrected[:, 3:6] -= obj_offset  # Right hand

    # Apply pose delta with interpolation
    for t in range(T):
        # Linear interpolation weight
        weight = t / transition_frame if t <= transition_frame else 1.0

        if is_right:
            corrected[t, 36:60] += pose_delta * weight
        else:
            corrected[t, 6:30] += pose_delta * weight

    # Recompute SDF for all frames (optimized batch version)
    if verbose:
        print("  Recomputing SDF for all frames (batched)...")

    # Check if pose_delta is zero - if so, we can skip MANO and just shift positions
    pose_unchanged = np.allclose(pose_delta, 0)

    if pose_unchanged:
        # Optimized path: pose unchanged, joints just shift by -obj_offset
        # Compute original joint positions once, then batch shift
        all_left_points = []
        all_right_points = []

        for t in range(T):
            # Use ORIGINAL data to get joint positions (before offset applied)
            left_j, left_f, _ = mano_forward.get_hand_data_from_repr(data, t, is_right=False)
            right_j, right_f, _ = mano_forward.get_hand_data_from_repr(data, t, is_right=True)

            # Shift by -obj_offset (equivalent to moving object by +obj_offset)
            left_all = np.concatenate([left_j, left_f], axis=0) - obj_offset
            right_all = np.concatenate([right_j, right_f], axis=0) - obj_offset

            all_left_points.append(left_all)
            all_right_points.append(right_all)

        # Stack all points: (T, 21, 3)
        all_left_points = np.stack(all_left_points, axis=0)  # (T, 21, 3)
        all_right_points = np.stack(all_right_points, axis=0)  # (T, 21, 3)

        # Batch compute SDF using Open3D (faster) or trimesh fallback
        all_left_sdf = compute_unsigned_distance(all_left_points, obj_mesh)  # (T, 21)
        all_right_sdf = compute_unsigned_distance(all_right_points, obj_mesh)  # (T, 21)

        corrected[:, 66:87] = all_left_sdf
        corrected[:, 87:108] = all_right_sdf
    else:
        # Fallback: pose changed, need to re-run MANO for each frame
        all_left_points = []
        all_right_points = []

        for t in range(T):
            left_j, left_f, _ = mano_forward.get_hand_data_from_repr(corrected, t, is_right=False)
            right_j, right_f, _ = mano_forward.get_hand_data_from_repr(corrected, t, is_right=True)

            left_all = np.concatenate([left_j, left_f], axis=0)
            right_all = np.concatenate([right_j, right_f], axis=0)

            all_left_points.append(left_all)
            all_right_points.append(right_all)

        # Stack all points: (T, 21, 3)
        all_left_points = np.stack(all_left_points, axis=0)  # (T, 21, 3)
        all_right_points = np.stack(all_right_points, axis=0)  # (T, 21, 3)

        # Batch compute SDF using Open3D (faster) or trimesh fallback
        all_left_sdf = compute_unsigned_distance(all_left_points, obj_mesh)  # (T, 21)
        all_right_sdf = compute_unsigned_distance(all_right_points, obj_mesh)  # (T, 21)

        corrected[:, 66:87] = all_left_sdf
        corrected[:, 87:108] = all_right_sdf

    return corrected


def process_single_file(
    input_path: Path,
    mesh_path: Path,
    mano_forward: MANOForward,
    output_path: Optional[Path] = None,
    transition_frame: int = 49,
    contact_threshold: float = 0.03,
    min_other_fingers: int = 2,
    verbose: bool = True,
) -> Dict:
    """Process a single grasp sequence file."""
    if verbose:
        print(f"Processing: {input_path.name}")

    data = np.load(input_path)
    if data.shape[1] != 117:
        raise ValueError(f"Expected 117D, got {data.shape[1]}D")

    obj_mesh = trimesh.load(mesh_path, process=False)
    obj_mesh.vertices = obj_mesh.vertices @ EGODEX_TO_GRAB_TRANSFORM.T
    centroid = obj_mesh.centroid.copy()
    obj_mesh.vertices = obj_mesh.vertices - centroid

    # Determine active hand based on global position displacement
    # The hand that moves more throughout the sequence is the grasping hand
    left_transl = data[:, 0:3]  # (T, 3)
    right_transl = data[:, 3:6]  # (T, 3)

    # Compute total displacement (sum of frame-to-frame distances)
    left_displacement = np.sum(np.linalg.norm(np.diff(left_transl, axis=0), axis=1))
    right_displacement = np.sum(np.linalg.norm(np.diff(right_transl, axis=0), axis=1))

    if right_displacement > left_displacement:
        is_right = True
        active_hand = 'right'
    else:
        is_right = False
        active_hand = 'left'

    if verbose:
        print(f"  Left hand displacement: {left_displacement*100:.1f} cm")
        print(f"  Right hand displacement: {right_displacement*100:.1f} cm")
        print(f"  Active hand: {active_hand} (is_right={is_right})")

    # Align object to grasp center
    obj_offset, pose_delta, opt_result = align_object_to_grasp(
        data, obj_mesh, mano_forward,
        frame_idx=transition_frame,
        is_right=is_right,
        contact_threshold=contact_threshold,
        min_other_fingers=min_other_fingers,
        verbose=verbose,
    )

    info = {
        'active_hand': active_hand,
        'original_valid': opt_result.original_valid,
        'final_valid': opt_result.final_valid,
        'success': opt_result.success,
        'obj_offset_cm': (obj_offset * 100).tolist(),
        'pose_delta_norm': float(np.linalg.norm(pose_delta)),
        'iterations': opt_result.iterations,
        'final_loss': opt_result.final_loss,
        'message': opt_result.message,
    }

    if opt_result.success:
        corrected_data = apply_correction(
            data, obj_mesh, mano_forward,
            obj_offset, pose_delta, is_right,
            transition_frame=transition_frame,
            verbose=verbose,
        )

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(output_path, corrected_data)
            if verbose:
                print(f"  Saved to: {output_path}")
    else:
        if verbose:
            print(f"  SKIP: {opt_result.message}")

    return info


def main():
    parser = argparse.ArgumentParser(description="Post-process grasp sequences")
    parser.add_argument("--input", type=str, help="Input .npy file")
    parser.add_argument("--mesh", type=str, help="Object mesh .ply file")
    parser.add_argument("--output", type=str, help="Output .npy file (default: {input}_corrected.npy)")
    parser.add_argument("--data_root", type=str, help="Data root for batch processing")
    parser.add_argument("--output_suffix", type=str, default="_corrected", help="Output suffix")
    parser.add_argument("--mano_root", type=str, default="../aitviewer/data/smplx")
    parser.add_argument("--transition_frame", type=int, default=49)
    parser.add_argument("--contact_threshold", type=float, default=0.03,
                        help="Distance threshold for contact (meters)")
    parser.add_argument("--min_other_fingers", type=int, default=2,
                        help="Minimum non-thumb fingers for grasp center")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    print("Loading MANO models...")
    mano_forward = MANOForward(Path(args.mano_root), device=args.device)

    if args.input:
        input_path = Path(args.input)

        if args.mesh:
            mesh_path = Path(args.mesh)
        else:
            parts = list(input_path.parts)
            for i, p in enumerate(parts):
                if p.startswith("diffh2o_representation_"):
                    parts[i] = "meshes_pointmap"
                    break
            mesh_path = Path(*parts).with_name(f"{input_path.stem}_mesh_world.ply")

        if not mesh_path.exists():
            raise FileNotFoundError(f"Mesh not found: {mesh_path}")

        # Default output path: {input_stem}_corrected.npy
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = input_path.parent / f"{input_path.stem}_corrected.npy"

        info = process_single_file(
            input_path, mesh_path, mano_forward,
            output_path=output_path,
            transition_frame=args.transition_frame,
            contact_threshold=args.contact_threshold,
            min_other_fingers=args.min_other_fingers,
            verbose=True,
        )

        print("\n" + "=" * 50)
        print(f"Original valid: {info['original_valid']}")
        print(f"Final valid: {info['final_valid']}")
        print(f"Success: {info['success']}")
        print(f"Object offset (cm): {info['obj_offset_cm']}")
        print(f"Pose delta norm: {info['pose_delta_norm']:.3f}")

    elif args.data_root:
        data_root = Path(args.data_root)
        grasp_dir = data_root / "diffh2o_representation_grasp"
        mesh_dir = data_root / "meshes_pointmap"

        grasp_files = list(grasp_dir.rglob("*.npy"))
        print(f"Found {len(grasp_files)} files")

        stats = {
            'already_valid': 0,
            'optimized': 0,
            'failed': 0,
            'no_mesh': 0,
            'error': 0
        }

        for f in tqdm(grasp_files, desc="Processing"):
            rel_path = f.relative_to(grasp_dir)
            mesh_file = mesh_dir / rel_path.parent / f"{f.stem}_mesh_world.ply"

            if not mesh_file.exists():
                stats['no_mesh'] += 1
                continue

            output_file = f.parent / f"{f.stem}{args.output_suffix}.npy"

            try:
                info = process_single_file(
                    f, mesh_file, mano_forward,
                    output_path=output_file,
                    transition_frame=args.transition_frame,
                    contact_threshold=args.contact_threshold,
                    min_other_fingers=args.min_other_fingers,
                    verbose=args.verbose,
                )

                if info['original_valid']:
                    stats['already_valid'] += 1
                elif info['success']:
                    stats['optimized'] += 1
                else:
                    stats['failed'] += 1

            except Exception as e:
                if args.verbose:
                    print(f"Error: {f.name}: {e}")
                stats['error'] += 1

        print("\n" + "=" * 50)
        print(f"Already valid: {stats['already_valid']}")
        print(f"Optimized: {stats['optimized']}")
        print(f"Failed: {stats['failed']}")
        print(f"No mesh: {stats['no_mesh']}")
        print(f"Error: {stats['error']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
