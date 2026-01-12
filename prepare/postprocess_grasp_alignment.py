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
import multiprocessing as mp
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# MANO finger pad vertex indices (palmar side of each finger segment)
# Generated via BFS from fingertips, keeping only palmar-facing vertices (normal.y < 0)
# Format: {finger_idx: [list of pad vertex indices]}
MANO_FINGER_PAD_VERTICES = {
    # Index finger (30 vertices) - BFS from vertex 333
    0: [333, 353, 352, 324, 354, 355, 327, 351, 323, 326, 348, 349, 350, 332, 329,
        346, 322, 325, 328, 347, 343, 345, 330, 331, 342, 344, 300, 298, 340, 341],
    # Middle finger (30 vertices) - BFS from vertex 444
    1: [444, 465, 434, 433, 463, 466, 467, 437, 436, 432, 435, 461, 462, 442, 438,
        439, 458, 431, 441, 440, 459, 455, 454, 457, 412, 409, 452, 410, 453, 456],
    # Pinky finger (30 vertices) - BFS from vertex 555
    2: [555, 576, 545, 575, 577, 578, 548, 553, 574, 560, 571, 572, 573, 547, 550,
        559, 569, 570, 566, 546, 549, 568, 567, 565, 552, 551, 523, 524, 564, 521],
    # Ring finger (30 vertices) - BFS from vertex 672
    3: [672, 692, 693, 677, 691, 694, 695, 665, 676, 688, 689, 690, 670, 664, 642,
        686, 687, 683, 666, 667, 663, 685, 639, 684, 682, 668, 669, 618, 640, 621],
    # Thumb (30 vertices) - BFS from vertex 745
    4: [745, 730, 766, 735, 728, 717, 720, 764, 768, 738, 734, 718, 767, 743, 763,
        737, 733, 721, 762, 740, 739, 756, 760, 736, 732, 709, 741, 742, 755, 710],
}

def get_finger_pad_vertices(finger_indices: np.ndarray) -> np.ndarray:
    """Get all finger pad vertex indices for selected fingers."""
    vertices = []
    for idx in finger_indices:
        vertices.extend(MANO_FINGER_PAD_VERTICES[idx])
    return np.array(vertices, dtype=np.int64)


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

    Positive = outside, Negative = inside (penetrating).

    Note: trimesh's signed_distance returns positive for inside, negative for outside,
    so we negate it to match the standard SDF convention.
    """
    pq = trimesh.proximity.ProximityQuery(obj_mesh)
    return -pq.signed_distance(points)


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
    contact_threshold: float = 0.01,
    min_contacts: int = 3,
    min_other_fingers: int = 2,
    require_thumb: bool = True,
    signed_sdf: np.ndarray = None,
    max_penetration: float = 0.01,
) -> GraspValidation:
    """
    Validate if grasp is effective.

    Args:
        fingertip_sdf: (5,) unsigned SDF values for fingertips [Index, Middle, Pinky, Ring, Thumb]
        contact_threshold: Distance threshold for contact (meters)
        min_contacts: Minimum number of fingertips in contact
        min_other_fingers: Minimum non-thumb fingers in contact
        require_thumb: Whether thumb contact is required
        signed_sdf: (5,) signed SDF values (negative = penetrating). If provided, checks penetration.
        max_penetration: Maximum allowed penetration depth (meters). Deeper penetration = invalid.
    """
    result = GraspValidation(fingertip_sdf=fingertip_sdf.copy())

    # Contact: close enough but not too deep penetration
    contact_mask = fingertip_sdf < contact_threshold

    # If signed SDF provided, filter out deep penetrations
    if signed_sdf is not None:
        deep_penetration = signed_sdf < -max_penetration
        contact_mask = contact_mask & ~deep_penetration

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

    # Add penetration info
    if signed_sdf is not None:
        pen_count = int((signed_sdf < -max_penetration).sum())
        if pen_count > 0:
            reasons.append(f"deep_pen={pen_count}")

    result.reason = "; ".join(reasons) if reasons else "valid"
    return result


def compute_object_offset_iterative(
    fingertips: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    hand_vertices: np.ndarray = None,
    min_other_fingers: int = 2,
    thumb_weight: float = 2.0,
    other_weight: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-4,
    penetration_weight: float = 3.0,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute object offset using iterative optimization.

    Iteratively finds offset that minimizes weighted distance of selected fingers
    to object surface. Thumb has higher weight. Penalizes penetration using
    finger pad vertices for more comprehensive detection.

    Args:
        fingertips: (5, 3) fingertip positions [Index, Middle, Pinky, Ring, Thumb]
        obj_mesh: Object mesh (centered at origin)
        hand_vertices: (778, 3) MANO hand vertices for finger pad penetration detection
        min_other_fingers: Number of non-thumb fingers to include
        thumb_weight: Weight for thumb (higher = more priority)
        other_weight: Weight for other fingers
        max_iter: Maximum iterations
        tol: Convergence tolerance
        penetration_weight: Extra weight multiplier for penetrating fingers
        verbose: Print optimization progress

    Returns:
        obj_offset: (3,) object position offset
        selected_indices: (K+1,) selected finger indices [thumb, other1, other2, ...]
    """
    # Select fingers: thumb + closest non-thumb fingers
    thumb_pos = fingertips[4]

    # Find closest non-thumb fingers to object (initial)
    other_indices = np.array([0, 1, 2, 3])  # Index, Middle, Pinky, Ring
    other_pos = fingertips[other_indices]
    other_sdf = compute_unsigned_distance(other_pos, obj_mesh)
    sorted_idx = np.argsort(other_sdf)
    selected_other_idx = other_indices[sorted_idx[:min_other_fingers]]

    # Selected finger indices: [thumb, other1, other2, ...]
    selected_indices = np.array([4] + selected_other_idx.tolist())

    # Selected finger positions: thumb first, then others
    selected_pos = np.vstack([thumb_pos, fingertips[selected_other_idx]])  # (K+1, 3)
    num_selected = len(selected_indices)

    # Get finger pad vertices for selected fingers (for penetration detection)
    if hand_vertices is not None:
        finger_pad_indices = get_finger_pad_vertices(selected_indices)
        finger_pad_pos = hand_vertices[finger_pad_indices]  # (N_pad, 3)
        # Create mapping from pad vertex to finger index
        pad_to_finger = []
        for i, finger_idx in enumerate(selected_indices):
            num_pad = len(MANO_FINGER_PAD_VERTICES[finger_idx])
            pad_to_finger.extend([i] * num_pad)
        pad_to_finger = np.array(pad_to_finger)
    else:
        finger_pad_pos = None
        pad_to_finger = None

    # Base weights: thumb has higher weight
    base_weights = np.array([thumb_weight] + [other_weight] * min_other_fingers)

    if verbose:
        selected_names = ['Thumb'] + [FINGERTIP_NAMES[i] for i in selected_other_idx]
        print(f"    Selected fingers: {selected_names}")
        print(f"    Base weights: {base_weights}")
        if finger_pad_pos is not None:
            print(f"    Using {len(finger_pad_indices)} finger pad vertices for penetration detection")

    # Iterative optimization
    offset = np.zeros(3, dtype=np.float32)

    for iter_idx in range(max_iter):
        # Compute finger positions relative to current offset
        relative_pos = selected_pos - offset

        # Find closest surface points and signed distances for fingertips
        closest_points, _ = find_closest_surface_points(relative_pos, obj_mesh)
        signed_dists = compute_signed_distance(relative_pos, obj_mesh)

        # Compute offset needed for each finger: finger_pos - closest_point
        # Direction: from closest_point to finger_pos
        finger_offsets = selected_pos - closest_points  # (K+1, 3)

        # Determine penetration status using finger pad vertices
        if finger_pad_pos is not None:
            # Check penetration for all finger pad vertices
            pad_relative_pos = finger_pad_pos - offset
            pad_signed_dists = compute_signed_distance(pad_relative_pos, obj_mesh)
            pad_penetrating = pad_signed_dists < 0

            # Aggregate penetration by finger: a finger is penetrating if any of its pad vertices penetrate
            finger_penetrating = np.zeros(num_selected, dtype=bool)
            finger_max_penetration = np.zeros(num_selected)
            for i in range(num_selected):
                finger_mask = pad_to_finger == i
                if np.any(pad_penetrating[finger_mask]):
                    finger_penetrating[i] = True
                    # Track max penetration depth for this finger
                    finger_max_penetration[i] = np.max(-pad_signed_dists[finger_mask])

            penetrating = finger_penetrating
        else:
            # Fallback to fingertip-only detection
            penetrating = signed_dists < 0
            finger_max_penetration = np.maximum(-signed_dists, 0)

        # Adjust weights based on penetration
        weights = base_weights.copy()
        # Scale weight by penetration depth (deeper = higher weight)
        for i in range(num_selected):
            if penetrating[i]:
                # Weight multiplier scales with penetration depth
                depth_factor = 1.0 + finger_max_penetration[i] * 100  # Scale by depth in cm
                weights[i] *= penetration_weight * min(depth_factor, 5.0)  # Cap at 5x

        weights = weights / weights.sum()  # Normalize

        # Weighted average of offsets
        new_offset = np.sum(finger_offsets * weights[:, None], axis=0)

        # Compute change
        delta = np.linalg.norm(new_offset - offset)

        if verbose and (iter_idx < 3 or iter_idx % 10 == 0 or delta < tol):
            dist_str = ", ".join([f"{d*100:.2f}" for d in signed_dists])
            pen_str = ", ".join(["P" if p else "." for p in penetrating])
            if finger_pad_pos is not None:
                pad_pen_count = int(pad_penetrating.sum())
                print(f"    Iter {iter_idx}: tip_dist (cm)=[{dist_str}], finger_pen=[{pen_str}], "
                      f"pad_pen={pad_pen_count}, delta={delta*100:.4f} cm")
            else:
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
        tip_pen_count = int(np.sum(final_signed < 0))
        if finger_pad_pos is not None:
            final_pad_pos = finger_pad_pos - offset
            final_pad_signed = compute_signed_distance(final_pad_pos, obj_mesh)
            pad_pen_count = int(np.sum(final_pad_signed < 0))
            print(f"    Final: tip_dist (cm)=[{dist_str}], tip_pen={tip_pen_count}, pad_pen={pad_pen_count}")
        else:
            print(f"    Final signed distances (cm): [{dist_str}], penetrations: {tip_pen_count}")

    return offset, selected_indices


def finetune_mano_pose(
    mano_forward: 'MANOForward',
    transl: np.ndarray,
    pose: np.ndarray,
    rot6d: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    is_right: bool,
    selected_finger_indices: np.ndarray,
    obj_offset: np.ndarray,
    thumb_weight: float = 2.0,
    other_weight: float = 1.0,
    penetration_penalty: float = 10.0,
    lr: float = 0.01,
    max_iter: int = 100,
    tol: float = 1e-5,
    pose_reg: float = 0.1,
    verbose: bool = False,
) -> Tuple[np.ndarray, float, int]:
    """
    Fine-tune MANO pose parameters to improve grasp quality.

    Uses gradient-based optimization to minimize weighted fingertip-to-surface
    distance while avoiding penetration.

    Args:
        mano_forward: MANO forward kinematics
        transl: (3,) hand translation
        pose: (24,) MANO PCA pose parameters
        rot6d: (6,) hand rotation in 6D representation
        obj_mesh: Object mesh (centered at origin)
        is_right: Whether to use right hand
        selected_finger_indices: (K,) indices of fingers to optimize (0-4)
        obj_offset: (3,) object position offset from iterative optimization
        thumb_weight: Weight for thumb distance
        other_weight: Weight for other finger distances
        penetration_penalty: Penalty for penetration
        lr: Learning rate
        max_iter: Maximum optimization iterations
        tol: Convergence tolerance
        pose_reg: Regularization weight for pose deviation
        verbose: Print optimization progress

    Returns:
        pose_delta: (24,) change in pose parameters
        final_loss: Final loss value
        iterations: Number of iterations
    """
    device = mano_forward.device
    mano = mano_forward.mano_right if is_right else mano_forward.mano_left

    # Convert rotation
    rot_mat = rotation_6d_to_matrix(torch.tensor(rot6d).view(1, 6))[0].numpy()
    orient = R.from_matrix(rot_mat).as_rotvec().astype(np.float32)

    # Create tensors
    transl_t = torch.tensor(transl, dtype=torch.float32, device=device).view(1, 3)
    orient_t = torch.tensor(orient, dtype=torch.float32, device=device).view(1, 3)
    pose_init = torch.tensor(pose, dtype=torch.float32, device=device).view(1, -1)
    obj_offset_t = torch.tensor(obj_offset, dtype=torch.float32, device=device)

    # Pose delta as optimizable parameter
    pose_delta = torch.zeros_like(pose_init, requires_grad=True)

    # Build weight array
    num_selected = len(selected_finger_indices)
    weights = []
    for idx in selected_finger_indices:
        if idx == 4:  # Thumb
            weights.append(thumb_weight)
        else:
            weights.append(other_weight)
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    weights = weights / weights.sum()

    # Optimizer
    optimizer = torch.optim.Adam([pose_delta], lr=lr)

    # Precompute mesh vertices for differentiable distance approximation
    # Note: Using distance to nearest vertex as approximation for surface distance
    vertices_mesh = torch.tensor(
        np.asarray(obj_mesh.vertices), dtype=torch.float32, device=device
    )

    # Get finger pad vertices for selected fingers (for penetration detection)
    finger_pad_vertex_indices = get_finger_pad_vertices(selected_finger_indices)
    finger_pad_indices_t = torch.tensor(finger_pad_vertex_indices, device=device, dtype=torch.long)

    if verbose:
        print(f"    MANO pose fine-tuning: selected fingers = {selected_finger_indices}")
        print(f"    Using {len(finger_pad_vertex_indices)} finger pad vertices for penetration detection")

    prev_loss = float('inf')
    final_iter = 0

    for iter_idx in range(max_iter):
        optimizer.zero_grad()

        # Forward MANO with current pose
        current_pose = pose_init + pose_delta
        output = mano(
            hand_pose=current_pose,
            global_orient=orient_t,
            transl=transl_t,
        )
        vertices = output.vertices[0]  # (778, 3)

        # Get fingertip positions (in world frame, then shift by obj_offset)
        fingertip_vertices = torch.tensor(MANO_FINGERTIP_VERTICES, device=device)
        fingertips = vertices[fingertip_vertices]  # (5, 3)
        selected_fingertips = fingertips[selected_finger_indices]  # (K, 3)

        # Transform to object frame (object moved by obj_offset)
        fingertips_in_obj = selected_fingertips - obj_offset_t  # (K, 3)

        # Compute distance to mesh surface (approximate using nearest vertex)
        # For differentiability, we use squared distance to nearest vertex
        dists_sq = torch.cdist(fingertips_in_obj.unsqueeze(0), vertices_mesh.unsqueeze(0))[0]  # (K, V)
        min_dist_sq, _ = dists_sq.min(dim=1)  # (K,)

        # Weighted distance loss (for fingertips to contact surface)
        dist_loss = (weights * min_dist_sq).sum()

        # Penetration penalty: use finger pad vertices for more comprehensive detection
        finger_pad_points = vertices[finger_pad_indices_t]  # (N_pad, 3)
        finger_pad_in_obj = finger_pad_points - obj_offset_t  # (N_pad, 3)

        with torch.no_grad():
            # Check penetration for all finger pad vertices
            pad_pts_np = finger_pad_in_obj.detach().cpu().numpy()
            pad_signed_dist = compute_signed_distance(pad_pts_np, obj_mesh)
            pad_penetrating = pad_signed_dist < 0
            pad_penetration_depth = np.maximum(-pad_signed_dist, 0)  # Depth is positive for penetration

        # Penetration loss: penalize based on penetration depth
        if np.any(pad_penetrating):
            # Use penetration depth as penalty (deeper = higher penalty)
            pen_depth_t = torch.tensor(pad_penetration_depth, dtype=torch.float32, device=device)

            # Compute differentiable distance to surface for penetrating points
            pad_dists_sq = torch.cdist(finger_pad_in_obj.unsqueeze(0), vertices_mesh.unsqueeze(0))[0]
            pad_min_dist_sq, _ = pad_dists_sq.min(dim=1)

            # Penetration loss: depth-weighted distance penalty
            pen_mask = torch.tensor(pad_penetrating, dtype=torch.float32, device=device)
            # Use depth as weight: deeper penetration = higher penalty
            depth_weight = pen_depth_t / (pen_depth_t.sum() + 1e-8)
            pen_loss = penetration_penalty * (pen_mask * depth_weight * pad_min_dist_sq).sum()

            # Also add direct penetration depth loss (non-differentiable but provides gradient direction)
            pen_loss = pen_loss + penetration_penalty * pen_depth_t.sum()
        else:
            pen_loss = torch.tensor(0.0, device=device)

        # Regularization: penalize large pose changes
        reg_loss = pose_reg * (pose_delta ** 2).sum()

        total_loss = dist_loss + pen_loss + reg_loss

        # Backward
        total_loss.backward()
        optimizer.step()

        loss_val = total_loss.item()

        if verbose and (iter_idx < 3 or iter_idx % 20 == 0):
            print(f"    Iter {iter_idx}: loss={loss_val:.6f} (dist={dist_loss.item():.6f}, "
                  f"pen={pen_loss.item():.6f}, reg={reg_loss.item():.6f})")

        # Check convergence
        if abs(prev_loss - loss_val) < tol:
            if verbose:
                print(f"    Converged at iter {iter_idx}")
            final_iter = iter_idx
            break

        prev_loss = loss_val
        final_iter = iter_idx

    # Return pose delta as numpy
    pose_delta_np = pose_delta.detach().cpu().numpy().flatten()

    if verbose:
        print(f"    Final pose delta norm: {np.linalg.norm(pose_delta_np):.4f}")

    return pose_delta_np, prev_loss, final_iter


def align_object_to_grasp(
    data: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    mano_forward: MANOForward,
    frame_idx: int,
    is_right: bool,
    contact_threshold: float = 0.01,
    min_other_fingers: int = 2,
    enable_pose_finetune: bool = True,
    pose_finetune_lr: float = 0.01,
    pose_finetune_max_iter: int = 100,
    pose_finetune_reg: float = 0.1,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, OptimizationResult]:
    """
    Align object position to grasp, optionally with hand pose fine-tuning.

    Strategy:
    1. Iteratively move object so selected fingers (thumb + 2 others) are close to surface
    2. If still not valid and enable_pose_finetune=True, fine-tune MANO pose parameters

    Args:
        data: (T, 117) representation
        obj_mesh: Object mesh (centered at origin)
        mano_forward: MANO forward kinematics
        frame_idx: Frame to process
        is_right: Whether to use right hand
        contact_threshold: Distance for valid contact (meters)
        min_other_fingers: Minimum non-thumb fingers required for valid grasp
        enable_pose_finetune: Whether to fine-tune MANO pose if iterative fails
        pose_finetune_lr: Learning rate for pose fine-tuning
        pose_finetune_max_iter: Max iterations for pose fine-tuning
        pose_finetune_reg: Regularization weight for pose changes

    Returns:
        obj_offset: (3,) object position offset
        pose_delta: (24,) pose parameter change (zeros if no fine-tuning)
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

    # Get hand joint positions and vertices
    joints, ft, hand_vertices = mano_forward.get_hand_data(transl, pose, rot6d, is_right)
    all_points = np.concatenate([joints, ft], axis=0)  # (21, 3)

    # Compute initial signed distance
    init_sdf_21 = compute_signed_distance(all_points, obj_mesh)
    init_ft_sdf = init_sdf_21[16:21]  # Fingertip signed distance

    # For validation, use absolute distance (unsigned)
    init_ft_unsigned = np.abs(init_ft_sdf)

    # Validate initial grasp (pass signed SDF to check penetration)
    init_valid = validate_grasp(init_ft_unsigned, contact_threshold, signed_sdf=init_ft_sdf)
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

    # Compute object offset using iterative optimization (with finger pad penetration detection)
    obj_offset, selected_indices = compute_object_offset_iterative(
        ft, obj_mesh, hand_vertices=hand_vertices, min_other_fingers=min_other_fingers, verbose=verbose
    )

    if verbose:
        print(f"  Object offset (cm): {obj_offset * 100}")

    # Verify grasp after iterative optimization
    # Moving object by offset = moving hand by -offset in object frame
    points_in_obj_frame = all_points - obj_offset
    iter_sdf_21 = compute_signed_distance(points_in_obj_frame, obj_mesh)
    iter_ft_sdf = iter_sdf_21[16:21]
    iter_ft_unsigned = np.abs(iter_ft_sdf)

    iter_valid = validate_grasp(iter_ft_unsigned, contact_threshold, signed_sdf=iter_ft_sdf)

    if verbose:
        print(f"  After iterative - fingertip signed dist (cm): {[f'{s*100:.1f}' for s in iter_ft_sdf]}")
        print(f"  After iterative - fingertip unsigned dist (cm): {[f'{s*100:.1f}' for s in iter_ft_unsigned]}")
        print(f"  After iterative - validation: {iter_valid.reason}")

    # Initialize pose_delta
    pose_delta = np.zeros(24, dtype=np.float32)

    # If still not valid and pose fine-tuning is enabled, fine-tune MANO pose
    if not iter_valid.is_valid and enable_pose_finetune:
        if verbose:
            print(f"  Iterative optimization incomplete, starting MANO pose fine-tuning...")

        pose_delta, final_loss, pose_iters = finetune_mano_pose(
            mano_forward=mano_forward,
            transl=transl,
            pose=pose,
            rot6d=rot6d,
            obj_mesh=obj_mesh,
            is_right=is_right,
            selected_finger_indices=selected_indices,
            obj_offset=obj_offset,
            lr=pose_finetune_lr,
            max_iter=pose_finetune_max_iter,
            pose_reg=pose_finetune_reg,
            verbose=verbose,
        )

        result.iterations = pose_iters
        result.final_loss = final_loss

        # Verify final grasp with updated pose
        _, final_ft, _ = mano_forward.get_hand_data(transl, pose + pose_delta, rot6d, is_right)
        final_ft_in_obj = final_ft - obj_offset
        final_ft_sdf = compute_signed_distance(final_ft_in_obj, obj_mesh)
        final_ft_unsigned = np.abs(final_ft_sdf)
        final_valid = validate_grasp(final_ft_unsigned, contact_threshold, signed_sdf=final_ft_sdf)

        if verbose:
            print(f"  After pose fine-tune - fingertip signed dist (cm): {[f'{s*100:.1f}' for s in final_ft_sdf]}")
            print(f"  After pose fine-tune - fingertip unsigned dist (cm): {[f'{s*100:.1f}' for s in final_ft_unsigned]}")
            print(f"  After pose fine-tune - validation: {final_valid.reason}")
    else:
        final_ft_sdf = iter_ft_sdf
        final_ft_unsigned = iter_ft_unsigned
        final_valid = iter_valid

    result.obj_offset = obj_offset
    result.pose_delta = pose_delta
    result.final_valid = final_valid.is_valid
    result.success = final_valid.is_valid

    if verbose:
        print(f"  Final fingertip signed dist (cm): {[f'{s*100:.1f}' for s in final_ft_sdf]}")
        print(f"  Final fingertip unsigned dist (cm): {[f'{s*100:.1f}' for s in final_ft_unsigned]}")
        print(f"  Final validation: {final_valid.reason}")

    if final_valid.is_valid:
        result.message = "Alignment successful"
    else:
        result.message = f"Alignment incomplete: {final_valid.reason}"

    return obj_offset, pose_delta, result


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
    enable_pose_finetune: bool = True,
    pose_finetune_lr: float = 0.01,
    pose_finetune_max_iter: int = 100,
    pose_finetune_reg: float = 0.1,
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
        enable_pose_finetune=enable_pose_finetune,
        pose_finetune_lr=pose_finetune_lr,
        pose_finetune_max_iter=pose_finetune_max_iter,
        pose_finetune_reg=pose_finetune_reg,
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

    # Always apply correction and save (even if validation didn't pass)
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
            status = "OK" if opt_result.success else f"WARN: {opt_result.message}"
            print(f"  Saved to: {output_path} [{status}]")

    return info


# Global MANO model for multiprocessing workers
_worker_mano_forward = None


def _init_worker(mano_root: str, device: str):
    """Initialize MANO model for worker process."""
    global _worker_mano_forward
    import os
    pid = os.getpid()
    print(f"Worker {pid} initializing MANO...", flush=True)
    _worker_mano_forward = MANOForward(Path(mano_root), device=device)
    print(f"Worker {pid} ready", flush=True)


def _process_file_worker(args_tuple: Tuple) -> Dict:
    """Worker function for multiprocessing."""
    (
        input_path,
        mesh_path,
        output_path,
        transition_frame,
        contact_threshold,
        min_other_fingers,
        enable_pose_finetune,
        pose_finetune_lr,
        pose_finetune_max_iter,
        pose_finetune_reg,
    ) = args_tuple

    global _worker_mano_forward

    try:
        info = process_single_file(
            Path(input_path),
            Path(mesh_path),
            _worker_mano_forward,
            output_path=Path(output_path) if output_path else None,
            transition_frame=transition_frame,
            contact_threshold=contact_threshold,
            min_other_fingers=min_other_fingers,
            enable_pose_finetune=enable_pose_finetune,
            pose_finetune_lr=pose_finetune_lr,
            pose_finetune_max_iter=pose_finetune_max_iter,
            pose_finetune_reg=pose_finetune_reg,
            verbose=False,
        )
        return {'status': 'success', 'info': info, 'file': str(input_path)}
    except Exception as e:
        return {'status': 'error', 'error': str(e), 'file': str(input_path)}


def process_batch_parallel(
    grasp_files: List[Path],
    mesh_dir: Path,
    grasp_dir: Path,
    output_suffix: str,
    mano_root: str,
    device: str,
    num_workers: int,
    transition_frame: int,
    contact_threshold: float,
    min_other_fingers: int,
    enable_pose_finetune: bool,
    pose_finetune_lr: float,
    pose_finetune_max_iter: int,
    pose_finetune_reg: float,
    skip_existing: bool = True,
) -> Dict:
    """Process batch of files in parallel using multiprocessing.

    Args:
        skip_existing: If True, skip files that already have output files.
    """
    # Prepare task arguments
    tasks = []
    skipped_no_mesh = 0
    skipped_existing = 0

    for f in grasp_files:
        rel_path = f.relative_to(grasp_dir)
        mesh_file = mesh_dir / rel_path.parent / f"{f.stem}_mesh_world.ply"

        if not mesh_file.exists():
            skipped_no_mesh += 1
            continue

        output_file = f.parent / f"{f.stem}{output_suffix}.npy"

        # Skip if output already exists
        if skip_existing and output_file.exists():
            skipped_existing += 1
            continue

        tasks.append((
            str(f),
            str(mesh_file),
            str(output_file),
            transition_frame,
            contact_threshold,
            min_other_fingers,
            enable_pose_finetune,
            pose_finetune_lr,
            pose_finetune_max_iter,
            pose_finetune_reg,
        ))

    print(f"Processing {len(tasks)} files with {num_workers} workers...")
    print(f"Skipped {skipped_no_mesh} files (no mesh)")
    print(f"Skipped {skipped_existing} files (already exist)")

    stats = {
        'already_valid': 0,
        'optimized': 0,
        'failed': 0,
        'no_mesh': skipped_no_mesh,
        'skipped_existing': skipped_existing,
        'error': 0
    }

    # Return early if no tasks to process
    if len(tasks) == 0:
        print("No files to process.")
        return stats

    # Use multiprocessing pool
    # Use spawn for CUDA compatibility
    ctx = mp.get_context('spawn') if 'cuda' in device else mp.get_context('fork')
    print(f"Initializing {num_workers} workers (this may take a moment)...")

    with ctx.Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(mano_root, device),
    ) as pool:
        # Use chunksize=1 for more frequent progress updates
        results = list(tqdm(
            pool.imap_unordered(_process_file_worker, tasks, chunksize=1),
            total=len(tasks),
            desc="Processing",
        ))

    # Aggregate results
    for result in results:
        if result['status'] == 'error':
            stats['error'] += 1
        else:
            info = result['info']
            if info['original_valid']:
                stats['already_valid'] += 1
            elif info['success']:
                stats['optimized'] += 1
            else:
                stats['failed'] += 1

    return stats


def main():
    parser = argparse.ArgumentParser(description="Post-process grasp sequences")
    parser.add_argument("--input", type=str, help="Input .npy file")
    parser.add_argument("--mesh", type=str, help="Object mesh .ply file")
    parser.add_argument("--output", type=str, help="Output .npy file (default: {input}_corrected.npy)")
    parser.add_argument("--data_root", type=str, help="Data root for batch processing")
    parser.add_argument("--output_suffix", type=str, default="_corrected", help="Output suffix")
    parser.add_argument("--mano_root", type=str, default="../aitviewer/data/smplx")
    parser.add_argument("--transition_frame", type=int, default=49)
    parser.add_argument("--contact_threshold", type=float, default=0.01,
                        help="Distance threshold for contact (meters)")
    parser.add_argument("--min_other_fingers", type=int, default=2,
                        help="Minimum non-thumb fingers for grasp center")
    parser.add_argument("--enable_pose_finetune", action="store_true", default=True,
                        help="Enable MANO pose fine-tuning after iterative optimization")
    parser.add_argument("--no_pose_finetune", action="store_false", dest="enable_pose_finetune",
                        help="Disable MANO pose fine-tuning")
    parser.add_argument("--pose_finetune_lr", type=float, default=0.01,
                        help="Learning rate for pose fine-tuning")
    parser.add_argument("--pose_finetune_max_iter", type=int, default=100,
                        help="Max iterations for pose fine-tuning")
    parser.add_argument("--pose_finetune_reg", type=float, default=0.1,
                        help="Regularization weight for pose changes")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel workers for batch processing")
    parser.add_argument("--skip_existing", action="store_true", default=True,
                        help="Skip files that already have output (default: True)")
    parser.add_argument("--no_skip_existing", action="store_false", dest="skip_existing",
                        help="Reprocess all files even if output exists")
    parser.add_argument("--device", type=str, default="cuda")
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
            enable_pose_finetune=args.enable_pose_finetune,
            pose_finetune_lr=args.pose_finetune_lr,
            pose_finetune_max_iter=args.pose_finetune_max_iter,
            pose_finetune_reg=args.pose_finetune_reg,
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

        if args.num_workers > 1:
            # Parallel processing
            stats = process_batch_parallel(
                grasp_files=grasp_files,
                mesh_dir=mesh_dir,
                grasp_dir=grasp_dir,
                output_suffix=args.output_suffix,
                mano_root=args.mano_root,
                device=args.device,
                num_workers=args.num_workers,
                transition_frame=args.transition_frame,
                contact_threshold=args.contact_threshold,
                min_other_fingers=args.min_other_fingers,
                enable_pose_finetune=args.enable_pose_finetune,
                pose_finetune_lr=args.pose_finetune_lr,
                pose_finetune_max_iter=args.pose_finetune_max_iter,
                pose_finetune_reg=args.pose_finetune_reg,
                skip_existing=args.skip_existing,
            )
        else:
            # Sequential processing (original behavior)
            stats = {
                'already_valid': 0,
                'optimized': 0,
                'failed': 0,
                'no_mesh': 0,
                'skipped_existing': 0,
                'error': 0
            }

            for f in tqdm(grasp_files, desc="Processing"):
                rel_path = f.relative_to(grasp_dir)
                mesh_file = mesh_dir / rel_path.parent / f"{f.stem}_mesh_world.ply"

                if not mesh_file.exists():
                    stats['no_mesh'] += 1
                    continue

                output_file = f.parent / f"{f.stem}{args.output_suffix}.npy"

                # Skip if output already exists
                if args.skip_existing and output_file.exists():
                    stats['skipped_existing'] += 1
                    continue

                try:
                    info = process_single_file(
                        f, mesh_file, mano_forward,
                        output_path=output_file,
                        transition_frame=args.transition_frame,
                        contact_threshold=args.contact_threshold,
                        min_other_fingers=args.min_other_fingers,
                        enable_pose_finetune=args.enable_pose_finetune,
                        pose_finetune_lr=args.pose_finetune_lr,
                        pose_finetune_max_iter=args.pose_finetune_max_iter,
                        pose_finetune_reg=args.pose_finetune_reg,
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
        print(f"Skipped (existing): {stats.get('skipped_existing', 0)}")
        print(f"Already valid: {stats['already_valid']}")
        print(f"Optimized: {stats['optimized']}")
        print(f"Failed: {stats['failed']}")
        print(f"No mesh: {stats['no_mesh']}")
        print(f"Error: {stats['error']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
