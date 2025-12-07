"""Fit MANO parameters to EgoDex joint positions.

This script optimizes MANO hand pose (PCA) and global orientation to match
the 3D joint positions from EgoDex ARKit hand tracking.

The optimization uses Adam optimizer with optional batch mode and temporal
smoothness constraints. Includes coordinate transformation from EgoDex to
GRAB/DiffH2O coordinate system.

Example:
  # Process a single sequence
  python prepare/fit_mano_to_egodex.py \
    --single_meta dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --out_dir dataset/EGODEX_HANDS/mano_fits

  # Process all sequences with batch optimization
  python prepare/fit_mano_to_egodex.py \
    --out_root dataset/EGODEX_HANDS \
    --use_batch

  # Process without batch mode (slower but sometimes more accurate)
  python prepare/fit_mano_to_egodex.py \
    --out_root dataset/EGODEX_HANDS \
    --no_batch
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# Suppress smplx MANO shape coefficient warning
@contextlib.contextmanager
def suppress_stdout():
    """Temporarily suppress stdout to hide smplx warnings."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield

try:
    import smplx
except ImportError:
    smplx = None

torch.set_grad_enabled(True)


# =============================================================================
# Coordinate Transformations
# =============================================================================

def get_egodex_to_grab_transform() -> np.ndarray:
    """Get 3x3 rotation matrix to transform EgoDex coordinates to GRAB coordinates.

    EgoDex uses ARKit coordinate system (Y-up, -Z forward).
    GRAB/DiffH2O uses a different convention.
    This transform aligns the two coordinate systems.
    """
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


def transform_points(points: np.ndarray, R_mat: np.ndarray) -> np.ndarray:
    """Transform points by rotation matrix. Points shape: (..., 3)"""
    return points @ R_mat.T


def transform_rotation_matrix(rot: np.ndarray, R_mat: np.ndarray) -> np.ndarray:
    """Transform a rotation matrix to new coordinate system."""
    return R_mat @ rot @ R_mat.T


# =============================================================================
# Joint Mappings
# =============================================================================

# EgoDex joint names that map to MANO joints (16 joints per hand)
# MANO order: wrist, index1-3, middle1-3, pinky1-3, ring1-3, thumb1-3
EGODEX_TO_MANO_LEFT = [
    'leftHand',  # 0: wrist
    'leftIndexFingerKnuckle',  # 1: index1 (MCP)
    'leftIndexFingerIntermediateBase',  # 2: index2 (PIP)
    'leftIndexFingerIntermediateTip',  # 3: index3 (DIP)
    'leftMiddleFingerKnuckle',  # 4: middle1
    'leftMiddleFingerIntermediateBase',  # 5: middle2
    'leftMiddleFingerIntermediateTip',  # 6: middle3
    'leftLittleFingerKnuckle',  # 7: pinky1
    'leftLittleFingerIntermediateBase',  # 8: pinky2
    'leftLittleFingerIntermediateTip',  # 9: pinky3
    'leftRingFingerKnuckle',  # 10: ring1
    'leftRingFingerIntermediateBase',  # 11: ring2
    'leftRingFingerIntermediateTip',  # 12: ring3
    'leftThumbKnuckle',  # 13: thumb1
    'leftThumbIntermediateBase',  # 14: thumb2
    'leftThumbIntermediateTip',  # 15: thumb3
]

EGODEX_TO_MANO_RIGHT = [
    'rightHand',  # 0: wrist
    'rightIndexFingerKnuckle',  # 1: index1
    'rightIndexFingerIntermediateBase',  # 2: index2
    'rightIndexFingerIntermediateTip',  # 3: index3
    'rightMiddleFingerKnuckle',  # 4: middle1
    'rightMiddleFingerIntermediateBase',  # 5: middle2
    'rightMiddleFingerIntermediateTip',  # 6: middle3
    'rightLittleFingerKnuckle',  # 7: pinky1
    'rightLittleFingerIntermediateBase',  # 8: pinky2
    'rightLittleFingerIntermediateTip',  # 9: pinky3
    'rightRingFingerKnuckle',  # 10: ring1
    'rightRingFingerIntermediateBase',  # 11: ring2
    'rightRingFingerIntermediateTip',  # 12: ring3
    'rightThumbKnuckle',  # 13: thumb1
    'rightThumbIntermediateBase',  # 14: thumb2
    'rightThumbIntermediateTip',  # 15: thumb3
]

# Additional fingertip joints from EgoDex (for better fitting)
EGODEX_FINGERTIPS_LEFT = [
    'leftIndexFingerTip',
    'leftMiddleFingerTip',
    'leftLittleFingerTip',
    'leftRingFingerTip',
    'leftThumbTip',
]

EGODEX_FINGERTIPS_RIGHT = [
    'rightIndexFingerTip',
    'rightMiddleFingerTip',
    'rightLittleFingerTip',
    'rightRingFingerTip',
    'rightThumbTip',
]

# MANO fingertip vertex indices
MANO_FINGERTIP_VERTICES = [333, 444, 555, 672, 745]


# =============================================================================
# Data Loading
# =============================================================================

def load_egodex_joints(
    h5_path: Path,
    frame_indices: np.ndarray,
    joint_names: List[str],
) -> np.ndarray:
    """Load joint positions from EgoDex HDF5 for specified frames.

    Applies coordinate transformation from EgoDex to GRAB coordinate system.

    Args:
        h5_path: Path to EgoDex HDF5 file
        frame_indices: Array of frame indices to load
        joint_names: List of joint names to load

    Returns:
        joints: (T, J, 3) array of joint positions in GRAB coordinates
    """
    with h5py.File(h5_path, 'r') as root:
        positions = []
        for name in joint_names:
            tf = root[f'/transforms/{name}'][frame_indices]  # (T, 4, 4)
            pos = tf[:, :3, 3]  # (T, 3)
            positions.append(pos)
    joints = np.stack(positions, axis=1)  # (T, J, 3)
    # Transform to GRAB coordinate system
    joints = transform_points(joints, EGODEX_TO_GRAB_TRANSFORM)
    return joints


def load_egodex_transforms(
    h5_path: Path,
    frame_indices: np.ndarray,
    joint_names: List[str],
) -> np.ndarray:
    """Load full 4x4 transforms from EgoDex HDF5.

    Applies coordinate transformation from EgoDex to GRAB coordinate system.

    Args:
        h5_path: Path to EgoDex HDF5 file
        frame_indices: Array of frame indices to load
        joint_names: List of joint names to load

    Returns:
        transforms: (T, J, 4, 4) array of transforms in GRAB coordinates
    """
    with h5py.File(h5_path, 'r') as root:
        transforms = []
        for name in joint_names:
            tf = root[f'/transforms/{name}'][frame_indices]  # (T, 4, 4)
            transforms.append(tf)
    tfs = np.stack(transforms, axis=1)  # (T, J, 4, 4)

    # Transform to GRAB coordinate system
    T, J = tfs.shape[:2]
    for t in range(T):
        for j in range(J):
            tfs[t, j, :3, 3] = transform_points(tfs[t, j, :3, 3], EGODEX_TO_GRAB_TRANSFORM)
            tfs[t, j, :3, :3] = transform_rotation_matrix(tfs[t, j, :3, :3], EGODEX_TO_GRAB_TRANSFORM)
    return tfs


# =============================================================================
# MANO Fitters
# =============================================================================

class MANOFitter(nn.Module):
    """Optimize MANO parameters to fit target joint positions (single frame)."""

    def __init__(
        self,
        mano_root: Path,
        is_rhand: bool,
        num_pca: int = 24,
        batch_size: int = 1,
        device: str = 'cuda',
    ):
        super().__init__()
        if smplx is None:
            raise ImportError("smplx is required. Install with: pip install smplx")

        self.device = device
        self.num_pca = num_pca
        self.is_rhand = is_rhand

        # Create MANO layer
        with suppress_stdout():
            self.mano = smplx.create(
                str(mano_root),
                model_type='mano',
                is_rhand=is_rhand,
                use_pca=True,
                num_pca_comps=num_pca,
                flat_hand_mean=True,
                batch_size=batch_size,
            ).to(device)

        # Freeze MANO weights
        for param in self.mano.parameters():
            param.requires_grad = False

        # Learnable parameters
        self.hand_pose = nn.Parameter(torch.zeros(batch_size, num_pca, device=device))
        self.global_orient = nn.Parameter(torch.zeros(batch_size, 3, device=device))
        self.transl = nn.Parameter(torch.zeros(batch_size, 3, device=device))

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returns joint positions and vertices."""
        output = self.mano(
            hand_pose=self.hand_pose,
            global_orient=self.global_orient,
            transl=self.transl,
        )
        return output.joints, output.vertices

    def get_params(self) -> Dict[str, np.ndarray]:
        """Return current parameters as numpy arrays."""
        return {
            'hand_pose': self.hand_pose.detach().cpu().numpy(),
            'global_orient': self.global_orient.detach().cpu().numpy(),
            'transl': self.transl.detach().cpu().numpy(),
        }

    def set_params(
        self,
        hand_pose: Optional[np.ndarray] = None,
        global_orient: Optional[np.ndarray] = None,
        transl: Optional[np.ndarray] = None,
    ):
        """Set parameters from numpy arrays."""
        if hand_pose is not None:
            self.hand_pose.data = torch.tensor(hand_pose, dtype=torch.float32, device=self.device)
        if global_orient is not None:
            self.global_orient.data = torch.tensor(global_orient, dtype=torch.float32, device=self.device)
        if transl is not None:
            self.transl.data = torch.tensor(transl, dtype=torch.float32, device=self.device)


class MANOBatchFitter(nn.Module):
    """Batch optimize MANO parameters for multiple frames with temporal smoothness."""

    def __init__(
        self,
        mano_root: Path,
        is_rhand: bool,
        num_pca: int = 24,
        batch_size: int = 1,
        device: str = 'cuda',
    ):
        super().__init__()
        if smplx is None:
            raise ImportError("smplx is required. Install with: pip install smplx")

        self.device = device
        self.num_pca = num_pca
        self.is_rhand = is_rhand
        self.batch_size = batch_size

        with suppress_stdout():
            self.mano = smplx.create(
                str(mano_root),
                model_type='mano',
                is_rhand=is_rhand,
                use_pca=True,
                num_pca_comps=num_pca,
                flat_hand_mean=True,
                batch_size=batch_size,
            ).to(device)

        for param in self.mano.parameters():
            param.requires_grad = False

        self.hand_pose = nn.Parameter(torch.zeros(batch_size, num_pca, device=device))
        self.global_orient = nn.Parameter(torch.zeros(batch_size, 3, device=device))
        self.transl = nn.Parameter(torch.zeros(batch_size, 3, device=device))

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        output = self.mano(
            hand_pose=self.hand_pose,
            global_orient=self.global_orient,
            transl=self.transl,
        )
        return output.joints, output.vertices

    def get_params(self) -> Dict[str, np.ndarray]:
        return {
            'hand_pose': self.hand_pose.detach().cpu().numpy(),
            'global_orient': self.global_orient.detach().cpu().numpy(),
            'transl': self.transl.detach().cpu().numpy(),
        }


# =============================================================================
# Fitting Functions
# =============================================================================

def fit_mano_to_joints(
    target_joints: np.ndarray,
    mano_root: Path,
    is_rhand: bool,
    num_pca: int = 24,
    num_iters: int = 500,
    lr: float = 0.01,
    device: str = 'cuda',
    init_transl: Optional[np.ndarray] = None,
    init_orient: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit MANO parameters to target joint positions for a single frame.

    Uses 21 joints (16 MANO joints + 5 fingertips from vertices) for better accuracy.

    Args:
        target_joints: (21, 3) target joint positions (16 joints + 5 fingertips)
        mano_root: Path to MANO model
        is_rhand: True for right hand
        num_pca: Number of PCA components
        num_iters: Optimization iterations
        lr: Learning rate
        device: torch device
        init_transl: Initial translation (warm start)
        init_orient: Initial orientation (warm start)
        verbose: Print progress

    Returns:
        hand_pose: (num_pca,) PCA coefficients
        global_orient: (3,) axis-angle orientation
        transl: (3,) translation
        loss: Final loss value
    """
    fitter = MANOFitter(mano_root, is_rhand, num_pca, batch_size=1, device=device)

    # Initialize translation from target wrist position
    if init_transl is not None:
        fitter.transl.data = torch.tensor(init_transl.reshape(1, 3), dtype=torch.float32, device=device)
    else:
        fitter.transl.data = torch.tensor(target_joints[0:1], dtype=torch.float32, device=device)

    if init_orient is not None:
        fitter.global_orient.data = torch.tensor(init_orient.reshape(1, 3), dtype=torch.float32, device=device)

    target_all = torch.tensor(target_joints, dtype=torch.float32, device=device).unsqueeze(0)  # (1, J, 3)

    # Joint weights: higher weight for wrist, distal joints, and fingertips
    J = target_all.shape[1]
    weights = torch.ones(J, device=device)
    if J > 0:
        weights[0] = 5.0  # wrist
    # Distal joints (DIP)
    for idx in [3, 6, 9, 12, 15]:
        if idx < J:
            weights[idx] = 2.0
    # Fingertips (if using 21 joints)
    for idx in [16, 17, 18, 19, 20]:
        if idx < J:
            weights[idx] = 3.0

    optimizer = optim.Adam(fitter.parameters(), lr=lr)

    best_loss = float('inf')
    best_params = None

    for i in range(num_iters):
        optimizer.zero_grad()
        pred_joints, pred_vertices = fitter()

        # Concatenate MANO joints with fingertip vertices
        pred_fingertips = pred_vertices[:, MANO_FINGERTIP_VERTICES, :]
        pred_all = torch.cat([pred_joints, pred_fingertips], dim=1)

        # Weighted MSE loss
        diff = (pred_all[:, :J] - target_all) ** 2
        weighted_diff = diff * weights.view(1, -1, 1)
        loss = weighted_diff.mean()

        # Regularization on hand pose
        reg_loss = 0.001 * (fitter.hand_pose ** 2).mean()
        total_loss = loss + reg_loss

        total_loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_params = fitter.get_params()

        if verbose and i % 100 == 0:
            print(f'  Iter {i}: loss={loss.item():.6f}')

    # Restore best parameters
    if best_params is not None:
        fitter.set_params(**best_params)

    params = fitter.get_params()
    return (
        params['hand_pose'][0],
        params['global_orient'][0],
        params['transl'][0],
        best_loss,
    )


def fit_mano_batch(
    target_joints: np.ndarray,
    init_orients: np.ndarray,
    init_transls: np.ndarray,
    mano_root: Path,
    is_rhand: bool,
    num_pca: int = 24,
    num_iters: int = 300,
    lr: float = 0.01,
    temporal_weight: float = 0.1,
    init_poses: Optional[np.ndarray] = None,
    device: str = 'cuda',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit MANO parameters to target joint positions for multiple frames in batch.

    Uses two-stage optimization:
    - Stage 1: High temporal weight for global consistency (30% of iterations)
    - Stage 2: Lower temporal weight for per-frame refinement (70% of iterations)

    Args:
        target_joints: (T, J, 3) target joint positions
        init_orients: (T, 3) initial global orientations (axis-angle)
        init_transls: (T, 3) initial translations
        mano_root: Path to MANO model
        is_rhand: Whether fitting right hand
        num_pca: Number of PCA components
        num_iters: Number of optimization iterations
        lr: Learning rate
        temporal_weight: Weight for temporal smoothness loss
        init_poses: (T, num_pca) initial hand poses (optional)
        device: torch device

    Returns:
        hand_pose: (T, num_pca) optimized hand poses
        global_orient: (T, 3) optimized global orientations
        transl: (T, 3) optimized translations
    """
    T = target_joints.shape[0]
    J = target_joints.shape[1]

    fitter = MANOBatchFitter(mano_root, is_rhand, num_pca, batch_size=T, device=device)

    # Initialize parameters
    fitter.transl.data = torch.tensor(init_transls, dtype=torch.float32, device=device)
    fitter.global_orient.data = torch.tensor(init_orients, dtype=torch.float32, device=device)
    if init_poses is not None:
        fitter.hand_pose.data = torch.tensor(init_poses, dtype=torch.float32, device=device)

    target_all = torch.tensor(target_joints, dtype=torch.float32, device=device)  # (T, J, 3)

    # Joint weights
    weights = torch.ones(J, device=device)
    if J > 0:
        weights[0] = 5.0  # wrist
    for idx in [3, 6, 9, 12, 15]:  # distal joints
        if idx < J:
            weights[idx] = 2.0
    for idx in [16, 17, 18, 19, 20]:  # fingertips
        if idx < J:
            weights[idx] = 3.0

    optimizer = optim.Adam(fitter.parameters(), lr=lr)

    best_loss = float('inf')
    best_params = None

    # Two-stage optimization
    stage1_iters = int(num_iters * 0.3)  # 30% for global consistency
    stage2_iters = num_iters - stage1_iters  # 70% for refinement

    # Stage 1: High temporal weight for global consistency
    for _ in range(stage1_iters):
        optimizer.zero_grad()
        pred_joints, pred_vertices = fitter()

        pred_fingertips = pred_vertices[:, MANO_FINGERTIP_VERTICES, :]
        pred_all = torch.cat([pred_joints, pred_fingertips], dim=1)

        diff = (pred_all[:, :J] - target_all) ** 2
        weighted_diff = diff * weights.view(1, -1, 1)
        joint_loss = weighted_diff.mean()

        reg_loss = 0.001 * (fitter.hand_pose ** 2).mean()

        # Higher temporal weight in stage 1
        if T > 1:
            pose_diff = fitter.hand_pose[1:] - fitter.hand_pose[:-1]
            orient_diff = fitter.global_orient[1:] - fitter.global_orient[:-1]
            transl_diff = fitter.transl[1:] - fitter.transl[:-1]
            temporal_loss = (temporal_weight * 3.0) * (
                (pose_diff ** 2).mean() +
                (orient_diff ** 2).mean() +
                (transl_diff ** 2).mean()
            )
        else:
            temporal_loss = 0.0

        total_loss = joint_loss + reg_loss + temporal_loss
        total_loss.backward()
        optimizer.step()

        if joint_loss.item() < best_loss:
            best_loss = joint_loss.item()
            best_params = fitter.get_params()

    # Stage 2: Lower temporal weight for per-frame refinement
    for _ in range(stage2_iters):
        optimizer.zero_grad()
        pred_joints, pred_vertices = fitter()

        pred_fingertips = pred_vertices[:, MANO_FINGERTIP_VERTICES, :]
        pred_all = torch.cat([pred_joints, pred_fingertips], dim=1)

        diff = (pred_all[:, :J] - target_all) ** 2
        weighted_diff = diff * weights.view(1, -1, 1)
        joint_loss = weighted_diff.mean()

        reg_loss = 0.001 * (fitter.hand_pose ** 2).mean()

        # Lower temporal weight in stage 2
        if T > 1 and temporal_weight > 0:
            pose_diff = fitter.hand_pose[1:] - fitter.hand_pose[:-1]
            orient_diff = fitter.global_orient[1:] - fitter.global_orient[:-1]
            transl_diff = fitter.transl[1:] - fitter.transl[:-1]
            temporal_loss = (temporal_weight * 0.5) * (
                (pose_diff ** 2).mean() +
                (orient_diff ** 2).mean() +
                (transl_diff ** 2).mean()
            )
        else:
            temporal_loss = 0.0

        total_loss = joint_loss + reg_loss + temporal_loss
        total_loss.backward()
        optimizer.step()

        if joint_loss.item() < best_loss:
            best_loss = joint_loss.item()
            best_params = fitter.get_params()

    if best_params is not None:
        return best_params['hand_pose'], best_params['global_orient'], best_params['transl']

    params = fitter.get_params()
    return params['hand_pose'], params['global_orient'], params['transl']


def fit_sequence(
    h5_path: Path,
    frame_indices: np.ndarray,
    mano_root: Path,
    num_pca: int = 24,
    num_iters: int = 300,
    device: str = 'cuda',
    use_batch: bool = True,
    batch_size: int = 0,
    temporal_weight: float = 0.1,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """Fit MANO to an entire sequence of EgoDex frames.

    Args:
        h5_path: Path to EgoDex HDF5 file
        frame_indices: Array of frame indices to process
        mano_root: Path to MANO model
        num_pca: Number of PCA components
        num_iters: Optimization iterations
        device: torch device
        use_batch: If True, use batch fitting with temporal smoothness
        batch_size: Maximum batch size (0 = all frames at once)
        temporal_weight: Weight for temporal smoothness in batch mode
        verbose: Print progress

    Returns:
        Dictionary with keys:
            left_hand_pose: (T, num_pca)
            left_global_orient: (T, 3)
            left_transl: (T, 3)
            right_hand_pose: (T, num_pca)
            right_global_orient: (T, 3)
            right_transl: (T, 3)
    """
    T = len(frame_indices)

    # Load EgoDex joints (16 joints + 5 fingertips = 21 joints)
    left_joints = load_egodex_joints(
        h5_path, frame_indices, EGODEX_TO_MANO_LEFT + EGODEX_FINGERTIPS_LEFT
    )
    right_joints = load_egodex_joints(
        h5_path, frame_indices, EGODEX_TO_MANO_RIGHT + EGODEX_FINGERTIPS_RIGHT
    )

    # Load wrist transforms for initialization
    left_wrist_tf = load_egodex_transforms(h5_path, frame_indices, ['leftHand'])[:, 0]
    right_wrist_tf = load_egodex_transforms(h5_path, frame_indices, ['rightHand'])[:, 0]

    results = {
        'left_hand_pose': np.zeros((T, num_pca), dtype=np.float32),
        'left_global_orient': np.zeros((T, 3), dtype=np.float32),
        'left_transl': np.zeros((T, 3), dtype=np.float32),
        'right_hand_pose': np.zeros((T, num_pca), dtype=np.float32),
        'right_global_orient': np.zeros((T, 3), dtype=np.float32),
        'right_transl': np.zeros((T, 3), dtype=np.float32),
    }

    if verbose:
        print(f'Fitting MANO to {T} frames (batch={use_batch})...')

    if use_batch:
        # Batch fitting mode
        actual_batch_size = batch_size if batch_size > 0 else T

        # Quick sequential initialization (few iterations per frame)
        quick_iters = 30

        # Left hand quick init
        left_init_poses = np.zeros((T, num_pca), dtype=np.float32)
        left_init_orients = np.zeros((T, 3), dtype=np.float32)
        left_init_transls = np.zeros((T, 3), dtype=np.float32)

        prev_orient = None
        prev_transl = None
        for t in tqdm(range(T), desc='Left hand (init)', disable=not verbose):
            wrist_rot = left_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = left_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                left_joints[t],
                mano_root,
                is_rhand=False,
                num_pca=num_pca,
                num_iters=quick_iters,
                device=device,
                init_transl=init_transl,
                init_orient=init_orient,
            )
            left_init_poses[t] = hand_pose
            left_init_orients[t] = global_orient
            left_init_transls[t] = transl
            prev_orient = global_orient
            prev_transl = transl

        # Right hand quick init
        right_init_poses = np.zeros((T, num_pca), dtype=np.float32)
        right_init_orients = np.zeros((T, 3), dtype=np.float32)
        right_init_transls = np.zeros((T, 3), dtype=np.float32)

        prev_orient = None
        prev_transl = None
        for t in tqdm(range(T), desc='Right hand (init)', disable=not verbose):
            wrist_rot = right_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = right_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                right_joints[t],
                mano_root,
                is_rhand=True,
                num_pca=num_pca,
                num_iters=quick_iters,
                device=device,
                init_transl=init_transl,
                init_orient=init_orient,
            )
            right_init_poses[t] = hand_pose
            right_init_orients[t] = global_orient
            right_init_transls[t] = transl
            prev_orient = global_orient
            prev_transl = transl

        # Process left hand in batches
        for start in tqdm(range(0, T, actual_batch_size), desc='Left hand (batch)', disable=not verbose):
            end = min(start + actual_batch_size, T)
            hand_pose, global_orient, transl = fit_mano_batch(
                left_joints[start:end],
                left_init_orients[start:end],
                left_init_transls[start:end],
                mano_root,
                is_rhand=False,
                num_pca=num_pca,
                num_iters=num_iters,
                temporal_weight=temporal_weight,
                init_poses=left_init_poses[start:end],
                device=device,
            )
            results['left_hand_pose'][start:end] = hand_pose
            results['left_global_orient'][start:end] = global_orient
            results['left_transl'][start:end] = transl

        # Process right hand in batches
        for start in tqdm(range(0, T, actual_batch_size), desc='Right hand (batch)', disable=not verbose):
            end = min(start + actual_batch_size, T)
            hand_pose, global_orient, transl = fit_mano_batch(
                right_joints[start:end],
                right_init_orients[start:end],
                right_init_transls[start:end],
                mano_root,
                is_rhand=True,
                num_pca=num_pca,
                num_iters=num_iters,
                temporal_weight=temporal_weight,
                init_poses=right_init_poses[start:end],
                device=device,
            )
            results['right_hand_pose'][start:end] = hand_pose
            results['right_global_orient'][start:end] = global_orient
            results['right_transl'][start:end] = transl

    else:
        # Sequential fitting mode (original behavior, slower but sometimes more accurate)
        prev_orient = None
        prev_transl = None
        for t in tqdm(range(T), desc='Left hand', disable=not verbose):
            wrist_rot = left_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = left_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                left_joints[t],
                mano_root,
                is_rhand=False,
                num_pca=num_pca,
                num_iters=num_iters,
                device=device,
                init_transl=init_transl,
                init_orient=init_orient,
            )
            results['left_hand_pose'][t] = hand_pose
            results['left_global_orient'][t] = global_orient
            results['left_transl'][t] = transl
            prev_orient = global_orient
            prev_transl = transl

        prev_orient = None
        prev_transl = None
        for t in tqdm(range(T), desc='Right hand', disable=not verbose):
            wrist_rot = right_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = right_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                right_joints[t],
                mano_root,
                is_rhand=True,
                num_pca=num_pca,
                num_iters=num_iters,
                device=device,
                init_transl=init_transl,
                init_orient=init_orient,
            )
            results['right_hand_pose'][t] = hand_pose
            results['right_global_orient'][t] = global_orient
            results['right_transl'][t] = transl
            prev_orient = global_orient
            prev_transl = transl

    return results


def process_sequence(
    meta_path: Path,
    mano_root: Path,
    out_dir: Path,
    num_pca: int = 24,
    num_iters: int = 300,
    device: str = 'cuda',
    use_batch: bool = True,
    batch_size: int = 0,
    temporal_weight: float = 0.1,
    verbose: bool = False,
) -> str:
    """Process a single sequence and save MANO fits."""
    with meta_path.open('r') as f:
        meta = json.load(f)

    h5_path = Path(meta['hdf5_path'])
    seq_id = meta.get('sequence_name', meta_path.stem)
    step = int(meta.get('downsample_step', 1))

    # Get frame indices
    with h5py.File(h5_path, 'r') as root:
        n_frames = root['/transforms/leftHand'].shape[0]
    frame_indices = np.arange(0, n_frames, step)

    # Fit MANO
    results = fit_sequence(
        h5_path,
        frame_indices,
        mano_root,
        num_pca=num_pca,
        num_iters=num_iters,
        device=device,
        use_batch=use_batch,
        batch_size=batch_size,
        temporal_weight=temporal_weight,
        verbose=verbose,
    )

    # Save results
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{seq_id}_mano.npz'
    np.savez(
        out_path,
        **results,
        frame_indices=frame_indices,
        downsample_step=step,
    )
    print(f'Saved MANO fits to {out_path}')

    return seq_id


def list_meta_jsons(sep_dir: Path) -> List[Path]:
    """List all metadata JSON files."""
    if not sep_dir.exists():
        return []
    return sorted(sep_dir.glob('*.json'))


def main(args: argparse.Namespace):
    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    mano_root = Path(args.mano_root)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.out_root) / 'mano_fits'

    if args.single_meta:
        meta_paths = [Path(args.single_meta)]
    else:
        sep_dir = Path(args.out_root) / 'separating_idcs'
        meta_paths = list_meta_jsons(sep_dir)
        if args.max_sequences > 0:
            meta_paths = meta_paths[:args.max_sequences]

    if not meta_paths:
        print('[ERROR] No metadata files found.')
        return

    print(f'Processing {len(meta_paths)} sequences on {device}')
    print(f'Batch mode: {args.use_batch}, Temporal weight: {args.temporal_weight}')

    for meta_path in meta_paths:
        try:
            seq_id = process_sequence(
                meta_path,
                mano_root,
                out_dir,
                num_pca=args.num_pca,
                num_iters=args.num_iters,
                device=device,
                use_batch=args.use_batch,
                batch_size=args.batch_size,
                temporal_weight=args.temporal_weight,
                verbose=args.verbose,
            )
            print(f'Processed {seq_id}')
        except Exception as e:
            print(f'[WARN] Skipping {meta_path}: {e}')
            if args.verbose:
                import traceback
                traceback.print_exc()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fit MANO to EgoDex joint positions')
    parser.add_argument('--out_root', type=str, default='dataset/EGODEX_HANDS',
                        help='Root directory')
    parser.add_argument('--out_dir', type=str, default='',
                        help='Output directory for MANO fits')
    parser.add_argument('--mano_root', type=str, default='../aitviewer/data/smplx',
                        help='MANO model root')
    parser.add_argument('--single_meta', type=str, default='',
                        help='Process single metadata JSON')
    parser.add_argument('--max_sequences', type=int, default=0,
                        help='Max sequences (0=all)')
    parser.add_argument('--num_pca', type=int, default=24,
                        help='Number of PCA components')
    parser.add_argument('--num_iters', type=int, default=300,
                        help='Optimization iterations per frame')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU device ID')
    parser.add_argument('--use_batch', action='store_true', default=True,
                        help='Use batch optimization with temporal smoothness (default: True)')
    parser.add_argument('--no_batch', action='store_true',
                        help='Disable batch optimization (use per-frame fitting)')
    parser.add_argument('--batch_size', type=int, default=0,
                        help='Batch size for batch fitting (0=all frames at once)')
    parser.add_argument('--temporal_weight', type=float, default=0.1,
                        help='Temporal smoothness weight for batch fitting')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed progress')

    args = parser.parse_args()
    if args.no_batch:
        args.use_batch = False
    main(args)
