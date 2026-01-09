# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Convert SceneHOI 117-dim motion representation to RaiSim-compatible format.

SceneHOI uses:
- PCA-compressed hand poses (24 dims per hand)
- 6D rotation representation
- Object-relative coordinates

RaiSim expects:
- Raw MANO joint angles (45 dims per hand)
- Quaternion rotations (wxyz)
- Global coordinates
"""
import os
import pickle
import numpy as np
import torch
from pytorch3d.transforms import (
    rotation_6d_to_matrix,
    matrix_to_quaternion,
)

# Import GraspXL rotation utilities (tested and verified)
from simulation.rotations import mat2euler as graspxl_mat2euler


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrices to axis-angle representation.

    Args:
        matrix: (*, 3, 3) rotation matrices

    Returns:
        (*, 3) axis-angle vectors
    """
    # Use quaternion as intermediate representation
    quat = matrix_to_quaternion(matrix)  # (*, 4) in wxyz format

    # Convert quaternion to axis-angle
    # quat = [w, x, y, z]
    w = quat[..., 0:1]
    xyz = quat[..., 1:4]

    # angle = 2 * arccos(w)
    # axis = xyz / sin(angle/2)
    sin_half_angle = torch.norm(xyz, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half_angle, w.abs())

    # Avoid division by zero
    eps = 1e-6
    axis = xyz / (sin_half_angle + eps)

    # axis-angle = axis * angle
    axis_angle = axis * angle

    return axis_angle


def matrix_to_euler_xyz(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrices to Euler angles (XYZ order, extrinsic).

    This matches the MANO URDF joint order:
    - right_wrist_rx (rotation around X)
    - right_wrist_ry (rotation around Y)
    - right_wrist_rz (rotation around Z)

    Args:
        matrix: (*, 3, 3) rotation matrices

    Returns:
        (*, 3) euler angles [rx, ry, rz] in radians
    """
    # Extract rotation matrix elements
    # For XYZ extrinsic (same as ZYX intrinsic):
    # R = Rz(rz) @ Ry(ry) @ Rx(rx)
    # But MANO URDF uses sequential joints, so we need XYZ intrinsic order
    # R = Rx(rx) @ Ry(ry) @ Rz(rz)

    # For XYZ intrinsic (same as ZYX extrinsic):
    # ry = asin(-R[2,0])
    # rx = atan2(R[2,1], R[2,2])
    # rz = atan2(R[1,0], R[0,0])

    # Handle gimbal lock
    eps = 1e-6

    # R[2,0] = -sin(ry)
    sy = -matrix[..., 2, 0]
    sy = torch.clamp(sy, -1.0 + eps, 1.0 - eps)
    ry = torch.asin(sy)

    # cos(ry)
    cy = torch.cos(ry)

    # Handle gimbal lock when cos(ry) is close to 0
    gimbal_lock = cy.abs() < eps

    # Normal case
    rx = torch.atan2(matrix[..., 2, 1], matrix[..., 2, 2])
    rz = torch.atan2(matrix[..., 1, 0], matrix[..., 0, 0])

    # Gimbal lock case (ry = +/- pi/2)
    # Set rz = 0 and compute rx from R[0,1] and R[1,1]
    rx_gimbal = torch.atan2(-matrix[..., 0, 1], matrix[..., 1, 1])
    rz_gimbal = torch.zeros_like(rz)

    rx = torch.where(gimbal_lock, rx_gimbal, rx)
    rz = torch.where(gimbal_lock, rz_gimbal, rz)

    euler = torch.stack([rx, ry, rz], dim=-1)
    return euler


class SceneHOIToRaiSimConverter:
    """Convert SceneHOI motion representation to RaiSim format."""

    # SceneHOI representation indices (117-dim)
    REPR_INDICES = {
        "pos_left": (0, 3),
        "pos_right": (3, 6),
        "pca_left": (6, 30),
        "global_orient_l": (30, 36),
        "pca_right": (36, 60),
        "global_orient_r": (60, 66),
        "sdf_left": (66, 87),
        "sdf_right": (87, 108),
        "object_pose": (108, 117),
    }

    def __init__(self, mano_right_path: str = None, mano_left_path: str = None):
        """
        Initialize converter with MANO models for PCA components.

        Args:
            mano_right_path: Path to MANO_RIGHT.pkl file.
            mano_left_path: Path to MANO_LEFT.pkl file.
        """
        self.use_pca = False
        # Separate PCA components for left and right hands
        self.pca_components_right = None
        self.pca_mean_right = None
        self.pca_components_left = None
        self.pca_mean_left = None

        # Try default paths for MANO models
        default_paths = [
            "../aitviewer/data/smplx/mano/",
            "../data/smplx/mano/",
            "../../data/smplx/mano/",
        ]

        # Load right hand MANO
        if mano_right_path is None:
            for path in default_paths:
                full_path = os.path.join(os.path.dirname(__file__), path, "MANO_RIGHT.pkl")
                if os.path.exists(full_path):
                    mano_right_path = full_path
                    break

        if mano_right_path and os.path.exists(mano_right_path):
            self._load_mano_pca(mano_right_path, is_right=True)
        else:
            print("Warning: MANO_RIGHT model not found, using identity PCA mapping")
            self.pca_components_right = np.eye(45)[:24]
            self.pca_mean_right = np.zeros(45)

        # Load left hand MANO
        if mano_left_path is None:
            for path in default_paths:
                full_path = os.path.join(os.path.dirname(__file__), path, "MANO_LEFT.pkl")
                if os.path.exists(full_path):
                    mano_left_path = full_path
                    break

        if mano_left_path and os.path.exists(mano_left_path):
            self._load_mano_pca(mano_left_path, is_right=False)
        else:
            print("Warning: MANO_LEFT model not found, using identity PCA mapping")
            self.pca_components_left = np.eye(45)[:24]
            self.pca_mean_left = np.zeros(45)

    def _load_mano_pca(self, mano_path: str, is_right: bool = True):
        """Load PCA components from MANO model."""
        try:
            with open(mano_path, 'rb') as f:
                mano_data = pickle.load(f, encoding='latin1')

            # MANO stores PCA as 'hands_components' (45, 45) and 'hands_mean' (45,)
            if 'hands_components' in mano_data:
                pca_components = np.array(mano_data['hands_components'][:24])  # (24, 45)
                pca_mean = np.array(mano_data['hands_mean'])  # (45,)
                self.use_pca = True
                hand_name = "right" if is_right else "left"
                print(f"Loaded MANO PCA ({hand_name}) from {mano_path}")

                if is_right:
                    self.pca_components_right = pca_components
                    self.pca_mean_right = pca_mean
                else:
                    self.pca_components_left = pca_components
                    self.pca_mean_left = pca_mean
            else:
                print(f"Warning: No PCA components in {mano_path}")
                if is_right:
                    self.pca_components_right = np.eye(45)[:24]
                    self.pca_mean_right = np.zeros(45)
                else:
                    self.pca_components_left = np.eye(45)[:24]
                    self.pca_mean_left = np.zeros(45)

        except Exception as e:
            print(f"Warning: Failed to load MANO model: {e}")
            if is_right:
                self.pca_components_right = np.eye(45)[:24]
                self.pca_mean_right = np.zeros(45)
            else:
                self.pca_components_left = np.eye(45)[:24]
                self.pca_mean_left = np.zeros(45)

    def pca_to_joints(self, pca_poses: np.ndarray, is_right: bool = True, flat_hand_mean: bool = True) -> np.ndarray:
        """
        Convert PCA hand pose to raw joint angles.

        Args:
            pca_poses: (T, 24) or (B, T, 24) PCA coefficients
            is_right: If True, use right hand PCA components, else left hand
            flat_hand_mean: If True (default for SceneHOI), PCA=0 means flat hand,
                           so we only apply PCA without adding hands_mean.
                           If False, add hands_mean to get MANO default pose.

        Returns:
            (T, 45) or (B, T, 45) raw joint angles in axis-angle format
        """
        if is_right:
            pca_components = self.pca_components_right
            pca_mean = self.pca_mean_right
        else:
            pca_components = self.pca_components_left
            pca_mean = self.pca_mean_left

        if pca_poses.ndim == 2:
            # (T, 24) -> (T, 45)
            # joints = pca @ components (+ mean if not flat_hand_mean)
            joints = pca_poses @ pca_components
            if not flat_hand_mean:
                joints = joints + pca_mean
        else:
            # (B, T, 24) -> (B, T, 45)
            joints = np.einsum('btc,co->bto', pca_poses, pca_components)
            if not flat_hand_mean:
                joints = joints + pca_mean

        return joints

    def rot6d_to_quaternion(self, rot6d: np.ndarray) -> np.ndarray:
        """
        Convert 6D rotation to quaternion (wxyz convention for RaiSim).

        Args:
            rot6d: (..., 6) 6D rotation representation

        Returns:
            (..., 4) quaternion in wxyz format
        """
        rot6d_t = torch.tensor(rot6d, dtype=torch.float32)
        mat = rotation_6d_to_matrix(rot6d_t)
        quat_xyzw = matrix_to_quaternion(mat)  # PyTorch3D returns wxyz actually
        # PyTorch3D matrix_to_quaternion returns (w, x, y, z) format
        return quat_xyzw.numpy()

    def rot6d_to_axis_angle(self, rot6d: np.ndarray) -> np.ndarray:
        """
        Convert 6D rotation to axis-angle.

        Args:
            rot6d: (..., 6) 6D rotation representation

        Returns:
            (..., 3) axis-angle representation
        """
        rot6d_t = torch.tensor(rot6d, dtype=torch.float32)
        mat = rotation_6d_to_matrix(rot6d_t)
        aa = matrix_to_axis_angle(mat)
        return aa.numpy()

    def rot6d_to_euler_xyz(self, rot6d: np.ndarray) -> np.ndarray:
        """
        Convert 6D rotation to Euler angles (XYZ order).

        Uses GraspXL's mat2euler which is verified to work correctly with
        RaiSim MANO URDF generalized coordinates.

        Args:
            rot6d: (..., 6) 6D rotation representation

        Returns:
            (..., 3) euler angles [rx, ry, rz] in radians
        """
        rot6d_t = torch.tensor(rot6d, dtype=torch.float32)
        mat = rotation_6d_to_matrix(rot6d_t)
        # Use GraspXL's mat2euler which matches RaiSim MANO URDF convention
        euler = graspxl_mat2euler(mat.numpy())
        return euler

    def rot6d_to_matrix(self, rot6d: np.ndarray) -> np.ndarray:
        """
        Convert 6D rotation to rotation matrix.

        Args:
            rot6d: (..., 6) 6D rotation representation

        Returns:
            (..., 3, 3) rotation matrix
        """
        rot6d_t = torch.tensor(rot6d, dtype=torch.float32)
        mat = rotation_6d_to_matrix(rot6d_t)
        return mat.numpy()

    def relative_to_global(
        self,
        pos_rel: np.ndarray,
        obj_pos: np.ndarray,
        obj_rot6d: np.ndarray
    ) -> np.ndarray:
        """
        Transform positions from object-relative to global coordinates.

        Args:
            pos_rel: (T, 3) relative position
            obj_pos: (T, 3) object global position
            obj_rot6d: (T, 6) object rotation 6D

        Returns:
            (T, 3) global position
        """
        rot6d_t = torch.tensor(obj_rot6d, dtype=torch.float32)
        rot_mat = rotation_6d_to_matrix(rot6d_t).numpy()  # (T, 3, 3)

        # pos_global = R @ pos_rel + obj_pos
        pos_global = np.einsum('tij,tj->ti', rot_mat, pos_rel) + obj_pos
        return pos_global

    def convert_motion(self, motion: np.ndarray) -> dict:
        """
        Convert full SceneHOI motion to RaiSim format.

        Args:
            motion: (T, 117) SceneHOI motion representation

        Returns:
            dict with keys:
                - 'right_hand_gc': (T, 52) generalized coordinates [pos(3), quat(4), joints(45)]
                - 'left_hand_gc': (T, 52) generalized coordinates
                - 'right_hand_euler': (T, 51) with euler angles [pos(3), euler(3), joints(45)]
                - 'left_hand_euler': (T, 51) with euler angles
                - 'obj_pos': (T, 3) object position
                - 'obj_quat': (T, 4) object quaternion (wxyz)
                - 'obj_euler': (T, 3) object euler angles
        """
        T = motion.shape[0]
        idx = self.REPR_INDICES

        # Extract components
        # NOTE: pos_left and pos_right are GLOBAL coordinates (not relative to object)
        # This is verified by checking visualize_sequences.py which uses them directly
        pos_left = motion[:, idx['pos_left'][0]:idx['pos_left'][1]]
        pos_right = motion[:, idx['pos_right'][0]:idx['pos_right'][1]]
        pca_left = motion[:, idx['pca_left'][0]:idx['pca_left'][1]]
        orient_left = motion[:, idx['global_orient_l'][0]:idx['global_orient_l'][1]]
        pca_right = motion[:, idx['pca_right'][0]:idx['pca_right'][1]]
        orient_right = motion[:, idx['global_orient_r'][0]:idx['global_orient_r'][1]]
        obj_pos = motion[:, idx['object_pose'][0]:idx['object_pose'][0]+3]
        obj_rot6d = motion[:, idx['object_pose'][0]+3:idx['object_pose'][1]]

        # Convert PCA to joint angles (use separate PCA for left and right hands)
        joints_left = self.pca_to_joints(pca_left, is_right=False)   # (T, 45)
        joints_right = self.pca_to_joints(pca_right, is_right=True)  # (T, 45)

        # Convert rotations to quaternions (wxyz for RaiSim)
        quat_left = self.rot6d_to_quaternion(orient_left)   # (T, 4)
        quat_right = self.rot6d_to_quaternion(orient_right)  # (T, 4)
        quat_obj = self.rot6d_to_quaternion(obj_rot6d)       # (T, 4)

        # Convert rotations to Euler angles (XYZ order for MANO URDF GC)
        euler_left = self.rot6d_to_euler_xyz(orient_left)   # (T, 3)
        euler_right = self.rot6d_to_euler_xyz(orient_right)  # (T, 3)
        euler_obj = self.rot6d_to_euler_xyz(obj_rot6d)       # (T, 3)

        # Convert rotations to rotation matrices (for RaiSim setBaseOrientation)
        rot_mat_left = self.rot6d_to_matrix(orient_left)    # (T, 3, 3)
        rot_mat_right = self.rot6d_to_matrix(orient_right)  # (T, 3, 3)
        rot_mat_obj = self.rot6d_to_matrix(obj_rot6d)       # (T, 3, 3)

        # Hand positions are already in global coordinates (no conversion needed)
        pos_left_global = pos_left
        pos_right_global = pos_right

        # Assemble generalized coordinates
        # Format for quaternion: [pos(3), quat(4), joints(45)] = 52 dims
        left_gc = np.concatenate([pos_left_global, quat_left, joints_left], axis=1)
        right_gc = np.concatenate([pos_right_global, quat_right, joints_right], axis=1)

        # Format for euler: [pos(3), euler(3), joints(45)] = 51 dims
        # Uses proper Euler XYZ angles matching MANO URDF joint order
        left_euler = np.concatenate([pos_left_global, euler_left, joints_left], axis=1)
        right_euler = np.concatenate([pos_right_global, euler_right, joints_right], axis=1)

        return {
            'left_hand_gc': left_gc.astype(np.float32),      # (T, 52)
            'right_hand_gc': right_gc.astype(np.float32),    # (T, 52)
            'left_hand_euler': left_euler.astype(np.float32),   # (T, 51)
            'right_hand_euler': right_euler.astype(np.float32), # (T, 51)
            'left_hand_rot_mat': rot_mat_left.astype(np.float32),   # (T, 3, 3)
            'right_hand_rot_mat': rot_mat_right.astype(np.float32), # (T, 3, 3)
            'obj_pos': obj_pos.astype(np.float32),           # (T, 3)
            'obj_quat': quat_obj.astype(np.float32),         # (T, 4)
            'obj_rot_mat': rot_mat_obj.astype(np.float32),   # (T, 3, 3)
            'obj_euler': euler_obj.astype(np.float32),       # (T, 3)
        }

    def convert_batch(self, motions: np.ndarray) -> list:
        """
        Convert batch of motions.

        Args:
            motions: (B, 1, T, 117) or (B, T, 117)

        Returns:
            List of converted motion dicts
        """
        if motions.ndim == 4:
            motions = motions[:, 0]  # Remove rep dimension

        results = []
        for i in range(len(motions)):
            results.append(self.convert_motion(motions[i]))
        return results

    @staticmethod
    def extract_object_name(data_id: str) -> str:
        """
        Extract object name from data_id.

        Args:
            data_id: e.g., 's1_apple_offhand_1' or 's1_cylindermedium_offhand_1'

        Returns:
            Object name, e.g., 'apple' or 'cylindermedium'
        """
        # Format: s{subject}_{object}_{action}_{seq}[_m]
        parts = data_id.split('_')
        if len(parts) >= 2:
            # Skip subject (s1, s2, etc.)
            # Object name is between subject and action
            # Action keywords: offhand, pass, use, etc.
            action_keywords = ['offhand', 'pass', 'use', 'lift', 'eat', 'drink', 'inspect']

            obj_parts = []
            for i, part in enumerate(parts[1:], 1):
                if part in action_keywords or part.isdigit() or part == 'm':
                    break
                obj_parts.append(part)

            if obj_parts:
                return '_'.join(obj_parts)

        return 'unknown'


if __name__ == "__main__":
    # Test the converter
    converter = SceneHOIToRaiSimConverter()

    # Create dummy motion
    T = 100
    motion = np.random.randn(T, 117).astype(np.float32)

    # Convert
    result = converter.convert_motion(motion)

    print("Conversion test:")
    print(f"  Input shape: ({T}, 117)")
    print(f"  right_hand_gc shape: {result['right_hand_gc'].shape}")
    print(f"  right_hand_euler shape: {result['right_hand_euler'].shape}")
    print(f"  obj_pos shape: {result['obj_pos'].shape}")
    print(f"  obj_quat shape: {result['obj_quat'].shape}")

    # Test object name extraction
    test_ids = ['s1_apple_offhand_1', 's1_cylindermedium_offhand_1_m', 's2_mug_use_3']
    for data_id in test_ids:
        obj_name = converter.extract_object_name(data_id)
        print(f"  {data_id} -> {obj_name}")
