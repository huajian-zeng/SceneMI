"""Fit MANO parameters to EgoDex joint positions.

This script optimizes MANO hand pose (PCA) and global orientation to match
the 3D joint positions from EgoDex ARKit hand tracking.

The optimization uses L-BFGS to minimize the distance between MANO joints
and EgoDex joints, producing PCA pose coefficients compatible with DiffH2O.

Example:
  python prepare/fit_mano_to_egodex.py \
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --out_dir dataset/EGODEX_HANDS/mano_fits

  # Process all sequences
  python prepare/fit_mano_to_egodex.py \
    --out_root dataset/EGODEX_HANDS \
    --max_sequences 0
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import smplx
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_axis_angle
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

torch.set_grad_enabled(True)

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

# Additional fingertip joints from EgoDex (for better fitting, use vertex positions)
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

# MANO fingertip vertex indices (approximate)
MANO_FINGERTIP_VERTICES = {
    'index': 333,
    'middle': 444,
    'pinky': 555,
    'ring': 672,
    'thumb': 745,
}


def load_egodex_joints(
    h5_path: Path,
    frame_indices: np.ndarray,
    joint_names: List[str],
) -> np.ndarray:
    """Load joint positions from EgoDex HDF5 for specified frames."""
    with h5py.File(h5_path, 'r') as root:
        positions = []
        for name in joint_names:
            tf = root[f'/transforms/{name}'][frame_indices]  # (T, 4, 4)
            pos = tf[:, :3, 3]  # (T, 3)
            positions.append(pos)
    return np.stack(positions, axis=1)  # (T, J, 3)


def load_egodex_transforms(
    h5_path: Path,
    frame_indices: np.ndarray,
    joint_names: List[str],
) -> np.ndarray:
    """Load full 4x4 transforms from EgoDex HDF5."""
    with h5py.File(h5_path, 'r') as root:
        transforms = []
        for name in joint_names:
            tf = root[f'/transforms/{name}'][frame_indices]  # (T, 4, 4)
            transforms.append(tf)
    return np.stack(transforms, axis=1)  # (T, J, 4, 4)


class MANOFitter(nn.Module):
    """Optimize MANO parameters to fit target joint positions."""

    def __init__(
        self,
        mano_root: Path,
        is_rhand: bool,
        num_pca: int = 24,
        batch_size: int = 1,
        device: str = 'cuda',
    ):
        super().__init__()
        self.device = device
        self.num_pca = num_pca
        self.is_rhand = is_rhand

        # Create MANO layer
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

    def forward(self) -> torch.Tensor:
        """Forward pass returns joint positions."""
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
    """
    Fit MANO parameters to target joint positions for a single frame.

    Args:
        target_joints: (16, 3) target joint positions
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
        hand_pose: (24,) PCA coefficients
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

    target = torch.tensor(target_joints, dtype=torch.float32, device=device).unsqueeze(0)  # (1, 16, 3)

    # Joint weights: higher weight for wrist and fingertips
    weights = torch.ones(16, device=device)
    weights[0] = 5.0  # wrist
    weights[3] = 2.0  # index tip
    weights[6] = 2.0  # middle tip
    weights[9] = 2.0  # pinky tip
    weights[12] = 2.0  # ring tip
    weights[15] = 2.0  # thumb tip

    optimizer = optim.Adam(fitter.parameters(), lr=lr)

    best_loss = float('inf')
    best_params = None

    for i in range(num_iters):
        optimizer.zero_grad()
        pred_joints, _ = fitter()

        # Weighted MSE loss
        diff = (pred_joints - target) ** 2  # (1, 16, 3)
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


def fit_sequence(
    h5_path: Path,
    frame_indices: np.ndarray,
    mano_root: Path,
    num_pca: int = 24,
    num_iters: int = 300,
    device: str = 'cuda',
) -> Dict[str, np.ndarray]:
    """
    Fit MANO to an entire sequence of EgoDex frames.

    Returns dict with keys:
        left_hand_pose: (T, 24)
        left_global_orient: (T, 3)
        left_transl: (T, 3)
        right_hand_pose: (T, 24)
        right_global_orient: (T, 3)
        right_transl: (T, 3)
    """
    T = len(frame_indices)

    # Load EgoDex joints
    left_joints = load_egodex_joints(h5_path, frame_indices, EGODEX_TO_MANO_LEFT)  # (T, 16, 3)
    right_joints = load_egodex_joints(h5_path, frame_indices, EGODEX_TO_MANO_RIGHT)  # (T, 16, 3)

    # Load wrist transforms for initialization
    left_wrist_tf = load_egodex_transforms(h5_path, frame_indices, ['leftHand'])[:, 0]  # (T, 4, 4)
    right_wrist_tf = load_egodex_transforms(h5_path, frame_indices, ['rightHand'])[:, 0]  # (T, 4, 4)

    results = {
        'left_hand_pose': np.zeros((T, num_pca), dtype=np.float32),
        'left_global_orient': np.zeros((T, 3), dtype=np.float32),
        'left_transl': np.zeros((T, 3), dtype=np.float32),
        'right_hand_pose': np.zeros((T, num_pca), dtype=np.float32),
        'right_global_orient': np.zeros((T, 3), dtype=np.float32),
        'right_transl': np.zeros((T, 3), dtype=np.float32),
    }

    print(f'Fitting MANO to {T} frames...')

    # Fit left hand
    prev_orient = None
    prev_transl = None
    for t in tqdm(range(T), desc='Left hand'):
        # Initialize from wrist transform
        wrist_rot = left_wrist_tf[t, :3, :3]
        init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
        init_transl = left_joints[t, 0] if prev_transl is None else prev_transl

        hand_pose, global_orient, transl, loss = fit_mano_to_joints(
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

    # Fit right hand
    prev_orient = None
    prev_transl = None
    for t in tqdm(range(T), desc='Right hand'):
        wrist_rot = right_wrist_tf[t, :3, :3]
        init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
        init_transl = right_joints[t, 0] if prev_transl is None else prev_transl

        hand_pose, global_orient, transl, loss = fit_mano_to_joints(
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

    for meta_path in meta_paths:
        try:
            seq_id = process_sequence(
                meta_path,
                mano_root,
                out_dir,
                num_pca=args.num_pca,
                num_iters=args.num_iters,
                device=device,
            )
            print(f'Processed {seq_id}')
        except Exception as e:
            print(f'[WARN] Skipping {meta_path}: {e}')
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fit MANO to EgoDex joint positions')
    parser.add_argument('--out_root', type=str, default='dataset/EGODEX_HANDS', help='Root directory')
    parser.add_argument('--out_dir', type=str, default='', help='Output directory for MANO fits')
    parser.add_argument('--mano_root', type=str, default='../aitviewer/data/smplx', help='MANO model root')
    parser.add_argument('--single_meta', type=str, default='', help='Process single metadata JSON')
    parser.add_argument('--max_sequences', type=int, default=0, help='Max sequences (0=all)')
    parser.add_argument('--num_pca', type=int, default=24, help='Number of PCA components')
    parser.add_argument('--num_iters', type=int, default=300, help='Optimization iterations per frame')
    parser.add_argument('--device', type=int, default=0, help='GPU device ID')
    main(parser.parse_args())
