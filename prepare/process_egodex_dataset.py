#!/usr/bin/env python3
"""
Unified EGODEX to DiffH2O Processing Pipeline.

This script processes an entire EGODEX dataset directory into DiffH2O-compatible
117D motion representations. All pretrained models are loaded once at startup
for efficient batch processing.

Pipeline Steps:
1. Extract metadata and detect transition frames
2. SAM3 segmentation for object masks (8 frames before transition)
3. Depth-Anything-3 for metric depth and pointmaps
4. SAM-3D Objects for 3D mesh reconstruction
5. Coordinate alignment (camera to world frame)
6. MANO fitting from EgoDex joints
7. Final DiffH2O representation assembly

Usage:
  # Process a single sample (for testing)
  python prepare/process_egodex_dataset.py \
    --single_hdf5 /mnt/ssd/DataSpace/Public/egodex/test/basic_pick_place/0.hdf5 \
    --out_root dataset/EGODEX_HANDS \
    --device 0

  # Process entire dataset
  python prepare/process_egodex_dataset.py \
    --data_root /mnt/ssd/DataSpace/Public/egodex/test \
    --out_root dataset/EGODEX_HANDS \
    --device 0

  # Process specific categories only
  python prepare/process_egodex_dataset.py \
    --data_root /mnt/ssd/DataSpace/Public/egodex/test \
    --out_root dataset/EGODEX_HANDS \
    --categories basic_pick_place

  # Resume from a specific step
  python prepare/process_egodex_dataset.py \
    --data_root /mnt/ssd/DataSpace/Public/egodex/test \
    --out_root dataset/EGODEX_HANDS \
    --resume_from sam3d

Output Structure (following DiffH2O conventions):
  dataset/EGODEX_HANDS/
    diffh2o_representation_full/     # Full 117D sequences
    diffh2o_representation_grasp/    # Grasp phase (50 frames, interpolated)
    diffh2o_representation_interaction/  # Interaction phase
    separating_idcs/                 # Metadata JSONs
    meshes_pointmap/                 # Object meshes (world coords)
    mano_fits/                       # Cached MANO parameters (optional)
"""

import argparse
import contextlib
import io
import json
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any


# Suppress smplx MANO shape coefficient warning (printed to stdout, not warnings module)
@contextlib.contextmanager
def suppress_stdout():
    """Temporarily suppress stdout to hide smplx warnings."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import trimesh
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# Conditional imports with error tracking
_import_errors: Dict[str, Exception] = {}

try:
    import cv2
except ImportError as e:
    cv2 = None
    _import_errors['cv2'] = e

try:
    from PIL import Image
except ImportError as e:
    Image = None
    _import_errors['PIL'] = e

try:
    import smplx
except ImportError as e:
    smplx = None
    _import_errors['smplx'] = e

try:
    from plyfile import PlyData
except ImportError as e:
    PlyData = None
    _import_errors['plyfile'] = e

# Add local module paths
ROOT = Path(__file__).resolve().parents[1]
SAM3_DIR = ROOT / "prepare" / "sam3"
DA3_DIR = ROOT / "prepare" / "Depth-Anything-3" / "src"
SAM3D_ROOT = ROOT / "prepare" / "sam-3d-objects"
SAM3D_NOTEBOOK = SAM3D_ROOT / "notebook"
ML_EGODEX_ROOT = ROOT / "prepare" / "ml-egodex"

for _p in [SAM3_DIR, DA3_DIR, SAM3D_ROOT, SAM3D_NOTEBOOK, ML_EGODEX_ROOT]:
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# SAM3 imports
try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
except Exception as e:
    build_sam3_image_model = None
    Sam3Processor = None
    _import_errors['sam3'] = e

# Depth-Anything-3 imports
try:
    from depth_anything_3.api import DepthAnything3
except Exception as e:
    DepthAnything3 = None
    _import_errors['depth_anything_3'] = e

# SAM-3D Objects imports
try:
    from inference import Inference as SAM3DInference, make_scene
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
    from pytorch3d.transforms import quaternion_to_matrix
except Exception as e:
    SAM3DInference = None
    make_scene = None
    compose_transform = None
    quaternion_to_matrix = None
    _import_errors['sam3d'] = e

# ml-egodex imports
try:
    from utils.data_utils import convert_to_camera_frame
    from utils.skeleton_tfs import LEFT_ARM, LEFT_FINGERS, RIGHT_ARM, RIGHT_FINGERS, NECK
except Exception as e:
    convert_to_camera_frame = None
    _import_errors['ml_egodex'] = e

torch.set_grad_enabled(False)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PipelineConfig:
    """Configuration for the EGODEX processing pipeline."""
    # Paths
    data_root: Path = Path("/mnt/ssd/DataSpace/Public/egodex/test")
    out_root: Path = Path("dataset/EGODEX_HANDS")
    mano_root: Path = Path("../aitviewer/data/smplx")
    sam3d_config: Path = Path("prepare/sam-3d-objects/checkpoints/hf/pipeline.yaml")

    # Device settings
    device: str = "cuda:0"

    # Processing parameters
    source_fps: float = 30.0
    target_fps: float = 20.0
    gaussian_sigma: float = 2.0
    window_sec: float = 1.0
    move_thresh: float = 0.02
    angle_thresh_deg: float = 30.0

    # SAM3 settings
    num_seg_frames: int = 8

    # Depth-Anything settings
    da3_model_name: str = "depth-anything/DA3NESTED-GIANT-LARGE"
    da3_process_res: int = 504

    # MANO fitting settings
    mano_num_pca: int = 24
    mano_num_iters: int = 300
    grasp_len: int = 50
    mano_use_batch: bool = True
    mano_batch_size: int = 0  # 0 means all frames at once
    mano_temporal_weight: float = 0.1

    # Processing options
    single_hdf5: Optional[Path] = None  # Process single file for testing
    categories: List[str] = field(default_factory=list)
    max_sequences: int = 0
    resume_from: str = ""
    skip_existing: bool = True
    save_intermediates: bool = False
    verbose: bool = True
    mano_only: bool = False  # If True, only fit MANO (skip SAM3, depth, SAM-3D)
    num_workers: int = 1  # Number of parallel workers for mano_only mode
    gpu_ids: List[int] = field(default_factory=list)  # GPU IDs for multi-GPU parallel processing


# =============================================================================
# Coordinate Transformations
# =============================================================================

def get_egodex_to_grab_transform() -> np.ndarray:
    """Get 3x3 rotation matrix to transform EgoDex coordinates to GRAB coordinates."""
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


def gs_to_arkit_cam(points: np.ndarray) -> np.ndarray:
    """Convert Gaussian from SAM-3D output to ARKit camera coordinates."""
    if points.size == 0:
        return points
    result = points.copy()
    result[:, 0] *= -1
    result[:, 1] *= -1
    return result


def cam_to_world(points_cam: np.ndarray, cam_ext: np.ndarray) -> np.ndarray:
    """Transform camera-frame points to world frame."""
    if points_cam.size == 0:
        return points_cam
    homo = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1), dtype=points_cam.dtype)], axis=1)
    world = (cam_ext @ homo.T).T
    return world[:, :3]


def gs_to_world(gs_xyz: np.ndarray, cam_ext: np.ndarray) -> np.ndarray:
    """Convert Gaussian from SAM-3D output to ARKit world coords."""
    if gs_xyz.size == 0:
        return gs_xyz
    gs_arkit_cam = gs_to_arkit_cam(gs_xyz)
    return cam_to_world(gs_arkit_cam, cam_ext)


# =============================================================================
# Model Manager
# =============================================================================

class ModelManager:
    """Manages loading and caching of all pretrained models."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = config.device

        # Model instances (loaded lazily)
        self._sam3_model = None
        self._sam3_processor = None
        self._da3_model = None
        self._sam3d_inference = None
        self._mano_left = None
        self._mano_right = None

        # Track which models are loaded
        self._loaded = set()

    def check_imports(self, required: List[str]) -> List[str]:
        """Check if required imports are available."""
        missing = []
        for name in required:
            if name in _import_errors:
                missing.append(f"{name}: {_import_errors[name]}")
        return missing

    @property
    def sam3(self) -> Tuple[Any, Any]:
        """Get SAM3 model and processor (lazy loading)."""
        if 'sam3' not in self._loaded:
            if build_sam3_image_model is None:
                raise ImportError(f"SAM3 not available: {_import_errors.get('sam3', 'unknown')}")
            print("[ModelManager] Loading SAM3...")
            self._sam3_model = build_sam3_image_model()
            self._sam3_processor = Sam3Processor(self._sam3_model)
            self._loaded.add('sam3')
            print("[ModelManager] SAM3 loaded.")
        return self._sam3_model, self._sam3_processor

    @property
    def da3(self) -> Any:
        """Get Depth-Anything-3 model (lazy loading)."""
        if 'da3' not in self._loaded:
            if DepthAnything3 is None:
                raise ImportError(f"Depth-Anything-3 not available: {_import_errors.get('depth_anything_3', 'unknown')}")
            print(f"[ModelManager] Loading Depth-Anything-3 ({self.config.da3_model_name})...")
            self._da3_model = DepthAnything3.from_pretrained(self.config.da3_model_name)
            self._da3_model = self._da3_model.to(device=self.device)
            self._loaded.add('da3')
            print("[ModelManager] Depth-Anything-3 loaded.")
        return self._da3_model

    @property
    def sam3d(self) -> Any:
        """Get SAM-3D Objects inference (lazy loading)."""
        if 'sam3d' not in self._loaded:
            if SAM3DInference is None:
                raise ImportError(f"SAM-3D not available: {_import_errors.get('sam3d', 'unknown')}")
            config_path = ROOT / self.config.sam3d_config
            if not config_path.exists():
                raise FileNotFoundError(f"SAM-3D config not found: {config_path}")
            print(f"[ModelManager] Loading SAM-3D Objects from {config_path}...")
            self._sam3d_inference = SAM3DInference(str(config_path), compile=False)
            self._loaded.add('sam3d')
            print("[ModelManager] SAM-3D Objects loaded.")
        return self._sam3d_inference

    def get_mano(self, is_rhand: bool, batch_size: int = 1) -> Any:
        """Get MANO model (creates new instance for batch_size)."""
        if smplx is None:
            raise ImportError(f"smplx not available: {_import_errors.get('smplx', 'unknown')}")

        with suppress_stdout():
            return smplx.create(
                str(self.config.mano_root),
                model_type='mano',
                is_rhand=is_rhand,
                use_pca=True,
                num_pca_comps=self.config.mano_num_pca,
                flat_hand_mean=True,
                batch_size=batch_size,
            )

    def unload_all(self):
        """Unload all models to free memory."""
        self._sam3_model = None
        self._sam3_processor = None
        self._da3_model = None
        self._sam3d_inference = None
        self._mano_left = None
        self._mano_right = None
        self._loaded.clear()
        torch.cuda.empty_cache()


# =============================================================================
# Step 1: Metadata Extraction
# =============================================================================

def gaussian_kernel1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    """Create a 1D Gaussian kernel."""
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def smooth_traj(traj: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smooth a T x 3 trajectory."""
    kernel = gaussian_kernel1d(sigma)
    pad = len(kernel) // 2
    padded = np.pad(traj, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(traj)
    for d in range(traj.shape[1]):
        out[:, d] = np.convolve(padded[:, d], kernel, mode="valid")
    return out


def wrist_speed(traj: np.ndarray, fps: float, sigma: float = 2.0) -> np.ndarray:
    """Return per-frame wrist speed magnitude (m/s)."""
    traj_smooth = smooth_traj(traj, sigma)
    if len(traj_smooth) < 2:
        return np.zeros(len(traj_smooth), dtype=np.float64)
    diff = np.diff(traj_smooth, axis=0)
    speed = np.linalg.norm(diff, axis=1) * fps
    return np.concatenate([[0.0], speed])


def local_minima(speed: np.ndarray, half_window: int) -> List[int]:
    """Detect local minima with a centered window."""
    idxs: List[int] = []
    if len(speed) == 0:
        return idxs
    half_window = max(1, half_window)
    for i in range(half_window, len(speed) - half_window):
        window = speed[i - half_window : i + half_window + 1]
        if window.argmin() == half_window:
            idxs.append(i)
    return idxs


def detect_transition_by_wrist_speed(
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    fps: float,
    sigma: float,
    window_sec: float,
    move_thresh: float,
    angle_thresh_deg: float,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Return transition index using wrist-speed minima."""
    left_speed = wrist_speed(left_pos, fps, sigma)
    right_speed = wrist_speed(right_pos, fps, sigma)
    max_speed = np.maximum(left_speed, right_speed)

    start_move = np.argmax(max_speed > move_thresh)
    if max_speed[start_move] <= move_thresh:
        start_move = 0

    half_window = int(round(window_sec * fps / 2.0))
    mins_left = local_minima(left_speed, half_window)
    mins_right = local_minima(right_speed, half_window)
    candidates = sorted(set(mins_left + mins_right))
    candidates = [i for i in candidates if i >= max(start_move, half_window)]

    def dir_change_idx(pos):
        pos_smooth = smooth_traj(pos, sigma)
        vel = np.diff(pos_smooth, axis=0)
        norms = np.linalg.norm(vel, axis=1)
        valid = norms[:-1] > move_thresh
        v1 = vel[:-1][valid]
        v2 = vel[1:][valid]
        if len(v1) == 0:
            return []
        dot = np.sum(v1 * v2, axis=1)
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8
        cos = np.clip(dot / denom, -1.0, 1.0)
        ang = np.degrees(np.arccos(cos))
        base_indices = np.nonzero(valid)[0]
        hits = base_indices[np.where(ang >= angle_thresh_deg)[0]] + 1
        return hits.tolist()

    cand_dir = sorted(set(dir_change_idx(left_pos) + dir_change_idx(right_pos)))
    cand_dir = [i for i in cand_dir if i >= start_move]
    candidates = sorted(set(candidates + cand_dir))

    if candidates:
        transition = candidates[0]
    else:
        transition = int(max(start_move, len(max_speed) * 0.3))

    transition = min(max(transition, 0), len(max_speed) - 1)
    return transition, left_speed, right_speed


def _attr_to_str(val) -> str:
    """Safely convert an HDF5 attribute to a clean string."""
    if val is None:
        return ""
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    try:
        if isinstance(val, np.ndarray) and val.size == 1:
            return _attr_to_str(val.item())
    except Exception:
        pass
    try:
        s = str(val)
    except Exception:
        return ""
    s = s.strip()
    return "" if s.lower() == "none" else s


def extract_action_metadata(root: h5py.File) -> Dict[str, object]:
    """Read descriptions and object hints from EgoDex attrs."""
    desc = _attr_to_str(root.attrs.get("description", ""))
    llm_desc = _attr_to_str(root.attrs.get("llm_description", ""))
    llm_desc2 = _attr_to_str(root.attrs.get("llm_description2", ""))
    which_llm = _attr_to_str(root.attrs.get("which_llm_description", ""))
    object_attr = _attr_to_str(root.attrs.get("object", ""))

    obj_list: List[str] = []
    if "llm_objects" in root.attrs:
        try:
            obj_attr = root.attrs["llm_objects"]
            obj_list = [_attr_to_str(o) for o in obj_attr if _attr_to_str(o)]
        except Exception:
            obj_list = []
    if not obj_list and object_attr:
        obj_list = [object_attr]

    return {
        "description": desc,
        "llm_description": llm_desc,
        "llm_description2": llm_desc2,
        "which_llm_description": which_llm,
        "llm_objects": obj_list,
        "object_attr": object_attr,
    }


def extract_metadata(h5_path: Path, config: PipelineConfig) -> Dict[str, object]:
    """Extract metadata and detect transition from a single HDF5 file."""
    with h5py.File(h5_path, "r") as root:
        left_tf = root["/transforms/leftHand"][:]
        right_tf = root["/transforms/rightHand"][:]
        meta_info = extract_action_metadata(root)

    n_frames = left_tf.shape[0]
    step = max(1, int(round(config.source_fps / config.target_fps)))
    idcs = np.arange(0, n_frames, step)

    left_tf = left_tf[idcs]
    right_tf = right_tf[idcs]

    left_pos = left_tf[:, :3, 3]
    right_pos = right_tf[:, :3, 3]

    transition_idx, _, _ = detect_transition_by_wrist_speed(
        left_pos,
        right_pos,
        fps=config.target_fps,
        sigma=config.gaussian_sigma,
        window_sec=config.window_sec,
        move_thresh=config.move_thresh,
        angle_thresh_deg=config.angle_thresh_deg,
    )
    end_idx = len(left_pos)

    seq_id = f"{h5_path.parent.name}_{h5_path.stem}"

    meta = {
        "transition_idx": int(transition_idx),
        "end_idx": int(end_idx),
        "hdf5_path": str(h5_path),
        "downsample_step": int(step),
        "transition_frame_idx": int(transition_idx * step),
        "sequence_name": seq_id,
        "sequence": h5_path.parent.name,
        "sequence_index": h5_path.stem,
        **meta_info,
    }

    return meta


# =============================================================================
# Step 2: SAM3 Segmentation
# =============================================================================

def get_prompt_from_meta(meta: Dict) -> str:
    """Extract object prompt from metadata."""
    objs: List[str] = meta.get("llm_objects", []) or []
    objs = [o for o in objs if isinstance(o, str) and o.strip()]
    if objs:
        return objs[0]
    for k in ("object_attr", "description", "llm_description", "llm_description2"):
        val = meta.get(k, "")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "object"


def load_video_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
    """Load a single frame from video."""
    if cv2 is None:
        raise ImportError("OpenCV not installed")
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {mp4_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_idx = min(max(frame_idx, 0), max(total - 1, 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {target_idx} from {mp4_path}")
    return frame


def run_sam3_segmentation(
    model_manager: ModelManager,
    image_bgr: np.ndarray,
    prompt: str,
) -> Tuple[Optional[np.ndarray], float]:
    """Run SAM3 segmentation on an image."""
    if Image is None:
        raise ImportError("Pillow not installed")

    _, processor = model_manager.sam3

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)

    state = processor.set_image(pil_img)
    output = processor.set_text_prompt(state=state, prompt=prompt)

    masks = output.get("masks", None)
    scores = output.get("scores", None)
    if masks is None or scores is None:
        return None, 0.0

    if torch.is_tensor(masks):
        masks_np = masks.detach().cpu().numpy()
    else:
        masks_np = np.asarray(masks)

    if torch.is_tensor(scores):
        scores_np = scores.detach().cpu().numpy()
    else:
        scores_np = np.asarray(scores)

    if scores_np.size == 0 or masks_np.size == 0:
        return None, 0.0

    if masks_np.ndim == 2:
        best_mask = masks_np
        best_score = float(scores_np.item())
    else:
        best_idx = int(np.argmax(scores_np))
        best_mask = masks_np[best_idx]
        best_score = float(scores_np[best_idx])

    while best_mask.ndim > 2 and best_mask.shape[0] == 1:
        best_mask = best_mask[0]
    if best_mask.ndim == 3 and best_mask.shape[-1] == 1:
        best_mask = best_mask[..., 0]

    h, w = image_bgr.shape[:2]
    if best_mask.shape != (h, w):
        best_mask = cv2.resize(best_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

    return best_mask.astype(np.uint8), best_score


def process_sam3_frames(
    model_manager: ModelManager,
    meta: Dict,
    config: PipelineConfig,
) -> Dict[int, np.ndarray]:
    """Process multiple frames with SAM3 and return masks."""
    h5_path = Path(meta["hdf5_path"])
    mp4_path = h5_path.with_suffix(".mp4")
    transition_frame_idx = meta.get("transition_frame_idx", 0)
    prompt = get_prompt_from_meta(meta)

    # Sample frame indices
    if transition_frame_idx > 0:
        lin = np.linspace(0, transition_frame_idx, num=config.num_seg_frames)
        frame_indices = []
        for f in lin:
            fi = int(round(float(f)))
            if fi not in frame_indices:
                frame_indices.append(fi)
    else:
        frame_indices = [0]

    masks = {}
    skipped = []
    num_indices = len(frame_indices)

    for i, target_idx in enumerate(frame_indices):
        # Determine the upper bound for searching (exclusive)
        if i + 1 < num_indices:
            upper_bound = frame_indices[i + 1]
        else:
            # Last sample point: allow searching up to transition_frame_idx (inclusive)
            upper_bound = (transition_frame_idx + 1) if transition_frame_idx > 0 else (target_idx + 1)

        # Try frames from target_idx to upper_bound - 1
        found = False
        for try_idx in range(target_idx, upper_bound):
            frame = load_video_frame(mp4_path, try_idx)
            mask, score = run_sam3_segmentation(model_manager, frame, prompt)
            if mask is not None and mask.sum() > 0:
                if try_idx != target_idx and config.verbose:
                    print(f"  Frame {target_idx}: no mask, found at frame {try_idx} instead")
                masks[try_idx] = mask
                if config.verbose:
                    print(f"  Frame {try_idx}: mask score={score:.3f}, pixels={mask.sum()}")
                found = True
                break

        if not found:
            skipped.append((target_idx, upper_bound - 1))

    if skipped and config.verbose:
        print(f"  Skipped {len(skipped)} sample point(s) (no mask found in search range):")
        for target_idx, last_tried in skipped:
            print(f"    - target frame {target_idx}, searched up to frame {last_tried}")

    return masks


# =============================================================================
# Step 3: Depth-Anything-3
# =============================================================================

def _scale_intrinsics(intr: np.ndarray, src_hw: Tuple[int, int], tgt_hw: Tuple[int, int]) -> np.ndarray:
    """Scale intrinsics from a source resolution to a target resolution."""
    sy = tgt_hw[0] / src_hw[0]
    sx = tgt_hw[1] / src_hw[1]
    intr_scaled = intr.copy()
    intr_scaled[0, 0] *= sx
    intr_scaled[1, 1] *= sy
    intr_scaled[0, 2] *= sx
    intr_scaled[1, 2] *= sy
    return intr_scaled


def _depth_to_pointmap_dense(depth: np.ndarray, intr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Back-project a depth map to an HxWx3 pointmap in camera frame."""
    h, w = depth.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth.astype(np.float32)
    pointmap = np.empty((h, w, 3), dtype=np.float32)
    pointmap[..., 2] = z
    pointmap[..., 0] = (xs - intr[0, 2]) * z / intr[0, 0]
    pointmap[..., 1] = (ys - intr[1, 2]) * z / intr[1, 1]
    invalid = ~np.isfinite(z) | (z <= 0)
    if mask is not None:
        invalid |= mask.astype(bool) == 0
    pointmap[invalid] = np.nan
    return pointmap


def process_depth_anything(
    model_manager: ModelManager,
    meta: Dict,
    masks: Dict[int, np.ndarray],
    config: PipelineConfig,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Run Depth-Anything-3 on masked frames."""
    h5_path = Path(meta["hdf5_path"])
    mp4_path = h5_path.with_suffix(".mp4")

    if not masks:
        return {}, {}

    mask_indices = sorted(masks.keys())

    # Load camera data
    with h5py.File(h5_path, "r") as root:
        cam_ext_all = np.asarray(root["/transforms/camera"], dtype=np.float32)
        cam_int = np.asarray(root["/camera/intrinsic"], dtype=np.float32)

    # Load frames and camera data
    images_rgb = []
    extrinsics_w2c = []
    intrinsics = []
    frames_bgr = {}

    for idx in mask_indices:
        frame = load_video_frame(mp4_path, idx)
        frames_bgr[idx] = frame
        images_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        max_idx = cam_ext_all.shape[0] - 1
        cam_idx = min(idx, max_idx)
        cam_ext = cam_ext_all[cam_idx]
        extrinsics_w2c.append(np.linalg.inv(cam_ext))
        intrinsics.append(cam_int)

    extrinsics_arr = np.stack(extrinsics_w2c).astype(np.float32)
    intrinsics_arr = np.stack(intrinsics).astype(np.float32)

    # Run Depth-Anything-3
    da3_model = model_manager.da3
    prediction = da3_model.inference(
        image=images_rgb,
        extrinsics=extrinsics_arr,
        intrinsics=intrinsics_arr,
        align_to_input_ext_scale=True,
        infer_gs=False,
        process_res=config.da3_process_res,
        process_res_method="upper_bound_resize",
        export_dir=None,
        export_format="mini_npz",
    )

    depths = prediction.depth
    intrinsics_proc = prediction.intrinsics if prediction.intrinsics is not None else intrinsics_arr

    # Generate pointmaps
    depth_maps = {}
    pointmaps = {}

    for i, frame_idx in enumerate(mask_indices):
        depth = depths[i]
        H, W = depth.shape
        mask_resized = cv2.resize(masks[frame_idx], (W, H), interpolation=cv2.INTER_NEAREST)

        # Use input intrinsics scaled to depth resolution
        intr_for_pm = _scale_intrinsics(
            intrinsics_arr[i],
            src_hw=frames_bgr[frame_idx].shape[:2],
            tgt_hw=depth.shape,
        )

        pointmap = _depth_to_pointmap_dense(depth, intr_for_pm, mask=None)  # No mask for SAM-3D

        depth_maps[frame_idx] = depth.astype(np.float32)
        pointmaps[frame_idx] = pointmap.astype(np.float32)

    return depth_maps, pointmaps


# =============================================================================
# Step 4: SAM-3D Reconstruction
# =============================================================================

def apply_make_scene_transform_to_verts(
    verts: np.ndarray, rotation, translation, scale
) -> Optional[np.ndarray]:
    """Apply make_scene() pose to mesh vertices."""
    if compose_transform is None or quaternion_to_matrix is None:
        return None

    rot = torch.as_tensor(rotation, dtype=torch.float32, device="cpu").detach()
    trans = torch.as_tensor(translation, dtype=torch.float32, device="cpu").detach()
    scl = torch.as_tensor(scale, dtype=torch.float32, device="cpu").detach()

    if rot.ndim == 1:
        rot = rot.unsqueeze(0)
    if trans.ndim == 1:
        trans = trans.unsqueeze(0)
    if scl.ndim == 1:
        scl = scl.unsqueeze(0)

    rot_mat = quaternion_to_matrix(rot)
    tfm = compose_transform(scale=scl, rotation=rot_mat, translation=trans)
    verts_t = torch.from_numpy(verts).float().unsqueeze(0)
    verts_tf = tfm.transform_points(verts_t)
    return verts_tf.squeeze(0).cpu().numpy()


def load_pointmap_for_sam3d(pointmap_np: np.ndarray) -> torch.Tensor:
    """Load pointmap and rotate to PyTorch3D camera convention."""
    if pointmap_np.ndim != 3 or 3 not in pointmap_np.shape:
        raise ValueError(f"Unexpected pointmap shape {pointmap_np.shape}")
    if pointmap_np.shape[0] == 3:
        pointmap_np = np.transpose(pointmap_np, (1, 2, 0))
    pointmap_np = pointmap_np.astype(np.float32)
    pointmap_t = torch.from_numpy(pointmap_np)

    try:
        from pytorch3d.transforms import Transform3d
        from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera

        cam_tf = camera_to_pytorch3d_camera(device=pointmap_t.device)
        transform = Transform3d(device=pointmap_t.device).rotate(cam_tf.rotation)
        pointmap_t = transform.transform_points(pointmap_t.reshape(1, -1, 3))[0].reshape(pointmap_t.shape)
    except Exception:
        pass

    return pointmap_t


def process_sam3d_reconstruction(
    model_manager: ModelManager,
    meta: Dict,
    masks: Dict[int, np.ndarray],
    pointmaps: Dict[int, np.ndarray],
    config: PipelineConfig,
) -> Tuple[Optional[trimesh.Trimesh], np.ndarray]:
    """Run SAM-3D reconstruction on the first valid frame."""
    h5_path = Path(meta["hdf5_path"])
    mp4_path = h5_path.with_suffix(".mp4")

    if not masks:
        raise ValueError("No masks available for SAM-3D reconstruction")

    # Use first frame with valid mask
    frame_idx = min(masks.keys())

    frame_bgr = load_video_frame(mp4_path, frame_idx)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mask = masks[frame_idx]

    # Get pointmap if available
    pointmap_tensor = None
    if frame_idx in pointmaps:
        pointmap_tensor = load_pointmap_for_sam3d(pointmaps[frame_idx])

    # Run SAM-3D
    sam3d = model_manager.sam3d
    outputs = sam3d(frame_rgb, mask, seed=42, pointmap=pointmap_tensor)

    # Extract mesh
    glb_obj = outputs.get("glb", None)
    if glb_obj is None or not hasattr(glb_obj, "vertices"):
        raise ValueError("SAM-3D did not produce a valid mesh")

    verts = np.asarray(glb_obj.vertices)

    # Rotate mesh from Y-up to Z-up
    rot_y_to_z = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=verts.dtype)
    verts_zup = verts @ rot_y_to_z

    # Apply scene transform
    rot = outputs.get("rotation")
    trans = outputs.get("translation")
    scale = outputs.get("scale")

    if rot is not None and trans is not None and scale is not None:
        verts_cam = apply_make_scene_transform_to_verts(verts_zup, rot, trans, scale)
        if verts_cam is not None:
            verts_zup = verts_cam

    # Load camera extrinsics for world transform
    with h5py.File(h5_path, "r") as root:
        cam_ext = np.asarray(root["/transforms/camera"][frame_idx], dtype=np.float32)

    # Transform to world coordinates
    verts_world = gs_to_world(verts_zup, cam_ext)

    # Create mesh
    mesh = trimesh.Trimesh(
        vertices=verts_world,
        faces=np.asarray(glb_obj.faces) if hasattr(glb_obj, "faces") else None,
        process=False,
    )

    return mesh, cam_ext


# =============================================================================
# Intermediate File Saving (for visualization/debugging)
# =============================================================================

def save_combined_ply(
    out_path: Path,
    mesh_xyz: np.ndarray,
    joints_xyz: np.ndarray,
    cloud_xyz: Optional[np.ndarray] = None,
    mesh_col: Tuple[int, int, int] = (255, 255, 0),
    cloud_col: Tuple[int, int, int] = (160, 160, 160),
) -> None:
    """Save a combined PLY file with mesh vertices, joints, and optional point cloud.

    Args:
        out_path: Output path for the PLY file
        mesh_xyz: (N, 3) mesh vertex positions
        joints_xyz: (J, 3) joint positions
        cloud_xyz: Optional (M, 3) point cloud positions
        mesh_col: RGB color for mesh vertices
        cloud_col: RGB color for point cloud
    """
    pts = []
    cols = []

    # Add point cloud (gray)
    if cloud_xyz is not None and cloud_xyz.size > 0:
        pts.append(cloud_xyz)
        cols.append(np.tile(np.array(cloud_col, dtype=np.uint8), (cloud_xyz.shape[0], 1)))

    # Add mesh vertices (yellow)
    if mesh_xyz.size > 0:
        pts.append(mesh_xyz)
        cols.append(np.tile(np.array(mesh_col, dtype=np.uint8), (mesh_xyz.shape[0], 1)))

    # Add joints with per-finger colors
    if joints_xyz.size > 0:
        joint_cols = get_joint_colors(joints_xyz.shape[0])
        pts.append(joints_xyz)
        cols.append(joint_cols)

    if pts:
        pts_all = np.concatenate(pts, axis=0)
        cols_all = np.concatenate(cols, axis=0)
    else:
        pts_all = np.zeros((0, 3), dtype=np.float32)
        cols_all = np.zeros((0, 3), dtype=np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {pts_all.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts_all, cols_all):
            f.write(f"{float(x)} {float(y)} {float(z)} {int(r)} {int(g)} {int(b)}\n")


def get_joint_colors(num_joints: int) -> np.ndarray:
    """Generate colors for hand joints based on finger assignment."""
    # Color scheme: different color per finger
    finger_colors = {
        'thumb': [238, 130, 238],    # violet
        'index': [255, 99, 71],      # tomato
        'middle': [230, 245, 250],   # azure
        'ring': [173, 255, 47],      # green-yellow
        'little': [0, 152, 191],     # cyan
        'wrist': [255, 0, 0],        # red
    }

    cols = []
    for i in range(num_joints):
        # Map joint index to finger (assuming standard MANO joint order)
        if i == 0:
            cols.append(finger_colors['wrist'])
        elif i in [1, 2, 3, 16]:  # index
            cols.append(finger_colors['index'])
        elif i in [4, 5, 6, 17]:  # middle
            cols.append(finger_colors['middle'])
        elif i in [7, 8, 9, 18]:  # little/pinky
            cols.append(finger_colors['little'])
        elif i in [10, 11, 12, 19]:  # ring
            cols.append(finger_colors['ring'])
        elif i in [13, 14, 15, 20]:  # thumb
            cols.append(finger_colors['thumb'])
        else:
            cols.append(finger_colors['wrist'])

    return np.array(cols, dtype=np.uint8)


def pointmap_to_world_cloud(
    pointmaps: Dict[int, np.ndarray],
    masks: Dict[int, np.ndarray],
    h5_path: Path,
    downsample: int = 4,
) -> np.ndarray:
    """Convert pointmaps to world coordinate point cloud.

    Args:
        pointmaps: Dict mapping frame_idx to (H, W, 3) pointmaps in camera coords
        masks: Dict mapping frame_idx to (H, W) binary masks
        h5_path: Path to HDF5 file for camera extrinsics
        downsample: Downsample factor for point cloud

    Returns:
        cloud_world: (N, 3) point cloud in world coordinates
    """
    if not pointmaps:
        return np.zeros((0, 3), dtype=np.float32)

    with h5py.File(h5_path, 'r') as root:
        cam_ext_all = np.asarray(root["/transforms/camera"], dtype=np.float32)

    all_points = []

    for frame_idx, pointmap in pointmaps.items():
        # Get camera extrinsics for this frame
        max_idx = cam_ext_all.shape[0] - 1
        cam_idx = min(frame_idx, max_idx)
        cam_ext = cam_ext_all[cam_idx]

        # Get mask if available
        H, W = pointmap.shape[:2]
        if frame_idx in masks:
            mask = masks[frame_idx]
            if mask.shape != (H, W):
                mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        else:
            mask = np.ones((H, W), dtype=np.uint8)

        # Extract valid points (downsample for efficiency)
        valid = np.isfinite(pointmap).all(axis=-1) & (mask > 0)
        ys, xs = np.where(valid)

        # Downsample
        if downsample > 1:
            indices = np.arange(0, len(ys), downsample)
            ys, xs = ys[indices], xs[indices]

        if len(ys) == 0:
            continue

        points_cam = pointmap[ys, xs]  # (N, 3)

        # Transform to world coordinates
        homo = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1), dtype=np.float32)], axis=1)
        points_world = (cam_ext @ homo.T).T[:, :3]

        all_points.append(points_world)

    if all_points:
        return np.concatenate(all_points, axis=0).astype(np.float32)
    return np.zeros((0, 3), dtype=np.float32)


def get_joints_at_frame(
    h5_path: Path,
    frame_idx: int,
) -> np.ndarray:
    """Load all hand joint positions at a specific frame in world coordinates.

    Returns:
        joints: (42, 3) array of joint positions (21 left + 21 right)
    """
    all_joint_names = (
        EGODEX_TO_MANO_LEFT + EGODEX_FINGERTIPS_LEFT +
        EGODEX_TO_MANO_RIGHT + EGODEX_FINGERTIPS_RIGHT
    )

    with h5py.File(h5_path, 'r') as root:
        joints = []
        for name in all_joint_names:
            tf = root[f'/transforms/{name}'][frame_idx]
            pos = tf[:3, 3]
            joints.append(pos)

    joints = np.array(joints, dtype=np.float32)
    # Transform to GRAB coordinate system
    joints = transform_points(joints, EGODEX_TO_GRAB_TRANSFORM)
    return joints


def save_transition_frame_outputs(
    seq_id: str,
    out_dir: Path,
    masks: Dict[int, np.ndarray],
    depth_maps: Dict[int, np.ndarray],
    h5_path: Path,
    transition_frame_idx: int,
    verbose: bool = True,
) -> None:
    """Save depth map and segmentation mask for the transition frame.

    Args:
        seq_id: Sequence identifier for file naming
        out_dir: Output directory
        masks: Dictionary of frame_idx -> segmentation mask
        depth_maps: Dictionary of frame_idx -> depth map
        h5_path: Path to HDF5 file (for loading RGB frame)
        transition_frame_idx: The transition frame index
        verbose: Whether to print progress
    """
    seq_out_dir = out_dir / seq_id
    seq_out_dir.mkdir(parents=True, exist_ok=True)

    # Find the closest frame to transition_frame_idx that has mask/depth
    available_frames = sorted(masks.keys())
    if not available_frames:
        if verbose:
            print(f"  [WARN] No masks available for transition frame output")
        return

    # Find closest frame (prefer the transition frame itself, then closest)
    if transition_frame_idx in available_frames:
        frame_idx = transition_frame_idx
    else:
        # Find closest frame
        frame_idx = min(available_frames, key=lambda x: abs(x - transition_frame_idx))
        if verbose:
            print(f"  Transition frame {transition_frame_idx} not in masks, using closest frame {frame_idx}")

    # Load RGB frame for reference
    mp4_path = h5_path.with_suffix(".mp4")
    try:
        frame_bgr = load_video_frame(mp4_path, frame_idx)
        # Save RGB frame
        rgb_path = seq_out_dir / f"{seq_id}_transition_rgb.png"
        cv2.imwrite(str(rgb_path), frame_bgr)
        if verbose:
            print(f"  Saved transition RGB: {rgb_path}")
    except Exception as e:
        if verbose:
            print(f"  [WARN] Could not save RGB frame: {e}")

    # Save segmentation overlay on original image
    if frame_idx in masks:
        mask = masks[frame_idx]

        # Save binary mask separately
        mask_binary_path = seq_out_dir / f"{seq_id}_transition_mask.png"
        mask_vis = (mask * 255).astype(np.uint8)
        cv2.imwrite(str(mask_binary_path), mask_vis)

        # Create overlay visualization on original RGB
        try:
            frame_bgr = load_video_frame(mp4_path, frame_idx)
            # Resize mask to match frame if needed
            if mask.shape[:2] != frame_bgr.shape[:2]:
                mask_resized = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
            else:
                mask_resized = mask

            # Create colored overlay with bright blue
            overlay = frame_bgr.copy()
            mask_bool = mask_resized.astype(bool)

            # Apply semi-transparent color to segmented region (bright blue #00BFFF)
            overlay_color = np.array([255, 191, 0], dtype=np.uint8)  # #00BFFF (Deep Sky Blue) in BGR
            alpha = 0.4  # Transparency
            overlay[mask_bool] = (
                (1 - alpha) * frame_bgr[mask_bool] + alpha * overlay_color
            ).astype(np.uint8)

            # Draw contour around segmented object
            contours, _ = cv2.findContours(
                (mask_resized * 255).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, (255, 191, 0), 2)  # #00BFFF contour

            seg_path = seq_out_dir / f"{seq_id}_transition_segmentation.png"
            cv2.imwrite(str(seg_path), overlay)
            if verbose:
                print(f"  Saved transition segmentation overlay: {seg_path}")
                print(f"  Saved transition binary mask: {mask_binary_path}")
        except Exception as e:
            if verbose:
                print(f"  [WARN] Could not create segmentation overlay: {e}")
                print(f"  Saved binary mask only: {mask_binary_path}")

    # Save depth map
    if frame_idx in depth_maps:
        depth = depth_maps[frame_idx]
        # Save raw depth as .npy
        depth_npy_path = seq_out_dir / f"{seq_id}_transition_depth.npy"
        np.save(depth_npy_path, depth)
        if verbose:
            print(f"  Saved transition depth (raw): {depth_npy_path} (shape={depth.shape})")

        # Save depth visualization as PNG (normalized for visualization)
        depth_valid = depth[np.isfinite(depth) & (depth > 0)]
        if depth_valid.size > 0:
            d_min, d_max = depth_valid.min(), depth_valid.max()
            depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
            depth_norm = np.clip(depth_norm, 0, 1)
            depth_vis = (depth_norm * 255).astype(np.uint8)
            # Apply colormap for better visualization
            depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
            depth_vis_path = seq_out_dir / f"{seq_id}_transition_depth_vis.png"
            cv2.imwrite(str(depth_vis_path), depth_colored)
            if verbose:
                print(f"  Saved transition depth (vis): {depth_vis_path}")


def save_intermediate_visualization(
    seq_id: str,
    out_dir: Path,
    obj_mesh: trimesh.Trimesh,
    pointmaps: Dict[int, np.ndarray],
    masks: Dict[int, np.ndarray],
    h5_path: Path,
    frame_idx: int,
    verbose: bool = True,
) -> None:
    """Save intermediate visualization PLY with cloud, mesh, and joints.

    All data is transformed to GRAB coordinate system for consistency with
    the final DiffH2O representation.

    Saves: {seq_id}/{seq_id}_cloud_mesh_joint_world.ply
    """
    seq_out_dir = out_dir / seq_id
    seq_out_dir.mkdir(parents=True, exist_ok=True)

    # Get mesh vertices and transform from ARKit world to GRAB coords
    # (obj_mesh from process_sam3d_reconstruction is in ARKit world coords)
    mesh_xyz = np.asarray(obj_mesh.vertices, dtype=np.float32)
    mesh_xyz = transform_points(mesh_xyz, EGODEX_TO_GRAB_TRANSFORM)

    # Get point cloud from pointmaps (transform from camera to ARKit world, then to GRAB coords)
    cloud_world = pointmap_to_world_cloud(pointmaps, masks, h5_path, downsample=4)
    if cloud_world.size > 0:
        cloud_world = transform_points(cloud_world, EGODEX_TO_GRAB_TRANSFORM)

    # Get joints at the specified frame (already transformed to GRAB coords in get_joints_at_frame)
    joints_world = get_joints_at_frame(h5_path, frame_idx)

    # Save combined PLY
    out_path = seq_out_dir / f"{seq_id}_cloud_mesh_joint_world.ply"
    save_combined_ply(out_path, mesh_xyz, joints_world, cloud_world)

    if verbose:
        print(f"  Saved intermediate visualization to {out_path}")
        print(f"    - Mesh vertices: {mesh_xyz.shape[0]}")
        print(f"    - Point cloud: {cloud_world.shape[0]}")
        print(f"    - Joints: {joints_world.shape[0]}")


# =============================================================================
# Step 5-6: MANO Fitting
# =============================================================================

EGODEX_TO_MANO_LEFT = [
    'leftHand', 'leftIndexFingerKnuckle', 'leftIndexFingerIntermediateBase',
    'leftIndexFingerIntermediateTip', 'leftMiddleFingerKnuckle',
    'leftMiddleFingerIntermediateBase', 'leftMiddleFingerIntermediateTip',
    'leftLittleFingerKnuckle', 'leftLittleFingerIntermediateBase',
    'leftLittleFingerIntermediateTip', 'leftRingFingerKnuckle',
    'leftRingFingerIntermediateBase', 'leftRingFingerIntermediateTip',
    'leftThumbKnuckle', 'leftThumbIntermediateBase', 'leftThumbIntermediateTip',
]

EGODEX_TO_MANO_RIGHT = [
    'rightHand', 'rightIndexFingerKnuckle', 'rightIndexFingerIntermediateBase',
    'rightIndexFingerIntermediateTip', 'rightMiddleFingerKnuckle',
    'rightMiddleFingerIntermediateBase', 'rightMiddleFingerIntermediateTip',
    'rightLittleFingerKnuckle', 'rightLittleFingerIntermediateBase',
    'rightLittleFingerIntermediateTip', 'rightRingFingerKnuckle',
    'rightRingFingerIntermediateBase', 'rightRingFingerIntermediateTip',
    'rightThumbKnuckle', 'rightThumbIntermediateBase', 'rightThumbIntermediateTip',
]

EGODEX_FINGERTIPS_LEFT = [
    'leftIndexFingerTip', 'leftMiddleFingerTip', 'leftLittleFingerTip',
    'leftRingFingerTip', 'leftThumbTip',
]

EGODEX_FINGERTIPS_RIGHT = [
    'rightIndexFingerTip', 'rightMiddleFingerTip', 'rightLittleFingerTip',
    'rightRingFingerTip', 'rightThumbTip',
]

MANO_FINGERTIP_VERTICES = [333, 444, 555, 672, 745]


def load_egodex_joints(h5_path: Path, frame_indices: np.ndarray, joint_names: List[str]) -> np.ndarray:
    """Load joint positions from EgoDex HDF5 for specified frames."""
    with h5py.File(h5_path, 'r') as root:
        positions = []
        for name in joint_names:
            tf = root[f'/transforms/{name}'][frame_indices]
            pos = tf[:, :3, 3]
            positions.append(pos)
    joints = np.stack(positions, axis=1)
    joints = transform_points(joints, EGODEX_TO_GRAB_TRANSFORM)
    return joints


def load_egodex_transforms(h5_path: Path, frame_indices: np.ndarray, joint_names: List[str]) -> np.ndarray:
    """Load full 4x4 transforms from EgoDex HDF5."""
    with h5py.File(h5_path, 'r') as root:
        transforms = []
        for name in joint_names:
            tf = root[f'/transforms/{name}'][frame_indices]
            transforms.append(tf)
    tfs = np.stack(transforms, axis=1)

    T, J = tfs.shape[:2]
    for t in range(T):
        for j in range(J):
            tfs[t, j, :3, 3] = transform_points(tfs[t, j, :3, 3], EGODEX_TO_GRAB_TRANSFORM)
            tfs[t, j, :3, :3] = transform_rotation_matrix(tfs[t, j, :3, :3], EGODEX_TO_GRAB_TRANSFORM)
    return tfs


class MANOFitter(nn.Module):
    """Optimize MANO parameters to fit target joint positions."""

    def __init__(self, model_manager: ModelManager, is_rhand: bool, batch_size: int = 1):
        super().__init__()
        self.device = model_manager.device
        self.num_pca = model_manager.config.mano_num_pca
        self.is_rhand = is_rhand

        self.mano = model_manager.get_mano(is_rhand, batch_size).to(self.device)
        for param in self.mano.parameters():
            param.requires_grad = False

        self.hand_pose = nn.Parameter(torch.zeros(batch_size, self.num_pca, device=self.device))
        self.global_orient = nn.Parameter(torch.zeros(batch_size, 3, device=self.device))
        self.transl = nn.Parameter(torch.zeros(batch_size, 3, device=self.device))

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

    def set_params(
        self,
        hand_pose: Optional[np.ndarray] = None,
        global_orient: Optional[np.ndarray] = None,
        transl: Optional[np.ndarray] = None,
    ):
        if hand_pose is not None:
            self.hand_pose.data = torch.tensor(hand_pose, dtype=torch.float32, device=self.device)
        if global_orient is not None:
            self.global_orient.data = torch.tensor(global_orient, dtype=torch.float32, device=self.device)
        if transl is not None:
            self.transl.data = torch.tensor(transl, dtype=torch.float32, device=self.device)


class MANOBatchFitter(nn.Module):
    """Batch optimize MANO parameters to fit target joint positions for multiple frames."""

    def __init__(self, model_manager: ModelManager, is_rhand: bool, batch_size: int):
        super().__init__()
        self.device = model_manager.device
        self.num_pca = model_manager.config.mano_num_pca
        self.is_rhand = is_rhand
        self.batch_size = batch_size

        self.mano = model_manager.get_mano(is_rhand, batch_size).to(self.device)
        for param in self.mano.parameters():
            param.requires_grad = False

        self.hand_pose = nn.Parameter(torch.zeros(batch_size, self.num_pca, device=self.device))
        self.global_orient = nn.Parameter(torch.zeros(batch_size, 3, device=self.device))
        self.transl = nn.Parameter(torch.zeros(batch_size, 3, device=self.device))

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


def fit_mano_to_joints(
    model_manager: ModelManager,
    target_joints: np.ndarray,
    is_rhand: bool,
    num_iters: int = 500,
    lr: float = 0.01,
    init_transl: Optional[np.ndarray] = None,
    init_orient: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit MANO parameters to target joint positions for a single frame."""
    fitter = MANOFitter(model_manager, is_rhand, batch_size=1)

    if init_transl is not None:
        fitter.transl.data = torch.tensor(init_transl.reshape(1, 3), dtype=torch.float32, device=fitter.device)
    else:
        fitter.transl.data = torch.tensor(target_joints[0:1], dtype=torch.float32, device=fitter.device)

    if init_orient is not None:
        fitter.global_orient.data = torch.tensor(init_orient.reshape(1, 3), dtype=torch.float32, device=fitter.device)

    target_all = torch.tensor(target_joints, dtype=torch.float32, device=fitter.device).unsqueeze(0)

    J = target_all.shape[1]
    weights = torch.ones(J, device=fitter.device)
    if J > 0:
        weights[0] = 5.0
    for idx in [3, 6, 9, 12, 15]:
        if idx < J:
            weights[idx] = 2.0
    for idx in [16, 17, 18, 19, 20]:
        if idx < J:
            weights[idx] = 3.0

    optimizer = optim.Adam(fitter.parameters(), lr=lr)

    best_loss = float('inf')
    best_params = None

    with torch.enable_grad():
        for i in range(num_iters):
            optimizer.zero_grad()
            pred_joints, pred_vertices = fitter()

            pred_fingertips = pred_vertices[:, MANO_FINGERTIP_VERTICES, :]
            pred_all = torch.cat([pred_joints, pred_fingertips], dim=1)

            diff = (pred_all[:, :J] - target_all) ** 2
            weighted_diff = diff * weights.view(1, -1, 1)
            loss = weighted_diff.mean()

            reg_loss = 0.001 * (fitter.hand_pose ** 2).mean()
            total_loss = loss + reg_loss

            total_loss.backward()
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_params = fitter.get_params()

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
    model_manager: ModelManager,
    target_joints: np.ndarray,
    init_orients: np.ndarray,
    init_transls: np.ndarray,
    is_rhand: bool,
    num_iters: int = 300,
    lr: float = 0.01,
    temporal_weight: float = 0.1,
    init_poses: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit MANO parameters to target joint positions for multiple frames in batch.

    Uses two-stage optimization:
    - Stage 1: High temporal weight for global consistency (30% of iterations)
    - Stage 2: Lower temporal weight for per-frame refinement (70% of iterations)

    Args:
        model_manager: ModelManager instance
        target_joints: (T, J, 3) target joint positions
        init_orients: (T, 3) initial global orientations (axis-angle)
        init_transls: (T, 3) initial translations
        is_rhand: Whether fitting right hand
        num_iters: Number of optimization iterations
        lr: Learning rate
        temporal_weight: Weight for temporal smoothness loss
        init_poses: (T, num_pca) initial hand poses (optional)

    Returns:
        hand_pose: (T, num_pca) optimized hand poses
        global_orient: (T, 3) optimized global orientations
        transl: (T, 3) optimized translations
    """
    T = target_joints.shape[0]
    J = target_joints.shape[1]
    device = model_manager.device

    fitter = MANOBatchFitter(model_manager, is_rhand, batch_size=T)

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

    with torch.enable_grad():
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


def fit_mano_sequence(
    model_manager: ModelManager,
    h5_path: Path,
    frame_indices: np.ndarray,
    verbose: bool = False,
    use_batch: bool = True,
    batch_size: int = 0,
    temporal_weight: float = 0.1,
) -> Dict[str, np.ndarray]:
    """Fit MANO to an entire sequence of EgoDex frames.

    Args:
        model_manager: ModelManager instance
        h5_path: Path to EgoDex HDF5 file
        frame_indices: Array of frame indices to process
        verbose: If True, print progress information
        use_batch: If True, use batch fitting (much faster). If False, use per-frame fitting.
        batch_size: Maximum batch size for batch fitting. 0 means process all frames at once.
        temporal_weight: Weight for temporal smoothness loss in batch mode.

    Returns:
        Dictionary with fitted MANO parameters for both hands.
    """
    T = len(frame_indices)
    num_pca = model_manager.config.mano_num_pca
    num_iters = model_manager.config.mano_num_iters

    left_joints = load_egodex_joints(
        h5_path, frame_indices, EGODEX_TO_MANO_LEFT + EGODEX_FINGERTIPS_LEFT
    )
    right_joints = load_egodex_joints(
        h5_path, frame_indices, EGODEX_TO_MANO_RIGHT + EGODEX_FINGERTIPS_RIGHT
    )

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
        # Batch fitting mode - process all frames at once (or in chunks)
        actual_batch_size = batch_size if batch_size > 0 else T

        # Quick sequential initialization (few iterations per frame to build chained init)
        quick_iters = 30  # Just enough to get reasonable init

        # Left hand quick init
        left_init_poses = np.zeros((T, num_pca), dtype=np.float32)
        left_init_orients = np.zeros((T, 3), dtype=np.float32)
        left_init_transls = np.zeros((T, 3), dtype=np.float32)

        prev_orient = None
        prev_transl = None
        for t in tqdm(range(T), desc='Left hand (init)'):
            wrist_rot = left_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = left_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                model_manager,
                left_joints[t],
                is_rhand=False,
                num_iters=quick_iters,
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
        for t in tqdm(range(T), desc='Right hand (init)'):
            wrist_rot = right_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = right_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                model_manager,
                right_joints[t],
                is_rhand=True,
                num_iters=quick_iters,
                init_transl=init_transl,
                init_orient=init_orient,
            )
            right_init_poses[t] = hand_pose
            right_init_orients[t] = global_orient
            right_init_transls[t] = transl
            prev_orient = global_orient
            prev_transl = transl

        # Process left hand in batches with good initialization
        for start in tqdm(range(0, T, actual_batch_size), desc='Left hand (batch)'):
            end = min(start + actual_batch_size, T)
            hand_pose, global_orient, transl = fit_mano_batch(
                model_manager,
                left_joints[start:end],
                left_init_orients[start:end],
                left_init_transls[start:end],
                is_rhand=False,
                num_iters=num_iters,
                temporal_weight=temporal_weight,
                init_poses=left_init_poses[start:end],
            )
            results['left_hand_pose'][start:end] = hand_pose
            results['left_global_orient'][start:end] = global_orient
            results['left_transl'][start:end] = transl

        # Process right hand in batches with good initialization
        for start in tqdm(range(0, T, actual_batch_size), desc='Right hand (batch)'):
            end = min(start + actual_batch_size, T)
            hand_pose, global_orient, transl = fit_mano_batch(
                model_manager,
                right_joints[start:end],
                right_init_orients[start:end],
                right_init_transls[start:end],
                is_rhand=True,
                num_iters=num_iters,
                temporal_weight=temporal_weight,
                init_poses=right_init_poses[start:end],
            )
            results['right_hand_pose'][start:end] = hand_pose
            results['right_global_orient'][start:end] = global_orient
            results['right_transl'][start:end] = transl

    else:
        # Sequential fitting mode (original behavior)
        prev_orient = None
        prev_transl = None
        iterator = tqdm(range(T), desc='Left hand')
        for t in iterator:
            wrist_rot = left_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = left_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                model_manager,
                left_joints[t],
                is_rhand=False,
                num_iters=num_iters,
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
        iterator = tqdm(range(T), desc='Right hand')
        for t in iterator:
            wrist_rot = right_wrist_tf[t, :3, :3]
            init_orient = R.from_matrix(wrist_rot).as_rotvec() if prev_orient is None else prev_orient
            init_transl = right_joints[t, 0] if prev_transl is None else prev_transl

            hand_pose, global_orient, transl, _ = fit_mano_to_joints(
                model_manager,
                right_joints[t],
                is_rhand=True,
                num_iters=num_iters,
                init_transl=init_transl,
                init_orient=init_orient,
            )
            results['right_hand_pose'][t] = hand_pose
            results['right_global_orient'][t] = global_orient
            results['right_transl'][t] = transl
            prev_orient = global_orient
            prev_transl = transl

    return results


# =============================================================================
# Step 7: Assemble DiffH2O Representation
# =============================================================================

def axis_to_rot6d(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle to 6D rotation representation."""
    mats = R.from_rotvec(rotvec).as_matrix()
    rot6d = matrix_to_rotation_6d(torch.tensor(mats, dtype=torch.float32))
    return rot6d.cpu().numpy()


def interpolate_rot6d(rot6d: np.ndarray, new_idx: np.ndarray, orig_idx: np.ndarray) -> np.ndarray:
    """Interpolate a sequence of 6D rotations via axis-angle."""
    mats = rotation_6d_to_matrix(torch.tensor(rot6d, dtype=torch.float32)).cpu().numpy()
    rotvec = R.from_matrix(mats).as_rotvec()
    interp = np.stack([np.interp(new_idx, orig_idx, rotvec[:, i]) for i in range(3)], axis=1)
    mats_interp = R.from_rotvec(interp).as_matrix()
    return matrix_to_rotation_6d(torch.tensor(mats_interp, dtype=torch.float32)).cpu().numpy()


def interpolate_grasp(data: np.ndarray, seq_len: int = 50) -> np.ndarray:
    """Interpolate grasp stage to a fixed length."""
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
    obj_pos: np.ndarray,
    obj_rot: np.ndarray,
) -> np.ndarray:
    """Compute unsigned distance from joints to object surface."""
    T, J, _ = joints.shape

    joints_obj = np.matmul(joints - obj_pos, obj_rot.T)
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


def get_mano_joints(
    model_manager: ModelManager,
    hand_pose: np.ndarray,
    global_orient: np.ndarray,
    transl: np.ndarray,
    is_rhand: bool,
) -> np.ndarray:
    """Forward MANO to get joint positions."""
    T = len(hand_pose)

    mano = model_manager.get_mano(is_rhand, batch_size=T)

    with torch.no_grad():
        output = mano(
            hand_pose=torch.tensor(hand_pose, dtype=torch.float32),
            global_orient=torch.tensor(global_orient, dtype=torch.float32),
            transl=torch.tensor(transl, dtype=torch.float32),
        )

    joints = output.joints.detach().cpu().numpy()
    verts = output.vertices.detach().cpu().numpy()

    fingertips = verts[:, MANO_FINGERTIP_VERTICES, :]
    all_joints = np.concatenate([joints, fingertips], axis=1)

    return all_joints


def assemble_diffh2o_representation(
    model_manager: ModelManager,
    meta: Dict,
    mano_fits: Dict[str, np.ndarray],
    obj_mesh: trimesh.Trimesh,
    config: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the full 117D DiffH2O representation."""
    transition_idx = int(meta['transition_idx'])
    end_idx = int(meta['end_idx'])

    T = len(mano_fits['left_hand_pose'])
    if end_idx > T or transition_idx >= T:
        raise ValueError(f'MANO fits length {T} is shorter than metadata indices')

    # Transform mesh to GRAB coordinates
    obj_mesh_grab = obj_mesh.copy()
    obj_mesh_grab.vertices = transform_points(np.asarray(obj_mesh_grab.vertices), EGODEX_TO_GRAB_TRANSFORM)

    obj_pos = obj_mesh_grab.centroid.copy()
    obj_rot = np.eye(3)
    obj_mesh_grab.vertices = obj_mesh_grab.vertices - obj_pos

    # Get MANO joints
    left_joints = get_mano_joints(
        model_manager,
        mano_fits['left_hand_pose'],
        mano_fits['left_global_orient'],
        mano_fits['left_transl'],
        is_rhand=False,
    )

    right_joints = get_mano_joints(
        model_manager,
        mano_fits['right_hand_pose'],
        mano_fits['right_global_orient'],
        mano_fits['right_transl'],
        is_rhand=True,
    )

    # Compute SDF
    sdf_left = compute_sdf(left_joints, obj_mesh_grab, obj_pos, obj_rot)
    sdf_right = compute_sdf(right_joints, obj_mesh_grab, obj_pos, obj_rot)

    # Anchor positions
    anchor = obj_pos
    left_pos_norm = mano_fits['left_transl'] - anchor
    right_pos_norm = mano_fits['right_transl'] - anchor
    obj_pos_norm = obj_pos - anchor

    # Build 117D representation
    data = np.zeros((T, 117), dtype=np.float32)

    data[:, 0:3] = left_pos_norm
    data[:, 3:6] = right_pos_norm
    data[:, 6:30] = mano_fits['left_hand_pose']
    data[:, 36:60] = mano_fits['right_hand_pose']
    data[:, 30:36] = axis_to_rot6d(mano_fits['left_global_orient'])
    data[:, 60:66] = axis_to_rot6d(mano_fits['right_global_orient'])
    data[:, 66:87] = sdf_left
    data[:, 87:108] = sdf_right
    data[:, 108:111] = obj_pos_norm
    ident_rot6d = matrix_to_rotation_6d(torch.eye(3).unsqueeze(0)).cpu().numpy().reshape(-1)
    data[:, 111:117] = ident_rot6d

    # Split and interpolate
    grasp_seq = data[:transition_idx] if transition_idx > 0 else data[:1]
    grasp_interp = interpolate_grasp(grasp_seq, seq_len=config.grasp_len)
    inter_seq = data[transition_idx:end_idx]
    full_seq = np.concatenate([grasp_interp, inter_seq], axis=0)

    return full_seq, grasp_interp, inter_seq


# =============================================================================
# Main Pipeline
# =============================================================================

class EgodexPipeline:
    """Main processing pipeline for EGODEX to DiffH2O conversion."""

    STEPS = ['metadata', 'sam3', 'depthanything', 'sam3d', 'mano', 'assemble']

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model_manager = ModelManager(config)

        # Create output directories (base dirs only, subdirs created per sequence)
        self.out_root = config.out_root
        self.sep_dir = self.out_root / "separating_idcs"
        self.mesh_dir = self.out_root / "meshes_pointmap"
        self.mano_dir = self.out_root / "mano_fits"
        self.full_dir = self.out_root / "diffh2o_representation_full"
        self.grasp_dir = self.out_root / "diffh2o_representation_grasp"
        self.inter_dir = self.out_root / "diffh2o_representation_interaction"

        # Only create base directories, subdirs created on demand
        for d in [self.sep_dir, self.mesh_dir, self.mano_dir,
                  self.full_dir, self.grasp_dir, self.inter_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def _get_output_path(self, base_dir: Path, category: str, index: str, suffix: str) -> Path:
        """Get output path with category/index structure.

        Args:
            base_dir: Base output directory (e.g., self.sep_dir)
            category: Category name (e.g., 'basic_pick_place')
            index: Sequence index (e.g., '0')
            suffix: File suffix (e.g., '.json', '.npy', '_mano.npz')

        Returns:
            Full path like base_dir/category/index{suffix}
        """
        out_dir = base_dir / category
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{index}{suffix}"

    def discover_sequences(self) -> List[Path]:
        """Find all HDF5 files to process."""
        # Single file mode for testing
        if self.config.single_hdf5 is not None:
            h5_path = self.config.single_hdf5
            if not h5_path.exists():
                raise FileNotFoundError(f"Single HDF5 file not found: {h5_path}")
            return [h5_path]

        data_root = self.config.data_root
        sequences = []

        for root, _, files in os.walk(data_root):
            root_path = Path(root)
            category = root_path.name

            # Filter by categories if specified
            if self.config.categories and category not in self.config.categories:
                continue

            for fn in sorted(files):
                if fn.endswith(".hdf5"):
                    sequences.append(root_path / fn)

        if self.config.max_sequences > 0:
            sequences = sequences[:self.config.max_sequences]

        return sequences

    def get_start_step(self) -> int:
        """Get the starting step index based on resume_from."""
        if not self.config.resume_from:
            return 0
        try:
            return self.STEPS.index(self.config.resume_from)
        except ValueError:
            print(f"[WARN] Unknown step '{self.config.resume_from}', starting from beginning")
            return 0

    def check_existing(self, category: str, index: str) -> bool:
        """Check if sequence has already been processed."""
        if not self.config.skip_existing:
            return False
        if self.config.mano_only:
            # For mano_only mode, check if MANO fits exist
            mano_path = self._get_output_path(self.mano_dir, category, index, "_mano.npz")
            return mano_path.exists()
        # For full pipeline, check if final representation exists
        full_path = self._get_output_path(self.full_dir, category, index, ".npy")
        return full_path.exists()

    def process_sequence(self, h5_path: Path) -> bool:
        """Process a single sequence through all pipeline steps."""
        category = h5_path.parent.name  # e.g., 'basic_pick_place'
        index = h5_path.stem  # e.g., '0'
        seq_id = f"{category}_{index}"  # For logging

        if self.check_existing(category, index):
            if self.config.verbose:
                print(f"[SKIP] {seq_id} already exists")
            return True

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"Processing: {seq_id}")
            print(f"{'='*60}")

        start_step = self.get_start_step()
        meta = None
        masks = {}
        pointmaps = {}
        obj_mesh = None
        mano_fits = None

        try:
            # Step 1: Metadata extraction (always needed for MANO fitting)
            meta_path = self._get_output_path(self.sep_dir, category, index, ".json")
            if start_step <= 0 or not meta_path.exists():
                if self.config.verbose:
                    print("[Step 1/6] Extracting metadata...")
                meta = extract_metadata(h5_path, self.config)

                # Save metadata
                with meta_path.open("w") as f:
                    json.dump(meta, f, indent=2)
            else:
                # Load existing metadata
                with meta_path.open("r") as f:
                    meta = json.load(f)

            # If mano_only mode, skip steps 2-4 and jump to MANO fitting
            if self.config.mano_only:
                if self.config.verbose:
                    print("[MANO-ONLY MODE] Skipping SAM3, Depth-Anything, SAM-3D...")

                # MANO fitting
                if self.config.verbose:
                    print("[MANO] Fitting MANO parameters...")

                h5_path_for_mano = Path(meta['hdf5_path'])
                step = int(meta.get('downsample_step', 1))

                with h5py.File(h5_path_for_mano, 'r') as root:
                    n_frames = root['/transforms/leftHand'].shape[0]
                frame_indices = np.arange(0, n_frames, step)

                mano_fits = fit_mano_sequence(
                    self.model_manager,
                    h5_path_for_mano,
                    frame_indices,
                    verbose=self.config.verbose,
                    use_batch=self.config.mano_use_batch,
                    batch_size=self.config.mano_batch_size,
                    temporal_weight=self.config.mano_temporal_weight,
                )
                mano_fits['frame_indices'] = frame_indices
                mano_fits['downsample_step'] = step

                # Save MANO fits
                mano_path = self._get_output_path(self.mano_dir, category, index, "_mano.npz")
                np.savez(mano_path, **mano_fits)

                if self.config.verbose:
                    print(f"[SUCCESS] {seq_id}: MANO fits saved to {mano_path}")

                return True

            # Full pipeline: Steps 2-6

            # Step 2: SAM3 segmentation
            if start_step <= 1:
                if self.config.verbose:
                    print("[Step 2/6] Running SAM3 segmentation...")
                masks = process_sam3_frames(self.model_manager, meta, self.config)
                if not masks:
                    raise ValueError("No valid masks produced by SAM3")

            # Step 3: Depth-Anything-3
            depth_maps = {}
            if start_step <= 2:
                if self.config.verbose:
                    print("[Step 3/6] Running Depth-Anything-3...")
                depth_maps, pointmaps = process_depth_anything(
                    self.model_manager, meta, masks, self.config
                )

                # Save transition frame outputs (depth map and segmentation mask)
                if self.config.verbose:
                    print("  Saving transition frame outputs (depth + segmentation)...")
                transition_frame_idx = meta.get('transition_frame_idx', 0)
                vis_out_dir = self.mesh_dir / category
                vis_out_dir.mkdir(parents=True, exist_ok=True)
                save_transition_frame_outputs(
                    seq_id=index,
                    out_dir=vis_out_dir,
                    masks=masks,
                    depth_maps=depth_maps,
                    h5_path=Path(meta['hdf5_path']),
                    transition_frame_idx=transition_frame_idx,
                    verbose=self.config.verbose,
                )

            # Step 4: SAM-3D reconstruction
            mesh_path = self._get_output_path(self.mesh_dir, category, index, "_mesh_world.ply")
            if start_step <= 3:
                if self.config.verbose:
                    print("[Step 4/6] Running SAM-3D reconstruction...")
                obj_mesh, _ = process_sam3d_reconstruction(
                    self.model_manager, meta, masks, pointmaps, self.config
                )

                # Save mesh
                obj_mesh.export(str(mesh_path))

                # Save intermediate visualization if requested
                if self.config.save_intermediates:
                    if self.config.verbose:
                        print("  Saving intermediate visualization...")
                    frame_idx = meta.get('transition_frame_idx', 0)
                    # Use category/index structure for intermediate files too
                    vis_out_dir = self.mesh_dir / category
                    vis_out_dir.mkdir(parents=True, exist_ok=True)
                    save_intermediate_visualization(
                        seq_id=index,
                        out_dir=vis_out_dir,
                        obj_mesh=obj_mesh,
                        pointmaps=pointmaps,
                        masks=masks,
                        h5_path=Path(meta['hdf5_path']),
                        frame_idx=frame_idx,
                        verbose=self.config.verbose,
                    )
            else:
                # Load existing mesh
                if mesh_path.exists():
                    obj_mesh = trimesh.load(mesh_path, process=False)
                else:
                    raise FileNotFoundError(f"Mesh not found: {mesh_path}")

            # Step 5: MANO fitting
            mano_path = self._get_output_path(self.mano_dir, category, index, "_mano.npz")
            if start_step <= 4:
                # Skip if MANO fits already exist
                if mano_path.exists():
                    if self.config.verbose:
                        print(f"[Step 5/6] MANO fits already exist, loading from {mano_path}")
                    mano_fits = dict(np.load(mano_path))
                else:
                    if self.config.verbose:
                        print("[Step 5/6] Fitting MANO parameters...")

                    h5_path_for_mano = Path(meta['hdf5_path'])
                    step = int(meta.get('downsample_step', 1))

                    with h5py.File(h5_path_for_mano, 'r') as root:
                        n_frames = root['/transforms/leftHand'].shape[0]
                    frame_indices = np.arange(0, n_frames, step)

                    mano_fits = fit_mano_sequence(
                        self.model_manager,
                        h5_path_for_mano,
                        frame_indices,
                        verbose=self.config.verbose,
                        use_batch=self.config.mano_use_batch,
                        batch_size=self.config.mano_batch_size,
                        temporal_weight=self.config.mano_temporal_weight,
                    )
                    mano_fits['frame_indices'] = frame_indices
                    mano_fits['downsample_step'] = step

                    # Save MANO fits
                    np.savez(mano_path, **mano_fits)
            else:
                # Load existing MANO fits
                if mano_path.exists():
                    mano_fits = dict(np.load(mano_path))
                else:
                    raise FileNotFoundError(f"MANO fits not found: {mano_path}")

            # Step 6: Assemble representation
            if self.config.verbose:
                print("[Step 6/6] Assembling DiffH2O representation...")

            full_seq, grasp_seq, inter_seq = assemble_diffh2o_representation(
                self.model_manager, meta, mano_fits, obj_mesh, self.config
            )

            # Save outputs with category/index structure
            full_path = self._get_output_path(self.full_dir, category, index, ".npy")
            grasp_path = self._get_output_path(self.grasp_dir, category, index, ".npy")
            inter_path = self._get_output_path(self.inter_dir, category, index, ".npy")

            np.save(full_path, full_seq)
            np.save(grasp_path, grasp_seq)
            np.save(inter_path, inter_seq)

            if self.config.verbose:
                print(f"[SUCCESS] {seq_id}: full={len(full_seq)}, grasp={len(grasp_seq)}, inter={len(inter_seq)}")

            return True

        except Exception as e:
            print(f"[ERROR] {seq_id}: {e}")
            if self.config.verbose:
                traceback.print_exc()
            return False

    def _save_status(
        self,
        status: str,
        total: int,
        processed: List[str],
        failed: List[str],
        skipped: List[str],
        start_time: float,
    ) -> Path:
        """Save current processing status to a JSON file."""
        import datetime

        elapsed = time.time() - start_time
        status_data = {
            "status": status,  # "running", "completed", "interrupted"
            "timestamp": datetime.datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 2),
            "elapsed_human": str(datetime.timedelta(seconds=int(elapsed))),
            "data_root": str(self.config.data_root),
            "out_root": str(self.config.out_root),
            "mano_only": self.config.mano_only,
            "num_workers": self.config.num_workers if self.config.mano_only else 1,
            "gpu_ids": self.config.gpu_ids if self.config.gpu_ids else [self.config.device],
            "total_sequences": total,
            "num_processed": len(processed),
            "num_failed": len(failed),
            "num_skipped": len(skipped),
            "num_remaining": total - len(processed) - len(failed) - len(skipped),
            "progress_percent": round((len(processed) + len(failed) + len(skipped)) / max(total, 1) * 100, 2),
            "processed": processed,
            "failed": failed,
            "skipped": skipped,
        }

        status_filename = "pipeline_status_mano.json" if self.config.mano_only else "pipeline_status.json"
        status_path = self.out_root / status_filename
        with status_path.open("w") as f:
            json.dump(status_data, f, indent=2)

        return status_path

    def run(self) -> Dict[str, Any]:
        """Run the full pipeline on all sequences."""
        sequences = self.discover_sequences()
        print(f"Found {len(sequences)} sequences to process")

        if not sequences:
            print("[WARN] No sequences found. Check data_root and categories.")
            return {"processed": 0, "failed": 0, "skipped": 0}

        # Check required imports based on mode
        if self.config.mano_only:
            missing = self.model_manager.check_imports(['smplx'])
            print("[MODE] MANO-only: only fitting MANO parameters (skipping SAM3, Depth, SAM-3D)")
        else:
            missing = self.model_manager.check_imports(['cv2', 'PIL', 'smplx', 'sam3', 'depth_anything_3', 'sam3d'])

        if missing:
            print("[WARN] Some imports are missing:")
            for m in missing:
                print(f"  - {m}")

        # Filter out already processed sequences
        sequences_to_process = []
        skipped = []
        for h5_path in sequences:
            category = h5_path.parent.name
            index = h5_path.stem
            seq_id = f"{category}_{index}"
            if self.check_existing(category, index):
                skipped.append(seq_id)
            else:
                sequences_to_process.append(h5_path)

        total_sequences = len(sequences)
        print(f"Sequences to process: {len(sequences_to_process)}, skipped (existing): {len(skipped)}")

        # Initialize tracking
        start_time = time.time()
        processed = []
        failed = []
        interrupted = False

        # Save initial status
        self._save_status("running", total_sequences, processed, failed, skipped, start_time)

        # Setup signal handler for graceful interruption
        def signal_handler(signum, frame):
            nonlocal interrupted
            interrupted = True
            print("\n[INTERRUPT] Received signal, saving status and exiting...")

        original_sigint = signal.signal(signal.SIGINT, signal_handler)
        original_sigterm = signal.signal(signal.SIGTERM, signal_handler)

        try:
            # Use multiprocessing for mano_only mode with num_workers > 1
            if self.config.mano_only and self.config.num_workers > 1 and len(sequences_to_process) > 0:
                processed, failed = self._run_parallel_with_status(
                    sequences_to_process, total_sequences, skipped, start_time
                )
            else:
                processed, failed = self._run_sequential_with_status(
                    sequences_to_process, total_sequences, skipped, start_time
                )

            final_status = "completed"

        except KeyboardInterrupt:
            interrupted = True
            final_status = "interrupted"
            print("\n[INTERRUPT] KeyboardInterrupt received")

        except Exception as e:
            final_status = "error"
            print(f"\n[ERROR] Pipeline error: {e}")
            if self.config.verbose:
                traceback.print_exc()

        finally:
            # Restore signal handlers
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)

            # Save final status
            status_path = self._save_status(
                final_status, total_sequences, processed, failed, skipped, start_time
            )

            elapsed = time.time() - start_time
            print(f"\nPipeline {final_status}:")
            print(f"  Total: {total_sequences}")
            print(f"  Processed: {len(processed)}")
            print(f"  Failed: {len(failed)}")
            print(f"  Skipped: {len(skipped)}")
            print(f"  Remaining: {total_sequences - len(processed) - len(failed) - len(skipped)}")
            print(f"  Elapsed: {elapsed:.1f}s")
            print(f"  Status saved to: {status_path}")

        return {
            "status": final_status,
            "processed": len(processed),
            "failed": len(failed),
            "skipped": len(skipped),
        }

    def _run_sequential(self, sequences: List[Path]) -> Tuple[List[str], List[str]]:
        """Run processing sequentially (legacy, without status updates)."""
        processed = []
        failed = []

        for h5_path in tqdm(sequences, desc="Processing sequences"):
            category = h5_path.parent.name
            index = h5_path.stem
            seq_id = f"{category}_{index}"

            success = self.process_sequence(h5_path)
            if success:
                processed.append(seq_id)
            else:
                failed.append(seq_id)

        return processed, failed

    def _run_sequential_with_status(
        self,
        sequences: List[Path],
        total: int,
        skipped: List[str],
        start_time: float,
    ) -> Tuple[List[str], List[str]]:
        """Run processing sequentially with periodic status updates."""
        processed = []
        failed = []
        last_save_time = time.time()
        save_interval = 60  # Save status every 60 seconds

        for h5_path in tqdm(sequences, desc="Processing sequences"):
            category = h5_path.parent.name
            index = h5_path.stem
            seq_id = f"{category}_{index}"

            success = self.process_sequence(h5_path)
            if success:
                processed.append(seq_id)
            else:
                failed.append(seq_id)

            # Periodic status save
            if time.time() - last_save_time > save_interval:
                self._save_status("running", total, processed, failed, skipped, start_time)
                last_save_time = time.time()

        return processed, failed

    def _run_parallel(self, sequences: List[Path]) -> Tuple[List[str], List[str]]:
        """Run processing in parallel using multiprocessing (legacy, without status updates)."""
        import multiprocessing as mp

        num_workers = min(self.config.num_workers, len(sequences))

        # Determine GPU assignment
        if self.config.gpu_ids:
            gpu_ids = self.config.gpu_ids
        else:
            # Default to single GPU from --device
            gpu_id = int(self.config.device.split(':')[-1]) if 'cuda' in self.config.device else -1
            gpu_ids = [gpu_id] if gpu_id >= 0 else []

        if gpu_ids:
            print(f"[PARALLEL] Using {num_workers} workers across GPUs: {gpu_ids}")
        else:
            print(f"[PARALLEL] Using {num_workers} workers on CPU")

        # Prepare arguments for worker processes
        # Distribute workers across GPUs in round-robin fashion
        worker_args = []
        for i, h5_path in enumerate(sequences):
            # Assign GPU based on sequence index
            if gpu_ids:
                assigned_gpu = gpu_ids[i % len(gpu_ids)]
                device = f"cuda:{assigned_gpu}"
            else:
                device = "cpu"

            worker_args.append((
                str(h5_path),
                str(self.config.out_root),
                str(self.config.mano_root),
                device,
                self.config.mano_num_pca,
                self.config.mano_num_iters,
                self.config.mano_use_batch,
                self.config.mano_batch_size,
                self.config.mano_temporal_weight,
                self.config.source_fps,
                self.config.target_fps,
                self.config.verbose,
            ))

        # Use spawn context for CUDA compatibility
        ctx = mp.get_context('spawn')
        with ctx.Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap(_process_mano_only_worker, worker_args),
                total=len(worker_args),
                desc=f"Processing ({num_workers} workers)",
            ))

        processed = []
        failed = []
        for seq_id, success in results:
            if success:
                processed.append(seq_id)
            else:
                failed.append(seq_id)

        return processed, failed

    def _run_parallel_with_status(
        self,
        sequences: List[Path],
        total: int,
        skipped: List[str],
        start_time: float,
    ) -> Tuple[List[str], List[str]]:
        """Run processing in parallel with periodic status updates."""
        import multiprocessing as mp

        num_workers = min(self.config.num_workers, len(sequences))

        # Determine GPU assignment
        if self.config.gpu_ids:
            gpu_ids = self.config.gpu_ids
        else:
            # Default to single GPU from --device
            gpu_id = int(self.config.device.split(':')[-1]) if 'cuda' in self.config.device else -1
            gpu_ids = [gpu_id] if gpu_id >= 0 else []

        if gpu_ids:
            print(f"[PARALLEL] Using {num_workers} workers across GPUs: {gpu_ids}")
        else:
            print(f"[PARALLEL] Using {num_workers} workers on CPU")

        # Prepare arguments for worker processes
        worker_args = []
        for i, h5_path in enumerate(sequences):
            if gpu_ids:
                assigned_gpu = gpu_ids[i % len(gpu_ids)]
                device = f"cuda:{assigned_gpu}"
            else:
                device = "cpu"

            worker_args.append((
                str(h5_path),
                str(self.config.out_root),
                str(self.config.mano_root),
                device,
                self.config.mano_num_pca,
                self.config.mano_num_iters,
                self.config.mano_use_batch,
                self.config.mano_batch_size,
                self.config.mano_temporal_weight,
                self.config.source_fps,
                self.config.target_fps,
                self.config.verbose,
            ))

        # Use spawn context for CUDA compatibility
        ctx = mp.get_context('spawn')
        processed = []
        failed = []
        last_save_time = time.time()
        save_interval = 60  # Save status every 60 seconds

        with ctx.Pool(processes=num_workers) as pool:
            with tqdm(total=len(worker_args), desc=f"Processing ({num_workers} workers)") as pbar:
                for seq_id, success in pool.imap(_process_mano_only_worker, worker_args):
                    if success:
                        processed.append(seq_id)
                    else:
                        failed.append(seq_id)
                    pbar.update(1)

                    # Periodic status save
                    if time.time() - last_save_time > save_interval:
                        self._save_status("running", total, processed, failed, skipped, start_time)
                        last_save_time = time.time()

        return processed, failed


def _process_mano_only_worker(args: Tuple) -> Tuple[str, bool]:
    """Worker function for parallel MANO-only processing.

    This function runs in a separate process and handles a single sequence.
    """
    (
        h5_path_str,
        out_root_str,
        mano_root_str,
        device,
        mano_num_pca,
        mano_num_iters,
        mano_use_batch,
        mano_batch_size,
        mano_temporal_weight,
        source_fps,
        target_fps,
        verbose,
    ) = args

    h5_path = Path(h5_path_str)
    out_root = Path(out_root_str)
    mano_root = Path(mano_root_str)

    category = h5_path.parent.name
    index = h5_path.stem
    seq_id = f"{category}_{index}"

    try:
        # Create output directories
        sep_dir = out_root / "separating_idcs" / category
        mano_dir = out_root / "mano_fits" / category
        sep_dir.mkdir(parents=True, exist_ok=True)
        mano_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Extract metadata
        meta_path = sep_dir / f"{index}.json"
        if not meta_path.exists():
            # Create a minimal config for metadata extraction
            config = PipelineConfig(
                source_fps=source_fps,
                target_fps=target_fps,
            )
            meta = extract_metadata(h5_path, config)
            with meta_path.open("w") as f:
                json.dump(meta, f, indent=2)
        else:
            with meta_path.open("r") as f:
                meta = json.load(f)

        # Step 2: Fit MANO
        h5_path_for_mano = Path(meta['hdf5_path'])
        step = int(meta.get('downsample_step', 1))

        with h5py.File(h5_path_for_mano, 'r') as root:
            n_frames = root['/transforms/leftHand'].shape[0]
        frame_indices = np.arange(0, n_frames, step)

        # Create model manager for this worker
        worker_config = PipelineConfig(
            mano_root=mano_root,
            device=device,
            mano_num_pca=mano_num_pca,
            mano_num_iters=mano_num_iters,
            mano_use_batch=mano_use_batch,
            mano_batch_size=mano_batch_size,
            mano_temporal_weight=mano_temporal_weight,
        )
        model_manager = ModelManager(worker_config)

        mano_fits = fit_mano_sequence(
            model_manager,
            h5_path_for_mano,
            frame_indices,
            verbose=False,  # Reduce output in parallel mode
            use_batch=mano_use_batch,
            batch_size=mano_batch_size,
            temporal_weight=mano_temporal_weight,
        )
        mano_fits['frame_indices'] = frame_indices
        mano_fits['downsample_step'] = step

        # Save MANO fits
        mano_path = mano_dir / f"{index}_mano.npz"
        np.savez(mano_path, **mano_fits)

        if verbose:
            print(f"[SUCCESS] {seq_id}")

        return seq_id, True

    except Exception as e:
        print(f"[ERROR] {seq_id}: {e}")
        return seq_id, False


def main():
    parser = argparse.ArgumentParser(
        description="Unified EGODEX to DiffH2O Processing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Path arguments
    parser.add_argument("--data_root", type=str, default="/mnt/ssd/DataSpace/Public/egodex/test",
                        help="Root directory containing EGODEX data")
    parser.add_argument("--out_root", type=str, default="dataset/EGODEX_HANDS",
                        help="Output root directory for DiffH2O representations")
    parser.add_argument("--mano_root", type=str, default="../aitviewer/data/smplx",
                        help="Path to MANO model files")
    parser.add_argument("--sam3d_config", type=str,
                        default="prepare/sam-3d-objects/checkpoints/hf/pipeline.yaml",
                        help="Path to SAM-3D Objects config file")

    # Device settings
    parser.add_argument("--device", type=int, default=0,
                        help="GPU device ID (-1 for CPU)")

    # Processing parameters
    parser.add_argument("--source_fps", type=float, default=30.0,
                        help="Source frame rate of EGODEX videos")
    parser.add_argument("--target_fps", type=float, default=20.0,
                        help="Target frame rate for DiffH2O")
    parser.add_argument("--num_seg_frames", type=int, default=8,
                        help="Number of frames to segment with SAM3")
    parser.add_argument("--grasp_len", type=int, default=50,
                        help="Target length for grasp phase interpolation")

    # MANO settings
    parser.add_argument("--mano_num_pca", type=int, default=24,
                        help="Number of PCA components for MANO")
    parser.add_argument("--mano_num_iters", type=int, default=300,
                        help="Optimization iterations for MANO fitting")
    parser.add_argument("--no_mano_batch", action="store_true",
                        help="Disable batch MANO fitting (use slower per-frame fitting)")
    parser.add_argument("--mano_batch_size", type=int, default=0,
                        help="Batch size for MANO fitting (0 = all frames at once)")
    parser.add_argument("--mano_temporal_weight", type=float, default=0.1,
                        help="Temporal smoothness weight for batch MANO fitting")

    # Depth-Anything settings
    parser.add_argument("--da3_model", type=str, default="depth-anything/DA3NESTED-GIANT-LARGE",
                        help="Depth-Anything-3 model name")

    # Processing options
    parser.add_argument("--single_hdf5", type=str, default="",
                        help="Process a single HDF5 file (for testing). Overrides --data_root")
    parser.add_argument("--categories", type=str, default="",
                        help="Comma-separated list of categories to process (empty = all)")
    parser.add_argument("--max_sequences", type=int, default=0,
                        help="Maximum number of sequences to process (0 = all)")
    parser.add_argument("--resume_from", type=str, default="",
                        choices=["", "metadata", "sam3", "depthanything", "sam3d", "mano", "assemble"],
                        help="Resume from a specific pipeline step")
    parser.add_argument("--no_skip_existing", action="store_true",
                        help="Reprocess sequences that already have outputs")
    parser.add_argument("--save_intermediates", action="store_true",
                        help="Save intermediate visualization: {seq_id}_cloud_mesh_joint_world.ply with point cloud, mesh, and joints")
    parser.add_argument("--quiet", action="store_true",
                        help="Reduce output verbosity")
    parser.add_argument("--mano_only", action="store_true",
                        help="Only fit MANO to joints (skip SAM3, Depth-Anything, SAM-3D). "
                             "Outputs saved to mano_fits/category/index_mano.npz")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel workers for --mano_only mode. "
                             "Each worker uses ~500MB GPU memory. Recommended: 4-8 per GPU.")
    parser.add_argument("--gpu_ids", type=str, default="",
                        help="Comma-separated GPU IDs for multi-GPU parallel processing "
                             "(e.g., '0,1' for 2 GPUs). Workers are distributed round-robin across GPUs. "
                             "If not specified, uses --device.")

    args = parser.parse_args()

    # Build config
    device = f"cuda:{args.device}" if args.device >= 0 and torch.cuda.is_available() else "cpu"
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    single_hdf5 = Path(args.single_hdf5) if args.single_hdf5 else None
    gpu_ids = [int(g.strip()) for g in args.gpu_ids.split(",") if g.strip()]

    config = PipelineConfig(
        data_root=Path(args.data_root),
        out_root=Path(args.out_root),
        mano_root=Path(args.mano_root),
        sam3d_config=Path(args.sam3d_config),
        device=device,
        source_fps=args.source_fps,
        target_fps=args.target_fps,
        num_seg_frames=args.num_seg_frames,
        da3_model_name=args.da3_model,
        mano_num_pca=args.mano_num_pca,
        mano_num_iters=args.mano_num_iters,
        grasp_len=args.grasp_len,
        mano_use_batch=not args.no_mano_batch,
        mano_batch_size=args.mano_batch_size,
        mano_temporal_weight=args.mano_temporal_weight,
        single_hdf5=single_hdf5,
        categories=categories,
        max_sequences=args.max_sequences,
        resume_from=args.resume_from,
        skip_existing=not args.no_skip_existing,
        save_intermediates=args.save_intermediates,
        verbose=not args.quiet,
        mano_only=args.mano_only,
        num_workers=args.num_workers,
        gpu_ids=gpu_ids,
    )

    print("EGODEX to DiffH2O Processing Pipeline")
    print("=" * 60)
    if config.mano_only:
        print("[MODE] MANO-only: fitting MANO parameters only")
        if config.num_workers > 1:
            if config.gpu_ids:
                print(f"[PARALLEL] Using {config.num_workers} workers across GPUs: {config.gpu_ids}")
            else:
                print(f"[PARALLEL] Using {config.num_workers} workers on GPU {args.device}")
    if single_hdf5:
        print(f"Single file: {single_hdf5}")
    else:
        print(f"Data root: {config.data_root}")
    print(f"Output root: {config.out_root}")
    print(f"Device: {config.device}")
    if categories:
        print(f"Categories: {categories}")
    print("=" * 60)

    pipeline = EgodexPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
