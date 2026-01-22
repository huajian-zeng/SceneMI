#!/usr/bin/env python3
"""
Visualize a GRAB, EgoDex, or HOT3D DiffH2O representation with hand meshes, the object mesh,
and world/object coordinate frames overlaid.

Supports three dataset types:
- GRAB: Uses file_names.txt mapping, subject-specific hand templates
- EgoDex: Uses sequence name directly, generic MANO, mesh from meshes_pointmap
- HOT3D: Uses sequence name (P0001_xxx_object_000), generic MANO, mesh from assets

Scene Visualization Options (HOT3D only):
- --show_scene: Full scene point cloud with language features (PCA-colored)
- --show_partial_scene: Pre-computed local scene (trajectory-filtered)
- --show_occ_map: Occupancy grid visualization (voxels colored by height)
- --show_gaussian: Photorealistic Gaussian splatting (requires CUDA and gsplat)

Controls (Viser web UI - use buttons/slider in browser):
- Prev (B) / Next (N) buttons: previous / next frame
- Reset (M) button: reset to the first frame
- Quit (X) button: close the viewer
- Frame slider: jump to any frame

Note: Keyboard shortcuts require clicking in the 3D viewport first.
"""

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import smplx
import torch
import trimesh
import viser
import viser.transforms as tf
from pytorch3d.transforms import rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R

from visualize.vis_utils import GENDER_MAP
from visualize.scene_utils import (
    load_scene_points_aligned,
    get_recording_id_from_seq_name,
    SCENE_DATA_ROOT,
    ANCHORS_ROOT,
)

torch.set_grad_enabled(False)


def get_object_scale(object_id: str) -> float:
    """Returns scale factor to convert GLB mesh to meters.

    Most HOT3D object GLB files store vertices in millimeters.
    Only aria_small (111305855142671) is already in meters.
    """
    if object_id == "111305855142671":
        return 1.0
    return 0.001


def get_egodex_to_grab_transform() -> np.ndarray:
    """Get 3x3 rotation matrix to transform EgoDex coordinates to GRAB coordinates.

    Same transformation as in preprocess_egodex.py:
    1. Apply rotation from given 4x4 matrix (Y->Z, Z->-Y, i.e., 90 deg around X)
    2. Then rotate 180 degrees around Z axis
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


def get_hot3d_to_grab_transform() -> np.ndarray:
    """HOT3D -> GRAB coordinate transform.

    90 degree counter-clockwise rotation around Z axis.
    Transform: (X, Y, Z) -> (-Y, X, Z)
    """
    R_z_ccw_90 = np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1],
    ], dtype=np.float32)
    return R_z_ccw_90


def load_name_map(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not path.exists():
        return mapping
    with path.open("r") as f:
        for line in f:
            seq_id, name = line.strip().split(",", 1)
            mapping[seq_id] = name
    return mapping


def parse_seq_info_grab(seq_id: str, mapping: Dict[str, str]) -> Tuple[str, str, str]:
    """Parse sequence info for GRAB dataset."""
    if seq_id not in mapping:
        raise KeyError(f"Sequence id {seq_id} not found in the mapping file")
    seq_name = mapping[seq_id]
    parts = seq_name.split("_")
    subject = parts[0]
    obj_name = parts[1]
    return seq_name, subject, obj_name


def parse_seq_info_egodex(seq_id: str, category: Optional[str] = None) -> Tuple[str, None, str, Optional[str]]:
    """Parse sequence info for EgoDex dataset (no subject, seq_name is the id).

    Args:
        seq_id: Sequence ID (e.g., '0' or 'add_remove_lid_0')
        category: Optional category from hierarchical path

    Returns:
        (seq_name, subject, obj_name, category)
    """
    if category:
        seq_name = f"{category}_{seq_id}"
    else:
        seq_name = seq_id
    return seq_name, None, seq_name, category


def parse_seq_info_hot3d(seq_id: str, metadata_path: Optional[Path] = None) -> Tuple[str, None, str, Optional[str]]:
    """Parse sequence info for HOT3D dataset.

    HOT3D sequence naming: P0001_4bf4e21a_aria_small_000
    Format: <recording_id>_<interaction_id>
    Where interaction_id contains object name.

    Args:
        seq_id: Sequence ID (e.g., 'P0001_4bf4e21a_aria_small_000')
        metadata_path: Optional path to metadata.json for object UID lookup

    Returns:
        (seq_name, subject, obj_name, object_uid)
    """
    seq_name = seq_id
    # Parse: P0001_4bf4e21a_aria_small_000 -> recording=P0001_4bf4e21a, interaction=aria_small_000
    parts = seq_id.split("_")
    if len(parts) >= 3:
        # First two parts are recording ID (P0001_4bf4e21a)
        recording_id = f"{parts[0]}_{parts[1]}"
        # Rest is interaction_id which contains object name
        interaction_parts = parts[2:]
        # Object name is everything except the last part (index)
        if len(interaction_parts) >= 2:
            obj_name = "_".join(interaction_parts[:-1])
        else:
            obj_name = interaction_parts[0] if interaction_parts else "unknown"
    else:
        obj_name = seq_id

    return seq_name, None, obj_name, None


def load_inference_results(results_path: Path, sample_idx: int) -> Dict:
    """Load motion data from inference results file.

    Args:
        results_path: Path to results .npy file (e.g., results_test_random.npy)
        sample_idx: Index of sample to load

    Returns:
        dict with:
            - motion: [T, 117] generated motion features
            - seq_name: Sequence identifier (for mesh lookup)
            - text_prompt: Text description used for generation (or None)
            - actual_length: Actual sequence length (or None)
    """
    # Load main results file
    results = np.load(results_path, allow_pickle=True).item()

    # Get sequence name/ID
    data_ids = results.get('data_id', [])
    if sample_idx >= len(data_ids):
        raise IndexError(f"sample_idx {sample_idx} out of range (max: {len(data_ids)-1})")
    seq_name = data_ids[sample_idx]

    # Get generated motion
    motions = results.get('motion', [])
    if sample_idx >= len(motions):
        raise IndexError(f"sample_idx {sample_idx} out of range for motions")
    motion = motions[sample_idx]
    # Handle case where motion may have extra dimension [1, T, D] -> [T, D]
    if motion.ndim == 3 and motion.shape[0] == 1:
        motion = motion[0]

    # Load text prompt from companion .txt file
    text_file = str(results_path).replace('.npy', '.txt')
    text_prompt = None
    if Path(text_file).exists():
        with open(text_file, "r") as f:
            texts = f.read().splitlines()
        if sample_idx < len(texts):
            text_prompt = texts[sample_idx]

    # Load actual length from companion _len.txt file
    len_file = str(results_path).replace('.npy', '_len.txt')
    actual_length = None
    if Path(len_file).exists():
        with open(len_file, "r") as f:
            lengths = f.read().splitlines()
        if sample_idx < len(lengths):
            try:
                actual_length = int(lengths[sample_idx])
            except ValueError:
                pass

    # Truncate motion to actual length if available
    if actual_length is not None and actual_length > 0 and actual_length < motion.shape[0]:
        motion = motion[:actual_length]

    return {
        'motion': motion,
        'seq_name': seq_name,
        'text_prompt': text_prompt,
        'actual_length': actual_length,
    }


def load_gt_for_sequence(seq_name: str, dataset: str, data_root: Path) -> Optional[np.ndarray]:
    """Load ground truth motion for a sequence.

    Args:
        seq_name: Sequence identifier
        dataset: Dataset type ('grab', 'egodex', 'hot3d')
        data_root: Root directory for dataset

    Returns:
        gt_data: [T, 117] ground truth motion features, or None if not found
    """
    # Determine GT path based on dataset
    if dataset == 'hot3d':
        gt_path = data_root / "diffh2o_representation_full" / f"{seq_name}.npy"
    elif dataset == 'egodex':
        gt_path = data_root / "diffh2o_representation_full" / f"{seq_name}.npy"
    else:
        # GRAB: seq_name might be in different formats
        gt_path = data_root / "diffh2o_representation_full" / f"{seq_name}.npy"

    if gt_path.exists():
        return np.load(gt_path)
    else:
        print(f"Warning: GT file not found at {gt_path}")
        return None


def make_mano(
    model_path: Path,
    is_rhand: bool,
    template: Optional[np.ndarray],
    num_pca: int,
    flat_hand_mean: bool = True,
):
    """Create MANO hand model with optional custom template.

    Args:
        flat_hand_mean: If True, use flat hand as mean pose (GRAB/EgoDex).
                        If False, use default MANO mean pose (HOT3D).
    """
    layer = smplx.create(
        model_path,
        model_type="mano",
        is_rhand=is_rhand,
        use_pca=True,
        num_pca_comps=num_pca,
        flat_hand_mean=flat_hand_mean,
        batch_size=1,
    )
    layer = layer.to(torch.float32)
    if template is not None:
        layer.v_template.data = torch.tensor(template, dtype=torch.float32)[None]
    with torch.no_grad():
        zero_pose = torch.zeros(1, num_pca)
        base_joint = layer(hand_pose=zero_pose).joints[0, 0].cpu().numpy()
    faces = np.asarray(layer.faces, dtype=np.int32)
    return layer, base_joint, faces


def build_hand_vertices(
    layer: smplx.MANO,
    base_joint: np.ndarray,
    pca_pose: np.ndarray,
    global_rot6d: np.ndarray,
    pos: np.ndarray,
    pos_is_transl: bool = False,
    betas: Optional[np.ndarray] = None,
    coord_transform: Optional[np.ndarray] = None,
):
    """Build hand mesh vertices from MANO parameters.

    Args:
        pos: Either wrist position (GRAB) or transl value (EgoDex/HOT3D).
        pos_is_transl: If True, pos is used directly as transl (for EgoDex/HOT3D).
                       If False, transl is computed as pos - base_joint (for GRAB).
        betas: Optional 10D shape parameters. If None, uses default shape.
        coord_transform: 3x3 rotation matrix for coordinate transformation (optional).
            If provided, compensates for the offset between MANO's transl and wrist joint
            that occurs when the stored transl was transformed but MANO's internal offset wasn't.
            This is needed for HOT3D data.
    """
    rot_mat = rotation_6d_to_matrix(
        torch.tensor(global_rot6d, dtype=torch.float32).view(1, 6)
    )[0].numpy()
    rot_vec = R.from_matrix(rot_mat).as_rotvec().astype(np.float32)
    if pos_is_transl:
        transl = pos.astype(np.float32)
    else:
        transl = pos.astype(np.float32)

    # Build kwargs for MANO forward
    mano_kwargs = {
        'hand_pose': torch.tensor(pca_pose, dtype=torch.float32).view(1, -1),
        'global_orient': torch.tensor(rot_vec, dtype=torch.float32).view(1, 3),
        'transl': torch.tensor(transl, dtype=torch.float32).view(1, 3),
    }
    if betas is not None:
        mano_kwargs['betas'] = torch.tensor(betas, dtype=torch.float32).view(1, -1)

    output = layer(**mano_kwargs)
    vertices = output.vertices[0].detach().cpu().numpy()

    # Apply coordinate transform compensation for HOT3D
    # The stored transl was transformed, but MANO's internal offset (from transl to wrist joint)
    # was not. We need to correct this offset.
    if coord_transform is not None:
        joints = output.joints[0].detach().cpu().numpy()
        # offset_local = joints[0] - transl (MANO's internal offset in its local frame)
        offset_local = joints[0] - transl
        # The correct offset should be: coord_transform @ offset_local
        # So we need to add: (coord_transform - I) @ offset_local to vertices
        correction = (coord_transform - np.eye(3)) @ offset_local
        vertices = vertices + correction

    return vertices


def main(args: argparse.Namespace):
    dataset_type = args.dataset.lower()

    # Mode flags
    inference_mode = args.results_path is not None
    text_prompt = None
    gt_data = None

    if inference_mode:
        # Load inference results
        results_path = Path(args.results_path)
        if not results_path.exists():
            raise FileNotFoundError(f"Results file not found: {results_path}")

        print(f"Loading inference results from: {results_path}")
        print(f"Sample index: {args.sample_idx}")

        inference_data = load_inference_results(results_path, args.sample_idx)
        data = inference_data['motion']
        seq_name = inference_data['seq_name']
        text_prompt = inference_data['text_prompt']

        print(f"Loaded sequence: {seq_name}")
        if text_prompt:
            print(f"Text prompt: {text_prompt}")

        # Set data_root based on dataset type
        if args.data_root is None:
            if dataset_type == "grab":
                args.data_root = "dataset/GRAB_HANDS"
            elif dataset_type == "egodex":
                args.data_root = "dataset/EGODEX_HANDS"
            elif dataset_type == "hot3d":
                args.data_root = "dataset/HOT3D_HANDS"

        data_root = Path(args.data_root)

        # Parse sequence info for mesh lookup
        egodex_category = None
        if dataset_type == "grab":
            mapping = load_name_map(Path(args.file_names))
            # seq_name from inference might be the full name or ID
            if seq_name in mapping:
                seq_name_parsed, subject, obj_name = parse_seq_info_grab(seq_name, mapping)
            else:
                # Try reverse lookup or direct use
                subject = None
                obj_name = seq_name.split("_")[1] if "_" in seq_name else seq_name
        elif dataset_type == "egodex":
            seq_name, subject, obj_name, egodex_category = parse_seq_info_egodex(seq_name)
        elif dataset_type == "hot3d":
            seq_name, subject, obj_name, _ = parse_seq_info_hot3d(seq_name)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        seq_id = seq_name
        mesh_seq_id = seq_id.removesuffix("_corrected")

        # Load GT data for side-by-side comparison
        if args.show_gt:
            gt_data = load_gt_for_sequence(seq_name, dataset_type, data_root)
            if gt_data is not None:
                print(f"Loaded GT data: {gt_data.shape[0]} frames")
            else:
                print("GT data not available, showing generated only")
                args.show_gt = False

    else:
        # Original direct file loading mode
        seq_path = Path(args.seq_path)

        # Infer data_root from seq_path if it's a full path containing data_repr
        if args.data_root is None:
            # Check if seq_path contains the data_repr folder
            if seq_path.is_file() or seq_path.suffix == ".npy":
                # seq_path can be:
                # - Flat: <data_root>/<data_repr>/<seq_id>.npy
                # - Hierarchical: <data_root>/<data_repr>/<category>/<index>.npy
                parent = seq_path.parent
                # Check for diffh2o_representation_* pattern in path to auto-detect data_repr
                for i, p in enumerate(seq_path.parts):
                    if p.startswith("diffh2o_representation_"):
                        # Found the data_repr folder, infer data_root
                        data_repr_idx = i
                        inferred_root = Path(*seq_path.parts[:data_repr_idx])
                        args.data_root = str(inferred_root)
                        args.data_repr = p  # Update data_repr to match actual path
                        print(f"Inferred data_root from seq_path: {inferred_root}")
                        print(f"Inferred data_repr from seq_path: {p}")
                        break
                else:
                    # Fallback to original logic if pattern not found
                    if parent.name == args.data_repr:
                        # Flat structure
                        inferred_root = parent.parent
                        print(f"Inferred data_root from seq_path: {inferred_root}")
                        args.data_root = str(inferred_root)
                    elif parent.parent.name == args.data_repr:
                        # Hierarchical structure
                        inferred_root = parent.parent.parent
                        print(f"Inferred data_root from seq_path (hierarchical): {inferred_root}")
                        args.data_root = str(inferred_root)
            # Fall back to defaults if inference failed
            if args.data_root is None:
                if dataset_type == "grab":
                    args.data_root = "dataset/GRAB_HANDS"
                elif dataset_type == "egodex":
                    args.data_root = "dataset/EGODEX_HANDS"
                elif dataset_type == "hot3d":
                    args.data_root = "dataset/HOT3D_HANDS"

        data_root = Path(args.data_root)
        seq_root = data_root / args.data_repr

        if not seq_path.suffix:
            seq_path = seq_root / f"{seq_path.name}.npy"
        if not seq_path.exists():
            raise FileNotFoundError(f"Cannot find sequence file: {seq_path}")

        seq_id = seq_path.stem

        # Strip _corrected suffix for mesh lookup (corrected files use original mesh)
        mesh_seq_id = seq_id.removesuffix("_corrected")

        # Detect hierarchical structure for EgoDex: data_repr/category/index.npy
        egodex_category = None
        if dataset_type == "egodex":
            # Check if parent is not the data_repr folder (hierarchical structure)
            if seq_path.parent.name != args.data_repr:
                egodex_category = seq_path.parent.name

        # Parse sequence info based on dataset type
        if dataset_type == "grab":
            mapping = load_name_map(Path(args.file_names))
            seq_name, subject, obj_name = parse_seq_info_grab(seq_id, mapping)
        elif dataset_type == "egodex":
            seq_name, subject, obj_name, egodex_category = parse_seq_info_egodex(seq_id, egodex_category)
        elif dataset_type == "hot3d":
            seq_name, subject, obj_name, _ = parse_seq_info_hot3d(seq_id)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}. Use 'grab', 'egodex', or 'hot3d'.")

        data = np.load(seq_path)

    print(f"Dataset: {dataset_type}, Sequence: {seq_name}")
    if inference_mode:
        print(f"Mode: Inference results visualization")
        if args.show_gt:
            print(f"Side-by-side: GT (yellow/cyan/purple) vs Generated (red/blue/green) at same position")

    if data.shape[1] != 117:
        raise ValueError(f"Expected 117 features, got {data.shape[1]}")

    left_pos = data[:, :3]
    right_pos = data[:, 3:6]
    # HOT3D uses 15D PCA (indices 6:21), GRAB/EgoDex use 24D PCA (indices 6:30)
    if dataset_type == "hot3d":
        left_pca = data[:, 6:21]   # 15D PCA for HOT3D
        right_pca = data[:, 36:51]  # 15D PCA for HOT3D
    else:
        left_pca = data[:, 6:30]   # 24D PCA for GRAB/EgoDex
        right_pca = data[:, 36:60]  # 24D PCA for GRAB/EgoDex
    left_rot6d = data[:, 30:36]
    right_rot6d = data[:, 60:66]
    left_sdf = data[:, 66:87]
    right_sdf = data[:, 87:108]
    obj_pos = data[:, 108:111]
    obj_rot = (
        rotation_6d_to_matrix(torch.tensor(data[:, 111:], dtype=torch.float32))
        .cpu()
        .numpy()
    )

    # Extract GT motion data for side-by-side comparison (if available)
    gt_left_pos = gt_right_pos = gt_left_pca = gt_right_pca = None
    gt_left_rot6d = gt_right_rot6d = gt_obj_pos = gt_obj_rot = None
    gt_left_sdf = gt_right_sdf = None
    show_gt_meshes = inference_mode and args.show_gt and gt_data is not None

    if show_gt_meshes:
        gt_left_pos = gt_data[:, :3]
        gt_right_pos = gt_data[:, 3:6]
        if dataset_type == "hot3d":
            gt_left_pca = gt_data[:, 6:21]
            gt_right_pca = gt_data[:, 36:51]
        else:
            gt_left_pca = gt_data[:, 6:30]
            gt_right_pca = gt_data[:, 36:60]
        gt_left_rot6d = gt_data[:, 30:36]
        gt_right_rot6d = gt_data[:, 60:66]
        gt_left_sdf = gt_data[:, 66:87]
        gt_right_sdf = gt_data[:, 87:108]
        gt_obj_pos = gt_data[:, 108:111]
        gt_obj_rot = (
            rotation_6d_to_matrix(torch.tensor(gt_data[:, 111:], dtype=torch.float32))
            .cpu()
            .numpy()
        )
        # Use minimum length between generated and GT
        min_len = min(len(data), len(gt_data))
        print(f"Generated frames: {len(data)}, GT frames: {len(gt_data)}, using: {min_len}")

    # Load MANO shape parameters (betas) for HOT3D
    mano_betas = None
    if dataset_type == "hot3d":
        log_path = data_root / "preprocess_log.json"
        if log_path.exists():
            with open(log_path, "r") as f:
                log_data = json.load(f)
            mano_betas = log_data.get("mano_betas")
            if mano_betas is not None:
                mano_betas = np.array(mano_betas, dtype=np.float32)
                print(f"Loaded MANO betas: {len(mano_betas)}D")
            else:
                print("No MANO betas found in preprocess_log.json")

    assets_root = Path(args.assets_root)

    # Load object mesh based on dataset type
    # If --mesh is provided, use it directly
    if args.mesh is not None:
        obj_mesh_path = Path(args.mesh)
    elif dataset_type == "grab":
        obj_mesh_path = assets_root / "contact_meshes" / f"{obj_name}.ply"
    elif dataset_type == "egodex":
        # EgoDex object meshes are in meshes_pointmap folder
        # Try hierarchical structure first: meshes_pointmap/category/index_mesh_world.ply
        obj_mesh_path = None
        mesh_candidates = []

        if egodex_category:
            # Hierarchical: meshes_pointmap/category/index_mesh_world.ply
            # Use mesh_seq_id (without _corrected suffix) for mesh lookup
            mesh_candidates.append(data_root / "meshes_pointmap" / egodex_category / f"{mesh_seq_id}_mesh_world.ply")

        # Legacy flat structures
        mesh_candidates.extend([
            data_root / "meshes_pointmap" / seq_name / f"{seq_name}_mesh_world.ply",
            data_root / "meshes_pointmap" / f"{seq_name}_mesh_world.ply",
        ])

        for candidate in mesh_candidates:
            if candidate.exists():
                obj_mesh_path = candidate
                break

        if obj_mesh_path is None:
            obj_mesh_path = mesh_candidates[0]  # For error message
    elif dataset_type == "hot3d":
        # HOT3D object meshes are .glb files in assets folder
        # Need to find object UID from preprocess_log.json or command line
        obj_mesh_path = None
        hot3d_assets = Path(args.hot3d_assets)
        object_uid = args.hot3d_object_uid

        # Try to find object UID from preprocess_log.json
        if object_uid is None:
            log_path = data_root / "preprocess_log.json"
            if log_path.exists():
                with open(log_path, "r") as f:
                    log_data = json.load(f)
                for seq_info in log_data.get("sequences", []):
                    if seq_info.get("seq_id") == seq_id:
                        object_uid = seq_info.get("object_uid")
                        recorded_obj_name = seq_info.get("object_name", obj_name)
                        print(f"Found in preprocess_log: object_uid={object_uid}, object_name={recorded_obj_name}")
                        break

        # If still no UID, try to find from annotation files
        if object_uid is None:
            # Extract recording_id from seq_id (e.g., P0001_4bf4e21a from P0001_4bf4e21a_aria_small_000)
            parts = seq_id.split("_")
            if len(parts) >= 2:
                recording_id = f"{parts[0]}_{parts[1]}"
                # Look for annotation in multiple possible locations
                annotation_candidates = [
                    data_root / "annotations" / recording_id / "annotations",
                    Path(f"/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed/{recording_id}/annotations"),
                ]
                for ann_dir in annotation_candidates:
                    if ann_dir.exists():
                        for ann_file in ann_dir.glob("*.json"):
                            with open(ann_file, "r") as f:
                                ann_data = json.load(f)
                            for interaction in ann_data.get("interactions", []):
                                # Match by interaction_id (e.g., aria_small_000)
                                interaction_id = interaction.get("interaction_id", "")
                                expected_suffix = "_".join(parts[2:])
                                if interaction_id == expected_suffix:
                                    object_uid = interaction.get("object_id")
                                    print(f"Found in annotation: object_uid={object_uid}")
                                    break
                            if object_uid:
                                break
                    if object_uid:
                        break

        # Build mesh path
        if object_uid:
            obj_mesh_path = hot3d_assets / f"{object_uid}.glb"
        else:
            # List available meshes and error out
            print(f"Could not find object UID for sequence: {seq_id}")
            print(f"Available HOT3D object meshes in {hot3d_assets}:")
            for glb_file in sorted(hot3d_assets.glob("*.glb"))[:10]:
                print(f"  {glb_file.name}")
            raise ValueError(
                f"HOT3D requires --hot3d_object_uid to specify the object mesh. "
                f"Object name from sequence: {obj_name}"
            )

    if not obj_mesh_path.exists():
        raise FileNotFoundError(f"Object mesh not found at {obj_mesh_path}")

    # Load mesh (handle .glb files which may be scenes)
    obj_tm = trimesh.load(obj_mesh_path, process=False)
    if isinstance(obj_tm, trimesh.Scene):
        # Concatenate all geometries in the scene
        meshes = list(obj_tm.geometry.values())
        if meshes:
            obj_tm = trimesh.util.concatenate(meshes)
        else:
            raise ValueError(f"No geometry found in {obj_mesh_path}")

    obj_base_vertices = np.asarray(obj_tm.vertices)
    obj_faces = np.asarray(obj_tm.faces, dtype=np.int32)

    # For EgoDex: apply coordinate transform and center the mesh
    # The preprocessing transforms coordinates and stores obj_pos = centroid - anchor
    if dataset_type == "egodex":
        # Apply same coordinate transformation as in preprocessing
        coord_transform = get_egodex_to_grab_transform()
        obj_base_vertices = obj_base_vertices @ coord_transform.T
        # Update trimesh vertices and use its centroid (consistent with preprocessing)
        obj_tm.vertices = obj_base_vertices
        mesh_centroid = obj_tm.centroid.copy()
        obj_base_vertices = obj_base_vertices - mesh_centroid
        print(f"Transformed and centered EgoDex mesh (centroid: {mesh_centroid})")

    # For HOT3D: apply scale to convert GLB units (mm) to meters
    if dataset_type == "hot3d" and object_uid:
        scale = get_object_scale(object_uid)
        if scale != 1.0:
            obj_base_vertices = obj_base_vertices * scale
            print(f"Applied HOT3D mesh scale: {scale} (mm -> m)")

    # Load hand templates based on dataset type
    left_template: Optional[np.ndarray] = None
    right_template: Optional[np.ndarray] = None

    if dataset_type == "grab" and subject is not None:
        # GRAB: use subject-specific hand templates
        gender = GENDER_MAP.get(subject, "neutral")
        left_template_path = assets_root / gender / f"{subject}_lhand.ply"
        right_template_path = assets_root / gender / f"{subject}_rhand.ply"
        if left_template_path.exists() and right_template_path.exists():
            left_template = trimesh.load(left_template_path, process=False).vertices
            right_template = trimesh.load(right_template_path, process=False).vertices
        else:
            print(f"Warning: Subject templates not found, using generic MANO")
    # EgoDex and HOT3D: use generic MANO (templates remain None)

    mano_root = Path(args.mano_root)
    # HOT3D uses default MANO mean pose (flat_hand_mean=False)
    # GRAB/EgoDex use flat hand mean pose (flat_hand_mean=True)
    use_flat_hand_mean = (dataset_type != "hot3d")
    mano_l, base_joint_l, faces_l = make_mano(
        mano_root, is_rhand=False, template=left_template, num_pca=left_pca.shape[1],
        flat_hand_mean=use_flat_hand_mean,
    )
    mano_r, base_joint_r, faces_r = make_mano(
        mano_root, is_rhand=True, template=right_template, num_pca=right_pca.shape[1],
        flat_hand_mean=use_flat_hand_mean,
    )

    # For EgoDex: positions are stored as transl values, not wrist positions
    # For GRAB and HOT3D: positions are wrist positions (anchored)
    pos_is_transl = (dataset_type == "egodex")

    # For HOT3D: need coordinate transform compensation for MANO offset
    # because stored transl was transformed but MANO's internal offset wasn't
    coord_transform = get_hot3d_to_grab_transform() if dataset_type == "hot3d" else None

    start_idx = min(max(args.frame, 0), len(data) - 1)

    server = viser.ViserServer(host=args.host, port=args.port)
    print(
        f"Viser server running at http://{args.host}:{args.port} - open in browser.\n"
        "Navigation: B=Prev, N=Next, M=Reset, X=Quit\n"
        "Visibility: G=GT, S=Scene, P=PartialScene, O=OccMap, H=Gaussian"
    )

    # Gaussian splatting visualization (HOT3D only)
    gaussian_viewer = None
    gaussian_render_enabled = [True]  # Use list to allow modification in nested function
    if args.show_gaussian and dataset_type == "hot3d":
        try:
            from visualize.gaussian_utils import (
                load_gaussian_splats_aligned,
                check_gaussian_dependencies,
            )
            from visualize.gaussian_renderer import create_gaussian_render_fn
            import nerfview

            check_gaussian_dependencies()

            print(f"Loading Gaussian splats for sequence: {seq_id}")
            splat_data = load_gaussian_splats_aligned(
                seq_id,
                scene_data_root=args.scene_data_root,
                anchors_root=ANCHORS_ROOT,
                device=args.gaussian_device,
                max_splats=args.gaussian_max_splats,
                gaussian_ply_path=args.gaussian_ply_path,
                apply_transform=not args.no_gaussian_transform,
                yup_to_zup=args.yup_to_zup,
            )

            base_render_fn = create_gaussian_render_fn(splat_data, device=args.gaussian_device)

            # Wrap render function to support visibility toggle
            def render_fn_with_toggle(camera, image_wh):
                if not gaussian_render_enabled[0]:
                    # Return transparent image when disabled
                    w, h = image_wh
                    return np.zeros((h, w, 4), dtype=np.uint8)
                return base_render_fn(camera, image_wh)

            # Create nerfview.Viewer to handle Gaussian rendering as background
            gaussian_viewer = nerfview.Viewer(
                server=server,
                render_fn=render_fn_with_toggle,
                mode="rendering",
            )
            print("Gaussian splatting viewer initialized - scene will render as background")

        except ImportError as e:
            print(f"Warning: Gaussian rendering unavailable - {e}")
            print("Falling back to point cloud mode. Install gsplat and nerfview for Gaussian support.")
            args.show_gaussian = False
        except RuntimeError as e:
            print(f"Warning: Gaussian rendering failed - {e}")
            print("Falling back to point cloud mode.")
            args.show_gaussian = False
        except Exception as e:
            print(f"Warning: Error setting up Gaussian rendering - {e}")
            import traceback
            traceback.print_exc()
            args.show_gaussian = False

    left_mesh = server.scene.add_mesh_simple(
        name="left_hand",
        vertices=build_hand_vertices(
            mano_l,
            base_joint_l,
            left_pca[start_idx],
            left_rot6d[start_idx],
            left_pos[start_idx],
            pos_is_transl=pos_is_transl,
            betas=mano_betas,
            coord_transform=coord_transform,
        ),
        faces=faces_l,
        color=(220, 120, 120),
    )
    right_mesh = server.scene.add_mesh_simple(
        name="right_hand",
        vertices=build_hand_vertices(
            mano_r,
            base_joint_r,
            right_pca[start_idx],
            right_rot6d[start_idx],
            right_pos[start_idx],
            pos_is_transl=pos_is_transl,
            betas=mano_betas,
            coord_transform=coord_transform,
        ),
        faces=faces_r,
        color=(120, 120, 220),
    )
    obj_mesh = server.scene.add_mesh_simple(
        name="object",
        vertices=obj_base_vertices @ obj_rot[start_idx].T + obj_pos[start_idx],
        faces=obj_faces,
        color=(168, 186, 158),
    )
    world_axis = server.scene.add_frame(
        name="world",
        wxyz=tf.SO3.identity().wxyz,
        position=(0.0, 0.0, 0.0),
        axes_length=args.axis_size,
        axes_radius=args.axis_size * 0.05,
    )
    obj_axis = server.scene.add_frame(
        name="object_frame",
        wxyz=tf.SO3.from_matrix(obj_rot[start_idx]).wxyz,
        position=tuple(obj_pos[start_idx].tolist()),
        axes_length=args.axis_size,
        axes_radius=args.axis_size * 0.05,
    )

    # Add GT meshes for comparison (same position, different colors)
    gt_left_mesh = gt_right_mesh = gt_obj_mesh = gt_obj_axis = None
    gt_label_handle = gen_label_handle = None
    if show_gt_meshes:
        gt_start_idx = min(start_idx, len(gt_data) - 1)

        # GT left hand (yellow/orange - distinct from generated red)
        gt_left_verts = build_hand_vertices(
            mano_l, base_joint_l, gt_left_pca[gt_start_idx], gt_left_rot6d[gt_start_idx],
            gt_left_pos[gt_start_idx], pos_is_transl=pos_is_transl, betas=mano_betas,
            coord_transform=coord_transform,
        )
        gt_left_mesh = server.scene.add_mesh_simple(
            name="gt_left_hand",
            vertices=gt_left_verts,
            faces=faces_l,
            color=(255, 200, 50),  # Yellow/orange for GT left hand
        )

        # GT right hand (cyan - distinct from generated blue)
        gt_right_verts = build_hand_vertices(
            mano_r, base_joint_r, gt_right_pca[gt_start_idx], gt_right_rot6d[gt_start_idx],
            gt_right_pos[gt_start_idx], pos_is_transl=pos_is_transl, betas=mano_betas,
            coord_transform=coord_transform,
        )
        gt_right_mesh = server.scene.add_mesh_simple(
            name="gt_right_hand",
            vertices=gt_right_verts,
            faces=faces_r,
            color=(50, 220, 220),  # Cyan for GT right hand
        )

        # GT object (purple/magenta - distinct from generated green)
        gt_obj_verts = obj_base_vertices @ gt_obj_rot[gt_start_idx].T + gt_obj_pos[gt_start_idx]
        gt_obj_mesh = server.scene.add_mesh_simple(
            name="gt_object",
            vertices=gt_obj_verts,
            faces=obj_faces,
            color=(200, 100, 200),  # Purple/magenta for GT object
        )

        # GT object axis (same position as GT object)
        gt_obj_axis = server.scene.add_frame(
            name="gt_object_frame",
            wxyz=tf.SO3.from_matrix(gt_obj_rot[gt_start_idx]).wxyz,
            position=tuple(gt_obj_pos[gt_start_idx].tolist()),
            axes_length=args.axis_size,
            axes_radius=args.axis_size * 0.05,
        )

        print(f"Added GT meshes (yellow/cyan/purple) at same position as generated (red/blue/green)")

    # Add scene point cloud visualization (HOT3D only)
    scene_pc_handle = None
    if args.show_scene and dataset_type == "hot3d":
        try:
            print(f"Loading full scene point cloud for sequence: {seq_id}")

            # Load scene points with coordinate transform and anchor centering
            scene_points, scene_colors, has_anchor = load_scene_points_aligned(
                seq_id,
                scene_data_root=args.scene_data_root,
                anchors_root=ANCHORS_ROOT,
                max_points=args.scene_max_points,
            )
            print(f"Loaded {len(scene_points)} scene points (anchor applied: {has_anchor})")

            if not has_anchor:
                print("Warning: No anchor found - scene may not be aligned with motion")

            # Convert colors to uint8 for viser
            scene_colors_uint8 = (scene_colors * 255).astype(np.uint8)

            # Add point cloud to scene
            scene_pc_handle = server.scene.add_point_cloud(
                name="scene",
                points=scene_points,
                colors=scene_colors_uint8,
                point_size=args.scene_point_size,
            )
            print(f"Full scene point cloud added with PCA-based coloring")

        except FileNotFoundError as e:
            print(f"Warning: Could not load scene - {e}")
        except Exception as e:
            print(f"Warning: Error loading scene - {e}")

    # Add partial (trajectory-filtered) scene visualization (HOT3D only)
    partial_scene_pc_handle = None
    if args.show_partial_scene and dataset_type == "hot3d":
        try:
            # Determine partial scene directory
            if args.partial_scene_dir:
                partial_scene_dir = Path(args.partial_scene_dir)
            else:
                partial_scene_dir = data_root / "local_scenes_5000"

            partial_scene_path = partial_scene_dir / f"{seq_id}.npz"
            print(f"Loading partial scene from: {partial_scene_path}")

            if not partial_scene_path.exists():
                raise FileNotFoundError(f"Partial scene not found: {partial_scene_path}")

            # Load pre-computed partial scene (already anchor-centered)
            scene_data = np.load(str(partial_scene_path))
            scene_xyz = scene_data['xyz'].astype(np.float32)
            scene_features = scene_data['features'].astype(np.float32)

            # Filter out padded zeros
            valid_mask = np.abs(scene_xyz).sum(axis=1) > 1e-6
            scene_xyz = scene_xyz[valid_mask]
            scene_features = scene_features[valid_mask]

            print(f"Loaded {len(scene_xyz)} partial scene points")

            # Compute PCA colors from features
            from sklearn.decomposition import PCA
            if len(scene_features) > 3:
                pca = PCA(n_components=3)
                pca_result = pca.fit_transform(scene_features)
                # Normalize to [0, 1]
                pca_min = pca_result.min(axis=0)
                pca_max = pca_result.max(axis=0)
                pca_range = pca_max - pca_min
                pca_range[pca_range < 1e-6] = 1.0
                scene_colors = (pca_result - pca_min) / pca_range
            else:
                scene_colors = np.ones((len(scene_xyz), 3)) * 0.5

            # Convert colors to uint8 for viser
            scene_colors_uint8 = (scene_colors * 255).astype(np.uint8)

            # Add point cloud to scene
            partial_scene_pc_handle = server.scene.add_point_cloud(
                name="partial_scene",
                points=scene_xyz,
                colors=scene_colors_uint8,
                point_size=args.scene_point_size,
            )
            print(f"Partial scene point cloud added with PCA-based coloring")

        except FileNotFoundError as e:
            print(f"Warning: Could not load partial scene - {e}")
        except Exception as e:
            print(f"Warning: Error loading partial scene - {e}")

    # Add occupancy map visualization (HOT3D only)
    occ_map_pc_handle = None
    if args.show_occ_map and dataset_type == "hot3d":
        try:
            # Determine occupancy map directory
            if args.occ_map_dir:
                occ_map_dir = Path(args.occ_map_dir)
            else:
                occ_map_dir = data_root / "occ_maps_48x24"

            occ_map_path = occ_map_dir / f"{seq_id}.npy"
            print(f"Loading occupancy map from: {occ_map_path}")

            if not occ_map_path.exists():
                raise FileNotFoundError(f"Occupancy map not found: {occ_map_path}")

            # Load occupancy map: [Z=24, Y=48, X=48]
            occ_map = np.load(str(occ_map_path)).astype(np.float32)
            print(f"Loaded occupancy map with shape: {occ_map.shape}")

            # Grid parameters (from precompute_occ_maps.py)
            # XY range: [-2, 2], Z range: [-0.5, 1.5]
            xy_min, xy_max = -2.0, 2.0
            z_min, z_max = -0.5, 1.5
            res_xy = occ_map.shape[2]  # 48
            res_z = occ_map.shape[0]   # 24

            cell_xy = (xy_max - xy_min) / res_xy
            cell_z = (z_max - z_min) / res_z

            # Find occupied voxels
            occupied_indices = np.argwhere(occ_map > 0.5)  # [N, 3] with (z_idx, y_idx, x_idx)
            print(f"Found {len(occupied_indices)} occupied voxels")

            if len(occupied_indices) > 0:
                # Convert voxel indices to 3D positions (center of each voxel)
                # occ_map shape: [Z, Y, X]
                z_idx = occupied_indices[:, 0]
                y_idx = occupied_indices[:, 1]
                x_idx = occupied_indices[:, 2]

                # Convert indices to world coordinates (anchor-centered)
                x_pos = xy_min + (x_idx + 0.5) * cell_xy
                y_pos = xy_min + (y_idx + 0.5) * cell_xy
                z_pos = z_min + (z_idx + 0.5) * cell_z

                voxel_positions = np.stack([x_pos, y_pos, z_pos], axis=1).astype(np.float32)

                # Color occupied voxels - green for clear "occupied" indication
                # Height gradient: darker green at bottom, brighter at top
                z_normalized = (z_pos - z_min) / (z_max - z_min)
                voxel_colors = np.zeros((len(voxel_positions), 3), dtype=np.uint8)
                voxel_colors[:, 0] = 50   # R: low (greenish)
                voxel_colors[:, 1] = (100 + z_normalized * 155).astype(np.uint8)  # G: 100-255 by height
                voxel_colors[:, 2] = 50   # B: low (greenish)

                # Add point cloud to scene (each point represents an occupied voxel)
                occ_map_pc_handle = server.scene.add_point_cloud(
                    name="occ_map",
                    points=voxel_positions,
                    colors=voxel_colors,
                    point_size=cell_xy * 0.1,  # Slightly smaller than cell size
                )
                print(f"Occupancy map visualization added ({len(voxel_positions)} voxels)")

        except FileNotFoundError as e:
            print(f"Warning: Could not load occupancy map - {e}")
        except Exception as e:
            print(f"Warning: Error loading occupancy map - {e}")
            import traceback
            traceback.print_exc()

    # Visibility state for toggles
    visibility_state = {
        "gt_visible": show_gt_meshes,
        "scene_visible": scene_pc_handle is not None,
        "partial_scene_visible": partial_scene_pc_handle is not None,
        "occ_map_visible": occ_map_pc_handle is not None,
        "gaussian_visible": gaussian_viewer is not None,
    }

    state = {"idx": start_idx}

    # Add text prompt display in GUI (inference mode only)
    prompt_text_gui = None
    if inference_mode and text_prompt:
        # Truncate long prompts for display
        display_prompt = text_prompt if len(text_prompt) <= 80 else text_prompt[:77] + "..."
        server.gui.add_markdown(f"**Prompt:** {display_prompt}")

    # Add mode indicator
    if inference_mode:
        mode_text = "Generated" + (" + GT" if show_gt_meshes else "")
        server.gui.add_markdown(f"**Mode:** {mode_text} | **Sequence:** {seq_name}")

    frame_slider = server.gui.add_slider(
        "Frame index",
        min=0,
        max=len(data) - 1,
        step=1,
        initial_value=start_idx,
    )
    prev_btn = server.gui.add_button("Prev (B)")
    next_btn = server.gui.add_button("Next (N)")
    reset_btn = server.gui.add_button("Reset (M)")
    quit_btn = server.gui.add_button("Quit (X)")

    # Visibility toggle controls
    server.gui.add_markdown("---")
    server.gui.add_markdown("**Visibility Toggles** (Keyboard: G/S/P/O/H)")

    # GT toggle checkbox (only if GT meshes exist)
    gt_checkbox = None
    if show_gt_meshes and gt_left_mesh is not None:
        gt_checkbox = server.gui.add_checkbox("Show GT (G)", initial_value=True)

    # Scene toggle checkbox (only if scene loaded)
    scene_checkbox = None
    if scene_pc_handle is not None:
        scene_checkbox = server.gui.add_checkbox("Show Scene (S)", initial_value=True)

    # Partial scene toggle checkbox
    partial_scene_checkbox = None
    if partial_scene_pc_handle is not None:
        partial_scene_checkbox = server.gui.add_checkbox("Show Partial Scene (P)", initial_value=True)

    # Occupancy map toggle checkbox
    occ_map_checkbox = None
    if occ_map_pc_handle is not None:
        occ_map_checkbox = server.gui.add_checkbox("Show Occ Map (O)", initial_value=True)

    # Gaussian splatting toggle checkbox
    gaussian_checkbox = None
    if gaussian_viewer is not None:
        gaussian_checkbox = server.gui.add_checkbox("Show Gaussian (H)", initial_value=True)

    def toggle_gt_visibility(visible: bool):
        """Toggle GT meshes visibility."""
        if gt_left_mesh is not None:
            gt_left_mesh.visible = visible
        if gt_right_mesh is not None:
            gt_right_mesh.visible = visible
        if gt_obj_mesh is not None:
            gt_obj_mesh.visible = visible
        if gt_obj_axis is not None:
            gt_obj_axis.visible = visible
        visibility_state["gt_visible"] = visible
        print(f"GT visibility: {'ON' if visible else 'OFF'}")

    def toggle_scene_visibility(visible: bool):
        """Toggle full scene point cloud visibility."""
        if scene_pc_handle is not None:
            scene_pc_handle.visible = visible
        visibility_state["scene_visible"] = visible
        print(f"Scene visibility: {'ON' if visible else 'OFF'}")

    def toggle_partial_scene_visibility(visible: bool):
        """Toggle partial scene point cloud visibility."""
        if partial_scene_pc_handle is not None:
            partial_scene_pc_handle.visible = visible
        visibility_state["partial_scene_visible"] = visible
        print(f"Partial scene visibility: {'ON' if visible else 'OFF'}")

    def toggle_occ_map_visibility(visible: bool):
        """Toggle occupancy map visibility."""
        if occ_map_pc_handle is not None:
            occ_map_pc_handle.visible = visible
        visibility_state["occ_map_visible"] = visible
        print(f"Occ map visibility: {'ON' if visible else 'OFF'}")

    def toggle_gaussian_visibility(visible: bool):
        """Toggle Gaussian splatting visibility."""
        gaussian_render_enabled[0] = visible
        visibility_state["gaussian_visible"] = visible
        print(f"Gaussian visibility: {'ON' if visible else 'OFF'}")

    # Checkbox event handlers
    if gt_checkbox is not None:
        @gt_checkbox.on_update
        def _(_event):
            toggle_gt_visibility(gt_checkbox.value)

    if scene_checkbox is not None:
        @scene_checkbox.on_update
        def _(_event):
            toggle_scene_visibility(scene_checkbox.value)

    if partial_scene_checkbox is not None:
        @partial_scene_checkbox.on_update
        def _(_event):
            toggle_partial_scene_visibility(partial_scene_checkbox.value)

    if occ_map_checkbox is not None:
        @occ_map_checkbox.on_update
        def _(_event):
            toggle_occ_map_visibility(occ_map_checkbox.value)

    if gaussian_checkbox is not None:
        @gaussian_checkbox.on_update
        def _(_event):
            toggle_gaussian_visibility(gaussian_checkbox.value)

    def log_frame(idx: int):
        euler = R.from_matrix(obj_rot[idx]).as_euler("xyz", degrees=True)
        left_sdf_min = left_sdf[idx, :16].min()
        right_sdf_min = right_sdf[idx, :16].min() # mano return 16 joints, no finger tips
        mode_str = "[Gen] " if inference_mode else ""
        print(
            f"{mode_str}[Frame {idx+1}/{len(data)}] "
            f"left {left_pos[idx].round(3)}, right {right_pos[idx].round(3)}, "
            f"obj {obj_pos[idx].round(3)}, obj_rot_xyz(deg) {np.round(euler, 1)}, "
            f"left_sdf_min {left_sdf_min:.4f}, right_sdf_min {right_sdf_min:.4f}"
        )
        # Log GT frame info if available
        if show_gt_meshes and idx < len(gt_data):
            gt_euler = R.from_matrix(gt_obj_rot[idx]).as_euler("xyz", degrees=True)
            gt_left_sdf_min = gt_left_sdf[idx, :16].min()
            gt_right_sdf_min = gt_right_sdf[idx, :16].min()
            print(
                f"[GT]  [Frame {idx+1}/{len(gt_data)}] "
                f"left {gt_left_pos[idx].round(3)}, right {gt_right_pos[idx].round(3)}, "
                f"obj {gt_obj_pos[idx].round(3)}, obj_rot_xyz(deg) {np.round(gt_euler, 1)}, "
                f"left_sdf_min {gt_left_sdf_min:.4f}, right_sdf_min {gt_right_sdf_min:.4f}"
            )

    updating_slider = threading.Lock()

    def update(idx: int):
        state["idx"] = idx % len(data)
        i = state["idx"]

        # Update generated meshes
        left_mesh.vertices = build_hand_vertices(
            mano_l, base_joint_l, left_pca[i], left_rot6d[i], left_pos[i],
            pos_is_transl=pos_is_transl, betas=mano_betas, coord_transform=coord_transform,
        )
        right_mesh.vertices = build_hand_vertices(
            mano_r, base_joint_r, right_pca[i], right_rot6d[i], right_pos[i],
            pos_is_transl=pos_is_transl, betas=mano_betas, coord_transform=coord_transform,
        )
        obj_mesh.vertices = obj_base_vertices @ obj_rot[i].T + obj_pos[i]
        obj_axis.wxyz = tf.SO3.from_matrix(obj_rot[i]).wxyz
        obj_axis.position = tuple(obj_pos[i].tolist())

        # Update GT meshes (if showing side-by-side, same position different colors)
        if show_gt_meshes and gt_left_mesh is not None:
            gt_i = min(i, len(gt_data) - 1)  # Clamp to GT data length

            gt_left_mesh.vertices = build_hand_vertices(
                mano_l, base_joint_l, gt_left_pca[gt_i], gt_left_rot6d[gt_i], gt_left_pos[gt_i],
                pos_is_transl=pos_is_transl, betas=mano_betas, coord_transform=coord_transform,
            )
            gt_right_mesh.vertices = build_hand_vertices(
                mano_r, base_joint_r, gt_right_pca[gt_i], gt_right_rot6d[gt_i], gt_right_pos[gt_i],
                pos_is_transl=pos_is_transl, betas=mano_betas, coord_transform=coord_transform,
            )
            gt_obj_mesh.vertices = obj_base_vertices @ gt_obj_rot[gt_i].T + gt_obj_pos[gt_i]
            gt_obj_axis.wxyz = tf.SO3.from_matrix(gt_obj_rot[gt_i]).wxyz
            gt_obj_axis.position = tuple(gt_obj_pos[gt_i].tolist())

        if not updating_slider.locked():
            with updating_slider:
                frame_slider.value = i
        log_frame(i)

    def step(delta: int):
        update(state["idx"] + delta)

    @frame_slider.on_update
    def _(_event):
        with updating_slider:
            update(int(frame_slider.value))

    @prev_btn.on_click
    def _(_event):
        print("Prev click")
        step(-1)

    @next_btn.on_click
    def _(_event):
        print("Next click")
        step(+1)

    @reset_btn.on_click
    def _(_event):
        print("Reset click")
        update(0)

    should_stop = threading.Event()

    @quit_btn.on_click
    def _(_event):
        print("Quit click")
        should_stop.set()

    if hasattr(server, "on_client_event"):
        @server.on_client_event
        def handle_key(event):
            if event.type != "keyboard":
                return
            if event.key == "b":
                step(-1)
            elif event.key == "n":
                step(1)
            elif event.key == "m":
                update(0)
            elif event.key in ("x", "Escape"):
                should_stop.set()
            # Visibility toggle keys
            elif event.key == "g":
                # Toggle GT visibility
                if gt_checkbox is not None:
                    new_val = not visibility_state["gt_visible"]
                    gt_checkbox.value = new_val
                    toggle_gt_visibility(new_val)
            elif event.key == "s":
                # Toggle scene visibility
                if scene_checkbox is not None:
                    new_val = not visibility_state["scene_visible"]
                    scene_checkbox.value = new_val
                    toggle_scene_visibility(new_val)
            elif event.key == "p":
                # Toggle partial scene visibility
                if partial_scene_checkbox is not None:
                    new_val = not visibility_state["partial_scene_visible"]
                    partial_scene_checkbox.value = new_val
                    toggle_partial_scene_visibility(new_val)
            elif event.key == "o":
                # Toggle occupancy map visibility
                if occ_map_checkbox is not None:
                    new_val = not visibility_state["occ_map_visible"]
                    occ_map_checkbox.value = new_val
                    toggle_occ_map_visibility(new_val)
            elif event.key == "h":
                # Toggle Gaussian splatting visibility
                if gaussian_checkbox is not None:
                    new_val = not visibility_state["gaussian_visible"]
                    gaussian_checkbox.value = new_val
                    toggle_gaussian_visibility(new_val)
    else:
        print("Keyboard events not supported by this Viser version; use buttons/slider.")

    log_frame(start_idx)
    try:
        while not should_stop.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize a GRAB, EgoDex, or HOT3D representation frame-by-frame."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="grab",
        choices=["grab", "egodex", "hot3d"],
        help="Dataset type: 'grab', 'egodex', or 'hot3d'.",
    )
    parser.add_argument(
        "--seq_path",
        type=str,
        default="dataset/GRAB_HANDS/diffh2o_representation_full/000000.npy",
        help="Path to a sequence .npy file or a sequence id without extension.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Root folder containing the representation subfolder. "
             "Defaults to 'dataset/GRAB_HANDS' for grab, 'dataset/EGODEX_HANDS' for egodex.",
    )
    parser.add_argument(
        "--data_repr",
        type=str,
        default="diffh2o_representation_full",
        help="Representation subfolder name.",
    )
    parser.add_argument(
        "--file_names",
        type=str,
        default="dataset/file_names.txt",
        help="Mapping file from sequence id to GRAB sequence name (GRAB only).",
    )
    parser.add_argument(
        "--mesh",
        type=str,
        default=None,
        help="Explicit path to object mesh file (overrides automatic mesh detection).",
    )
    parser.add_argument(
        "--assets_root",
        type=str,
        default="assets",
        help="Root directory containing contact meshes and subject templates.",
    )
    parser.add_argument(
        "--hot3d_assets",
        type=str,
        default="/mnt/ssd/DataSpace/Public/hot3d_data/assets",
        help="Path to HOT3D object assets folder (contains .glb files).",
    )
    parser.add_argument(
        "--hot3d_object_uid",
        type=str,
        default=None,
        help="HOT3D object UID for loading the mesh (e.g., '111305855142671').",
    )
    parser.add_argument(
        "--mano_root",
        type=str,
        default="../aitviewer/data/smplx",
        help="Folder with MANO model files (expects mano/MANO_LEFT.pkl and MANO_RIGHT.pkl).",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Frame index to show initially.",
    )
    parser.add_argument(
        "--axis_size",
        type=float,
        default=0.08,
        help="Size of the coordinate frame gizmos.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface for the Viser server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for the Viser server.",
    )
    # Scene visualization arguments (HOT3D only)
    parser.add_argument(
        "--show_scene",
        action="store_true",
        default=False,
        help="Show full scene point cloud with PCA-colored features (HOT3D only).",
    )
    parser.add_argument(
        "--show_partial_scene",
        action="store_true",
        default=False,
        help="Show pre-computed partial scene (trajectory-filtered) from local_scenes directory (HOT3D only).",
    )
    parser.add_argument(
        "--partial_scene_dir",
        type=str,
        default=None,
        help="Directory for pre-computed partial scenes (default: data_root/local_scenes_5000).",
    )
    parser.add_argument(
        "--scene_data_root",
        type=str,
        default=SCENE_DATA_ROOT,
        help="Root directory for preprocessed scene data.",
    )
    parser.add_argument(
        "--scene_max_points",
        type=int,
        default=50000,
        help="Maximum number of scene points to display.",
    )
    parser.add_argument(
        "--scene_point_size",
        type=float,
        default=0.003,
        help="Point size for scene visualization.",
    )
    # Occupancy map visualization (HOT3D only)
    parser.add_argument(
        "--show_occ_map",
        action="store_true",
        default=False,
        help="Show occupancy grid visualization (HOT3D only). Displays occupied voxels as point cloud.",
    )
    parser.add_argument(
        "--occ_map_dir",
        type=str,
        default=None,
        help="Directory for pre-computed occupancy maps (default: data_root/occ_maps_48x24).",
    )
    # Gaussian splatting visualization (HOT3D only)
    parser.add_argument(
        "--show_gaussian",
        action="store_true",
        default=False,
        help="Render Gaussian splats instead of point cloud (HOT3D only). Requires CUDA and gsplat.",
    )
    parser.add_argument(
        "--gaussian_ply_path",
        type=str,
        default=None,
        help="Explicit path to Gaussian PLY file. Auto-detected from scene data if not provided.",
    )
    parser.add_argument(
        "--gaussian_max_splats",
        type=int,
        default=5000000,
        help="Maximum number of Gaussian splats to load (for performance). Default: 5000000.",
    )
    parser.add_argument(
        "--gaussian_device",
        type=str,
        default="cuda:0",
        help="Device for Gaussian rendering. Default: cuda:0.",
    )
    parser.add_argument(
        "--no_gaussian_transform",
        action="store_true",
        default=False,
        help="Skip HOT3D->GRAB coordinate transform for custom PLY files already in GRAB coords.",
    )
    parser.add_argument(
        "--yup_to_zup",
        action="store_true",
        default=False,
        help="Apply Y-up to Z-up transform for PLY files exported from SuperSplat or other Y-up viewers.",
    )
    # Inference results visualization arguments
    parser.add_argument(
        "--results_path",
        type=str,
        default=None,
        help="Path to inference results .npy file (e.g., results_test_random.npy). "
             "When provided, visualizes generated motion instead of GT data.",
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=0,
        help="Index of sample to visualize from inference results (default: 0).",
    )
    parser.add_argument(
        "--show_gt",
        action="store_true",
        default=True,
        help="Show GT motion side-by-side with generated motion (default: True).",
    )
    parser.add_argument(
        "--no_show_gt",
        action="store_true",
        default=False,
        help="Disable GT motion side-by-side visualization.",
    )
    parser.add_argument(
        "--gt_offset",
        type=float,
        default=0.5,
        help="X offset (in meters) for GT visualization in side-by-side mode (default: 0.5).",
    )

    args = parser.parse_args()
    # Handle --no_show_gt flag
    if args.no_show_gt:
        args.show_gt = False

    # data_root inference/defaults are handled in main() to support
    # inferring from seq_path when it's a full path

    main(args)
