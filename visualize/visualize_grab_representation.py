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

    print(f"Dataset: {dataset_type}, Sequence: {seq_name}")

    data = np.load(seq_path)
    if data.shape[1] != 117:
        raise ValueError(f"Expected 117 features, got {data.shape[1]} in {seq_path}")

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
        f"Viser server running at http://{args.host}:{args.port} — open in browser. "
        "Use buttons/slider or B/N/M/X keys in the viewer to navigate."
    )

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

    # Add scene point cloud visualization (HOT3D only)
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
            server.scene.add_point_cloud(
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
            server.scene.add_point_cloud(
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
                server.scene.add_point_cloud(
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

    state = {"idx": start_idx}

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

    def log_frame(idx: int):
        euler = R.from_matrix(obj_rot[idx]).as_euler("xyz", degrees=True)
        left_sdf_min = left_sdf[idx, :16].min()
        right_sdf_min = right_sdf[idx, :16].min() # mano return 16 joints, no finger tips
        print(
            f"[Frame {idx+1}/{len(data)}] "
            f"left {left_pos[idx].round(3)}, right {right_pos[idx].round(3)}, "
            f"obj {obj_pos[idx].round(3)}, obj_rot_xyz(deg) {np.round(euler, 1)}, "
            f"left_sdf_min {left_sdf_min:.4f}, right_sdf_min {right_sdf_min:.4f}"
        )

    updating_slider = threading.Lock()

    def update(idx: int):
        state["idx"] = idx % len(data)
        i = state["idx"]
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

    args = parser.parse_args()

    # data_root inference/defaults are handled in main() to support
    # inferring from seq_path when it's a full path

    main(args)
