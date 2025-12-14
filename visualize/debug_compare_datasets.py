#!/usr/bin/env python3
"""
Debug visualization to compare coordinate systems across GRAB, EgoDex, and HOT3D datasets.

Shows samples from all three datasets side by side to verify coordinate alignment.

Usage:
    python visualize/debug_compare_datasets.py
    python visualize/debug_compare_datasets.py --grab_seq 000000 --egodex_seq add_remove_lid/0 --hot3d_seq P0001_4bf4e21a_aria_small_000
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import smplx
import torch
import trimesh
import viser
import viser.transforms as tf
from pytorch3d.transforms import rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R

torch.set_grad_enabled(False)


# Dataset colors
COLORS = {
    'grab': {
        'left_hand': (220, 120, 120),   # Red
        'right_hand': (120, 120, 220),  # Blue
        'object': (168, 186, 158),      # Green
    },
    'egodex': {
        'left_hand': (220, 180, 120),   # Orange
        'right_hand': (120, 180, 220),  # Cyan
        'object': (186, 168, 158),      # Brown
    },
    'hot3d': {
        'left_hand': (220, 120, 220),   # Magenta
        'right_hand': (120, 220, 220),  # Teal
        'object': (158, 186, 168),      # Olive
    },
}

# Offset for each dataset to avoid overlap
OFFSETS = {
    'grab': np.array([0.0, 0.0, 0.0]),
    'egodex': np.array([1.0, 0.0, 0.0]),
    'hot3d': np.array([2.0, 0.0, 0.0]),
}


def get_object_scale(object_id: str) -> float:
    """Returns scale factor to convert GLB mesh to meters.

    Most HOT3D object GLB files store vertices in millimeters.
    Only aria_small (111305855142671) is already in meters.
    """
    if object_id == "111305855142671":
        return 1.0
    return 0.001


def get_egodex_to_grab_transform() -> np.ndarray:
    """EgoDex -> GRAB coordinate transform."""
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


def make_mano(mano_root: Path, is_rhand: bool, num_pca: int, flat_hand_mean: bool = True):
    """Create MANO hand model."""
    layer = smplx.create(
        str(mano_root),
        model_type="mano",
        is_rhand=is_rhand,
        use_pca=True,
        num_pca_comps=num_pca,
        flat_hand_mean=flat_hand_mean,
        batch_size=1,
    )
    layer = layer.to(torch.float32)
    faces = np.asarray(layer.faces, dtype=np.int32)
    return layer, faces


def build_hand_vertices_and_joints(layer, pca_pose, global_rot6d, pos, betas=None, coord_transform=None):
    """Build hand mesh vertices and joints from MANO parameters.

    Args:
        layer: MANO model layer
        pca_pose: PCA hand pose coefficients
        global_rot6d: 6D global orientation
        pos: Translation (transl parameter for MANO)
        betas: Shape parameters (optional)
        coord_transform: 3x3 rotation matrix for coordinate transformation (optional).
            If provided, compensates for the offset between MANO's transl and wrist joint
            that occurs when the stored transl was transformed but MANO's internal offset wasn't.

    Returns:
        vertices: (778, 3) hand mesh vertices
        joints: (16, 3) hand joints (wrist is index 0)
    """
    rot_mat = rotation_6d_to_matrix(
        torch.tensor(global_rot6d, dtype=torch.float32).view(1, 6)
    )[0].numpy()
    rot_vec = R.from_matrix(rot_mat).as_rotvec().astype(np.float32)
    transl = pos.astype(np.float32)

    mano_kwargs = {
        'hand_pose': torch.tensor(pca_pose, dtype=torch.float32).view(1, -1),
        'global_orient': torch.tensor(rot_vec, dtype=torch.float32).view(1, 3),
        'transl': torch.tensor(transl, dtype=torch.float32).view(1, 3),
    }
    if betas is not None:
        mano_kwargs['betas'] = torch.tensor(betas, dtype=torch.float32).view(1, -1)

    output = layer(**mano_kwargs)
    vertices = output.vertices[0].detach().cpu().numpy()
    joints = output.joints[0].detach().cpu().numpy()

    # Apply coordinate transform compensation for HOT3D
    # The stored transl was transformed, but MANO's internal offset (from transl to wrist joint)
    # was not. We need to correct this offset.
    if coord_transform is not None:
        # offset_local = joints[0] - transl (MANO's internal offset in its local frame)
        offset_local = joints[0] - transl
        # The correct offset should be: coord_transform @ offset_local
        # So we need to add: (coord_transform - I) @ offset_local to vertices and joints
        correction = (coord_transform - np.eye(3)) @ offset_local
        vertices = vertices + correction
        joints = joints + correction

    return vertices, joints


def build_hand_vertices(layer, pca_pose, global_rot6d, pos, betas=None, coord_transform=None):
    """Build hand mesh vertices from MANO parameters."""
    vertices, _ = build_hand_vertices_and_joints(layer, pca_pose, global_rot6d, pos, betas, coord_transform)
    return vertices


def load_dataset_sample(dataset_type: str, seq_path: Path, data_root: Path, assets_root: Path, mano_root: Path):
    """Load a sample from the specified dataset."""

    data = np.load(seq_path)
    seq_id = seq_path.stem

    # Parse data
    left_pos = data[:, :3]
    right_pos = data[:, 3:6]
    obj_pos = data[:, 108:111]
    obj_rot = rotation_6d_to_matrix(torch.tensor(data[:, 111:117], dtype=torch.float32)).cpu().numpy()

    if dataset_type == "hot3d":
        left_pca = data[:, 6:21]
        right_pca = data[:, 36:51]
        flat_hand_mean = False
    else:
        left_pca = data[:, 6:30]
        right_pca = data[:, 36:60]
        flat_hand_mean = True

    left_rot6d = data[:, 30:36]
    right_rot6d = data[:, 60:66]

    # Load MANO
    mano_l, faces_l = make_mano(mano_root, is_rhand=False, num_pca=left_pca.shape[1], flat_hand_mean=flat_hand_mean)
    mano_r, faces_r = make_mano(mano_root, is_rhand=True, num_pca=right_pca.shape[1], flat_hand_mean=flat_hand_mean)

    # Load MANO betas for HOT3D
    mano_betas = None
    if dataset_type == "hot3d":
        log_path = data_root / "preprocess_log.json"
        if log_path.exists():
            with open(log_path, "r") as f:
                log_data = json.load(f)
            mano_betas = log_data.get("mano_betas")
            if mano_betas is not None:
                mano_betas = np.array(mano_betas, dtype=np.float32)

    # Load object mesh
    obj_mesh = None
    obj_faces = None
    obj_verts = None

    if dataset_type == "grab":
        # Parse object name from file_names.txt
        file_names_path = Path("dataset/file_names.txt")
        if file_names_path.exists():
            with open(file_names_path, "r") as f:
                for line in f:
                    sid, name = line.strip().split(",", 1)
                    if sid == seq_id:
                        obj_name = name.split("_")[1]
                        obj_mesh_path = assets_root / "contact_meshes" / f"{obj_name}.ply"
                        if obj_mesh_path.exists():
                            obj_mesh = trimesh.load(obj_mesh_path, process=False)
                        break
    elif dataset_type == "egodex":
        # EgoDex object mesh
        mesh_path = data_root / "meshes_pointmap" / seq_path.parent.name / f"{seq_id}_mesh_world.ply"
        if mesh_path.exists():
            obj_mesh = trimesh.load(mesh_path, process=False)
            # Apply coordinate transform and center
            coord_transform = get_egodex_to_grab_transform()
            obj_mesh.vertices = np.asarray(obj_mesh.vertices) @ coord_transform.T
            mesh_centroid = obj_mesh.centroid.copy()
            obj_mesh.vertices = obj_mesh.vertices - mesh_centroid
    elif dataset_type == "hot3d":
        # HOT3D object mesh
        hot3d_assets = Path("/mnt/ssd/DataSpace/Public/hot3d_data/assets")
        log_path = data_root / "preprocess_log.json"
        if log_path.exists():
            with open(log_path, "r") as f:
                log_data = json.load(f)
            for seq_info in log_data.get("sequences", []):
                if seq_info.get("seq_id") == seq_id:
                    object_uid = seq_info.get("object_uid")
                    if object_uid:
                        mesh_path = hot3d_assets / f"{object_uid}.glb"
                        if mesh_path.exists():
                            scene = trimesh.load(str(mesh_path), process=False)
                            if isinstance(scene, trimesh.Scene):
                                meshes = list(scene.geometry.values())
                                if meshes:
                                    obj_mesh = trimesh.util.concatenate(meshes)
                            else:
                                obj_mesh = scene
                            # Apply scale to convert GLB units to meters
                            # Most HOT3D objects are in mm, need scale=0.001
                            scale = get_object_scale(object_uid)
                            if scale != 1.0:
                                obj_mesh.apply_scale(scale)
                    break

    if obj_mesh is not None:
        obj_verts = np.asarray(obj_mesh.vertices)
        obj_faces = np.asarray(obj_mesh.faces, dtype=np.int32)

    # For HOT3D, we need to apply coordinate transform compensation
    # because the stored transl was transformed but MANO's internal offset wasn't
    coord_transform = get_hot3d_to_grab_transform() if dataset_type == "hot3d" else None

    return {
        'data': data,
        'left_pos': left_pos,
        'right_pos': right_pos,
        'left_pca': left_pca,
        'right_pca': right_pca,
        'left_rot6d': left_rot6d,
        'right_rot6d': right_rot6d,
        'obj_pos': obj_pos,
        'obj_rot': obj_rot,
        'obj_verts': obj_verts,
        'obj_faces': obj_faces,
        'mano_l': mano_l,
        'mano_r': mano_r,
        'faces_l': faces_l,
        'faces_r': faces_r,
        'mano_betas': mano_betas,
        'seq_id': seq_id,
        'coord_transform': coord_transform,
    }


def main(args: argparse.Namespace):
    mano_root = Path(args.mano_root)
    assets_root = Path(args.assets_root)

    datasets = {}

    # Load GRAB sample
    if args.grab_seq:
        grab_root = Path(args.grab_root)
        grab_path = grab_root / "diffh2o_representation_full" / f"{args.grab_seq}.npy"
        if grab_path.exists():
            print(f"Loading GRAB: {grab_path}")
            datasets['grab'] = load_dataset_sample('grab', grab_path, grab_root, assets_root, mano_root)
        else:
            print(f"GRAB sequence not found: {grab_path}")

    # Load EgoDex sample
    if args.egodex_seq:
        egodex_root = Path(args.egodex_root)
        # Handle hierarchical path
        if "/" in args.egodex_seq:
            category, idx = args.egodex_seq.rsplit("/", 1)
            egodex_path = egodex_root / "diffh2o_representation_full" / category / f"{idx}.npy"
        else:
            egodex_path = egodex_root / "diffh2o_representation_full" / f"{args.egodex_seq}.npy"
        if egodex_path.exists():
            print(f"Loading EgoDex: {egodex_path}")
            datasets['egodex'] = load_dataset_sample('egodex', egodex_path, egodex_root, assets_root, mano_root)
        else:
            print(f"EgoDex sequence not found: {egodex_path}")

    # Load HOT3D sample
    if args.hot3d_seq:
        hot3d_root = Path(args.hot3d_root)
        hot3d_path = hot3d_root / "diffh2o_representation_full" / f"{args.hot3d_seq}.npy"
        if hot3d_path.exists():
            print(f"Loading HOT3D: {hot3d_path}")
            datasets['hot3d'] = load_dataset_sample('hot3d', hot3d_path, hot3d_root, assets_root, mano_root)
        else:
            print(f"HOT3D sequence not found: {hot3d_path}")

    if not datasets:
        print("No datasets loaded!")
        return

    # Print coordinate info
    print("\n=== Coordinate System Comparison ===")
    for name, ds in datasets.items():
        print(f"\n{name.upper()}:")
        print(f"  Frames: {len(ds['data'])}")
        print(f"  Left hand Y: [{ds['left_pos'][:,1].min():.3f}, {ds['left_pos'][:,1].max():.3f}]")
        print(f"  Object Y: [{ds['obj_pos'][:,1].min():.3f}, {ds['obj_pos'][:,1].max():.3f}]")
        obj_euler_0 = R.from_matrix(ds['obj_rot'][0]).as_euler('xyz', degrees=True)
        print(f"  Object rotation (frame 0): {np.round(obj_euler_0, 1)}")

    # Print first frame positions for HOT3D (wrist relative to object)
    print("\n=== First Frame Positions (Frame 0) ===")
    for name, ds in datasets.items():
        print(f"\n{name.upper()} Frame 0:")
        left_wrist = ds['left_pos'][0]
        right_wrist = ds['right_pos'][0]
        obj_pos = ds['obj_pos'][0]
        obj_rot = ds['obj_rot'][0]

        print(f"  Object position (world):     {np.round(obj_pos, 4)}")
        print(f"  Left wrist (world):          {np.round(left_wrist, 4)}")
        print(f"  Right wrist (world):         {np.round(right_wrist, 4)}")

        # Wrist relative to object
        left_rel = left_wrist - obj_pos
        right_rel = right_wrist - obj_pos
        print(f"  Left wrist (rel to obj):     {np.round(left_rel, 4)}")
        print(f"  Right wrist (rel to obj):    {np.round(right_rel, 4)}")

        # Distance from wrist to object
        left_dist = np.linalg.norm(left_rel)
        right_dist = np.linalg.norm(right_rel)
        print(f"  Left wrist distance to obj:  {left_dist:.4f} m")
        print(f"  Right wrist distance to obj: {right_dist:.4f} m")

        # Object rotation as euler angles
        obj_euler = R.from_matrix(obj_rot).as_euler('xyz', degrees=True)
        print(f"  Object rotation (euler xyz): {np.round(obj_euler, 2)} deg")

        # Left hand rotation
        left_rot6d = ds['left_rot6d'][0]
        left_rot_mat = rotation_6d_to_matrix(torch.tensor(left_rot6d).view(1, 6))[0].numpy()
        left_euler = R.from_matrix(left_rot_mat).as_euler('xyz', degrees=True)
        print(f"  Left wrist rotation (euler): {np.round(left_euler, 2)} deg")

    # Start viser server
    server = viser.ViserServer(host=args.host, port=args.port)
    print(f"\nViser server running at http://{args.host}:{args.port}")

    # Add world frame
    server.scene.add_frame(
        name="world",
        wxyz=tf.SO3.identity().wxyz,
        position=(0.0, 0.0, 0.0),
        axes_length=0.2,
        axes_radius=0.01,
    )

    # Add labels for each dataset
    for i, (name, offset) in enumerate(OFFSETS.items()):
        if name in datasets:
            server.scene.add_label(
                name=f"{name}_label",
                text=name.upper(),
                position=tuple((offset + np.array([0, 0, 0.5])).tolist()),
            )

    # Create meshes for each dataset
    meshes = {}
    frame_idx = 0

    for name, ds in datasets.items():
        offset = OFFSETS[name]
        colors = COLORS[name]
        coord_tf = ds.get('coord_transform')

        # Left hand
        left_verts = build_hand_vertices(
            ds['mano_l'],
            ds['left_pca'][frame_idx],
            ds['left_rot6d'][frame_idx],
            ds['left_pos'][frame_idx],
            betas=ds['mano_betas'],
            coord_transform=coord_tf,
        )
        meshes[f'{name}_left'] = server.scene.add_mesh_simple(
            name=f"{name}/left_hand",
            vertices=left_verts + offset,
            faces=ds['faces_l'],
            color=colors['left_hand'],
        )

        # Right hand
        right_verts = build_hand_vertices(
            ds['mano_r'],
            ds['right_pca'][frame_idx],
            ds['right_rot6d'][frame_idx],
            ds['right_pos'][frame_idx],
            betas=ds['mano_betas'],
            coord_transform=coord_tf,
        )
        meshes[f'{name}_right'] = server.scene.add_mesh_simple(
            name=f"{name}/right_hand",
            vertices=right_verts + offset,
            faces=ds['faces_r'],
            color=colors['right_hand'],
        )

        # Object
        if ds['obj_verts'] is not None:
            obj_verts = ds['obj_verts'] @ ds['obj_rot'][frame_idx].T + ds['obj_pos'][frame_idx]
            meshes[f'{name}_obj'] = server.scene.add_mesh_simple(
                name=f"{name}/object",
                vertices=obj_verts + offset,
                faces=ds['obj_faces'],
                color=colors['object'],
            )

        # Object frame
        server.scene.add_frame(
            name=f"{name}/object_frame",
            wxyz=tf.SO3.from_matrix(ds['obj_rot'][frame_idx]).wxyz,
            position=tuple((ds['obj_pos'][frame_idx] + offset).tolist()),
            axes_length=0.08,
            axes_radius=0.004,
        )

        # Debug: Add lines from object to RIGHT wrist for HOT3D
        if name == 'hot3d':
            # Get MANO wrist joint position (RIGHT HAND)
            right_verts, right_joints = build_hand_vertices_and_joints(
                ds['mano_r'],
                ds['right_pca'][frame_idx],
                ds['right_rot6d'][frame_idx],
                ds['right_pos'][frame_idx],
                betas=ds['mano_betas'],
                coord_transform=coord_tf,
            )
            mano_wrist_pos = right_joints[0]  # MANO wrist joint (index 0)
            stored_wrist_pos = ds['right_pos'][frame_idx]  # Stored position (transl)
            obj_center = ds['obj_pos'][frame_idx]

            # Distance calculations
            dist_stored_to_obj = np.linalg.norm(stored_wrist_pos - obj_center)
            dist_mano_to_obj = np.linalg.norm(mano_wrist_pos - obj_center)
            dist_stored_to_mano = np.linalg.norm(stored_wrist_pos - mano_wrist_pos)

            print(f"\n=== HOT3D Debug RIGHT HAND (Frame {frame_idx}) ===")
            print(f"  Stored wrist_pos (transl):  {np.round(stored_wrist_pos, 4)}")
            print(f"  MANO wrist joint:           {np.round(mano_wrist_pos, 4)}")
            print(f"  Object center:              {np.round(obj_center, 4)}")
            print(f"  Distance stored->obj:       {dist_stored_to_obj:.4f} m")
            print(f"  Distance MANO_wrist->obj:   {dist_mano_to_obj:.4f} m")
            print(f"  Distance stored->MANO:      {dist_stored_to_mano:.4f} m (this is the offset!)")

            # Line from object to stored wrist position (YELLOW)
            # Shape must be (N, 2, 3) for N line segments
            meshes[f'{name}_line_stored'] = server.scene.add_line_segments(
                name=f"{name}/debug/line_to_stored_wrist",
                points=np.array([[obj_center + offset, stored_wrist_pos + offset]]),
                colors=np.array([[255, 255, 0]]),  # Yellow
                line_width=3.0,
            )

            # Line from object to MANO wrist joint (CYAN)
            meshes[f'{name}_line_mano'] = server.scene.add_line_segments(
                name=f"{name}/debug/line_to_mano_wrist",
                points=np.array([[obj_center + offset, mano_wrist_pos + offset]]),
                colors=np.array([[0, 255, 255]]),  # Cyan
                line_width=3.0,
            )

            # Line from stored to MANO wrist (RED - shows the offset)
            meshes[f'{name}_line_offset'] = server.scene.add_line_segments(
                name=f"{name}/debug/line_offset",
                points=np.array([[stored_wrist_pos + offset, mano_wrist_pos + offset]]),
                colors=np.array([[255, 0, 0]]),  # Red
                line_width=4.0,
            )

            # Add point markers
            meshes[f'{name}_point_stored'] = server.scene.add_point_cloud(
                name=f"{name}/debug/stored_wrist_point",
                points=np.array([stored_wrist_pos + offset]),
                colors=np.array([[255, 255, 0]]),  # Yellow
                point_size=0.015,
            )
            meshes[f'{name}_point_mano'] = server.scene.add_point_cloud(
                name=f"{name}/debug/mano_wrist_point",
                points=np.array([mano_wrist_pos + offset]),
                colors=np.array([[0, 255, 255]]),  # Cyan
                point_size=0.015,
            )
            meshes[f'{name}_point_obj'] = server.scene.add_point_cloud(
                name=f"{name}/debug/obj_center_point",
                points=np.array([obj_center + offset]),
                colors=np.array([[0, 255, 0]]),  # Green
                point_size=0.015,
            )

            # Labels with distances (store handles for updating)
            label_offset_z = 0.05
            meshes[f'{name}_label_stored'] = server.scene.add_label(
                name=f"{name}/debug/label_stored",
                text=f"Stored: {dist_stored_to_obj:.3f}m",
                position=tuple((stored_wrist_pos + offset + np.array([0, 0, label_offset_z])).tolist()),
            )
            meshes[f'{name}_label_mano'] = server.scene.add_label(
                name=f"{name}/debug/label_mano",
                text=f"MANO: {dist_mano_to_obj:.3f}m",
                position=tuple((mano_wrist_pos + offset + np.array([0, 0, -label_offset_z])).tolist()),
            )
            midpoint = (stored_wrist_pos + mano_wrist_pos) / 2
            meshes[f'{name}_label_offset'] = server.scene.add_label(
                name=f"{name}/debug/label_offset",
                text=f"OFFSET: {dist_stored_to_mano:.3f}m",
                position=tuple((midpoint + offset + np.array([0.05, 0, 0])).tolist()),
            )

    # GUI controls
    max_frames = max(len(ds['data']) for ds in datasets.values())
    frame_slider = server.gui.add_slider("Frame", min=0, max=max_frames-1, step=1, initial_value=0)

    # Offset toggle
    use_offset = server.gui.add_checkbox("Separate datasets", initial_value=True)

    def update_frame(idx: int):
        for name, ds in datasets.items():
            i = min(idx, len(ds['data']) - 1)
            offset = OFFSETS[name] if use_offset.value else np.zeros(3)
            coord_tf = ds.get('coord_transform')

            # Update hands
            left_verts = build_hand_vertices(
                ds['mano_l'],
                ds['left_pca'][i],
                ds['left_rot6d'][i],
                ds['left_pos'][i],
                betas=ds['mano_betas'],
                coord_transform=coord_tf,
            )
            meshes[f'{name}_left'].vertices = left_verts + offset

            right_verts = build_hand_vertices(
                ds['mano_r'],
                ds['right_pca'][i],
                ds['right_rot6d'][i],
                ds['right_pos'][i],
                betas=ds['mano_betas'],
                coord_transform=coord_tf,
            )
            meshes[f'{name}_right'].vertices = right_verts + offset

            # Update object
            if ds['obj_verts'] is not None and f'{name}_obj' in meshes:
                obj_verts = ds['obj_verts'] @ ds['obj_rot'][i].T + ds['obj_pos'][i]
                meshes[f'{name}_obj'].vertices = obj_verts + offset

            # Update HOT3D debug lines (RIGHT HAND)
            if name == 'hot3d':
                right_verts, right_joints = build_hand_vertices_and_joints(
                    ds['mano_r'],
                    ds['right_pca'][i],
                    ds['right_rot6d'][i],
                    ds['right_pos'][i],
                    betas=ds['mano_betas'],
                    coord_transform=coord_tf,
                )
                mano_wrist_pos = right_joints[0]
                stored_wrist_pos = ds['right_pos'][i]
                obj_center = ds['obj_pos'][i]

                # Update line segments (shape: N, 2, 3)
                if f'{name}_line_stored' in meshes:
                    meshes[f'{name}_line_stored'].points = np.array([[
                        obj_center + offset, stored_wrist_pos + offset
                    ]])
                if f'{name}_line_mano' in meshes:
                    meshes[f'{name}_line_mano'].points = np.array([[
                        obj_center + offset, mano_wrist_pos + offset
                    ]])
                if f'{name}_line_offset' in meshes:
                    meshes[f'{name}_line_offset'].points = np.array([[
                        stored_wrist_pos + offset, mano_wrist_pos + offset
                    ]])

                # Update point markers
                if f'{name}_point_stored' in meshes:
                    meshes[f'{name}_point_stored'].points = np.array([stored_wrist_pos + offset])
                if f'{name}_point_mano' in meshes:
                    meshes[f'{name}_point_mano'].points = np.array([mano_wrist_pos + offset])
                if f'{name}_point_obj' in meshes:
                    meshes[f'{name}_point_obj'].points = np.array([obj_center + offset])

                # Calculate distances
                dist_stored_to_obj = np.linalg.norm(stored_wrist_pos - obj_center)
                dist_mano_to_obj = np.linalg.norm(mano_wrist_pos - obj_center)
                dist_stored_to_mano = np.linalg.norm(stored_wrist_pos - mano_wrist_pos)

                # Update labels with new distances and positions
                label_offset_z = 0.05
                if f'{name}_label_stored' in meshes:
                    meshes[f'{name}_label_stored'].text = f"Stored: {dist_stored_to_obj:.3f}m"
                    meshes[f'{name}_label_stored'].position = tuple(
                        (stored_wrist_pos + offset + np.array([0, 0, label_offset_z])).tolist()
                    )
                if f'{name}_label_mano' in meshes:
                    meshes[f'{name}_label_mano'].text = f"MANO: {dist_mano_to_obj:.3f}m"
                    meshes[f'{name}_label_mano'].position = tuple(
                        (mano_wrist_pos + offset + np.array([0, 0, -label_offset_z])).tolist()
                    )
                if f'{name}_label_offset' in meshes:
                    midpoint = (stored_wrist_pos + mano_wrist_pos) / 2
                    meshes[f'{name}_label_offset'].text = f"OFFSET: {dist_stored_to_mano:.3f}m"
                    meshes[f'{name}_label_offset'].position = tuple(
                        (midpoint + offset + np.array([0.05, 0, 0])).tolist()
                    )

                # Print debug info
                print(f"\n=== HOT3D Debug RIGHT HAND (Frame {i}) ===")
                print(f"  Stored wrist_pos (transl):  {np.round(stored_wrist_pos, 4)}")
                print(f"  MANO wrist joint:           {np.round(mano_wrist_pos, 4)}")
                print(f"  Object center:              {np.round(obj_center, 4)}")
                print(f"  Distance stored->obj:       {dist_stored_to_obj:.4f} m")
                print(f"  Distance MANO_wrist->obj:   {dist_mano_to_obj:.4f} m")
                print(f"  Distance stored->MANO:      {dist_stored_to_mano:.4f} m (OFFSET)")

        # Print frame info
        print(f"\n[Frame {idx}]")
        for name, ds in datasets.items():
            i = min(idx, len(ds['data']) - 1)
            euler = R.from_matrix(ds['obj_rot'][i]).as_euler('xyz', degrees=True)
            print(f"  {name}: obj_pos={ds['obj_pos'][i].round(3)}, obj_rot={np.round(euler, 1)}")

    @frame_slider.on_update
    def _(_):
        update_frame(int(frame_slider.value))

    @use_offset.on_update
    def _(_):
        update_frame(int(frame_slider.value))

    print("\nControls:")
    print("  - Frame slider: navigate through frames")
    print("  - 'Separate datasets' checkbox: toggle offset between datasets")

    # Keep server running
    import time
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare coordinate systems across datasets")
    parser.add_argument("--grab_seq", type=str, default="000000", help="GRAB sequence ID")
    parser.add_argument("--egodex_seq", type=str, default="add_remove_lid/0", help="EgoDex sequence (e.g., 'add_remove_lid/0')")
    parser.add_argument("--hot3d_seq", type=str, default="P0001_4bf4e21a_aria_small_000", help="HOT3D sequence ID")
    parser.add_argument("--grab_root", type=str, default="dataset/GRAB_HANDS", help="GRAB data root")
    parser.add_argument("--egodex_root", type=str, default="dataset/EGODEX_HANDS", help="EgoDex data root")
    parser.add_argument("--hot3d_root", type=str, default="dataset/HOT3D_HANDS", help="HOT3D data root")
    parser.add_argument("--assets_root", type=str, default="assets", help="Assets root")
    parser.add_argument("--mano_root", type=str, default="../aitviewer/data/smplx", help="MANO model root")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=8080, help="Server port")

    args = parser.parse_args()
    main(args)
