#!/usr/bin/env python3
"""
Visualize a GRAB DiffH2O representation with hand meshes, the object mesh,
and world/object coordinate frames overlaid.

Controls (Open3D window):
- A / D : previous / next frame
- R     : reset to the first frame
- Q or ESC : close
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import open3d as o3d
import smplx
import torch
import trimesh
from pytorch3d.transforms import rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R

from visualize.vis_utils import GENDER_MAP

torch.set_grad_enabled(False)


def load_name_map(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with path.open("r") as f:
        for line in f:
            seq_id, name = line.strip().split(",", 1)
            mapping[seq_id] = name
    return mapping


def parse_seq_info(seq_id: str, mapping: Dict[str, str]) -> Tuple[str, str, str]:
    if seq_id not in mapping:
        raise KeyError(f"Sequence id {seq_id} not found in the mapping file")
    seq_name = mapping[seq_id]
    parts = seq_name.split("_")
    subject = parts[0]
    obj_name = parts[1]
    return seq_name, subject, obj_name


def make_mano(model_path: Path, is_rhand: bool, template: np.ndarray, num_pca: int):
    layer = smplx.create(
        model_path,
        model_type="mano",
        is_rhand=is_rhand,
        use_pca=True,
        num_pca_comps=num_pca,
        flat_hand_mean=True,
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


def make_mesh(vertices: np.ndarray, faces: np.ndarray, color):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.compute_vertex_normals()
    if color is not None:
        mesh.paint_uniform_color(color)
    return mesh


def build_hand_vertices(
    layer: smplx.MANO,
    base_joint: np.ndarray,
    pca_pose: np.ndarray,
    global_rot6d: np.ndarray,
    wrist_pos: np.ndarray,
):
    rot_mat = rotation_6d_to_matrix(
        torch.tensor(global_rot6d, dtype=torch.float32).view(1, 6)
    )[0].numpy()
    rot_vec = R.from_matrix(rot_mat).as_rotvec().astype(np.float32)
    transl = (wrist_pos - base_joint).astype(np.float32)
    output = layer(
        hand_pose=torch.tensor(pca_pose, dtype=torch.float32).view(1, -1),
        global_orient=torch.tensor(rot_vec, dtype=torch.float32).view(1, 3),
        transl=torch.tensor(transl, dtype=torch.float32).view(1, 3),
    )
    return output.vertices[0].detach().cpu().numpy()


def main(args: argparse.Namespace):
    data_root = Path(args.data_root)
    seq_root = data_root / args.data_repr

    seq_path = Path(args.seq_path)
    if not seq_path.suffix:
        seq_path = seq_root / f"{seq_path.name}.npy"
    if not seq_path.exists():
        raise FileNotFoundError(f"Cannot find sequence file: {seq_path}")

    mapping = load_name_map(Path(args.file_names))
    seq_id = seq_path.stem
    seq_name, subject, obj_name = parse_seq_info(seq_id, mapping)

    data = np.load(seq_path)
    if data.shape[1] != 117:
        raise ValueError(f"Expected 117 features, got {data.shape[1]} in {seq_path}")

    left_pos = data[:, :3]
    right_pos = data[:, 3:6]
    left_pca = data[:, 6:30]
    right_pca = data[:, 36:60]
    left_rot6d = data[:, 30:36]
    right_rot6d = data[:, 60:66]
    obj_pos = data[:, 108:111]
    obj_rot = (
        rotation_6d_to_matrix(torch.tensor(data[:, 111:], dtype=torch.float32))
        .cpu()
        .numpy()
    )

    assets_root = Path(args.assets_root)
    obj_mesh_path = assets_root / "contact_meshes" / f"{obj_name}.ply"
    if not obj_mesh_path.exists():
        raise FileNotFoundError(f"Object mesh not found at {obj_mesh_path}")
    obj_tm = trimesh.load(obj_mesh_path, process=False)
    obj_base_vertices = np.asarray(obj_tm.vertices)
    obj_faces = np.asarray(obj_tm.faces, dtype=np.int32)

    gender = GENDER_MAP.get(subject, "neutral")
    left_template = trimesh.load(
        assets_root / gender / f"{subject}_lhand.ply", process=False
    ).vertices
    right_template = trimesh.load(
        assets_root / gender / f"{subject}_rhand.ply", process=False
    ).vertices

    mano_root = Path(args.mano_root)
    mano_l, base_joint_l, faces_l = make_mano(
        mano_root, is_rhand=False, template=left_template, num_pca=left_pca.shape[1]
    )
    mano_r, base_joint_r, faces_r = make_mano(
        mano_root, is_rhand=True, template=right_template, num_pca=right_pca.shape[1]
    )

    start_idx = min(max(args.frame, 0), len(data) - 1)

    left_mesh = make_mesh(
        build_hand_vertices(
            mano_l, base_joint_l, left_pca[start_idx], left_rot6d[start_idx], left_pos[start_idx]
        ),
        faces_l,
        color=[0.86, 0.47, 0.47],
    )
    right_mesh = make_mesh(
        build_hand_vertices(
            mano_r,
            base_joint_r,
            right_pca[start_idx],
            right_rot6d[start_idx],
            right_pos[start_idx],
        ),
        faces_r,
        color=[0.47, 0.47, 0.86],
    )

    obj_mesh = make_mesh(
        obj_base_vertices @ obj_rot[start_idx] + obj_pos[start_idx],
        obj_faces,
        color=[0.66, 0.73, 0.62],
    )

    axis_template = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=args.axis_size
    )
    axis_base_vertices = np.asarray(axis_template.vertices)
    axis_triangles = np.asarray(axis_template.triangles)
    world_axis = make_mesh(axis_base_vertices, axis_triangles, color=None)
    obj_axis = make_mesh(
        axis_base_vertices @ obj_rot[start_idx] + obj_pos[start_idx],
        axis_triangles,
        color=None,
    )

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"{seq_id}: {seq_name}", width=1280, height=960)
    vis.add_geometry(left_mesh)
    vis.add_geometry(right_mesh)
    vis.add_geometry(obj_mesh)
    vis.add_geometry(world_axis)
    vis.add_geometry(obj_axis)

    state = {"idx": start_idx}

    def log_frame(idx: int):
        euler = R.from_matrix(obj_rot[idx]).as_euler("xyz", degrees=True)
        print(
            f"[Frame {idx+1}/{len(data)}] "
            f"left {left_pos[idx].round(3)}, right {right_pos[idx].round(3)}, "
            f"obj {obj_pos[idx].round(3)}, obj_rot_xyz(deg) {np.round(euler, 1)}"
        )

    def update(idx: int):
        state["idx"] = idx % len(data)
        i = state["idx"]
        l_verts = build_hand_vertices(
            mano_l, base_joint_l, left_pca[i], left_rot6d[i], left_pos[i]
        )
        r_verts = build_hand_vertices(
            mano_r, base_joint_r, right_pca[i], right_rot6d[i], right_pos[i]
        )
        obj_verts = obj_base_vertices @ obj_rot[i] + obj_pos[i]
        obj_axis_verts = axis_base_vertices @ obj_rot[i] + obj_pos[i]

        left_mesh.vertices = o3d.utility.Vector3dVector(l_verts)
        right_mesh.vertices = o3d.utility.Vector3dVector(r_verts)
        obj_mesh.vertices = o3d.utility.Vector3dVector(obj_verts)
        obj_axis.vertices = o3d.utility.Vector3dVector(obj_axis_verts)

        left_mesh.compute_vertex_normals()
        right_mesh.compute_vertex_normals()
        obj_mesh.compute_vertex_normals()
        obj_axis.compute_vertex_normals()

        vis.update_geometry(left_mesh)
        vis.update_geometry(right_mesh)
        vis.update_geometry(obj_mesh)
        vis.update_geometry(obj_axis)
        vis.poll_events()
        vis.update_renderer()
        log_frame(i)
        return False

    def step(delta: int):
        return update((state["idx"] + delta) % len(data))

    vis.register_key_callback(ord("D"), lambda v: step(+1))
    vis.register_key_callback(ord("A"), lambda v: step(-1))
    vis.register_key_callback(ord("R"), lambda v: update(0))
    vis.register_key_callback(256, lambda v: v.close())  # ESC
    vis.register_key_callback(ord("Q"), lambda v: v.close())

    log_frame(start_idx)
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize a GRAB representation frame-by-frame."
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
        default="dataset/GRAB_HANDS",
        help="Root folder containing the representation subfolder.",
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
        help="Mapping file from sequence id to GRAB sequence name.",
    )
    parser.add_argument(
        "--assets_root",
        type=str,
        default="assets",
        help="Root directory containing contact meshes and subject templates.",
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

    main(parser.parse_args())
