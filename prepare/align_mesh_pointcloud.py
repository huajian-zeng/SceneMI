#!/usr/bin/env python3
"""
Rigid ICP alignment between a world-frame mesh and a world-frame partial point cloud.

Example (matches current EgoDex assets):
  python prepare/align_mesh_pointcloud.py \
    --mesh dataset/EGODEX_HANDS/meshes_pointmap/basic_pick_place_0_mesh_world.ply \
    --pcd dataset/EGODEX_HANDS/depthanything/basic_pick_place_0_pc_world_all.ply \
    --out_mesh dataset/EGODEX_HANDS/meshes_pointmap/basic_pick_place_0_mesh_world_aligned.ply \
    --out_json dataset/EGODEX_HANDS/meshes_pointmap/basic_pick_place_0_icp_transform.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import open3d as o3d


def _load_mesh_as_pcd(mesh_path: Path, sample_points: int) -> o3d.geometry.PointCloud:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise ValueError(f"Mesh is empty: {mesh_path}")
    mesh.compute_vertex_normals()
    if sample_points > 0:
        pcd = mesh.sample_points_uniformly(number_of_points=sample_points)
    else:
        pcd = mesh.sample_points_poisson_disk(number_of_points=200000)
    return pcd


def _load_pcd(pcd_path: Path) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    if pcd.is_empty():
        raise ValueError(f"Point cloud is empty: {pcd_path}")
    return pcd


def _preprocess_pcd(
    pcd: o3d.geometry.PointCloud, voxel_size: float, std_ratio: float, nb_neighbors: int
) -> o3d.geometry.PointCloud:
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    if nb_neighbors > 0:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    radius = voxel_size * 2 if voxel_size > 0 else 0.02
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
    )
    return pcd


def _initial_transform_from_centroid(
    src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud
) -> np.ndarray:
    src_center = np.asarray(src.get_center())
    tgt_center = np.asarray(tgt.get_center())
    tfm = np.eye(4, dtype=np.float64)
    tfm[:3, 3] = tgt_center - src_center
    return tfm


def run_icp(
    src: o3d.geometry.PointCloud,
    tgt: o3d.geometry.PointCloud,
    max_corr: float,
    init: np.ndarray,
    max_iter: int,
) -> Tuple[np.ndarray, float, float]:
    icp = o3d.pipelines.registration.registration_icp(
        src,
        tgt,
        max_corr,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter),
    )
    return icp.transformation, icp.fitness, icp.inlier_rmse


def save_transform_json(out_path: Path, transform: np.ndarray, meta: dict | None = None) -> None:
    payload = {"transform": transform.tolist()}
    if meta:
        payload.update(meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="ascii") as f:
        json.dump(payload, f, indent=2)


def main(args: argparse.Namespace) -> None:
    mesh_path = Path(args.mesh)
    pcd_path = Path(args.pcd)
    out_mesh_path = Path(args.out_mesh)
    out_json_path = (
        Path(args.out_json)
        if args.out_json
        else out_mesh_path.with_name(out_mesh_path.stem + "_icp.json")
    )

    src_pcd = _load_mesh_as_pcd(mesh_path, sample_points=args.sample_mesh_points)
    tgt_pcd = _load_pcd(pcd_path)

    src_pcd = _preprocess_pcd(src_pcd, args.voxel_size, args.std_ratio, args.nb_neighbors)
    tgt_pcd = _preprocess_pcd(tgt_pcd, args.voxel_size, args.std_ratio, args.nb_neighbors)

    if args.use_centroid_init:
        init = _initial_transform_from_centroid(src_pcd, tgt_pcd)
    else:
        init = np.eye(4, dtype=np.float64)

    transform, fitness, rmse = run_icp(
        src_pcd, tgt_pcd, max_corr=args.max_corr, init=init, max_iter=args.max_iter
    )

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.transform(transform)
    out_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out_mesh_path), mesh)

    save_transform_json(
        out_json_path,
        transform,
        meta={
            "mesh_input": str(mesh_path),
            "pcd_input": str(pcd_path),
            "fitness": fitness,
            "rmse": rmse,
            "voxel_size": args.voxel_size,
            "max_corr": args.max_corr,
            "max_iter": args.max_iter,
        },
    )

    print(f"ICP done. Fitness={fitness:.4f}, RMSE={rmse:.4f}")
    print(f"Aligned mesh saved to {out_mesh_path}")
    print(f"Transform JSON saved to {out_json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align a world-frame mesh to a world-frame partial point cloud (rigid ICP).")
    parser.add_argument("--mesh", required=True, help="Input mesh .ply (world frame).")
    parser.add_argument("--pcd", required=True, help="Input point cloud .ply (world frame).")
    parser.add_argument(
        "--out_mesh",
        required=True,
        help="Output aligned mesh .ply (world frame).",
    )
    parser.add_argument(
        "--out_json",
        default="",
        help="Optional JSON to save 4x4 transform and metrics (defaults to <out_mesh>_icp.json).",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.005,
        help="Voxel size for downsampling (meters).",
    )
    parser.add_argument(
        "--nb_neighbors",
        type=int,
        default=20,
        help="Neighbors for statistical outlier removal (0 to disable).",
    )
    parser.add_argument(
        "--std_ratio",
        type=float,
        default=2.0,
        help="Std ratio for statistical outlier removal.",
    )
    parser.add_argument(
        "--max_corr",
        type=float,
        default=0.02,
        help="Max correspondence distance for ICP (meters).",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=100,
        help="Maximum ICP iterations.",
    )
    parser.add_argument(
        "--sample_mesh_points",
        type=int,
        default=200000,
        help="Number of points sampled from mesh for ICP.",
    )
    parser.add_argument(
        "--use_centroid_init",
        action="store_true",
        help="Use centroid translation as ICP initialization (rigid, no scale).",
    )
    main(parser.parse_args())
