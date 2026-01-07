#!/usr/bin/env python3
"""
Generate anchor positions for existing HOT3D preprocessed data.

This script computes anchor positions (object position at transition frame)
for all existing interactions in the HOT3D dataset. The anchors are needed
for aligning scene point clouds with motion data.

Usage:
    python prepare/generate_anchors.py

The anchors are saved to: dataset/HOT3D_HANDS/anchors/{seq_id}.npy
"""

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from tqdm import tqdm

# Add hot3d to path
HOT3D_PATH = Path('/home/huajianzeng/project/scene/reference_project/hot3d/hot3d')
sys.path.insert(0, str(HOT3D_PATH))

try:
    from dataset_api import Hot3dDataProvider
    from data_loaders.loader_object_library import load_object_library
    from data_loaders.mano_layer import MANOHandModel
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
except ImportError as e:
    print(f"[ERROR] Failed to import hot3d modules: {e}")
    sys.exit(1)


# Coordinate transformation: rotate world coordinates 90 degrees clockwise around Z axis
COORD_TRANSFORM = np.array([
    [ 0,  -1,  0],
    [1,  0,  0],
    [ 0,  0,  1]
], dtype=np.float32)


def transform_position(pos: np.ndarray) -> np.ndarray:
    """Transform position by the coordinate transformation matrix."""
    if pos.ndim == 1:
        return COORD_TRANSFORM @ pos
    return pos @ COORD_TRANSFORM.T


def get_object_pose_at_timestamp(
    data_provider,
    object_id: str,
    timestamp_ns: int,
) -> Optional[np.ndarray]:
    """Get object position at a given timestamp (transformed coordinates)."""
    pose_provider = data_provider.object_pose_data_provider
    coll_dt = pose_provider.get_pose_at_timestamp(
        timestamp_ns=timestamp_ns,
        time_query_options=TimeQueryOptions.CLOSEST,
        time_domain=TimeDomain.TIME_CODE
    )

    if coll_dt is None:
        return None

    coll = coll_dt.pose3d_collection
    if object_id not in coll.poses:
        return None

    se3 = coll.poses[object_id].T_world_object
    if se3 is None:
        return None

    position = np.asarray(se3.translation()).reshape(-1).astype(np.float32)
    position = transform_position(position)

    return position


def compute_anchor_for_interaction(
    interaction: Dict,
    data_provider,
    source_fps: float = 30.0,
    target_fps: float = 20.0,
) -> Optional[np.ndarray]:
    """Compute anchor position for an interaction."""
    object_id = interaction['object_id']
    start_ts = interaction['start_timestamp_ns']
    end_ts = interaction['end_timestamp_ns']
    transition_sec = interaction['transition_sec']
    start_sec = interaction['start_sec']

    device_provider = data_provider.device_data_provider
    all_timestamps = device_provider.get_sequence_timestamps()

    valid_ts = [ts for ts in all_timestamps if start_ts <= ts <= end_ts]

    step = max(1, int(round(source_fps / target_fps)))
    valid_ts = valid_ts[::step]

    if len(valid_ts) < 2:
        return None

    transition_offset_sec = transition_sec - start_sec
    transition_ts = start_ts + int(transition_offset_sec * 1e9)
    transition_idx = np.searchsorted(valid_ts, transition_ts)
    transition_idx = max(1, min(transition_idx, len(valid_ts) - 1))

    # Get object position at transition frame
    anchor = get_object_pose_at_timestamp(data_provider, object_id, valid_ts[transition_idx])

    if anchor is None:
        # Try to find nearest valid object position
        for offset in range(1, len(valid_ts)):
            for sign in [1, -1]:
                idx = transition_idx + sign * offset
                if 0 <= idx < len(valid_ts):
                    anchor = get_object_pose_at_timestamp(data_provider, object_id, valid_ts[idx])
                    if anchor is not None:
                        return anchor

    return anchor


def main():
    # Configuration
    raw_root = Path("/mnt/ssd/DataSpace/Public/hot3d_data")
    annotation_root = Path("/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed")
    out_root = Path("dataset/HOT3D_HANDS")
    assets_dir = Path("/mnt/ssd/DataSpace/Public/hot3d_data/assets")
    mano_root = Path("../aitviewer/data/smplx/mano")

    anchors_dir = out_root / 'anchors'
    anchors_dir.mkdir(parents=True, exist_ok=True)

    # Load existing processed files to know which anchors to generate
    full_dir = out_root / 'diffh2o_representation_full'
    existing_files = list(full_dir.glob('*.npy'))
    print(f"Found {len(existing_files)} existing motion files")

    # Group by sequence
    seq_to_interactions = {}
    for f in existing_files:
        # Parse: P0001_10a27bf7_cellphone_000.npy
        parts = f.stem.split('_')
        seq_name = f"{parts[0]}_{parts[1]}"
        if seq_name not in seq_to_interactions:
            seq_to_interactions[seq_name] = []
        seq_to_interactions[seq_name].append(f.stem)

    print(f"Found {len(seq_to_interactions)} sequences")

    # Load object library and MANO model
    print("Loading object library...")
    object_library = load_object_library(str(assets_dir))

    print("Loading MANO model...")
    mano_hand_model = MANOHandModel(str(mano_root.resolve()), joint_mapper=None)

    # Process each sequence
    total_generated = 0
    total_failed = 0

    for seq_name, interaction_ids in tqdm(seq_to_interactions.items(), desc="Processing sequences"):
        raw_path = raw_root / seq_name
        ann_path = annotation_root / seq_name

        if not raw_path.exists() or not ann_path.exists():
            print(f"[WARN] Missing data for {seq_name}")
            total_failed += len(interaction_ids)
            continue

        # Load annotations
        annotations_dir = ann_path / 'annotations'
        json_files = list(annotations_dir.glob('*.json'))
        if not json_files:
            print(f"[WARN] No annotations for {seq_name}")
            total_failed += len(interaction_ids)
            continue

        with open(json_files[0], 'r') as f:
            annotations = json.load(f)
        interactions = annotations.get('interactions', [])

        # Create interaction lookup
        interaction_lookup = {inter['interaction_id']: inter for inter in interactions}

        # Initialize data provider
        try:
            data_provider = Hot3dDataProvider(
                sequence_folder=str(raw_path),
                object_library=object_library,
                mano_hand_model=mano_hand_model,
                fail_on_missing_data=False,
            )
        except Exception as e:
            print(f"[ERROR] Failed to create data provider for {seq_name}: {e}")
            total_failed += len(interaction_ids)
            continue

        # Process each interaction
        for seq_id in interaction_ids:
            anchor_path = anchors_dir / f'{seq_id}.npy'
            if anchor_path.exists():
                total_generated += 1
                continue

            # Parse interaction_id from seq_id
            # seq_id format: P0001_10a27bf7_cellphone_000
            parts = seq_id.split('_')
            # interaction_id is: cellphone_000
            interaction_id = '_'.join(parts[2:])

            if interaction_id not in interaction_lookup:
                print(f"[WARN] Interaction {interaction_id} not found in annotations for {seq_name}")
                total_failed += 1
                continue

            interaction = interaction_lookup[interaction_id]

            try:
                anchor = compute_anchor_for_interaction(interaction, data_provider)
                if anchor is not None:
                    np.save(anchor_path, anchor)
                    total_generated += 1
                else:
                    print(f"[WARN] Could not compute anchor for {seq_id}")
                    total_failed += 1
            except Exception as e:
                print(f"[ERROR] Failed to compute anchor for {seq_id}: {e}")
                total_failed += 1

    print(f"\nDone!")
    print(f"  Generated: {total_generated}")
    print(f"  Failed: {total_failed}")


if __name__ == "__main__":
    main()
