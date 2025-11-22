# EgoDex Dataset Guide

This document summarizes the EgoDex dataset shipped in `ml-egodex/` and how to work with it using the provided utilities.

## What is EgoDex?
- Large-scale egocentric dexterous manipulation dataset captured on Apple Vision Pro.
- ~829 hours of 1080p, 30 Hz video with paired skeletal pose and language annotations across 194 tasks.
- Train/test split plus an extra split collected after the benchmark freeze.

## Getting the Data
Download the zips you need (test is the smallest to start):
- Train parts 1–5 (`part1.zip` … `part5.zip`), Test (`test.zip`), Extra (`extra.zip`).
- Each zip unpacks to task folders containing paired MP4/HDF5 files with matching indices.

Example:
```bash
curl "https://ml-site.cdn-apple.com/datasets/egodex/test.zip" -o test.zip
unzip test.zip
```

## Directory Layout
```
part1/
  task_name/
    0.mp4
    0.hdf5
    1.mp4
    1.hdf5
    ...
```
MP4 duration (T seconds) ↔ HDF5 length N=30·T frames.

## HDF5 Structure (per episode)
- `camera/intrinsic` — 3×3 camera intrinsics (same for all files).
- `transforms/*` — SE(3) poses (N×4×4) for camera and all joints (hands, fingers, arms, spine, neck, etc.) in the ARKit world frame.
- `confidences/*` — optional scalar confidences (N,) for corresponding joints.
- Attributes: `llm_description` (and optionally `llm_description2` with selector `which_llm_description` for reversible tasks), plus `llm_type`.

**Frames of reference:** all transforms are expressed in the ARKit origin frame. Use `utils.data_utils.convert_to_camera_frame(tfs, cam_ext)` to move poses into the camera frame when needed.

## Python Environment
```bash
conda create -n egodex python=3.11
conda activate egodex
conda install -c conda-forge ffmpeg=7.1.1
pip install -r ml-egodex/requirements.txt
```

## Loading Data with `SimpleDataset`
`ml-egodex/simple_dataset.py` offers a minimal PyTorch dataset that pairs frames and annotations.

Key behavior:
- Discovers all `*.hdf5` under a root via `utils.data_utils.index_episodes`.
- Returns a single frame by global index: `(tfs, cam_ext, cam_int, img, lang_instruct, confs)`.
- `query_tfs` limits which joint transforms are loaded (default is both wrists; see `utils/skeleton_tfs.py` for names).
- Images are decoded per frame with `torchcodec.VideoDecoder`.

Example usage:
```python
from ml-egodex.simple_dataset import SimpleDataset
from ml-egodex.utils.data_utils import convert_to_camera_frame
from ml-egodex.utils.skeleton_tfs import WRISTS

ds = SimpleDataset("/path/to/egodex/test", query_tfs=WRISTS)
tfs, cam_ext, cam_int, img, lang, confs = ds[0]
tfs_cam = convert_to_camera_frame(tfs, cam_ext)  # poses in camera frame
```

## Visualization Tools
- `ml-egodex/visualize_2d.py` — projects selected joints into RGB frames and writes a video.
  ```bash
  python ml-egodex/visualize_2d.py --data_dir /path/to/egodex/test --num_episodes 1 --output_mp4 reprojection.mp4
  ```
- `ml-egodex/visualize_3d.py` — animates 3D joint positions with Plotly.
  ```bash
  python ml-egodex/visualize_3d.py --file /path/to/egodex/test/some_task/0.hdf5
  ```
Joint groupings (hands, arms, etc.) are enumerated in `ml-egodex/utils/skeleton_tfs.py`.

## Evaluating Predictions
`ml-egodex/compute_metrics.py` implements the best-of-K distance benchmark from the paper.
- Call `evaluate_distance(gt_actions, gt_padding, pred_actions, best_k=[1,5,10])`.
- Expects action dim 48 (positions + rotations); it measures Euclidean distances over 12 tracked keypoints and reports average/final errors for each k.

## Tips
- Intrinsics are constant; `utils.data_utils.get_camera_intrinsics()` provides the same matrix without opening a file.
- When sampling multiple frames per clip, slice ranges directly from HDF5 (e.g., `root['/transforms/joint'][start:start+chunk]`).
- Check `root.attrs['which_llm_description']` when `llm_type` is `reversible` to pick the right language description.

## Preprocessing for DiffH2O (EgoDex → GRAB-style layout)
- Script: `prepare/preprocess_egodex.py` (example defaults to `/mnt/ssd/egodex/test` and processes one file).
- It mirrors the GRAB pipeline: downsample to `--target_fps` (default 20), detect transition via wrist-speed minima (0.5 s window after a motion threshold), anchor positions at the transition frame, interpolate the grasp stage to 50 frames, and write `diffh2o_representation_full/grasp/interaction` plus `separating_idcs.npy`.
- Unavailable GRAB fields (MANO PCA, contacts, object pose) are zero/identity-filled; wrist rotations come from ARKit transforms.
- Example:
  ```bash
  python prepare/preprocess_egodex.py \
    --data_root /mnt/ssd/egodex/test \
    --out_root dataset/EGODEX_HANDS \
    --max_sequences 1  # set 0 to process all
  ```

## Visualizing preprocessed EgoDex
- Script: `prepare/visualize_egodex.py` renders 3D wrist trajectories (and object if present) for full/grasp/interaction splits.
- Example:
  ```bash
  python prepare/visualize_egodex.py \
    --seq dataset/EGODEX_HANDS/diffh2o_representation_full/<seq_id>.npy \
    --grasp_len 50 \
    --max_frames 200
  ```
- Add a 2D transition frame overlay (requires raw EgoDex HDF5/MP4):
  ```bash
  python prepare/visualize_egodex.py \
    --seq dataset/EGODEX_HANDS/diffh2o_representation_full/<seq_id>.npy \
    --data_root /mnt/ssd/egodex/test \  # uses SimpleDataset to load raw episode, no manual hdf5 path
    --transition_idx 49 \               # omit to default to grasp_len-1
    --save figs/egodex_vis.png
  ```
  If `--data_root` is omitted, only the 3D plots are produced; provide it to also save `_transition` PNG.
