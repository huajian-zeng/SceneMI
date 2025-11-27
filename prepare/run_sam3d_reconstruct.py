#!/usr/bin/env python3
"""
Run SAM-3D Objects on an EgoDex frame + mask to generate a mesh.

Default behavior matches run_sam3_seg.py (first frame). Pass --use_transition_frame to
use the transition frame stored in the meta JSON (legacy behavior).

Example:
  python prepare/run_sam3d_reconstruct.py \
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --mask dataset/EGODEX_HANDS/transition_frames/basic_pick_place_0_mask.png \
    --config prepare/sam-3d-objects/checkpoints/hf/pipeline.yaml \
    --out_dir dataset/EGODEX_HANDS/meshes
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

try:
    import cv2  # type: ignore
except ImportError as exc:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore
    _cv2_err = exc
else:
    _cv2_err = None

torch.set_grad_enabled(False)

ROOT = Path(__file__).resolve().parents[1]
SAM3D_ROOT = ROOT / "prepare" / "sam-3d-objects"
SAM3D_NOTEBOOK = SAM3D_ROOT / "notebook"

# Add SAM-3D paths for local imports (no pip install required)
for _p in (SAM3D_ROOT, SAM3D_NOTEBOOK):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

try:
    from inference import Inference, make_scene  # type: ignore
except Exception as exc:  # pragma: no cover - import guard
    Inference = None  # type: ignore
    make_scene = None  # type: ignore
    _sam3d_err = exc
else:
    _sam3d_err = None


def load_meta(meta_path: Path) -> dict:
    with meta_path.open("r") as f:
        return json.load(f)


def load_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
    if cv2 is None:  # pragma: no cover
        raise ImportError(f"OpenCV not installed: {_cv2_err}")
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


def load_mask(mask_path: Path, target_hw: Tuple[int, int]) -> np.ndarray:
    if cv2 is None:  # pragma: no cover
        raise ImportError(f"OpenCV not installed: {_cv2_err}")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask {mask_path}")
    if mask.ndim == 3:
        # prefer alpha channel if present, otherwise last channel
        mask = mask[..., -1]
    mask = (mask > 0).astype(np.uint8)
    h, w = target_hw
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def run_sam3d(
    image_rgb: np.ndarray, mask: np.ndarray, config_path: Path, seed: Optional[int] = None
):
    if Inference is None:  # pragma: no cover
        raise ImportError(f"SAM-3D not available: {_sam3d_err}")
    if not config_path.exists():
        raise FileNotFoundError(f"SAM-3D config not found: {config_path}")

    infer = Inference(str(config_path), compile=False)
    out = infer(image_rgb, mask, seed=seed)
    return out


def extract_transform(outputs: dict) -> dict:
    """
    Pull the translation / rotation / scale values from the SAM-3D output and
    convert them to plain Python lists for JSON serialization.
    """
    transform = {}
    for key in ("translation", "rotation", "scale"):
        if key not in outputs:
            continue
        val = outputs[key]
        if isinstance(val, torch.Tensor):
            val = val.detach().cpu()
        try:
            val_list = val.tolist()
        except Exception:
            continue
        # squeeze leading singleton dimension (e.g., [[x, y, z]] -> [x, y, z])
        if isinstance(val_list, list) and len(val_list) == 1 and isinstance(val_list[0], (list, tuple)):
            val_list = val_list[0]
        transform[key] = val_list
    return transform


def save_transform_json(transform: dict, out_path: Path, extra_meta: Optional[dict] = None) -> None:
    if not transform:
        print("[WARN] No transform data found; skipping JSON export")
        return
    payload = {"transform": transform}
    if extra_meta:
        payload.update(extra_meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="ascii") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved transform JSON to {out_path}")


def main(args: argparse.Namespace) -> None:
    meta_path = Path(args.meta_json)
    meta = load_meta(meta_path)
    seq_id = meta_path.stem

    h5_path = Path(meta.get("hdf5_path", ""))
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 path missing or invalid in meta: {h5_path}")
    mp4_path = h5_path.with_suffix(".mp4")
    if not mp4_path.exists():
        raise FileNotFoundError(f"Paired MP4 not found: {mp4_path}")

    if args.use_transition_frame:
        frame_idx = meta.get("transition_frame_idx")
        if frame_idx is None:
            step = int(meta.get("downsample_step", 1))
            frame_idx = int(meta.get("transition_idx", 0) * step)
    elif args.frame_idx is not None:
        frame_idx = args.frame_idx
    else:
        frame_idx = 0

    frame_bgr = load_frame(mp4_path, frame_idx)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) if cv2 is not None else frame_bgr[..., ::-1]

    mask_path = Path(args.mask) if args.mask else Path(args.out_dir) / f"{seq_id}_mask.png"
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    mask = load_mask(mask_path, target_hw=frame_rgb.shape[:2])

    outputs = run_sam3d(frame_rgb, mask, Path(args.config), seed=args.seed)
    transform_data = extract_transform(outputs)
    scene_gs = None
    if "gaussian" in outputs:
        if make_scene is None:  # pragma: no cover
            raise ImportError(f"SAM-3D not available: {_sam3d_err}")
        # Apply pose/scale transforms to the gaussian the same way as the notebooks.
        scene_gs = make_scene(outputs)
        outputs["scene_gs"] = scene_gs

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = out_dir / f"{seq_id}.glb"
    ply_path = out_dir / f"{seq_id}_gs.ply"
    transform_path = Path(args.transform_json) if args.transform_json else out_dir / f"{seq_id}_transform.json"

    if transform_data:
        extra_meta = {"seq_id": seq_id, "meta_json": str(meta_path)}
        if frame_idx is not None:
            extra_meta["frame_idx"] = int(frame_idx)
        save_transform_json(transform_data, transform_path, extra_meta=extra_meta)

    glb_obj = outputs.get("glb", None)
    if glb_obj is not None and hasattr(glb_obj, "export"):
        glb_obj.export(str(glb_path))
        print(f"Saved GLB mesh to {glb_path}")

    if args.save_gaussian:
        gs_to_save = scene_gs or outputs.get("gs")
        if gs_to_save is None:
            print("[WARN] Gaussian splat missing; skipping export")
        else:
            gs_to_save.save_ply(str(ply_path))
            print(f"Saved Gaussian splat to {ply_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SAM-3D Objects on EgoDex transition frame + mask.")
    parser.add_argument(
        "--meta_json",
        type=str,
        required=True,
        help="Path to separating_idcs JSON (e.g., dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json)",
    )
    parser.add_argument(
        "--mask",
        type=str,
        default="",
        help="Path to binary mask PNG. If empty, defaults to <out_dir>/<seq_id>_mask.png.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to SAM-3D pipeline.yaml (e.g., prepare/sam-3d-objects/checkpoints/hf/pipeline.yaml)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="dataset/EGODEX_HANDS/meshes",
        help="Directory to save mesh outputs.",
    )
    parser.add_argument(
        "--transform_json",
        type=str,
        default="",
        help="Optional path to save the layout transformation as JSON (translation/rotation/scale). Defaults to <out_dir>/<seq_id>_transform.json.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for SAM-3D.")
    parser.add_argument(
        "--save_gaussian",
        action="store_true",
        help="Also save Gaussian splat as <seq_id>_gs.ply if available.",
    )
    parser.add_argument(
        "--frame_idx",
        type=int,
        default=None,
        help="Explicit frame index into the source MP4; defaults to 0 (first frame).",
    )
    parser.add_argument(
        "--use_transition_frame",
        action="store_true",
        help="Use transition frame from meta instead of the first frame (legacy behavior).",
    )
    main(parser.parse_args())
