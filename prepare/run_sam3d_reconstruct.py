#!/usr/bin/env python3
"""
Run SAM-3D Objects on an EgoDex frame + mask to generate a mesh.

Default behavior matches run_sam3_seg.py (first frame). Pass --use_transition_frame to
use the transition frame stored in the meta JSON (legacy behavior).
Optionally supply a dense pointmap (HxWx3 .npy) from run_depthanything_pointcloud.py
with --save_pointmaps to bypass SAM-3D's internal pointmap inference.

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


def apply_make_scene_transform_to_verts(
    verts: np.ndarray, rotation, translation, scale
) -> Optional[np.ndarray]:
    """
    Mimic make_scene() pose application for meshes: scale -> rotate (quat) -> translate.
    """
    try:
        from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
        from pytorch3d.transforms import quaternion_to_matrix
    except Exception as exc:  # pragma: no cover - optional dep guard
        print(f"[WARN] Missing transforms for mesh export: {exc}")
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


def load_meta(meta_path: Path) -> dict:
    with meta_path.open("r") as f:
        return json.load(f)


def resolve_seq_name(meta: dict, meta_path: Path, override: str = "") -> str:
    candidates = [
        override,
        meta.get("sequence_name"),
        meta.get("sequence"),
        meta.get("seq_name"),
        meta.get("seq_id"),
    ]
    for cand in candidates:
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return meta_path.stem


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


def load_pointmap(pointmap_path: Path) -> torch.Tensor:
    """
    Load a dense pointmap saved by run_depthanything_pointcloud.py (HxWx3 or 3xHxW)
    and rotate it to PyTorch3D camera convention.
    """
    if not pointmap_path.exists():
        raise FileNotFoundError(f"Pointmap not found: {pointmap_path}")
    pointmap_np = np.load(pointmap_path)
    if pointmap_np.ndim != 3 or 3 not in pointmap_np.shape:
        raise ValueError(f"Unexpected pointmap shape {pointmap_np.shape}; expected HxWx3")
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
    except Exception as exc:  # pragma: no cover - best-effort rotation
        print(f"[WARN] Failed to rotate pointmap to PyTorch3D convention: {exc}")
    return pointmap_t


def run_sam3d(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    config_path: Path,
    seed: Optional[int] = None,
    pointmap: Optional[torch.Tensor] = None,
):
    if Inference is None:  # pragma: no cover
        raise ImportError(f"SAM-3D not available: {_sam3d_err}")
    if not config_path.exists():
        raise FileNotFoundError(f"SAM-3D config not found: {config_path}")

    infer = Inference(str(config_path), compile=False)
    out = infer(image_rgb, mask, seed=seed, pointmap=pointmap)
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
    seq_id = resolve_seq_name(meta, meta_path, args.seq_name)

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

    out_dir = Path(args.out_dir) / seq_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mask:
        mask_path = Path(args.mask)
    else:
        mask_path_seq = out_dir / f"{seq_id}_mask.png"
        mask_path_flat = Path(args.out_dir) / f"{seq_id}_mask.png"
        mask_path = mask_path_seq if mask_path_seq.exists() else mask_path_flat
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    mask = load_mask(mask_path, target_hw=frame_rgb.shape[:2])

    pointmap_tensor = None
    if args.pointmap_path:
        pointmap_tensor = load_pointmap(Path(args.pointmap_path))

    outputs = run_sam3d(frame_rgb, mask, Path(args.config), seed=args.seed, pointmap=pointmap_tensor)
    transform_data = extract_transform(outputs)
    scene_gs = None
    if "gaussian" in outputs:
        if make_scene is None:  # pragma: no cover
            raise ImportError(f"SAM-3D not available: {_sam3d_err}")
        # Apply pose/scale transforms to the gaussian the same way as the notebooks.
        scene_gs = make_scene(outputs)
        outputs["scene_gs"] = scene_gs

    glb_path = out_dir / f"{seq_id}.glb"
    gs_ply_path = out_dir / f"{seq_id}_gs.ply"
    mesh_ply_path = out_dir / f"{seq_id}_mesh_zup.ply"
    mesh_ply_cam_path = out_dir / f"{seq_id}_mesh_zup_cam.ply"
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
        try:
            mesh_copy = glb_obj.copy() if hasattr(glb_obj, "copy") else glb_obj
            if hasattr(mesh_copy, "vertices"):
                verts = np.asarray(mesh_copy.vertices)
                # rotate mesh back (from y-up to z-up) to align with Gaussians
                rot_y_to_z = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=verts.dtype)
                verts_zup = verts @ rot_y_to_z

                mesh_copy.vertices = verts_zup
                mesh_copy.export(str(mesh_ply_path))
                print(f"Saved Z-up PLY mesh to {mesh_ply_path}")

                rot = outputs.get("rotation")
                trans = outputs.get("translation")
                scale = outputs.get("scale")
                if rot is None or trans is None or scale is None:
                    print("[WARN] Transform missing; skipping transformed Z-up PLY export")
                else:
                    verts_cam = apply_make_scene_transform_to_verts(verts_zup, rot, trans, scale)
                    if verts_cam is None:
                        print("[WARN] Failed to apply transform to mesh; skipping camera-frame PLY export")
                    else:
                        mesh_world = mesh_copy.copy() if hasattr(mesh_copy, "copy") else mesh_copy
                        mesh_world.vertices = verts_cam
                        mesh_world.export(str(mesh_ply_cam_path))
                        print(f"Saved camera-frame Z-up PLY mesh to {mesh_ply_cam_path}")
            else:
                print("[WARN] GLB mesh has no vertices; skipping Z-up PLY export")
        except Exception as exc:  # pragma: no cover - best effort export
            print(f"[WARN] Failed to save Z-up PLY mesh: {exc}")

    if args.save_gaussian:
        gs_to_save = scene_gs or outputs.get("gs")
        if gs_to_save is None:
            print("[WARN] Gaussian splat missing; skipping export")
        else:
            gs_to_save.save_ply(str(gs_ply_path))
            print(f"Saved Gaussian splat to {gs_ply_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SAM-3D Objects on EgoDex transition frame + mask.")
    parser.add_argument(
        "--meta_json",
        type=str,
        required=True,
        help="Path to separating_idcs JSON (e.g., dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json)",
    )
    parser.add_argument(
        "--seq_name",
        type=str,
        default="",
        help="Override sequence name used for saving outputs; defaults to meta['sequence_name'] or the meta filename stem.",
    )
    parser.add_argument(
        "--mask",
        type=str,
        default="",
        help="Path to binary mask PNG. If empty, defaults to <out_dir>/<seq_id>_mask.png.",
    )
    parser.add_argument(
        "--pointmap_path",
        type=str,
        default="",
        help="Optional HxWx3 pointmap .npy (e.g., from run_depthanything_pointcloud.py --save_pointmaps) to feed SAM-3D instead of its internal pointmap inference.",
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
