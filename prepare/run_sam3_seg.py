#!/usr/bin/env python3
"""
Run SAM3 on 8 frames from start→transition to get object masks and save visualizations/raw frames.

Example:
  # Default: uniformly sample 8 frames between first and transition (inclusive)
  python prepare/run_sam3_seg.py \
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --out_dir dataset/EGODEX_HANDS/transition_frames

  # Single frame override
  python prepare/run_sam3_seg.py \
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --out_dir dataset/EGODEX_HANDS/transition_frames \
    --frame_idx 0

  # Transition frame only (legacy behavior)
  python prepare/run_sam3_seg.py \
    --meta_json dataset/EGODEX_HANDS/separating_idcs/basic_pick_place_0.json \
    --out_dir dataset/EGODEX_HANDS/transition_frames \
    --use_transition_frame
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

# optional imports (OpenCV for frame IO, PIL for SAM3 input)
try:
    import cv2  # type: ignore
except ImportError as exc:  # pragma: no cover - soft dependency
    cv2 = None  # type: ignore
    _cv2_err = exc
else:
    _cv2_err = None

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - soft dependency
    Image = None  # type: ignore
    _pil_err = exc
else:
    _pil_err = None


ROOT = Path(__file__).resolve().parents[1]  # repository root
SAM3_DIR = ROOT / "prepare" / "sam3"
if str(SAM3_DIR) not in sys.path:
    sys.path.append(str(SAM3_DIR))

try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
except Exception as exc:  # pragma: no cover - import guard
    build_sam3_image_model = None  # type: ignore
    Sam3Processor = None  # type: ignore
    _sam3_err = exc
else:
    _sam3_err = None


torch.set_grad_enabled(False)


def _load_meta(meta_path: Path) -> dict:
    with meta_path.open("r") as f:
        return json.load(f)


def _resolve_seq_name(meta: dict, meta_path: Path, override: str = "") -> str:
    """Return a sequence identifier for naming outputs."""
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


def _get_transition_frame_idx(meta: dict) -> Optional[int]:
    """Return transition frame index in original frame rate (not downsampled)."""
    idx = meta.get("transition_frame_idx")
    if idx is not None:
        try:
            return int(idx)
        except Exception:
            pass
    ds_idx = meta.get("transition_idx")
    step = int(meta.get("downsample_step", 1))
    if ds_idx is not None:
        try:
            return int(ds_idx) * step
        except Exception:
            return None
    return None


def _get_prompt(meta: dict, override: Optional[str]) -> str:
    if override:
        return override
    objs: List[str] = meta.get("llm_objects", []) or []
    objs = [o for o in objs if isinstance(o, str) and o.strip()]
    if objs:
        return objs[0]
    for k in ("object_attr", "description", "llm_description", "llm_description2"):
        val = meta.get(k, "")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "object"


def _load_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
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


def _run_sam3(image_bgr: np.ndarray, prompt: str) -> Tuple[Optional[np.ndarray], float]:
    if Image is None:  # pragma: no cover
        raise ImportError(f"Pillow not installed: {_pil_err}")
    if build_sam3_image_model is None or Sam3Processor is None:  # pragma: no cover
        raise ImportError(f"SAM3 not available: {_sam3_err}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)

    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    state = processor.set_image(pil_img)
    output = processor.set_text_prompt(state=state, prompt=prompt)

    masks = output.get("masks", None)
    scores = output.get("scores", None)
    if masks is None or scores is None:
        raise RuntimeError("SAM3 output missing masks or scores")

    # Convert to numpy
    if torch.is_tensor(masks):
        masks_np = masks.detach().cpu().numpy()
    else:
        masks_np = np.asarray(masks)

    if torch.is_tensor(scores):
        scores_np = scores.detach().cpu().numpy()
    else:
        scores_np = np.asarray(scores)

    # Handle empty results (object not found / occluded)
    if scores_np.size == 0 or masks_np.size == 0:
        return None, 0.0

    if masks_np.ndim == 2:
        best_mask = masks_np
        best_score = float(scores_np.item())
    else:
        best_idx = int(np.argmax(scores_np))
        best_mask = masks_np[best_idx]
        best_score = float(scores_np[best_idx])

    # Handle possible shape (1, H, W) or (H, W)
    while best_mask.ndim > 2 and best_mask.shape[0] == 1:
        best_mask = best_mask[0]
    if best_mask.ndim == 3 and best_mask.shape[-1] == 1:
        best_mask = best_mask[..., 0]

    # If mask resolution differs from image, resize to match
    h, w = image_bgr.shape[:2]
    if best_mask.shape != (h, w):
        if cv2 is None:  # pragma: no cover
            raise ImportError(f"OpenCV not installed: {_cv2_err}")
        best_mask = cv2.resize(best_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)

    return best_mask.astype(np.uint8), best_score


def _visualize_mask(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    mask_bool = mask.astype(bool)
    overlay = frame_bgr.copy()
    color = np.array([0, 128, 255], dtype=np.uint8)  # orange-ish for visibility
    overlay[mask_bool] = (alpha * color + (1 - alpha) * overlay[mask_bool]).astype(np.uint8)
    # Add a simple outline
    if cv2 is not None:
        contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), thickness=2)
    return overlay


def main(args: argparse.Namespace) -> None:
    meta_path = Path(args.meta_json)
    meta = _load_meta(meta_path)
    seq_id = _resolve_seq_name(meta, meta_path, args.seq_name)
    prompt = _get_prompt(meta, args.prompt)
    transition_frame_idx = _get_transition_frame_idx(meta)

    h5_path = Path(meta.get("hdf5_path", ""))
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 path missing or invalid in meta: {h5_path}")
    mp4_path = h5_path.with_suffix(".mp4")
    if not mp4_path.exists():
        raise FileNotFoundError(f"Paired MP4 not found: {mp4_path}")

    base_out_dir = Path(args.out_dir)
    out_dir = base_out_dir / seq_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if cv2 is None:  # pragma: no cover
        raise ImportError(f"OpenCV not installed: {_cv2_err}")

    if args.frame_idx is not None:
        frame_indices = [args.frame_idx]
    elif args.use_transition_frame:
        frame_indices = [transition_frame_idx if transition_frame_idx is not None else 0]
    else:
        if transition_frame_idx is None:
            frame_indices = [0]
        else:
            lin = np.linspace(0, transition_frame_idx, num=max(args.num_frames, 1))
            frame_indices = []
            for f in lin:
                fi = int(round(float(f)))
                if fi not in frame_indices:
                    frame_indices.append(fi)
            if not frame_indices:
                frame_indices = [0]

    saved = []
    skipped = []
    # Build search ranges: for each sample point, search from that point up to (but not including) the next sample point
    num_indices = len(frame_indices)
    for i, target_idx in enumerate(frame_indices):
        # Determine the upper bound for searching (exclusive)
        if i + 1 < num_indices:
            upper_bound = frame_indices[i + 1]
        else:
            # Last sample point: allow searching up to transition_frame_idx (inclusive)
            upper_bound = (transition_frame_idx + 1) if transition_frame_idx is not None else (target_idx + 1)

        # Try frames from target_idx to upper_bound - 1
        found = False
        for try_idx in range(target_idx, upper_bound):
            frame = _load_frame(mp4_path, try_idx)
            mask, score = _run_sam3(frame, prompt)

            if mask is not None:
                # Found a valid mask
                if try_idx != target_idx:
                    print(f"[frame {target_idx:05d}] no mask, found at frame {try_idx:05d} instead")
                vis = _visualize_mask(frame, mask)

                prefix = f"{seq_id}_frame{try_idx:05d}"
                frame_path = out_dir / f"{prefix}.png"
                vis_path = out_dir / f"{prefix}_seg.png"
                mask_path = out_dir / f"{prefix}_mask.png"

                cv2.imwrite(str(frame_path), frame)
                cv2.imwrite(str(vis_path), vis)
                cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))

                saved.append((try_idx, score, frame_path, vis_path, mask_path))
                found = True
                break

        if not found:
            skipped.append((target_idx, upper_bound - 1))

    print(f"Prompt='{prompt}'")
    print(f"Transition frame idx (raw fps): {transition_frame_idx}")
    if skipped:
        print(f"Skipped {len(skipped)} sample point(s) (no mask found in search range):")
        for target_idx, last_tried in skipped:
            print(f"  - target frame {target_idx:05d}, searched up to frame {last_tried:05d}")
    for frame_idx, score, frame_path, vis_path, mask_path in saved:
        print(f"[frame {frame_idx:05d}] score={score:.3f} frame={frame_path} vis={vis_path} mask={mask_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SAM3 on EgoDex frames; default samples 8 frames from start to transition.")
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
        help="Override sequence name used for filenames; defaults to meta['sequence_name'] or the meta filename stem.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="dataset/EGODEX_HANDS/transition_frames",
        help="Output directory for frame, mask, and visualization",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Override text prompt; if empty, uses llm_objects/object/description from meta",
    )
    parser.add_argument(
        "--frame_idx",
        type=int,
        default=None,
        help="Explicit frame index into the source MP4; defaults to 0 (first frame).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=8,
        help="When neither frame_idx nor use_transition_frame is set, uniformly sample this many frames from start to transition.",
    )
    parser.add_argument(
        "--use_transition_frame",
        action="store_true",
        help="Use transition frame from meta instead of the first frame.",
    )
    main(parser.parse_args())
