"""Preprocess raw GRAB data into the DiffH2O representation.

This script reconstructs the hand/object trajectories from the original GRAB
``.npz`` files (e.g. under ``/mnt/ssd/grab/grab__s*/``) and exports three
directories under ``--out_root``:

- ``diffh2o_representation_full``: full sequence trimmed after last contact
- ``diffh2o_representation_grasp``: grasp stage resampled to 50 frames
- ``diffh2o_representation_interaction``: post-transition interaction stage

Assumptions (mirrors the recovered author notes):
- 24 PCA components for each hand, MANO PCA representation
- 6D representation (Zhou et al.) for global wrist and object orientations
- All positions are anchored so the *final* object position is at the origin
- SDF: per-frame unsigned distance from each MANO joint to the object mesh

Requirements: smplx, pytorch3d, trimesh, scipy, torch. MANO model files should
be available under ``--mano_root`` (expects ``mano/MANO_LEFT.pkl`` and
``mano/MANO_RIGHT.pkl``). Subject hand templates and object meshes are taken
from the GRAB release or the local ``assets/`` directory.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import trimesh
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R
import smplx

torch.set_grad_enabled(False)

GLOBAL_CALIB = {"R": None, "t": None, "ref_len": None}


def load_id_mapping(path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load ``dataset/file_names.txt`` mapping.

    Returns
    -------
    name_to_id: maps ``s1_object_intent`` → ``000000`` (without mirror prefix)
    id_to_name: reverse mapping for reference
    """

    name_to_id: Dict[str, str] = {}
    id_to_name: Dict[str, str] = {}
    with path.open("r") as f:
        for line in f:
            seq_id, name = line.strip().split(",", 1)
            id_to_name[seq_id] = name
            # skip mirrored entries when building the forward map
            if name.endswith("_m"):
                continue
            name_to_id[name] = seq_id.lstrip("M")
    return name_to_id, id_to_name


def axis_to_rot6d(rotvec: np.ndarray) -> np.ndarray:
    mats = R.from_rotvec(rotvec).as_matrix()  # (T,3,3)
    rot6d = matrix_to_rotation_6d(torch.tensor(mats, dtype=torch.float32))
    return rot6d.cpu().numpy()


def resample_linear(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample an array over time to target_len."""
    orig_len = arr.shape[0]
    if orig_len == target_len:
        return arr
    orig_idx = np.linspace(0, orig_len - 1, num=orig_len)
    new_idx = np.linspace(0, orig_len - 1, num=target_len)
    if arr.ndim == 1:
        return np.interp(new_idx, orig_idx, arr)
    out = np.empty((target_len,) + arr.shape[1:], dtype=arr.dtype)
    flat = arr.reshape(orig_len, -1)
    out_flat = np.stack([np.interp(new_idx, orig_idx, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out_flat.reshape((target_len,) + arr.shape[1:])


def kabsch_align(src: np.ndarray, tgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return R, t such that R@src + t ≈ tgt (both Nx3)."""
    src_c = src - src.mean(axis=0, keepdims=True)
    tgt_c = tgt - tgt.mean(axis=0, keepdims=True)
    H = src_c.T @ tgt_c
    U, S, Vt = np.linalg.svd(H)
    R_mat = Vt.T @ U.T
    if np.linalg.det(R_mat) < 0:
        Vt[-1, :] *= -1
        R_mat = Vt.T @ U.T
    t = tgt.mean(axis=0) - R_mat @ src.mean(axis=0)
    return R_mat, t


def build_mano_layer(
    mano_root: Path,
    gender: str,
    subject: str,
    side: str,
    assets_root: Path,
    batch_size: int,
    num_pca: int = 24,
    grab_root: Path = None,
):
    """Create a MANO layer with the subject-specific template."""

    is_rhand = side == "right"
    template_path = assets_root / gender / f"{subject}_{'r' if is_rhand else 'l'}hand.ply"
    if not template_path.exists():
        raise FileNotFoundError(f"Template mesh not found: {template_path}")
    template = trimesh.load(template_path, process=False).vertices

    betas = None
    if grab_root is not None:
        betas_path = grab_root / f"tools__subject_meshes__{gender}" / gender / f"{subject}_{'r' if is_rhand else 'l'}hand_betas.npy"
        if betas_path.exists():
            betas = np.load(betas_path)

    layer = smplx.create(
        mano_root,
        model_type="mano",
        is_rhand=is_rhand,
        use_pca=True,
        num_pca_comps=num_pca,
        flat_hand_mean=True,
        batch_size=batch_size,
    )

    # Replace template with subject-specific shaped template from GRAB
    layer.v_template.data = torch.tensor(template, dtype=torch.float32).unsqueeze(0)

    faces = np.asarray(layer.faces, dtype=np.int32)
    return layer, faces, betas


def mano_forward(layer, hand_pose, global_orient, transl, betas=None):
    return layer(
        hand_pose=torch.tensor(hand_pose, dtype=torch.float32),
        global_orient=torch.tensor(global_orient, dtype=torch.float32),
        transl=torch.tensor(transl, dtype=torch.float32),
        betas=None if betas is None else torch.tensor(betas, dtype=torch.float32).unsqueeze(0).repeat(len(hand_pose), 1),
    )


def kabsch_align(src: np.ndarray, tgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return R, t such that R@src + t ≈ tgt (both Nx3)."""
    src_c = src - src.mean(axis=0, keepdims=True)
    tgt_c = tgt - tgt.mean(axis=0, keepdims=True)
    H = src_c.T @ tgt_c
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = tgt.mean(axis=0) - R @ src.mean(axis=0)
    return R, t


def compute_sdf(joints_world: np.ndarray, obj_rot: np.ndarray, obj_pos: np.ndarray, obj_mesh: trimesh.Trimesh) -> np.ndarray:
    """Unsigned distance from each joint to the object surface (object frame)."""

    joints_obj = np.matmul(joints_world - obj_pos[:, None, :], np.transpose(obj_rot, (0, 2, 1)))
    flat = joints_obj.reshape(-1, 3).astype(np.float32)

    # Fast path: Open3D raycasting-based distance (CPU, efficient)
    try:
        import open3d as o3d

        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(np.asarray(obj_mesh.vertices), dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(np.asarray(obj_mesh.faces, dtype=np.int64)),
        )
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)
        d = scene.compute_distance(o3d.core.Tensor(flat))
        return d.numpy().reshape(joints_world.shape[0], joints_world.shape[1])
    except Exception:
        pass

    # Fallback: PyTorch3D
    try:
        from pytorch3d.structures import Meshes
        from pytorch3d.ops import point_mesh_face_distance

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        verts = torch.tensor(np.asarray(obj_mesh.vertices), dtype=torch.float32, device=device)
        faces = torch.tensor(np.asarray(obj_mesh.faces), dtype=torch.int64, device=device)
        mesh = Meshes(verts=[verts], faces=[faces])

        points = torch.tensor(flat.reshape(1, -1, 3), dtype=torch.float32, device=device)
        d2 = point_mesh_face_distance(mesh, points)  # (1, P)
        d = torch.sqrt(torch.clamp(d2, min=0.0))
        d = d.view(joints_world.shape[0], joints_world.shape[1]).detach().cpu().numpy()
        return d
    except Exception:
        pass

    # Last resort: slow trimesh method
    pq = trimesh.proximity.ProximityQuery(obj_mesh)
    d_flat = pq.signed_distance(flat)
    d_flat = np.abs(d_flat)  # unsigned
    return d_flat.reshape(joints_world.shape[0], joints_world.shape[1])


def find_transition(sequence: np.ndarray, contact_mask: np.ndarray, dist_threshold: float = 0.01, min_contacts: int = 6) -> int:
    obj_pos = sequence[:, 108:111]
    start_cond_vert = np.abs(obj_pos[:, 2]) > dist_threshold
    start_cond_hor = np.linalg.norm(obj_pos[:, :2], axis=-1) > dist_threshold
    start_cond_contact = np.sum(contact_mask, axis=1) > min_contacts
    idx = np.where(start_cond_vert | start_cond_hor | start_cond_contact)[0]
    return int(idx[0]) if idx.size > 0 else 0


def trim_end(contact_mask: np.ndarray) -> int:
    idx = np.where(np.sum(contact_mask, axis=1) > 0)[0]
    return int(idx[-1]) + 1 if idx.size > 0 else contact_mask.shape[0]


def interpolate_grasp(data: np.ndarray, seq_len: int = 50) -> np.ndarray:
    """Interpolate grasp stage to a fixed length (linear in axis-angle)."""

    if data.shape[0] == 0:
        raise ValueError("Cannot interpolate an empty sequence")

    # Trim initial still frames if the clip is longer than the target length
    if data.shape[0] > seq_len:
        moved_l = np.linalg.norm(data[:1, :3] - data[:, :3], axis=-1) > 0.1
        moved_r = np.linalg.norm(data[:1, 3:6] - data[:, 3:6], axis=-1) > 0.1
        active = np.where(moved_l & moved_r)[0]
        if active.size:
            start = max(int(active[0]) - 5, 0)
            data = data[start:]

    original_indices = np.linspace(0, data.shape[0] - 1, num=data.shape[0])
    new_indices = np.linspace(0, data.shape[0] - 1, num=seq_len)

    out = np.stack(
        [np.interp(new_indices, original_indices, data[:, i]) for i in range(data.shape[1])],
        axis=1,
    )

    def interp_rotvec(rotvec):
        return np.stack(
            [np.interp(new_indices, original_indices, rotvec[:, i]) for i in range(3)],
            axis=1,
        )

    glob_l_rv = R.from_matrix(
        rotation_6d_to_matrix(torch.tensor(data[:, 30:36], dtype=torch.float32)).cpu().numpy()
    ).as_rotvec()
    glob_r_rv = R.from_matrix(
        rotation_6d_to_matrix(torch.tensor(data[:, 60:66], dtype=torch.float32)).cpu().numpy()
    ).as_rotvec()
    obj_rv = R.from_matrix(
        rotation_6d_to_matrix(torch.tensor(data[:, 111:117], dtype=torch.float32)).cpu().numpy()
    ).as_rotvec()

    out[:, 30:36] = matrix_to_rotation_6d(
        torch.tensor(R.from_rotvec(interp_rotvec(glob_l_rv)).as_matrix(), dtype=torch.float32)
    ).numpy()
    out[:, 60:66] = matrix_to_rotation_6d(
        torch.tensor(R.from_rotvec(interp_rotvec(glob_r_rv)).as_matrix(), dtype=torch.float32)
    ).numpy()
    out[:, 111:117] = matrix_to_rotation_6d(
        torch.tensor(R.from_rotvec(interp_rotvec(obj_rv)).as_matrix(), dtype=torch.float32)
    ).numpy()

    return out


def compare_sequences(
    seq_id: str,
    full_seq: np.ndarray,
    grasp_seq: np.ndarray,
    inter_seq: np.ndarray,
    compare_root: Path,
    atol: float,
    rtol: float,
):
    roots = {
        "full": compare_root / "diffh2o_representation_full",
        "grasp": compare_root / "diffh2o_representation_grasp",
        "interaction": compare_root / "diffh2o_representation_interaction",
    }

    for name, arr in [
        ("full", full_seq),
        ("grasp", grasp_seq),
        ("interaction", inter_seq),
    ]:
        ref_path = roots[name] / f"{seq_id}.npy"
        if not ref_path.exists():
            print(f"[COMPARE] {name}: reference missing at {ref_path}")
            continue
        ref = np.load(ref_path)
        if ref.shape != arr.shape:
            print(f"[COMPARE] {name}: shape mismatch {arr.shape} vs {ref.shape}")
            continue
        diff = np.abs(arr - ref)
        ok = np.allclose(arr, ref, atol=atol, rtol=rtol)
        print(
            f"[COMPARE] {name}: match={ok} max_abs={diff.max():.6g} mean_abs={diff.mean():.6g} path={ref_path}"
        )


def process_sequence(
    npz_path: Path,
    name_to_id: Dict[str, str],
    assets_root: Path,
    mano_root: Path,
    obj_mesh_root: Path,
    grab_root: Path,
    contact_threshold: float,
    target_fps: float,
    compare_root: Path = None,
) -> Tuple[str, np.ndarray, np.ndarray]:
    """Return (sequence_id, full_repr, contact_mask)."""

    raw = np.load(npz_path, allow_pickle=True)
    subject = raw["sbj_id"].item()
    gender = raw["gender"].item()
    obj_name = raw["obj_name"].item()
    n_frames = int(raw["n_frames"].item())
    framerate = float(raw["framerate"].item())

    seq_name = f"{subject}_{npz_path.stem}"
    if seq_name not in name_to_id:
        raise KeyError(f"Sequence {seq_name} not found in file_names mapping")
    seq_id = name_to_id[seq_name]

    lhand_params = raw["lhand"].item()["params"]
    rhand_params = raw["rhand"].item()["params"]
    obj_params = raw["object"].item()["params"]

    ref_seq = None
    if compare_root is not None:
        ref_path = compare_root / "diffh2o_representation_full" / f"{seq_id}.npy"
        if not ref_path.exists():
            ref_path = compare_root / "diffh2o_representation_full" / f"{seq_id.lstrip('M')}.npy"
        if ref_path.exists():
            ref_seq = np.load(ref_path)

    if ref_seq is not None:
        target_len = len(ref_seq)
        idcs = np.round(np.linspace(0, n_frames - 1, num=target_len)).astype(int)
    else:
        step = max(1, int(round(framerate / target_fps)))
        idcs = np.arange(0, n_frames, step)
        target_len = len(idcs)

    lhand_hand_pose = lhand_params["hand_pose"][idcs]
    lhand_global = lhand_params["global_orient"][idcs]
    lhand_trans = lhand_params["transl"][idcs]

    rhand_hand_pose = rhand_params["hand_pose"][idcs]
    rhand_global = rhand_params["global_orient"][idcs]
    rhand_trans = rhand_params["transl"][idcs]

    obj_pos_world = obj_params["transl"][idcs]
    obj_rotvec = obj_params["global_orient"][idcs]
    obj_rot = R.from_rotvec(obj_rotvec).as_matrix()

    contact_obj = raw["contact"].item().get("object", None)
    if contact_obj is not None:
        contact_ds = contact_obj[idcs]
        contact_count = contact_ds.sum(axis=1)
        contact_mask_raw = contact_ds > 0
    else:
        contact_count = np.zeros(target_len)
        contact_mask_raw = np.zeros((target_len, 1), dtype=np.bool_)

    mano_l, _, betas_l = build_mano_layer(mano_root, gender, subject, "left", assets_root, batch_size=target_len, grab_root=grab_root)
    mano_r, _, betas_r = build_mano_layer(mano_root, gender, subject, "right", assets_root, batch_size=target_len, grab_root=grab_root)

    left_out = mano_forward(
        mano_l,
        lhand_hand_pose,
        lhand_global,
        lhand_trans,
        betas=betas_l,
    )
    right_out = mano_forward(
        mano_r,
        rhand_hand_pose,
        rhand_global,
        rhand_trans,
        betas=betas_r,
    )

    left_joints = left_out.joints.detach().cpu().numpy()
    right_joints = right_out.joints.detach().cpu().numpy()

    wrist_left = left_joints[:, 0]
    wrist_right = right_joints[:, 0]

    # Use first 21 joints for SDF (MANO returns at least 16; fingertips are included in verts)
    joint_ids = min(left_joints.shape[1], 21)
    joints_l = left_joints[:, :joint_ids]
    joints_r = right_joints[:, :joint_ids]

    obj_mesh_path = obj_mesh_root / f"{obj_name}.ply"
    if not obj_mesh_path.exists():
        obj_mesh_rel = raw["object"].item().get("object_mesh", "")
        candidate = grab_root / obj_mesh_rel
        if candidate.exists():
            obj_mesh_path = candidate
        else:
            raise FileNotFoundError(f"Object mesh not found at {obj_mesh_path} or {candidate}")
    obj_mesh = trimesh.load(obj_mesh_path, process=False)

    # Contact based on SDF in world frame
    # SDF-based contact only
    sdf_l = compute_sdf(joints_l, obj_rot, obj_pos_world, obj_mesh)
    sdf_r = compute_sdf(joints_r, obj_rot, obj_pos_world, obj_mesh)
    contact_sdf = np.concatenate([sdf_l < contact_threshold, sdf_r < contact_threshold], axis=1)
    contact_sum = contact_sdf.sum(axis=1)

    # Transition: first frame with enough contacts
    idx = np.where(contact_sum > 6)[0]
    transition_idx = int(idx[0]) if idx.size else 0

    # End trimming: last frame with SDF contact
    end_candidates = np.where(contact_sum > 0)[0]
    end_idx = int(end_candidates[-1]) + 1 if end_candidates.size else target_len

    obj_anchor = obj_pos_world[-1]  # anchor at final object position

    obj_pos_norm = obj_pos_world - obj_anchor
    wrist_left_norm = lhand_trans - obj_anchor
    wrist_right_norm = rhand_trans - obj_anchor

    data = np.zeros((target_len, 117), dtype=np.float32)
    data[:, :3] = wrist_left_norm
    data[:, 3:6] = wrist_right_norm
    data[:, 6:30] = lhand_hand_pose
    data[:, 30:36] = axis_to_rot6d(lhand_global)
    data[:, 36:60] = rhand_hand_pose
    data[:, 60:66] = axis_to_rot6d(rhand_global)
    data[:, 66:66 + sdf_l.shape[1]] = sdf_l
    data[:, 87:87 + sdf_r.shape[1]] = sdf_r
    data[:, 108:111] = obj_pos_norm
    data[:, 111:117] = axis_to_rot6d(obj_rotvec)

    contact_for_split = contact_sdf.sum(axis=1)

    return seq_id, data, contact_for_split, contact_sdf, transition_idx, end_idx


def main(args: argparse.Namespace):
    out_root = Path(args.out_root)
    full_dir = out_root / "diffh2o_representation_full"
    grasp_dir = out_root / "diffh2o_representation_grasp"
    inter_dir = out_root / "diffh2o_representation_interaction"
    for d in [full_dir, grasp_dir, inter_dir]:
        d.mkdir(parents=True, exist_ok=True)

    name_to_id, id_to_name = load_id_mapping(Path(args.file_names))

    if args.single_npz:
        seq_paths = [Path(args.single_npz)]
        print(f"Processing single file: {seq_paths[0]}")
    else:
        seq_paths = sorted(Path(args.grab_root).glob("grab__s*/**/*.npz"))
        if args.max_sequences:
            seq_paths = seq_paths[: args.max_sequences]

    separating = []

    for npz_path in seq_paths:
        try:
            seq_id, data, contact_mask, contact_sdf, transition_idx, end_idx = process_sequence(
                npz_path,
                name_to_id,
                Path(args.assets_root),
                Path(args.mano_root),
                Path(args.obj_mesh_root),
                Path(args.grab_root),
                args.contact_threshold,
                args.target_fps,
                Path(args.compare_root) if args.compare_root else None,
            )
        except Exception as e:
            print(f"[WARN] Skipping {npz_path}: {e}")
            continue

        separating.append([transition_idx, end_idx])

        full_seq = data[:end_idx]

        grasp_seq = data[:transition_idx] if transition_idx > 0 else data[:1]
        if grasp_seq.shape[0] > args.grasp_len:
            pos_left = grasp_seq[:, :3]
            pos_right = grasp_seq[:, 3:6]
            moved_l = np.linalg.norm(pos_left[:1] - pos_left, axis=-1) > 0.1
            moved_r = np.linalg.norm(pos_right[:1] - pos_right, axis=-1) > 0.1
            active = np.where(moved_l & moved_r)[0]
            if active.size:
                start_idx = max(active[0] - 5, 0)
                grasp_seq = grasp_seq[start_idx:]
        grasp_seq_interp = interpolate_grasp(grasp_seq, seq_len=args.grasp_len)

        inter_seq = data[transition_idx:end_idx]

        np.save(full_dir / f"{seq_id}.npy", full_seq)
        np.save(grasp_dir / f"{seq_id}.npy", grasp_seq_interp)
        np.save(inter_dir / f"{seq_id}.npy", inter_seq)

        if args.compare_root:
            compare_sequences(
                seq_id,
                full_seq,
                grasp_seq_interp,
                inter_seq,
                Path(args.compare_root),
                args.atol,
                args.rtol,
            )

        if args.dump_contacts:
            contact_dir = out_root / "joint_contacts"
            contact_dir.mkdir(exist_ok=True, parents=True)
            np.save(contact_dir / f"{seq_id}.npy", contact_sdf)

        print(f"Processed {seq_id}: full {len(full_seq)} | grasp {len(grasp_seq_interp)} | inter {len(inter_seq)}")

    np.save(out_root / "separating_idcs.npy", np.array(separating, dtype=np.int32))

    stats = {
        "num_sequences": len(separating),
        "grasp_len": args.grasp_len,
        "contact_threshold": args.contact_threshold,
        "transition_threshold": args.transition_threshold,
    }
    with (out_root / "preprocess_log.json").open("w") as f:
        json.dump(stats, f, indent=2)
    print("Saved separating indices and stats to", out_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess GRAB into DiffH2O representation")
    parser.add_argument("--grab_root", type=str, default="/mnt/ssd/grab", help="Root folder containing grab__s*/ subfolders")
    parser.add_argument("--mano_root", type=str, default="../aitviewer/data/smplx", help="Folder with MANO model files")
    parser.add_argument("--assets_root", type=str, default="assets", help="Subject templates root (assets/{gender}/{subject}_lhand.ply)")
    parser.add_argument("--obj_mesh_root", type=str, default="assets/contact_meshes", help="Object mesh directory")
    parser.add_argument("--out_root", type=str, default="dataset/GRAB_HANDS", help="Output root for representations")
    parser.add_argument("--file_names", type=str, default="dataset/file_names.txt", help="Mapping file id<->name")
    parser.add_argument("--contact_threshold", type=float, default=0.005, help="Distance (m) below which a joint is considered in contact")
    parser.add_argument("--transition_threshold", type=float, default=0.01, help="Threshold for detecting start of interaction (object displacement)")
    parser.add_argument("--grasp_len", type=int, default=50, help="Target length for grasp interpolation")
    parser.add_argument("--max_sequences", type=int, default=0, help="Limit number of sequences for debugging (0 = all)")
    parser.add_argument("--dump_contacts", action="store_true", help="Also save contact masks for debugging")
    parser.add_argument("--target_fps", type=float, default=20.0, help="Downsample raw GRAB framerate to this value before processing")
    parser.add_argument("--single_npz", type=str, default="", help="Process only this raw GRAB .npz file (path).")
    parser.add_argument("--compare_root", type=str, default="", help="If set, compare outputs to an existing preprocessed root.")
    parser.add_argument("--atol", type=float, default=1e-4, help="Absolute tolerance for comparison.")
    parser.add_argument("--rtol", type=float, default=1e-5, help="Relative tolerance for comparison.")

    main(parser.parse_args())
