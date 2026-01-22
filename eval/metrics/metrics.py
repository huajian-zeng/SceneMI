# Copyright (c) Meta Platforms, Inc. and affiliates.

import multiprocessing
from itertools import repeat

import numpy as np
import smplx
import torch
import trimesh
from tqdm import tqdm

from eval.metrics import contactutils
from eval.metrics.intersect import get_sample_intersect_volume
from eval.metrics.power_spectrum import power_spectrum, ps_entropy, split_into_equal_len_chunks, ps_kld, split_into_equal_len_chunks_list, \
    extract_chunk_stack_list


def _pre_compute_closest_dist(frame, obj_faces, obj_vertices, sbj_vertices):
    obj_mesh = trimesh.Trimesh(vertices=obj_vertices[frame], faces=obj_faces)
    trimesh.repair.fix_normals(obj_mesh)
    _, _dist_to_closets_point_on_obj, _, = trimesh.proximity.closest_point(obj_mesh, sbj_vertices[frame])
    return _dist_to_closets_point_on_obj


class ObjectContactMetrics:
    def __init__(self, device, use_multiprocessing=True, use_distance_based_contact=False, contact_threshold=0.005, phy_contact_threshold=0.100):
        """
        Initialize ObjectContactMetrics.

        Args:
            device: torch device
            use_multiprocessing: whether to use multiprocessing for distance computation
            use_distance_based_contact: if True, use distance-based contact detection (within threshold)
                                        instead of penetration-based. Recommended for HOT3D
                                        where object meshes may have topology issues causing
                                        unreliable penetration detection.
            contact_threshold: distance threshold in meters for contact detection (default 5mm=0.005)
                               Used for Contact Ratio and IVU metrics.
            phy_contact_threshold: distance threshold for Phy metric (default 100mm=0.100)
                                   Larger threshold for HOT3D egocentric data.
        """
        self.volume = {}
        self.depth = {}
        self.contact_ratio = {}
        self.ivu = {}

        self._use_multiprocessing = use_multiprocessing
        self._use_distance_based_contact = use_distance_based_contact
        self._contact_threshold = contact_threshold
        self._phy_contact_threshold = phy_contact_threshold
        self.device = device
        self.pool = multiprocessing.Pool(64)
        return

    def cleanup(self):
        """Call explicitly when done with all evaluations."""
        if hasattr(self, 'pool') and self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __del__(self):
        self.cleanup()

    def compute_mesh_area(self, vertices, faces):
        """
        Compute the surface area of a mesh.
        Args:
            vertices: (N, 3) array of vertex positions
            faces: (F, 3) array of face indices
        Returns:
            total surface area
        """
        if isinstance(vertices, torch.Tensor):
            vertices = vertices.detach().cpu().numpy()
        if isinstance(faces, torch.Tensor):
            faces = faces.detach().cpu().numpy()
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        return mesh.area

    def compute_metrics(self, sbj_vertices, sbj_faces, obj_vertices, obj_faces, obj_poses, start_id, end_id):
        assert (len(sbj_vertices.shape) == 3)
        n_frames = sbj_vertices.shape[0]
        n_sbj_vertices = sbj_vertices.shape[1]
        assert (sbj_vertices.shape[2] == 3)

        volume_list = []
        depth_list = []
        ratio_list = []
        ratio_list_for_phy = []  # Using phy_contact_threshold (100mm) for Phy metric
        ivu_list = []

        contact_frames = []

        # Compute hand mesh area (using first frame as reference, assuming constant topology)
        sbj_mesh_area = self.compute_mesh_area(sbj_vertices[0], sbj_faces)
        # Convert mesh area from m^2 to cm^2 (multiply by 10000)
        sbj_mesh_area_cm2 = sbj_mesh_area * 10000.0

        if start_id == -1 or start_id == end_id:
            volume_list = [0.0]
            depth_list = [0.0]
            ratio_list = [0.0]
            ratio_list_for_phy = [0.0]
            ivu_list = [0.0]
        else:
            if self._use_multiprocessing:
                dist_to_closest_point_list = self.pool.starmap(_pre_compute_closest_dist, zip(np.arange(start=start_id, stop=end_id), repeat(obj_faces),
                                                                                     repeat(obj_vertices), repeat(sbj_vertices)))


            for frame in range(start_id, end_id):
                # Compute distance to closest point (always needed for distance-based contact)
                if self._use_multiprocessing:
                    self._dist_to_closets_point_on_obj = dist_to_closest_point_list[frame-start_id]
                else:
                    self._dist_to_closets_point_on_obj = _pre_compute_closest_dist(frame, obj_faces, obj_vertices, sbj_vertices)

                if self._use_distance_based_contact:
                    # Distance-based contact detection (recommended for HOT3D)
                    # Count vertices within contact_threshold as in contact
                    contact_ratio = self.compute_contact_ratio(obj_faces=obj_faces, obj_vertices=obj_vertices[frame],
                                                               sbj_vertices=sbj_vertices[frame],
                                                               in_contact_threshold=self._contact_threshold)
                    # Also compute ratio for Phy using larger threshold (100mm)
                    contact_ratio_for_phy = self.compute_contact_ratio(obj_faces=obj_faces, obj_vertices=obj_vertices[frame],
                                                                       sbj_vertices=sbj_vertices[frame],
                                                                       in_contact_threshold=self._phy_contact_threshold)
                    has_contact = contact_ratio > 0

                    if has_contact:
                        # Also compute penetration for volume/depth stats
                        obj_triangles = obj_vertices[:,obj_faces.numpy()]
                        exterior = contactutils.batch_mesh_contains_points(sbj_vertices[None, frame, :].float().to(self.device),
                                                            obj_triangles[None, frame, :, :].float().to(self.device),
                                                            torch.Tensor([0.4395064455, 0.617598629942, 0.652231566745]).to(self.device))
                        penetr_mask = ~exterior.squeeze(dim=0)

                        if penetr_mask.sum() > 0:
                            max_depth, volume = self.compute_interpenetration_volume_depth_mesh_2_mesh(obj_faces=obj_faces,
                                                                                                    obj_vertices=obj_vertices[frame],
                                                                                                    sbj_faces=sbj_faces,
                                                                                                    sbj_vertices=sbj_vertices[frame],
                                                                                                    penetr_mask=penetr_mask.detach().cpu().numpy())
                        else:
                            max_depth = 0.0
                            volume = 0.0
                        contact_frames.append(frame-start_id)
                    else:
                        max_depth = 0.0
                        volume = 0.0

                    # Compute IVU
                    volume_cm3 = volume * 1e6
                    contact_region_cm2 = contact_ratio * sbj_mesh_area_cm2
                    if contact_region_cm2 > 0:
                        ivu = volume_cm3 / contact_region_cm2
                    else:
                        ivu = 0.0
                else:
                    # Penetration-based contact detection (LatentHOI style, for GRAB)
                    obj_triangles = obj_vertices[:,obj_faces.numpy()]
                    exterior = contactutils.batch_mesh_contains_points(sbj_vertices[None, frame, :].float().to(self.device),
                                                        obj_triangles[None, frame, :, :].float().to(self.device),
                                                        torch.Tensor([0.4395064455, 0.617598629942, 0.652231566745]).to(self.device))
                    penetr_mask = ~exterior.squeeze(dim=0)

                    # Match LatentHOI behavior: only compute contact_ratio when penetration exists
                    if penetr_mask.sum() == 0:
                        max_depth = 0.0
                        volume = 0.0
                        contact_ratio = 0.0  # LatentHOI: contact=0 when no penetration
                        contact_ratio_for_phy = 0.0
                        ivu = 0.0
                    else:
                        max_depth, volume = self.compute_interpenetration_volume_depth_mesh_2_mesh(obj_faces=obj_faces,
                                                                                                obj_vertices=obj_vertices[frame],
                                                                                                sbj_faces=sbj_faces,
                                                                                                sbj_vertices=sbj_vertices[frame],
                                                                                                penetr_mask=penetr_mask.detach().cpu().numpy())

                        contact_ratio = self.compute_contact_ratio(obj_faces=obj_faces, obj_vertices=obj_vertices[frame],
                                                                sbj_vertices=sbj_vertices[frame],
                                                                in_contact_threshold=self._contact_threshold)
                        # Also compute ratio for Phy using larger threshold
                        contact_ratio_for_phy = self.compute_contact_ratio(obj_faces=obj_faces, obj_vertices=obj_vertices[frame],
                                                                           sbj_vertices=sbj_vertices[frame],
                                                                           in_contact_threshold=self._phy_contact_threshold)
                        contact_frames.append(frame-start_id)

                        # Compute IVU (Interpenetration Volume per contact Unit)
                        volume_cm3 = volume * 1e6
                        contact_region_cm2 = contact_ratio * sbj_mesh_area_cm2
                        if contact_region_cm2 > 0:
                            ivu = volume_cm3 / contact_region_cm2
                        else:
                            ivu = 0.0

                volume_list += [volume]
                depth_list += [max_depth]
                ratio_list += [contact_ratio]
                ratio_list_for_phy += [contact_ratio_for_phy]
                ivu_list += [ivu]

        if len(contact_frames) == 0:
            contact_frames = [0]
            contact_frames_res = []
        else:
            contact_frames_res = contact_frames
        contact_frames = np.array(contact_frames)

        self.volume = {
            "inter_volume_mean": np.mean(volume_list), "inter_volume_contact": np.mean(np.array(volume_list)[contact_frames]), "inter_volume_max": np.max(volume_list),
            "inter_volume_mean_last_5": np.mean(volume_list[-5:]),
            "inter_volume_last": volume_list[-1],
        }
        self.depth = {
            "inter_depth_mean": np.mean(depth_list), "inter_depth_contact": np.mean(np.array(depth_list)[contact_frames]), "inter_depth_max": np.max(depth_list),
            "inter_depth_mean_last_5": np.mean(depth_list[-5:]),
            "inter_depth_last": depth_list[-1]
        }
        self.contact_ratio = {
            "contact_ratio_mean": np.mean(ratio_list), "contact_ratio_contact": np.mean(np.array(ratio_list)[contact_frames]), "contact_ratio_max": np.max(ratio_list),
            "contact_ratio_mean_last_5": np.mean(ratio_list[-5:]),
            "contact_ratio_last": ratio_list[-1], "contact_frames": contact_frames_res
        }

        # IVU (Interpenetration Volume per contact Unit)
        # Filter out zero values for meaningful statistics (only frames with both contact and penetration)
        ivu_nonzero = [v for v in ivu_list if v > 0]
        self.ivu = {
            "ivu_mean": np.mean(ivu_list),
            "ivu_contact": np.mean(np.array(ivu_list)[contact_frames]) if len(contact_frames) > 0 else 0.0,
            "ivu_max": np.max(ivu_list),
            "ivu_mean_nonzero": np.mean(ivu_nonzero) if len(ivu_nonzero) > 0 else 0.0,
        }

        jerk_pos = compute_jerk(obj_poses[:,:3])
        jerk_ang = compute_jerk(obj_poses[:,3:6])

        self.jerk = {"jerk_pos": jerk_pos, "jerk_ang": jerk_ang}

        # Compute off-ground masks (following LatentHOI implementation)
        # Off-ground detection: object is moving if mean vertex displacement > 1cm between frames
        # IMPORTANT: Use the same frame range as ratio_list (start_id to end_id)
        if start_id == -1 or start_id == end_id:
            # Edge case: no valid frames, set single-element tensor to match ratio_list
            off_ground_masks = torch.zeros((1,), dtype=torch.int32)
        else:
            if isinstance(obj_vertices, torch.Tensor):
                obj_vertices_eval = obj_vertices[start_id:end_id]
            else:
                obj_vertices_eval = torch.tensor(obj_vertices[start_id:end_id])

            if len(obj_vertices_eval) > 1:
                obj_vertices_dis = obj_vertices_eval[1:] - obj_vertices_eval[:-1]
                obj_vertices_dis = torch.norm(obj_vertices_dis, dim=-1).mean(dim=-1)

                off_ground_masks = (obj_vertices_dis > 0.01).to(torch.int)
                off_ground_masks = torch.cat([torch.zeros((1,), dtype=torch.int32), off_ground_masks], dim=0)
            else:
                off_ground_masks = torch.zeros((len(obj_vertices_eval),), dtype=torch.int32)

        # Verify ratio_list and off_ground_masks have same length
        assert len(ratio_list) == len(off_ground_masks), \
            f"ratio_list ({len(ratio_list)}) and off_ground_masks ({len(off_ground_masks)}) must have same length"

        # Store ratio_list and off_ground_masks for combined Phy computation later
        # (Phy needs to combine both hands' contact ratios, done at higher level)
        self.ratio_list = ratio_list
        self.off_ground_masks = off_ground_masks

        # Placeholder phy dict (actual Phy computed in evaluate_seqs with both hands)
        self.phy = {
            "phy_mean": 0.0,
            "ratio_list": ratio_list,
            "ratio_list_for_phy": ratio_list_for_phy,  # Using phy_contact_threshold (100mm)
            "off_ground_masks": off_ground_masks,
        }

        return

    def compute_interpenetration_volume_depth_mesh_2_mesh(self, obj_faces, obj_vertices, sbj_faces, sbj_vertices, penetr_mask):
        """
        Original source: https://github.com/hwjiang1510/GraspTTA/tree/master/metric
        https://github.com/CGAL/cgal-swig-bindings
        """
        #if do_intersect_single_frame_cgal(sbj_vertices, sbj_faces, obj_vertices, obj_faces):
        volume = get_sample_intersect_volume(
            sample_info={
                "sbj_verts": sbj_vertices,
                "obj_verts": obj_vertices,
                "sbj_faces": sbj_faces,
                "obj_faces": obj_faces
            }, mode="voxels"  # voxels
        )
        if volume is None:
            volume = 0.0
            max_depth = 0.0
        else:
            float(volume*1e6)

        max_depth = self.compute_max_depth(obj_faces, obj_vertices, sbj_vertices, penetr_mask)
        # else:
        #     volume = 0.0
        #     max_depth = 0.0

        return max_depth, volume

    def compute_contact_ratio(self, obj_faces, obj_vertices, sbj_vertices, in_contact_threshold=0.005):
        """
        nr. sbj vertices / nr. sbj vertices close to object (below in_contact_threshold)
        """
        n_sbj_vertices = sbj_vertices.shape[0]

        n_verts_in_contact = np.sum(self._dist_to_closets_point_on_obj < in_contact_threshold)

        ratio = n_verts_in_contact / n_sbj_vertices

        return ratio

    def compute_max_depth(self, obj_faces, obj_vertices, sbj_vertices, penetr_mask):
        """
        Original source: https://github.com/hwjiang1510/GraspTTA/tree/master/metric/penetration.py
        """
        obj_mesh = trimesh.Trimesh(vertices=obj_vertices, faces=obj_faces)
        trimesh.repair.fix_normals(obj_mesh)

        if penetr_mask.sum() == 0:
            max_depth = 0.0
        else:
            max_depth = self._dist_to_closets_point_on_obj[penetr_mask == 1].max()

        return max_depth


def human_ground_interpenetration_depth(sbj_vertices, up_dir=2):
    verts_below_ground_mask = sbj_vertices[:, :, up_dir] < 0.0

    avg_depth = torch.mean(sbj_vertices[..., up_dir][verts_below_ground_mask]).item()

    return {"avg_ground_interpenetration_depth": avg_depth}




def compute_jerk(positions):
    # Calculate velocity by taking the first derivative of positions
    velocity = np.gradient(positions, axis=0)

    # Calculate acceleration by taking the first derivative of velocity
    acceleration = np.gradient(velocity, axis=0)

    # Calculate jerk by taking the first derivative of acceleration
    jerk = np.gradient(acceleration, axis=0)

    # If you want the magnitude of jerk for each time point:
    jerk_magnitude = np.linalg.norm(jerk, axis=1)

    return np.mean(jerk_magnitude)


def diversity():
    """
    Average L2 Pairwise Distance over multiple samples

    https://github.com/Khrylx/DLow/blob/master/motion_pred/eval.py
    https://arxiv.org/pdf/2003.08386.pdf
    """

    return


def pos_2_acc(pos_sequence_list: list):
    """
    (n_motions, seq_len, n_joints, n_features)
    """
    acc_sequence_list = []
    for pos_seq in pos_sequence_list:
        acc_seq = np.diff(pos_seq, n=2, axis=0)
        acc_sequence_list.append(acc_seq)

    return acc_sequence_list


def eval_PSKL_J_list(joint_pos_pred, joint_pos_gt, eval_seq_len=30):
    """
    https://github.com/sanweiliti/LEMO
    https://github.com/eth-ait/motion-transformer/blob/c134b266d2cdcc247a169c5369e3b3a747e65ee3/spl/evaluation_dist_metrics_amass.py#L379

    (Predicted, Ground Truth) and (Ground Truth, Predicted)

    :param joint_pos_pred: [batch_size/n_motions, (sequence_length/n_steps, n_joints, n_features)]
    :param joint_pos_gt: [batch_size/n_motions, (sequence_length/n_steps, n_joints, n_features)]
    :param eval_seq_len: number of frames

    """

    # compute acceleration
    joint_accel_pred = pos_2_acc(joint_pos_pred)
    joint_accel_gt = pos_2_acc(joint_pos_gt)

    results = {}

    all_gt_target_eval_len = split_into_equal_len_chunks_list(joint_accel_gt, eval_seq_len)
    # -> (batch_size, n_joints, eval_seq_len, feature_size)
    all_gt_target_eval_len = all_gt_target_eval_len.swapaxes(1, 2)

    ps_gt_test = power_spectrum(all_gt_target_eval_len)
    ent_gt_test = ps_entropy(ps_gt_test)

    results["entropy_gt_test"] = ent_gt_test.mean()

    results["entropy_prediction"] = list()
    results["kld_prediction_test"] = list()
    results["kld_test_prediction"] = list()

    pred_len = max([p.shape[0] for p in joint_accel_pred])

    for sec, frame in enumerate(range(0, pred_len - eval_seq_len + 1, 1)):
        joint_accel_stacked_pred = extract_chunk_stack_list(joint_accel_pred, frame, eval_seq_len)
        # -> (batch_size, n_joints, eval_seq_len, feature_size)
        joint_accel_stacked_pred = joint_accel_stacked_pred.swapaxes(1, 2)

        # compare a chunk of the predictions with the real data
        ps_pred = power_spectrum(joint_accel_stacked_pred)

        ent_pred = ps_entropy(ps_pred)
        results["entropy_prediction"].append(ent_pred.mean())

        kld_pred_test = ps_kld(ps_pred, ps_gt_test)
        results["kld_prediction_test"].append(kld_pred_test.mean())

        kld_test_pred = ps_kld(ps_gt_test, ps_pred)
        results["kld_test_prediction"].append(kld_test_pred.mean())

    mean_results = {}
    for k, v in results.items():
        if not np.isscalar(v):
            mean_results[k + "_mean"] = np.mean(v[::eval_seq_len])  # only take non overlapping
            mean_results[k + "_mean_overlap"] = np.mean(v)

    return {**mean_results, **results}


def eval_PSKL_J(joint_pos_pred, joint_pos_gt, eval_seq_len=30):
    """
    https://github.com/sanweiliti/LEMO
    https://github.com/eth-ait/motion-transformer/blob/c134b266d2cdcc247a169c5369e3b3a747e65ee3/spl/evaluation_dist_metrics_amass.py#L379

    (Predicted, Ground Truth) and (Ground Truth, Predicted)

    :param joint_pos_pred: (n_motions, sequence_length, n_joints, n_features)
    :param joint_pos_gt: (n_motions, sequence_length, n_joints, n_features)
    :param eval_seq_len: number of frames

    """

    # compute acceleration
    joint_accel_pred = np.diff(joint_pos_pred, n=2, axis=1)
    joint_accel_gt = np.diff(joint_pos_gt, n=2, axis=1)

    results = {}

    all_gt_target_eval_len = split_into_equal_len_chunks(joint_accel_gt, eval_seq_len)
    # -> (batch_size, n_joints, seq_len, feature_size)
    all_gt_target_eval_len = all_gt_target_eval_len.swapaxes(1, 2)

    ps_gt_test = power_spectrum(all_gt_target_eval_len)
    ent_gt_test = ps_entropy(ps_gt_test)

    results["entropy_gt_test"] = ent_gt_test.mean()

    results["entropy_prediction"] = list()
    results["kld_prediction_test"] = list()
    results["kld_test_prediction"] = list()

    # -> (batch_size, n_joints, seq_len, feature_size)
    joint_accel_pred = joint_accel_pred.swapaxes(1, 2)
    pred_len = joint_accel_pred.shape[2]

    for sec, frame in enumerate(range(0, pred_len - eval_seq_len + 1, 1)):
        # Compare 1 second chunk of the predictions with 1 second real data.
        ps_pred = power_spectrum(joint_accel_pred[:, :, frame:frame + eval_seq_len])

        ent_pred = ps_entropy(ps_pred)
        results["entropy_prediction"].append(ent_pred.mean())

        kld_pred_test = ps_kld(ps_pred, ps_gt_test)
        results["kld_prediction_test"].append(kld_pred_test.mean())

        kld_test_pred = ps_kld(ps_gt_test, ps_pred)
        results["kld_test_prediction"].append(kld_test_pred.mean())

    mean_results = {}
    for k, v in results.items():
        mean_results[k + "_mean"] = np.mean(v)

    return {**mean_results, **results}
