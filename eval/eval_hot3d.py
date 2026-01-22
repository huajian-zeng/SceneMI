# Copyright (c) Meta Platforms, Inc. and affiliates.

import smplx
import trimesh
import os
import tqdm
import torch
import torch.nn.functional as F
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import pdist, squareform
from eval.metrics.metrics import ObjectContactMetrics
from pytorch3d.transforms.rotation_conversions import rotation_6d_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d


# HOT3D object name to mesh UID mapping
HOT3D_OBJECT_MESH_UID = {
    'aria_small': '111305855142671',
    'birdhouse_toy': '195041665639898',
    'bottle_bbq': '106434519822892',
    'bottle_mustard': '261746112525368',
    'bottle_ranch': '70709727230291',
    'bowl': '194930206998778',
    'can_parmesan': '171735388712249',
    'can_soup': '98604936546412',
    'can_tomato_sauce': '183136364331389',
    'carton_milk': '125863066770940',
    'carton_oj': '204462113746498',
    'cellphone': '5462893327580',
    'coffee_pot': '228358276546933',
    'dino_toy': '208243983021975',
    'dumbbell_5lb': '27078911029651',
    'dvd_remote': '249541253457812',
    'flask': '4111539686391',
    'food_vegetables': '96945373046044',
    'food_waffles': '253405647833885',
    'holder_black': '232501673989606',
    'holder_gray': '143541090750632',
    'keyboard': '37787722328019',
    'mouse': '265826671143948',
    'mug_patterned': '117658302265452',
    'mug_white': '223371871635142',
    'plate_bamboo': '248247003992116',
    'potato_masher': '79582884925181',
    'puzzle_toy': '106957734975303',
    'spatula_red': '270231216246839',
    'spoon_wooden': '225397651484143',
    'vase': '163340972252026',
    'whiteboard_eraser': '258906041248094',
    'whiteboard_marker': '238686662724712',
}

HOT3D_MESH_PATH = '/mnt/ssd/DataSpace/Public/hot3d_data/assets'

# Default decimation ratio for object meshes
default_decimation_ratio = 0.01

special_decimation_ratios = {
    'keyboard': 0.02,
    'coffee_pot': 0.02,
    'dino_toy': 0.02,
    'puzzle_toy': 0.02,
}


def rotation_6d_to_matrix_local(d6: torch.Tensor) -> torch.Tensor:
    """
    Converts 6D rotation representation by Zhou et al. [1] to rotation matrix
    using Gram--Schmidt orthogonalization per Section B of [1].
    Args:
        d6: 6D rotation representation, of size (*, 6)

    Returns:
        batch of rotation matrices of size (*, 3, 3)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def compute_all_metrics(_vertices_sbj, _faces_sbj, _verts_obj, _faces_obj, obj_poses, start_id, end_id, fps=15, eval_contact_last_x_frames_only=False,
                        eval_contact_evenly_distributed=False, eval_contact_n_frames=5, device=None) -> dict:

    # Use distance-based contact for HOT3D because object meshes may have topology issues
    # (non-watertight, holes, wrong normals) causing unreliable penetration detection.
    # Use default 5mm threshold. Note: HOT3D GT Phy is ~14% due to larger hand-object distances
    # in egocentric RGB-based data compared to GRAB motion capture data.
    contact_collision_metric = ObjectContactMetrics(device, use_distance_based_contact=True, contact_threshold=0.005, phy_contact_threshold=0.100)

    if eval_contact_last_x_frames_only:
        contact_collision_metric.compute_metrics(sbj_vertices=_vertices_sbj[-eval_contact_n_frames:],
                                                    sbj_faces=_faces_sbj,
                                                    obj_vertices=_verts_obj[-eval_contact_n_frames:], obj_faces=_faces_obj,
                                                    obj_poses=obj_poses.detach().cpu(), start_id=start_id, end_id=end_id)
    elif eval_contact_evenly_distributed:
        frames = np.linspace(start=0, stop=_verts_obj.shape[0] - 1, num=eval_contact_n_frames).round()
        contact_collision_metric.compute_metrics(sbj_vertices=_vertices_sbj[frames],
                                                    sbj_faces=_faces_sbj,
                                                    obj_vertices=_verts_obj[frames], obj_faces=_faces_obj,
                                                    obj_poses=obj_poses.detach().cpu(), start_id=start_id, end_id=end_id)
    else:
        contact_collision_metric.compute_metrics(sbj_vertices=_vertices_sbj.detach().cpu(), sbj_faces=_faces_sbj.detach().cpu(),
                                                    obj_vertices=_verts_obj.detach().cpu(), obj_faces=_faces_obj.detach().cpu(),
                                                    obj_poses=obj_poses.detach().cpu(), start_id=start_id, end_id=end_id)

    volume_pred = contact_collision_metric.volume
    depth_pred = contact_collision_metric.depth
    contact_ratio_pred = contact_collision_metric.contact_ratio
    ivu_pred = contact_collision_metric.ivu
    jerk = contact_collision_metric.jerk
    phy = contact_collision_metric.phy

    # Explicitly cleanup multiprocessing pool to avoid resource leaks
    contact_collision_metric.cleanup()

    return {**volume_pred, **depth_pred, **contact_ratio_pred, **ivu_pred, **jerk, **phy}


def nearest_point(A, B, topk=1):
    # Ensure tensors are on the same device
    assert A.device == B.device, "Both tensors must be on the same device"

    # Calculate pairwise distances
    dists = torch.cdist(A, B)

    # Get the minimum distance and index
    # get top 5 nearest points
    C, D = torch.topk(dists, topk, dim=2, largest=False)

    return C, D


class EvalNodeHOT3D:
    """Evaluation node for HOT3D dataset."""

    def __init__(self, mano_model_path, obj_model_path=None):
        """
        Initialize HOT3D evaluator.

        Args:
            mano_model_path: Path to MANO model files
            obj_model_path: Path to HOT3D object meshes (default: HOT3D_MESH_PATH)
        """
        self.mano_model_path = mano_model_path
        self.obj_model_path = obj_model_path if obj_model_path else HOT3D_MESH_PATH

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load HOT3D file names mapping
        self.id_dict = {}
        file_names_path = 'dataset/file_names_hot3d.txt'
        if os.path.exists(file_names_path):
            with open(file_names_path, 'r') as file:
                for line in file:
                    line = line.strip()
                    value, key = line.split(',', 1)
                    self.id_dict[key] = value

    def parse_seq_name(self, seq_name):
        """
        Parse HOT3D sequence name.
        Format: P0001_4bf4e21a_aria_small_000
        Returns: (subject_id, session_id, object_name, sequence_idx)
        """
        parts = seq_name.split('_')
        sbj_id = parts[0]  # P0001
        session_id = parts[1]  # 4bf4e21a
        # Object name is everything between second underscore and last underscore
        obj_name = '_'.join(parts[2:-1])
        seq_idx = parts[-1]  # 000
        return sbj_id, session_id, obj_name, seq_idx

    def load_object_mesh(self, obj_name):
        """Load HOT3D object mesh by name."""
        if obj_name not in HOT3D_OBJECT_MESH_UID:
            print(f"Warning: Object {obj_name} not in HOT3D mapping, using placeholder")
            return trimesh.creation.box(extents=[0.05, 0.05, 0.05])

        mesh_uid = HOT3D_OBJECT_MESH_UID[obj_name]
        obj_mesh_path = os.path.join(self.obj_model_path, mesh_uid + ".glb")

        if os.path.exists(obj_mesh_path):
            obj_mesh = trimesh.load(obj_mesh_path, force='mesh')
            # Simplify mesh for evaluation
            decimation_ratio = special_decimation_ratios.get(obj_name, default_decimation_ratio)
            target_faces = max(int(len(obj_mesh.faces) * decimation_ratio), 100)
            obj_mesh = obj_mesh.simplify_quadratic_decimation(target_faces)
            trimesh.repair.fix_normals(obj_mesh)
            return obj_mesh
        else:
            print(f"Warning: Object mesh not found at {obj_mesh_path}, using placeholder")
            return trimesh.creation.box(extents=[0.05, 0.05, 0.05])

    def evaluate_seqs(self, samples, seq_names, seq_lens, samples_kf=None, eval_physics=False,
                      eval_grasp_reference=False, num_reps=1, num_downsample_frames=15, fps_data=15):
        """
        Evaluate generated sequences.

        Args:
            samples: Generated motion samples [N, 1, T, D]
            seq_names: List of sequence names
            seq_lens: List of sequence lengths
            samples_kf: Ground truth keyframes for grasp reference evaluation
            eval_physics: Whether to evaluate physics metrics (penetration, contact)
            eval_grasp_reference: Whether to evaluate grasp reference accuracy
            num_reps: Number of repetitions
            num_downsample_frames: Number of frames to downsample to
            fps_data: FPS of data (15 for HOT3D)
        """
        inter_volume = []
        inter_depth = []
        inter_depth_max = []
        contact_ratio = []
        ivu = []
        jerk_pos = []
        jerk_ang = []
        phy = []  # Physical Plausibility
        acc_glob_pos_list = []
        acc_loc_pos_list = []
        acc_glob_rot_list = []
        acc_loc_rot_list = []
        t_vel_list = []
        num_contact_frames = []
        handedness_list = []
        grasp_error_list = []
        wrist_pos = []

        for seq, seq_name in enumerate(seq_names[:samples.shape[0]]):
            seq_len = min(seq_lens[0][seq], 150)

            # Parse sequence name
            sbj_id, session_id, obj_name, seq_idx = self.parse_seq_name(seq_name)

            frames_per_pose_input = seq_len // num_downsample_frames
            downsampled_idcs = np.arange(0, seq_len, frames_per_pose_input)[:num_downsample_frames]
            feature_vec_full = samples[seq][0]
            feature_vec = feature_vec_full[1:]  # remove pre-transition frame

            # Create MANO models with generic templates (HOT3D uses flat_hand_mean=False)
            self.mano_model_l = smplx.create(
                self.mano_model_path, model_type="mano", use_pca=True,
                flat_hand_mean=False, is_rhand=False,
                batch_size=num_downsample_frames, num_pca_comps=24
            ).to(self.device)
            self.mano_model_r = smplx.create(
                self.mano_model_path, model_type="mano", use_pca=True,
                flat_hand_mean=False, is_rhand=True,
                batch_size=num_downsample_frames, num_pca_comps=24
            ).to(self.device)

            hand_l, hand_r, aa_l, aa_r = self.get_mano_obj_seq(feature_vec[downsampled_idcs], num_downsample_frames)

            wrist_pos.append(np.concatenate(
                (hand_l.joints.detach().cpu().numpy(), hand_r.joints.detach().cpu().numpy()), axis=1
            ))

            if samples_kf is not None and eval_grasp_reference:
                feature_vec_kf = samples_kf[seq][:1, :, -1].repeat(num_downsample_frames, 1)
                hand_l_kf, hand_r_kf, _, _ = self.get_mano_obj_seq(feature_vec_kf, num_downsample_frames)

            # Load object mesh
            obj_mesh = self.load_object_mesh(obj_name)

            # Evaluate accelerations
            acc_glob_pos, acc_loc_pos, acc_glob_rot, acc_loc_rot = self.evaluate_accelerations(
                hand_l, hand_r, aa_l, aa_r
            )
            acc_glob_pos_list.append(acc_glob_pos.detach().cpu().numpy())
            acc_loc_pos_list.append(acc_loc_pos.detach().cpu().numpy())
            acc_glob_rot_list.append(acc_glob_rot.detach().cpu().numpy())
            acc_loc_rot_list.append(acc_loc_rot.detach().cpu().numpy())

            if eval_grasp_reference:
                t_vel = self.evaluate_tvel(feature_vec_full)
                handedness, grasp_error = self.evaluate_handedness_and_grasp_error(
                    feature_vec, feature_vec_kf, hand_l, hand_r, hand_l_kf, hand_r_kf, obj_mesh
                )
                handedness_list.append(handedness)
                grasp_error_list.append(grasp_error.detach().cpu().numpy())
                t_vel_list.append(t_vel * fps_data)
                print('handedness accuracy', np.mean(handedness_list))
                print('grasp_error', np.mean(grasp_error_list))
                print('transition_velocity', np.mean(t_vel_list))

            if eval_physics:
                # IMPORTANT: Use downsampled feature_vec to match hand meshes
                # (hand_l/hand_r were created from feature_vec[downsampled_idcs])
                res_l, res_r = self.evaluate_physics(
                    feature_vec[downsampled_idcs], hand_l, hand_r, obj_mesh, num_downsample_frames
                )

                inter_volume.append(np.mean([res_l['inter_volume_mean'] + res_r['inter_volume_mean']]) * 1e6)
                inter_depth.append(np.mean([res_l['inter_depth_mean'] + res_r['inter_depth_mean']]) * 1e3)
                inter_depth_max.append(np.max([res_l['inter_depth_max'], res_r['inter_depth_mean']]) * 1e3)
                contact_ratio.append(np.mean([res_l['contact_ratio_contact'], res_r['contact_ratio_contact']]))
                # IVU: use mean of both hands' ivu_contact (during contact frames)
                ivu.append(np.mean([res_l['ivu_contact'], res_r['ivu_contact']]))
                jerk_pos.append(res_l['jerk_pos'])
                jerk_ang.append(res_l['jerk_ang'])

                # Physical Plausibility: use ratio_list_for_phy (100mm threshold) for Phy calculation
                # This is separate from contact_ratio which uses 5mm threshold
                ratio_list_for_phy_l = res_l.get('ratio_list_for_phy', res_l.get('ratio_list', []))
                ratio_list_for_phy_r = res_r.get('ratio_list_for_phy', res_r.get('ratio_list', []))
                off_ground_masks = res_l.get('off_ground_masks', res_r.get('off_ground_masks', None))

                if off_ground_masks is not None and (ratio_list_for_phy_l or ratio_list_for_phy_r):
                    # Combine contact ratios from both hands (sum) or use single hand
                    if ratio_list_for_phy_l and ratio_list_for_phy_r:
                        in_contact_ratio = torch.tensor([x + y for x, y in zip(ratio_list_for_phy_l, ratio_list_for_phy_r)])
                    elif ratio_list_for_phy_r:
                        in_contact_ratio = torch.tensor(ratio_list_for_phy_r)
                    else:
                        in_contact_ratio = torch.tensor(ratio_list_for_phy_l)

                    in_contact_flag = (in_contact_ratio > 0.02).to(torch.int)  # >2% combined contact
                    off_ground_mask_bool = off_ground_masks > 0

                    if off_ground_mask_bool.sum() > 0:
                        # Phy = proportion of off-ground frames with good contact (>2%)
                        phy_val = (torch.masked_select(in_contact_flag, off_ground_mask_bool).sum() / off_ground_mask_bool.sum()).item()
                    else:
                        phy_val = 0.0
                    phy.append(phy_val)

        res_dict = {}

        od_metric = self.evaluate_overall_diversity(np.array(wrist_pos), downsampled_idcs.shape[0])

        res_dict['acc_glob_pos'] = np.array(acc_glob_pos_list)
        res_dict['acc_loc_pos'] = np.array(acc_loc_pos_list)
        res_dict['acc_glob_rot'] = np.array(acc_glob_rot_list)
        res_dict['acc_loc_rot'] = np.array(acc_loc_rot_list)
        res_dict['t_vels'] = np.array(t_vel_list)

        res_dict['overall_diversity'] = od_metric

        if num_reps > 1:
            res_dict['sample_diversity'] = od_metric

        if eval_grasp_reference:
            res_dict['handedness'] = np.array(handedness_list)
            res_dict['grasp_error'] = np.array(grasp_error_list)

        if eval_physics:
            res_dict['inter_volume'] = np.array(inter_volume)
            res_dict['inter_depth'] = np.array(inter_depth)
            res_dict['inter_depth_max'] = np.array(inter_depth_max)
            res_dict['contact_ratio'] = np.array(contact_ratio)
            res_dict['ivu'] = np.array(ivu)
            res_dict['jerk_pos'] = np.array(jerk_pos)
            res_dict['jerk_ang'] = np.array(jerk_ang)
            res_dict['num_contact_frames'] = np.array(num_contact_frames)
            res_dict['phy'] = np.array(phy)

            res_dict['inter_volume_mean'] = np.mean(inter_volume) if inter_volume else 0
            res_dict['inter_depth_mean'] = np.mean(inter_depth) if inter_depth else 0
            res_dict['contact_ratio_mean'] = np.mean(contact_ratio) if contact_ratio else 0
            res_dict['ivu_mean'] = np.mean(ivu) if ivu else 0
            res_dict['jerk_pos_mean'] = np.mean(jerk_pos) if jerk_pos else 0
            res_dict['jerk_ang_mean'] = np.mean(jerk_ang) if jerk_ang else 0
            res_dict['num_contact_frames_mean'] = np.mean(num_contact_frames) if num_contact_frames else 0
            res_dict['phy_mean'] = np.mean(phy) if phy else 0

        return res_dict

    def get_mano_obj_seq(self, feature_vec, seq_len_eval):
        """Get MANO hand sequences from feature vector."""
        if isinstance(feature_vec, torch.Tensor):
            feature_vec = feature_vec.clone().detach().to(self.device)
        else:
            feature_vec = torch.tensor(feature_vec).to(self.device)

        pos_left = feature_vec[:, :3]
        pos_right = feature_vec[:, 3:6]

        joint_rotations_l = feature_vec[:, 6:30]
        joint_rotations_r = feature_vec[:, 36:60]

        aa_l = feature_vec[:, 6:30].clone().mm(self.mano_model_l.hand_components).reshape(-1, 15, 3)
        aa_r = feature_vec[:, 36:60].clone().mm(self.mano_model_r.hand_components).reshape(-1, 15, 3)

        global_orient_l = matrix_to_axis_angle(
            rotation_6d_to_matrix_local(feature_vec[:, 30:36]).reshape(-1, 1, 3, 3)
        )
        global_orient_r = matrix_to_axis_angle(
            rotation_6d_to_matrix_local(feature_vec[:, 60:66]).reshape(-1, 1, 3, 3)
        )

        aa_l = torch.cat((global_orient_l, aa_l), axis=1)
        aa_r = torch.cat((global_orient_r, aa_r), axis=1)

        trans_l = pos_left - self.mano_model_l(
            hand_pose=torch.zeros((seq_len_eval, 24)).to(self.device)
        ).joints[0, 0]
        trans_r = pos_right - self.mano_model_r(
            hand_pose=torch.zeros((seq_len_eval, 24)).to(self.device)
        ).joints[0, 0]

        hand_seq_l = self.mano_model_l(
            hand_pose=joint_rotations_l,
            global_orient=global_orient_l.squeeze(1),
            transl=trans_l,
        )

        hand_seq_r = self.mano_model_r(
            hand_pose=joint_rotations_r,
            global_orient=global_orient_r.squeeze(1),
            transl=trans_r,
        )

        return hand_seq_l, hand_seq_r, aa_l, aa_r

    def evaluate_overall_diversity(self, wrist_pos, num_downsampled_frames=15):
        """Evaluate overall diversity of generated samples."""
        pairwise_distances = []

        pairwise_distances.append(
            np.mean(
                pdist(
                    wrist_pos.reshape(len(wrist_pos), -1),
                    metric="euclidean",
                )
            )
            / num_downsampled_frames
        )

        return np.mean(pairwise_distances)

    def evaluate_sample_diversity(self, wrist_pos, num_downsampled_frames=15):
        """Evaluate sample diversity."""
        pairwise_distance = np.mean(
            pdist(
                wrist_pos.reshape(wrist_pos.shape[0], -1),
                metric="euclidean",
            )
        ) / num_downsampled_frames

        return pairwise_distance

    def evaluate_handedness_and_grasp_error(self, feature_vec, feature_vec_kf, hand_l, hand_r,
                                            hand_l_kf, hand_r_kf, object_mesh, second_hand_thresh=0.05):
        """Evaluate handedness accuracy and grasp error."""
        if isinstance(feature_vec, torch.Tensor):
            feature_vec = feature_vec.clone().detach().to(self.device)
        else:
            feature_vec = torch.tensor(feature_vec).to(self.device)
        if isinstance(feature_vec_kf, torch.Tensor):
            feature_vec_kf = feature_vec_kf.clone().detach().to(self.device)
        else:
            feature_vec_kf = torch.tensor(feature_vec_kf).to(self.device)

        obj_rot = rotation_6d_to_matrix_local(feature_vec[:1, -6:]).reshape(-1, 3, 3)
        obj_rot_kf = rotation_6d_to_matrix_local(feature_vec_kf[:1, -6:]).reshape(-1, 3, 3)

        obj_verts = torch.matmul(
            torch.tensor(object_mesh.vertices, dtype=torch.float32).to(self.device), obj_rot
        )
        obj_verts += feature_vec[:1, np.newaxis, -9:-6]

        obj_verts_kf = torch.matmul(
            torch.tensor(object_mesh.vertices, dtype=torch.float32).to(self.device), obj_rot_kf
        )
        obj_verts_kf += feature_vec_kf[:1, np.newaxis, -9:-6]

        hand_l_verts = hand_l.vertices[:1].clone().detach() if isinstance(hand_l.vertices, torch.Tensor) else torch.tensor(hand_l.vertices[:1])
        hand_r_verts = hand_r.vertices[:1].clone().detach() if isinstance(hand_r.vertices, torch.Tensor) else torch.tensor(hand_r.vertices[:1])
        hand_l_kf_verts = hand_l_kf.vertices[:1].clone().detach() if isinstance(hand_l_kf.vertices, torch.Tensor) else torch.tensor(hand_l_kf.vertices[:1])
        hand_r_kf_verts = hand_r_kf.vertices[:1].clone().detach() if isinstance(hand_r_kf.vertices, torch.Tensor) else torch.tensor(hand_r_kf.vertices[:1])

        l_nearest = nearest_point(hand_l_verts, obj_verts.clone().detach())[0].min()
        r_nearest = nearest_point(hand_r_verts, obj_verts.clone().detach())[0].min()

        l_nearest_kf = nearest_point(hand_l_kf_verts, obj_verts_kf.clone().detach())[0].min()
        r_nearest_kf = nearest_point(hand_r_kf_verts, obj_verts_kf.clone().detach())[0].min()

        hand_correct = 0
        both_hands = False

        hand_idx = torch.argmin(torch.hstack([l_nearest_kf, r_nearest_kf]))
        hand_idx_pred = torch.argmin(torch.hstack([l_nearest, r_nearest]))
        second_hand_pred = r_nearest if hand_idx_pred == 0 else l_nearest
        both_hands_pred = True if second_hand_pred < second_hand_thresh else False

        if hand_idx == 0:
            hand_joint_ids = np.arange(16)
            if r_nearest_kf < second_hand_thresh:
                hand_joint_ids = np.arange(32)
                both_hands = True
        else:
            hand_joint_ids = np.arange(16, 32)
            if l_nearest_kf < second_hand_thresh:
                hand_joint_ids = np.arange(32)
                both_hands = True

        if (both_hands and both_hands_pred) or (hand_idx_pred == hand_idx):
            hand_correct = 1

        hand_joints = torch.cat((hand_l.joints[0], hand_r.joints[0]), dim=0)
        hand_joints_kf = torch.cat((hand_l_kf.joints[0], hand_r_kf.joints[0]), dim=0)

        grasp_error = torch.mean(
            torch.norm(
                hand_joints[hand_joint_ids] - hand_joints_kf[hand_joint_ids], dim=-1
            ),
            axis=-1,
        )

        return hand_correct, grasp_error

    def evaluate_accelerations(self, hand_l, hand_r, aa_l, aa_r):
        """Evaluate motion accelerations for smoothness."""
        wrist_pos_l = hand_l.joints[:, :1]
        wrist_pos_r = hand_r.joints[:, :1]

        joint_pos_l = hand_l.joints[:, 1:]
        joint_pos_r = hand_r.joints[:, 1:]

        wrist_rot_l = aa_l[:, :1]
        wrist_rot_r = aa_r[:, :1]

        joint_rot_l = aa_l[:, 1:]
        joint_rot_r = aa_r[:, 1:]

        wrist_pos = torch.cat((wrist_pos_l, wrist_pos_r), axis=1)
        joints_relative = torch.cat(
            ((joint_pos_l - wrist_pos_l), (joint_pos_r - wrist_pos_r)), axis=1
        )

        wrist_rot = torch.cat((wrist_rot_l, wrist_rot_r), axis=1)
        joint_rot = torch.cat((joint_rot_l, joint_rot_r), axis=1)

        # Compute velocity by taking the first derivative of the position
        velocity_glob = torch.gradient(wrist_pos, axis=0)[0]
        velocity_loc = torch.gradient(joints_relative, axis=0)[0]
        velocity_glob_rot = torch.gradient(wrist_rot, axis=0)[0]
        velocity_loc_rot = torch.gradient(joint_rot, axis=0)[0]

        # Compute acceleration by taking the first derivative of the velocity
        acc_glob = torch.mean(torch.abs(torch.gradient(velocity_glob, axis=0)[0]))
        acc_loc = torch.mean(torch.abs(torch.gradient(velocity_loc, axis=0)[0]))
        acc_glob_rot = torch.mean(torch.abs(torch.gradient(velocity_glob_rot, axis=0)[0]))
        acc_loc_rot = torch.mean(torch.abs(torch.gradient(velocity_loc_rot, axis=0)[0]))

        return acc_glob, acc_loc, acc_glob_rot, acc_loc_rot

    def evaluate_tvel(self, feature_vec):
        """Evaluate transition velocity."""
        t_vel = np.linalg.norm(feature_vec[1, :6] - feature_vec[0, :6])
        return t_vel

    def evaluate_physics(self, feature_vec, hand_seq_l, hand_seq_r, obj_mesh, downsampled_seq_len):
        """Evaluate physics metrics (penetration, contact)."""
        obj_verts = obj_mesh.vertices

        feature_vec = torch.tensor(feature_vec).to(self.device)
        obj_rot = rotation_6d_to_matrix_local(feature_vec[:, -6:]).reshape(-1, 3, 3)
        obj_verts = torch.matmul(
            torch.tensor(obj_verts, dtype=torch.float32).to(self.device), obj_rot
        )
        obj_verts += feature_vec[:, np.newaxis, -9:-6]

        obj_rot_vec = R.from_matrix(obj_rot.detach().cpu().numpy()).as_rotvec()
        obj_poses = np.concatenate(
            (feature_vec[:, -9:-6].detach().cpu().numpy(), obj_rot_vec), axis=-1
        )

        res_dict_l = compute_all_metrics(
            hand_seq_l.vertices.to(self.device),
            torch.tensor(self.mano_model_l.faces.astype(np.int32)).to(self.device),
            obj_verts.clone().detach(),
            torch.tensor(obj_mesh.faces.astype(np.int32)).to(self.device),
            torch.tensor(obj_poses).to(self.device),
            0, downsampled_seq_len, fps=15, device=self.device
        )
        res_dict_r = compute_all_metrics(
            hand_seq_r.vertices.to(self.device),
            torch.tensor(self.mano_model_r.faces.astype(np.int32)).to(self.device),
            obj_verts.clone().detach(),
            torch.tensor(obj_mesh.faces.astype(np.int32)).to(self.device),
            torch.tensor(obj_poses).to(self.device),
            0, downsampled_seq_len, fps=15, device=self.device
        )

        return res_dict_l, res_dict_r

    def get_start_end_idcs(self, hand_seq, obj_poses, thresh=0.2):
        """Get start and end indices based on hand-object distance."""
        hand_obj_dist = np.linalg.norm(
            hand_seq.joints[:, 0].cpu().detach().numpy() - obj_poses[:, :3], axis=-1
        )
        close_frames = np.where(hand_obj_dist < thresh)[0]
        if close_frames.shape[0] > 0:
            start_idx = close_frames[0]
            end_idx = close_frames[-1]
        else:
            start_idx = -1
            end_idx = -1

        return start_idx, end_idx
