# Copyright (c) Meta Platforms, Inc. and affiliates.

# Python
import argparse
import json
import os
import shutil

# Thirdparty
import aitviewer
import numpy as np
import scipy
import torch
import torch.nn.functional as F
import trimesh
import trimesh.registration
from aitviewer.headless import HeadlessRenderer
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.meshes import Meshes
from aitviewer.renderables.point_clouds import PointClouds
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer
from pathlib import Path
from pytorch3d.transforms.rotation_conversions import rotation_6d_to_matrix
from scipy.spatial.transform import Rotation as R
from vis_utils import GENDER_MAP, make_mano_sequence_wt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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



hand_r_mesh_color = (121 / 255.0, 119 / 255.0, 158 / 255.0, 1.0)
hand_l_mesh_color = (158 / 255.0, 121 / 255.0, 119 / 255.0, 1.0)
obj_mesh_color = (121 / 255.0, 140 / 255.0, 119 / 255.0, 1.0)
keyframe_color = (50 / 255, 131 / 255, 131 / 255, 206 / 255)
pc_hand_color = (200 / 255, 85 / 255, 85 / 255, 0.6)



def render_sequence(
    pose_data_path,
    keyframe_vis=False,
    pre_grasp=False,
    save_video=False,
    vis_gt=False,
    num_reps=1,
    resolution='high',
    range_min=0,
    range_max=20,
    dataset='grab',
    output_fps=30,
    show_scene=False,
    local_scenes_path=None,
    scene_point_size=3.0,
):
    assert range_max > range_min, "range_max must be greater than range_min"

    if resolution == 'high':
        resolution = (4000, 3000)
    elif resolution == 'medium':
        resolution = (2000, 1500)
    else:
        resolution = (500, 375)

    # Initialize Viewer
    v = (
            HeadlessRenderer(size=resolution) if save_video else Viewer(size=resolution)
        )

    # Set playback FPS to control animation speed
    # This is the key setting that determines real-time playback speed
    v.playback_fps = output_fps

    ### Camera settings
    v.scene.camera.fov = 40
    v.scene.camera.target = [0.0, 0.218, -0.093]
    v.scene.camera.position = [0.0, 0.65, 2.152]
    v.scene.camera.up = [0, 1.0, 0]
    v.scene.floor.position = [0.0, -0.4, 0.0]
    ### Further adjustments
    v.auto_set_camera_target = False
    v.auto_set_floor = False
    v.scene.remove(v.scene.lights[0])
    v.scene.remove(v.scene.origin)


    # Load results file for both generated and GT visualization
    # For GT visualization, we use data_id from results to load GT from dataset
    text_file = pose_data_path.replace('.npy', '.txt')
    len_file = pose_data_path.replace('.npy', '_len.txt')
    feature_vec_in = (
        np.load(pose_data_path, allow_pickle=True)
    )

    # Read in text prompts
    with open(text_file, "r") as f:
        texts = np.asarray([f.read().splitlines()])[0]

    # Read in sequence lengths
    with open(len_file, "r") as f:
        lengths = np.asarray([f.read().splitlines()])[0]

    range_max = min(len(texts), range_max)

    # Select file names mapping based on dataset
    if dataset == 'hot3d':
        file_names_path = "dataset/file_names_hot3d.txt"
    elif dataset == 'egodex':
        file_names_path = "dataset/EGODEX_HANDS/file_names.txt"
    else:
        file_names_path = "dataset/file_names.txt"

    id_dict = {}
    if os.path.exists(file_names_path):
        with open(file_names_path, "r") as file:
            for line in file:
                line = line.strip()
                seq_id, seq_name = line.split(",", 1)
                # Map sequence name to sequence ID (e.g., "s1_apple_offhand_1" -> "000002")
                id_dict[seq_name] = seq_id


    count = 0
    sample_text_mapping = {}  # Mapping from sample index to text

    import time
    total_sequences = (range_max - range_min)
    print(f"\n[DEBUG VIS] Starting visualization of {total_sequences} sequences")
    print(f"[DEBUG VIS] num_reps={num_reps}, range_min={range_min}, range_max={range_max}")
    print(f"[DEBUG VIS] save_video={save_video}, vis_gt={vis_gt}, dataset={dataset}")
    vis_start_time = time.time()

    for rep in range(num_reps):
        for i in range(range_min // num_reps, range_max // num_reps):
            seq_start_time = time.time()
            # Get sequence name from results file (same for both generated and GT)
            seq_name = feature_vec_in.item()['data_id'][i]
            # For HOT3D and EgoDex, seq_name is the same as seq_id (no mapping needed)
            if dataset in ['hot3d', 'egodex']:
                seq_id = seq_name
            else:
                seq_id = id_dict[seq_name]

            # Parse sequence name based on dataset format
            if dataset == 'hot3d':
                # HOT3D format: P0001_4bf4e21a_aria_small_000
                # or P0001_10a27bf7_cellphone_000
                parts = seq_name.split('_')
                sbj_id = parts[0]  # P0001
                # Object name is everything between second underscore and last underscore
                # e.g., aria_small from P0001_4bf4e21a_aria_small_000
                obj_name = '_'.join(parts[2:-1])
                intent_name = parts[-1]  # 000
            elif dataset == 'egodex':
                # EgoDex format: basic_pick_place_0
                # Use generic subject ID since EgoDex doesn't have subject-specific templates
                sbj_id = 'generic'
                obj_name = 'object'  # EgoDex objects are diverse, use placeholder
                intent_name = seq_name.split('_')[-1]
            else:
                # GRAB format: S1_ChocolateSim_C13
                sbj_id = seq_name.split('_')[0]
                obj_name = seq_name.split('_')[1]
                intent_name = seq_name.split('_')[2]

            data = [[seq_id, sbj_id, obj_name, intent_name]]

            print(f"\n[DEBUG VIS] Processing sequence {count+1}/{total_sequences}: {seq_name}")
            print(f"[DEBUG VIS]   obj_name={obj_name}, sbj_id={sbj_id}")

            # Load hand templates based on dataset
            if dataset in ['hot3d', 'egodex']:
                # HOT3D and EgoDex use generic MANO hand templates
                sbj_vtemp_lhand = None
                sbj_vtemp_rhand = None
            else:
                sbj_vtemp_lhand = trimesh.load("assets/" + GENDER_MAP[sbj_id] + "/" + sbj_id + "_lhand.ply")
                sbj_vtemp_rhand = trimesh.load("assets/" + GENDER_MAP[sbj_id] + "/" + sbj_id + "_rhand.ply")

            # Load MANO hand models
            # HOT3D uses 15D PCA, GRAB uses 24D PCA
            num_pca = 15 if dataset == 'hot3d' else 24

            # flat_hand_mean: True for GRAB/EgoDex, False for HOT3D
            # (consistent with visualize_grab_representation.py)
            use_flat_hand_mean = (dataset != 'hot3d')

            if sbj_vtemp_lhand is not None:
                smpl_layer_lhand = SMPLLayer(
                    model_type="mano",
                    use_pca=args.is_pca,
                    v_template=sbj_vtemp_lhand.vertices,
                    flat_hand_mean=use_flat_hand_mean,
                    is_rhand=False,
                    num_pca_comps=num_pca,
                )
                smpl_layer_rhand = SMPLLayer(
                    model_type="mano",
                    use_pca=args.is_pca,
                    v_template=sbj_vtemp_rhand.vertices,
                    flat_hand_mean=use_flat_hand_mean,
                    is_rhand=True,
                    num_pca_comps=num_pca,
                )
            else:
                # HOT3D/EgoDex: use default MANO templates
                # HOT3D: flat_hand_mean=False, EgoDex: flat_hand_mean=True
                smpl_layer_lhand = SMPLLayer(
                    model_type="mano",
                    use_pca=args.is_pca,
                    flat_hand_mean=use_flat_hand_mean,
                    is_rhand=False,
                    num_pca_comps=num_pca,
                )
                smpl_layer_rhand = SMPLLayer(
                    model_type="mano",
                    use_pca=args.is_pca,
                    flat_hand_mean=use_flat_hand_mean,
                    is_rhand=True,
                    num_pca_comps=num_pca,
                )

            if vis_gt:
                # Load GT motion from dataset directory using seq_id (files are named by numeric ID)
                if dataset == 'hot3d':
                    gt_path = os.path.join('dataset/HOT3D_HANDS/diffh2o_representation_full', seq_name + '.npy')
                elif dataset == 'egodex':
                    gt_path = os.path.join('dataset/EGODEX_HANDS/diffh2o_representation_grasp', seq_id + '.npy')
                else:
                    gt_path = os.path.join('dataset/GRAB_HANDS/diffh2o_representation_full', seq_id + '.npy')
                feature_vec = np.load(gt_path)
            else:
                feature_vec = feature_vec_in.item()["motion"][
                    rep * (range_max-range_min) // num_reps + i
                ][
                    0
                ]

            # Truncate to actual sequence length (if available)
            sample_idx = rep * (range_max - range_min) // num_reps + i
            if sample_idx < len(lengths):
                actual_len = int(lengths[sample_idx])
                if actual_len > 0 and actual_len < feature_vec.shape[0]:
                    feature_vec = feature_vec[:actual_len]

            # Truncate to pre-grasp portion (first half of sequence)
            if pre_grasp:
                pre_grasp_len = feature_vec.shape[0] // 2
                feature_vec = feature_vec[:pre_grasp_len]

            # Load object mesh based on dataset
            print(f"[DEBUG VIS]   Loading object mesh for {obj_name}...")
            mesh_load_start = time.time()
            if dataset == 'hot3d':
                if obj_name in HOT3D_OBJECT_MESH_UID:
                    mesh_uid = HOT3D_OBJECT_MESH_UID[obj_name]
                    obj_mesh_path = os.path.join(HOT3D_MESH_PATH, mesh_uid + ".glb")
                    if os.path.exists(obj_mesh_path):
                        obj_mesh = trimesh.load(obj_mesh_path, force='mesh')
                    else:
                        print(f"Warning: Object mesh not found at {obj_mesh_path}, using placeholder")
                        obj_mesh = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
                else:
                    print(f"Warning: Object {obj_name} not in HOT3D mapping, using placeholder")
                    obj_mesh = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
            elif dataset == 'egodex':
                # EgoDex has diverse objects without standard meshes, use placeholder box
                obj_mesh = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
            else:
                obj_mesh = trimesh.load(
                    "assets/contact_meshes/"
                    + obj_name
                    + ".ply"
                )
            mesh_load_time = time.time() - mesh_load_start
            print(f"[DEBUG VIS]   Mesh loaded in {mesh_load_time:.2f}s ({obj_mesh.vertices.shape[0]} vertices)")

            # Get object pose
            obj_verts = obj_mesh.vertices.copy()

            obj_rot = rotation_6d_to_matrix(torch.tensor(feature_vec[:, -6:])).reshape(
                -1, 3, 3
            ).numpy()

            # Retrieve hand positions
            pos_left = torch.tensor(feature_vec[:, :3], dtype=torch.float32).to(device)
            pos_right = torch.tensor(feature_vec[:, 3:6], dtype=torch.float32).to(device)


            # Retrieve global hand rotations
            global_orient_l = R.from_matrix(
                rotation_6d_to_matrix(torch.tensor(feature_vec[:, 30:36])).numpy()
            ).as_rotvec()
            global_orient_r =  R.from_matrix(
                rotation_6d_to_matrix(torch.tensor(feature_vec[:, 60:66])).numpy()
            ).as_rotvec()

            # Retrieve local hand rotations
            # HOT3D uses 15D PCA (6:21 and 36:51), GRAB uses 24D PCA (6:30 and 36:60)
            if dataset == 'hot3d':
                joint_rotations_l = feature_vec[:, 6:21]
                joint_rotations_r = feature_vec[:, 36:51]
            else:
                joint_rotations_l = feature_vec[:, 6:30]
                joint_rotations_r = feature_vec[:, 36:60]

            # Translate sequence to avoid overlap
            if not save_video:
                pos_left[..., 0] += count * 2.0
                pos_right[..., 0] += count * 2.0

            # Shift by the MANO zero offset for visualization
            # For EgoDex: positions are stored as transl values directly (no offset needed)
            # For GRAB/HOT3D: positions are wrist positions, need to subtract base joint offset

            if dataset == 'egodex':
                # EgoDex stores transl values directly
                trans_l = pos_left.detach().cpu().numpy()
                trans_r = pos_right.detach().cpu().numpy()
            else:
                # GRAB/HOT3D store wrist positions, need to compute transl
                trans_l = (
                    pos_left
                    - smpl_layer_lhand.bm(hand_pose=torch.zeros((1, num_pca)).to(device)).joints[0, 0]
                ).detach().cpu().numpy()
                trans_r = (
                    pos_right
                    - smpl_layer_rhand.bm(hand_pose=torch.zeros((1, num_pca)).to(device))
                    .joints[0, 0]
                ).detach().cpu().numpy()

            # Create MANO sequences
            seq_l = SMPLSequence(
                joint_rotations_l,
                smpl_layer_lhand,
                trans=trans_l,
                poses_root=global_orient_l,
                z_up=True,
                is_rigged=False,
            )
            seq_r = SMPLSequence(
                joint_rotations_r,
                smpl_layer_rhand,
                trans=trans_r,
                poses_root=global_orient_r,
                z_up=True,
                is_rigged=False,
            )

            # Create object sequences
            # Apply rotation: vertices @ R^T (same as visualize_grab_representation.py)
            print(f"[DEBUG VIS]   Transforming object vertices ({obj_verts.shape[0]} frames x {obj_verts.shape[1]} verts)...")
            transform_start = time.time()
            obj_verts = np.matmul(obj_verts, obj_rot.transpose(0, 2, 1))
            obj_verts += feature_vec[:, np.newaxis, -9:-6]
            print(f"[DEBUG VIS]   Object transform done in {time.time() - transform_start:.2f}s")

            if not save_video:
                obj_verts[..., 0] += count * 2.0
                obj_verts[..., 1] += rep * 2.0

            # Make hands watertight for nicer visualization
            print(f"[DEBUG VIS]   Making hands watertight...")
            wt_start = time.time()
            (
                verts_hand_l,
                verts_hand_r,
                faces_hand_l,
                faces_hand_r,
            ) = make_mano_sequence_wt(
                seq_l.vertices, seq_r.vertices, seq_l.faces, seq_r.faces
            )
            print(f"[DEBUG VIS]   Watertight done in {time.time() - wt_start:.2f}s")

            ### Collect Meshes to render
            print(f"[DEBUG VIS]   Creating mesh objects...")
            mesh_create_start = time.time()
            mesh_frame = Meshes(
                obj_verts, obj_mesh.faces, z_up=True, color=obj_mesh_color
            )

            seq_l_mesh = Meshes(
                verts_hand_l, faces_hand_l, z_up=True, color=hand_l_mesh_color
            )
            seq_r_mesh = Meshes(
                verts_hand_r, faces_hand_r, z_up=True, color=hand_r_mesh_color
            )
            print(f"[DEBUG VIS]   Mesh objects created in {time.time() - mesh_create_start:.2f}s")

            ### Add object and hand meshes to the scene
            print(f"[DEBUG VIS]   Adding meshes to scene...")
            scene_add_start = time.time()
            v.scene.add(mesh_frame, seq_l_mesh, seq_r_mesh)
            print(f"[DEBUG VIS]   Meshes added to scene in {time.time() - scene_add_start:.2f}s")

            ### Add scene point cloud if requested (HOT3D only)
            if show_scene and dataset == 'hot3d' and local_scenes_path is not None:
                scene_path = Path(local_scenes_path) / f"{seq_name}.npz"
                if scene_path.exists():
                    print(f"[DEBUG VIS]   Loading scene point cloud from {scene_path}...")
                    scene_load_start = time.time()
                    scene_data = np.load(str(scene_path))
                    scene_xyz = scene_data['xyz'].astype(np.float32)
                    scene_features = scene_data['features'].astype(np.float32)

                    # Filter out padded zeros
                    valid_mask = np.abs(scene_xyz).sum(axis=1) > 1e-6
                    scene_xyz = scene_xyz[valid_mask]
                    scene_features = scene_features[valid_mask]

                    print(f"[DEBUG VIS]   Loaded {len(scene_xyz)} scene points")

                    # PCA for coloring (768D -> 3D RGB)
                    from sklearn.decomposition import PCA
                    if len(scene_features) > 3:
                        pca = PCA(n_components=3)
                        pca_colors = pca.fit_transform(scene_features)
                        pca_min = pca_colors.min(axis=0)
                        pca_max = pca_colors.max(axis=0)
                        pca_range = pca_max - pca_min
                        pca_range[pca_range < 1e-6] = 1.0
                        pca_colors = (pca_colors - pca_min) / pca_range
                    else:
                        pca_colors = np.ones((len(scene_xyz), 3)) * 0.5

                    # Add alpha channel (RGBA required by aitviewer)
                    alpha = np.ones((len(scene_xyz), 1), dtype=np.float32)
                    pca_colors = np.concatenate([pca_colors, alpha], axis=1)

                    # Add to aitviewer scene
                    scene_pc = PointClouds(
                        points=scene_xyz[np.newaxis],  # Shape: (1, N, 3)
                        colors=pca_colors[np.newaxis],  # Shape: (1, N, 4)
                        point_size=scene_point_size,
                        z_up=True,
                    )
                    v.scene.add(scene_pc)
                    print(f"[DEBUG VIS]   Scene point cloud added in {time.time() - scene_load_start:.2f}s")
                else:
                    print(f"[DEBUG VIS]   Warning: Scene file not found: {scene_path}")

            ### Visualization of grasp keyframes
            if keyframe_vis:
                feature_vec_kf = feature_vec_in.item()["gt_kf"][
                    rep * (range_max-range_min) // num_reps + i
                ]
                obj_rot_kf = rotation_6d_to_matrix(
                    torch.tensor(feature_vec_kf[:, -6:])
                ).reshape(-1, 3, 3)
                obj_verts_kf = obj_mesh.vertices.copy()
                obj_verts_kf = np.tile(
                    obj_verts_kf, (feature_vec_kf.shape[0], 1, 1)
                )

                pos_left_kf = feature_vec_kf[:, np.newaxis, :3]
                pos_right_kf = feature_vec_kf[:, np.newaxis, 3:6]

                if not save_video:
                    pos_left_kf[..., 0] += count * 2.0
                    pos_right_kf[..., 0] += count * 2.0
                    pos_left_kf[..., 1] += rep * 2.0
                    pos_right_kf[..., 1] += rep * 2.0

                global_orient_l_kf = R.from_matrix(
                    rotation_6d_to_matrix(
                        torch.tensor(feature_vec_kf[:, 30:36])
                    ).numpy()
                ).as_rotvec()
                global_orient_r_kf = R.from_matrix(
                    rotation_6d_to_matrix(
                        torch.tensor(feature_vec_kf[:, 60:66])
                    ).numpy()
                ).as_rotvec()

                # HOT3D uses 15D PCA, GRAB uses 24D PCA
                if dataset == 'hot3d':
                    joint_rotations_l_kf = feature_vec_kf[:, 6:21]
                    joint_rotations_r_kf = feature_vec_kf[:, 36:51]
                else:
                    joint_rotations_l_kf = feature_vec_kf[:, 6:30]
                    joint_rotations_r_kf = feature_vec_kf[:, 36:60]

                if dataset == 'egodex':
                    # EgoDex stores transl values directly
                    trans_l_kf = pos_left_kf[:, 0]
                    trans_r_kf = pos_right_kf[:, 0]
                else:
                    # GRAB/HOT3D store wrist positions, need to compute transl
                    trans_l_kf = (
                        pos_left_kf[:, 0]
                        - smpl_layer_lhand.bm(hand_pose=torch.zeros((1, num_pca)).to(device))
                        .joints[0, 0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    trans_r_kf = (
                        pos_right_kf[:, 0]
                        - smpl_layer_rhand.bm(hand_pose=torch.zeros((1, num_pca)).to(device))
                        .joints[0, 0]
                        .detach()
                        .cpu()
                        .numpy()
                    )


                seq_l_kf = SMPLSequence(
                    joint_rotations_l_kf[-1:],
                    smpl_layer_lhand,
                    trans=trans_l_kf[-1:],
                    poses_root=global_orient_l_kf[-1:],
                    z_up=True,
                    is_rigged=False,
                    color=keyframe_color,
                )
                seq_r_kf = SMPLSequence(
                    joint_rotations_r_kf[-1:],
                    smpl_layer_rhand,
                    trans=trans_r_kf[-1:],
                    poses_root=global_orient_r_kf[-1:],
                    z_up=True,
                    is_rigged=False,
                    color=keyframe_color,
                )


                # Apply rotation: vertices @ R^T
                obj_verts_kf = torch.matmul(
                    torch.tensor(obj_verts_kf, dtype=torch.float32), obj_rot_kf.transpose(1, 2)
                ).numpy()

                if not save_video:
                    obj_verts_kf[..., 0] += count * 2.0
                    obj_verts_kf[..., 1] += rep * 2.0

                obj_verts_kf += feature_vec_kf[:, np.newaxis, -9:-6]
                (
                    verts_hand_l_kf,
                    verts_hand_r_kf,
                    faces_hand_l_kf,
                    faces_hand_r_kf,
                ) = make_mano_sequence_wt(
                    seq_l_kf.vertices, seq_r_kf.vertices, seq_l_kf.faces, seq_r_kf.faces
                )

                seq_l_kf_mesh = Meshes(
                    verts_hand_l_kf, faces_hand_l, z_up=True, color=keyframe_color
                )
                seq_r_kf_mesh = Meshes(
                    verts_hand_r_kf, faces_hand_r, z_up=True, color=keyframe_color
                )

                mesh_frame_kf = Meshes(
                    obj_verts_kf[-1], obj_mesh.faces, z_up=True, color=keyframe_color
                )

                ### Add keyframe meshes to scene
                v.scene.add(seq_r_kf_mesh, seq_l_kf_mesh, mesh_frame_kf)


            if save_video:
                print(f"[DEBUG VIS]   Running viewer to render frames...")
                render_start = time.time()
                v.run()
                render_time = time.time() - render_start
                print(f"[DEBUG VIS]   Rendering done in {render_time:.2f}s")
                # Add _gt suffix for ground truth visualization
                gt_suffix = "_gt" if vis_gt else ""
                video_folder = "/ours_videos" + gt_suffix + "/"
                video_name = str(count).zfill(4) + gt_suffix + ".mp4"
                print(f"[DEBUG VIS]   Saving video: {video_name}")
                video_save_start = time.time()
                v.save_video(
                    video_dir="/".join(pose_data_path.split("/")[:-1])
                    + video_folder
                    + video_name,
                    frame_dir="/".join(pose_data_path.split("/")[:-1])
                    + video_folder
                    + str(count).zfill(4)
                    + gt_suffix,
                    quality="high",
                    output_fps=output_fps,
                )
                video_save_time = time.time() - video_save_start
                print(f"[DEBUG VIS]   Video saved in {video_save_time:.2f}s")

                # Record sample to text mapping
                sample_idx = rep * (range_max - range_min) // num_reps + i
                sample_text_mapping[video_name] = {
                    "text": texts[sample_idx],
                    "seq_name": seq_name,
                    "length": int(lengths[sample_idx]),
                }

                nodes = v.scene.nodes.copy()
                for node in nodes:
                    if node.name in ["Meshes", "PointClouds"]:
                        v.scene.remove(node)
            ### Count the actual number of sequences (if some are skipped)
            count += 1
            seq_time = time.time() - seq_start_time
            elapsed = time.time() - vis_start_time
            avg_time = elapsed / count if count > 0 else 0
            remaining = avg_time * (total_sequences - count)
            print(f"[DEBUG VIS] Sequence {count}/{total_sequences} done in {seq_time:.2f}s "
                  f"(avg: {avg_time:.2f}s/seq, ETA: {remaining/60:.1f}min)")

    # Save sample to text mapping as JSON
    if save_video and sample_text_mapping:
        gt_suffix = "_gt" if vis_gt else ""
        video_folder = "/ours_videos" + gt_suffix + "/"
        json_path = "/".join(pose_data_path.split("/")[:-1]) + video_folder + "sample_text_mapping.json"
        with open(json_path, "w") as f:
            json.dump(sample_text_mapping, f, indent=2)

    if not save_video:
        v.run()

        for k in range(num_reps):
            shutil.rmtree(os.path.join(pose_data_path.split(".")[0], str(k).zfill(4)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script with command line arguments")

    parser.add_argument(
        "--folder_path", type=str, required=True, help="Folder path containing results_test_*.npy (objects_unseen, random, or scenes_unseen)"
    )
    parser.add_argument("--is_pca", action="store_true", default=True, help="If PCA representation is used for the pose representation")
    parser.add_argument("--pre_grasp", action="store_true", default=False, help="If only the pre-grasp pose is used for the visualization")
    parser.add_argument("--kf_vis", action="store_true", default=False, help="If the keyframes should be visualized")
    parser.add_argument("--vis_gt", action="store_true", default=False, help="If the GT poses should be visualized")
    parser.add_argument("--save_video", action="store_true", default=True, help="If a video should be saved instead of rendering in interactive mode")
    parser.add_argument("--num_reps", default=1, type=int, help="If multiple samples were generated for the same text prompt.")
    parser.add_argument("--range_min", default=0, type=int, help="The index of the first sequence to be visualized")
    parser.add_argument("--range_max", default=1000, type=int, help="The index of the last sequence to be visualized")
    parser.add_argument("--resolution", default="low", type=str, help="The resolution of the visualization. Either 'high', 'medium', or 'low'")
    parser.add_argument("--dataset", default="grab", type=str, choices=["grab", "hot3d", "egodex"], help="Dataset type: 'grab', 'hot3d', or 'egodex'")
    parser.add_argument("--output_fps", default=30, type=int, help="Output video FPS (HOT3D: 15, GRAB: 30)")
    parser.add_argument("--show_scene", action="store_true", default=False, help="Show local scene point cloud (HOT3D only)")
    parser.add_argument("--local_scenes_path", type=str, default="dataset/HOT3D_HANDS/local_scenes_5000",
                        help="Path to pre-computed local scenes directory")
    parser.add_argument("--scene_point_size", type=float, default=3.0, help="Point size for scene visualization")

    args = parser.parse_args()

    # Construct full file path from folder path
    # Try multiple possible file names
    possible_names = [
        "results_test_objects_unseen.npy",
        "results_test_random.npy",
        "results_test_scenes_unseen.npy",
    ]
    file_path = None
    for name in possible_names:
        candidate = os.path.join(args.folder_path, name)
        if os.path.exists(candidate):
            file_path = candidate
            break
    if file_path is None:
        raise FileNotFoundError(f"Results file not found in {args.folder_path}. Tried: {possible_names}")

    render_sequence(
        file_path,
        args.kf_vis,
        args.pre_grasp,
        args.save_video,
        args.vis_gt,
        args.num_reps,
        args.resolution,
        args.range_min,
        args.range_max,
        args.dataset,
        args.output_fps,
        args.show_scene,
        args.local_scenes_path,
        args.scene_point_size,
    )
