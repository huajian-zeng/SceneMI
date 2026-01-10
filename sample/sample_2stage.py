"""
Unified two-stage sampling script supporting both DDPM and Flow Matching.
Stage 1: Generate grasp trajectory
Stage 2: Generate full interaction with inpainting

Config is automatically loaded from model_path/args.json.
Works with any model architecture (UNet, MDM, DiT).

Usage:
    python -m sample.sample_2stage --model_path <path> --grasp_model_path <path>

Examples:
    # Flow Matching (auto-detected)
    python -m sample.sample_2stage \\
        --model_path save/diffh2o_full_flow/model.pt \\
        --grasp_model_path save/diffh2o_grasp_flow/model.pt \\
        --guidance

    # DDPM (auto-detected)
    python -m sample.sample_2stage \\
        --model_path save/diffh2o_full/model.pt \\
        --grasp_model_path save/diffh2o_grasp/model.pt \\
        --guidance
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import copy
import time
import numpy as np
import torch

from data_loaders.humanml.utils.data_utils import REPRESENTATION_IDCS
from data_loaders.tensors import collate
from utils import dist_util
from utils.fixseed import fixseed
from utils.generation_template import get_template
from utils.model_util import create_model_and_diffusion, load_saved_model
from utils.output_util import sample_to_hand_motion, stich_pregrasp, recover_from_ric
from utils.parser_util import generate_args

from sample.sampling_utils import (
    create_evaluator,
    evaluate_sequences,
    extract_metrics_from_results,
    is_hot3d_dataset,
    load_dataset,
    setup_output_path,
    save_args,
    handle_text_prompts,
    fix_ambiguous_object_names,
    get_conditioning_thresholds,
    sample_ddpm,
    sample_flow_matching,
    save_results,
)


def get_grasp_references_unified(is_flow_matching: bool):
    """Get the appropriate grasp references function based on diffusion type."""
    if is_flow_matching:
        from sample.condition_hands_flow import get_grasp_references
    else:
        from sample.condition_hands import get_grasp_references
    return get_grasp_references


def get_guidance_class(is_flow_matching: bool):
    """Get the appropriate guidance class based on diffusion type."""
    if is_flow_matching:
        from sample.condition_hands_flow import CondKeyLocationsFlowMatching
        return CondKeyLocationsFlowMatching
    else:
        from sample.condition_hands import CondKeyLocations
        return CondKeyLocations


def load_grasp_model(data, args_traj):
    """Load grasp model for trajectory prediction."""
    grasp_model, grasp_diffusion = create_model_and_diffusion(args_traj, data)

    print(f"Loading grasp model checkpoints from [{args_traj.grasp_model_path}]...")
    load_saved_model(grasp_model, args_traj.grasp_model_path)

    grasp_model.to(dist_util.dev())
    grasp_model.eval()
    return grasp_model, grasp_diffusion


def main():
    # Load args from model_path/args.json
    args = generate_args()
    print(args.__dict__)
    print(f"Architecture: {args.arch}")

    # Determine diffusion mode from saved args
    is_flow_matching = getattr(args, 'use_flow_matching', False)
    if is_flow_matching:
        print("##### Mode: Flow Matching (Two-Stage) #####")
    else:
        print("##### Mode: DDPM Diffusion (Two-Stage) #####")
    print(f"##### Guidance Mode: {args.guidance} #####")
    print(f"##### Inpainting Mode: {args.inpainting} #####")

    args = get_template(args, guidance=args.guidance)

    # Store interaction args
    args_interaction = args
    niter = os.path.basename(args.model_path).replace('model', '').replace('.pt', '').replace('_best', '_best')

    # Load grasp model args
    args = generate_args(model_path=args.grasp_model_path)

    # Override dataset config from interaction model for cross-dataset evaluation
    # (e.g., grasp model trained on EgoDex, evaluate on GRAB)
    # Note: For grasp model, we need to use grasp-specific mean/std files
    dataset_attrs = [
        'dataset', 'data_dir', 'motion_representation', 'split_file',
        'mean_name', 'std_name', 'proj_matrix_name',
    ]
    # Map interaction mean/std to grasp versions (e.g., diffh2o_full -> diffh2o_grasp)
    mean_std_mapping = {
        'Mean_diffh2o_full.npy': 'Mean_diffh2o_grasp.npy',
        'Std_diffh2o_full.npy': 'Std_diffh2o_grasp.npy',
        'rand_proj_diffh2o.npy': 'rand_proj_diffh2o_grasp.npy',
        'rand_proj_diffh2o_full.npy': 'rand_proj_diffh2o_grasp.npy',
    }
    for attr in dataset_attrs:
        if hasattr(args_interaction, attr):
            old_val = getattr(args, attr, None)
            new_val = getattr(args_interaction, attr)
            # For mean/std/proj files, map full -> grasp version
            if attr in ['mean_name', 'std_name', 'proj_matrix_name'] and new_val in mean_std_mapping:
                new_val = mean_std_mapping[new_val]
            if old_val != new_val:
                print(f"Overriding grasp model {attr}: {old_val} -> {new_val}")
                setattr(args, attr, new_val)

    # Ensure flow matching consistency
    if is_flow_matching:
        if not getattr(args, 'use_flow_matching', False):
            print("Warning: use_flow_matching not set in grasp model args, enabling it")
            args.use_flow_matching = True
        if not getattr(args_interaction, 'use_flow_matching', False):
            print("Warning: use_flow_matching not set in interaction model args, enabling it")
            args_interaction.use_flow_matching = True

    fixseed(args.seed)
    out_path = args_interaction.output_dir

    # Get grasp references function based on diffusion type
    get_grasp_references = get_grasp_references_unified(is_flow_matching)
    CondKeyLocations = get_guidance_class(is_flow_matching)

    num_downsampled_frames = args.num_downsampled_frames
    n_frames = args.max_frames_interaction if not args.pre_grasp else args.max_frames_grasp
    n_frames_post = args.max_frames_interaction

    is_using_data = not any([
        args.input_text, args.text_prompt, args.action_file, args.action_name
    ])
    dist_util.setup_dist(args.device)

    # Setup output path
    stage_suffix = "2stage_gt_eval" if getattr(args_interaction, 'eval_gt', False) else "2stage"
    out_path = setup_output_path(args_interaction, niter, stage_suffix)

    # Handle text prompts
    handle_text_prompts(args)

    assert args.num_samples <= args.batch_size, \
        f'Please either increase batch_size({args.batch_size}) or reduce num_samples({args.num_samples})'

    args.batch_size = args.num_samples
    args_interaction.batch_size = args.num_samples

    print('Loading dataset...')
    data = load_dataset(args, n_frames, n_frames)
    data_interaction = load_dataset(args_interaction, n_frames, n_frames)

    # Determine number of repetitions
    if args.eval_entire_set:
        num_reps = len(data.dataset.t2m_dataset.name_list) // args.batch_size * args.num_repetitions
    else:
        num_reps = args.num_repetitions
    print(f"NUM REPS: {num_reps}")

    # Get conditioning thresholds based on diffusion type
    cond_until, impute_until_grasp, impute_until_interaction = get_conditioning_thresholds(is_flow_matching)

    # Initialize result containers
    all_motions = []
    all_motions_downsampled = []
    all_gt_kf = []
    all_lengths = []
    all_data_id = []
    all_text = []

    # Metrics containers (all metrics that may be returned by evaluators)
    metrics = {
        # Physics metrics
        'iv': [], 'id': [], 'id_max': [], 'cr': [], 'ivu': [], 'jp': [], 'ja': [], 'nc': [],
        # Grasp reference metrics
        't_vels': [], 'handedness': [], 'grasp_error': [],
        # Acceleration metrics (always computed for HOT3D)
        'acc_glob_pos': [], 'acc_loc_pos': [], 'acc_glob_rot': [], 'acc_loc_rot': [],
    }

    # Inference time tracking
    inference_times = []

    pos_left_idcs = REPRESENTATION_IDCS['pos_left']
    pos_right_idcs = REPRESENTATION_IDCS['pos_right']
    glob_orient_l_idcs = REPRESENTATION_IDCS['global_orient_l']
    glob_orient_r_idcs = REPRESENTATION_IDCS['global_orient_r']
    obj_pose_idcs = REPRESENTATION_IDCS['object_pose']

    # Check if we're in GT evaluation mode (skip model loading)
    is_eval_gt = getattr(args, 'eval_gt', False)

    for rep_i in range(num_reps):
        print(f"REP {rep_i}")

        # Setup evaluator (dataset-aware: GRAB or HOT3D)
        evaluator = create_evaluator(args)

        # Only load model if not in GT evaluation mode
        if not is_eval_gt:
            print("Creating model and diffusion...")
            model, diffusion = create_model_and_diffusion(args, data)

            # Load checkpoint
            print(f"Loading checkpoints from [{args.model_path}]...")
            load_saved_model(model, args.model_path)

            model.to(dist_util.dev())
            model.eval()
            model_device = next(model.parameters()).device
        else:
            print("##### GT Evaluation Mode: Skipping model loading #####")
            model_device = dist_util.dev()

        # Get data
        if is_using_data:
            iterator_pre = iter(data)
            iterator = iter(data_interaction)

            motion_gt_grasp, model_kwargs_grasp = next(iterator_pre)
            texts_pre = model_kwargs_grasp['y']['text']

            motion_gt, model_kwargs = next(iterator)
            texts = model_kwargs['y']['text']

            for _ in range(rep_i):
                motion_gt_grasp, model_kwargs_grasp = next(iterator_pre)
                texts_pre = model_kwargs_grasp['y']['text']
                motion_gt, model_kwargs = next(iterator)
                texts = model_kwargs['y']['text']
        else:
            iterator_pre = iter(data)
            iterator = iter(data_interaction)

            for _ in range(rep_i + 1):
                motion_gt_grasp, model_kwargs_grasp = next(iterator_pre)
                motion_gt, model_kwargs = next(iterator)

            collate_args = [{
                'inp': torch.zeros(n_frames),
                'tokens': None,
                'lengths': n_frames,
            }] * args.num_samples

            collate_args = [dict(arg, text=txt) for arg, txt in zip(collate_args, texts)]
            _, model_kwargs_grasp = collate(collate_args)

        # Fix ambiguous object names
        texts_pre, texts = fix_ambiguous_object_names(texts_pre, texts)
        model_kwargs_grasp['y']['text'] = texts_pre
        model_kwargs['y']['text'] = texts

        key_frames = [0, 49]

        # Transform into unnormalized space
        motion_gt = data_interaction.dataset.t2m_dataset.inv_transform_th(
            motion_gt.cpu().permute(0, 2, 3, 1)).float().permute(0, 1, 3, 2)
        motion_gt_kf = motion_gt[..., key_frames]

        # Save args
        save_args(args, out_path)

        # GT evaluation mode: skip sampling and evaluate GT directly
        if is_eval_gt:
            print("##### GT Evaluation Mode: Skipping sampling, evaluating ground truth #####")

            # GT motion is already in pose space: [bs, 1, D, T]
            # Convert to [bs, 1, T, D] for evaluation
            gt_motion_np = motion_gt.cpu().numpy().transpose(0, 1, 3, 2)  # [bs, 1, T, D]

            # Apply same post-processing as generated samples
            positions_left, positions_right, global_orient_l, global_orient_r, obj_pos = recover_from_ric(
                gt_motion_np, object_rot_relative=False, add_obj_pos=False)
            gt_motion_np[..., :pos_left_idcs[1]] = positions_left.swapaxes(1, 2)
            gt_motion_np[..., pos_right_idcs[0]:pos_right_idcs[1]] = positions_right.swapaxes(1, 2)
            gt_motion_np[..., glob_orient_l_idcs[0]:glob_orient_l_idcs[1]] = global_orient_l[:, np.newaxis]
            gt_motion_np[..., glob_orient_r_idcs[0]:glob_orient_r_idcs[1]] = global_orient_r[:, np.newaxis]

            motions_full = gt_motion_np
            cur_lengths = [model_kwargs['y']['lengths']]
            cur_texts = model_kwargs['y']['text']

            all_motions.extend(motions_full[:, np.newaxis])
            all_lengths.extend(cur_lengths)
            all_text.extend(cur_texts)
            all_data_id.extend(model_kwargs['y']['data_id'])

            # Downsample for diversity
            for j in range(len(cur_lengths[0])):
                frames_per_pose_input = np.array(cur_lengths[0])[j] // num_downsampled_frames
                if frames_per_pose_input > 0:
                    idcs = np.arange(0, np.array(cur_lengths[0])[j], frames_per_pose_input)
                    motions_full_ds = motions_full[j, 0, idcs, :6]
                    motions_full_ds = motions_full_ds[:num_downsampled_frames]
                    all_motions_downsampled.append(motions_full_ds)

            # Evaluate GT
            if args.gen_only_interaction:
                res = evaluate_sequences(
                    evaluator=evaluator,
                    motions=motions_full[:, :, :],
                    seq_names=model_kwargs['y']['data_id'],
                    seq_lens=cur_lengths,
                    args=args,
                    samples_kf=None,
                    num_reps=num_reps,
                )
                extract_metrics_from_results(res, args, metrics)
            elif args.gen_only_grasp:
                res = {}
            else:
                res = evaluate_sequences(
                    evaluator=evaluator,
                    motions=motions_full[:, :, n_frames - 1:],
                    seq_names=model_kwargs['y']['data_id'],
                    seq_lens=cur_lengths,
                    args=args,
                    samples_kf=motion_gt_kf,
                    num_reps=num_reps,
                )
                extract_metrics_from_results(res, args, metrics)

            all_gt_kf.extend(motion_gt_kf.swapaxes(2, 3))
            continue  # Skip to next rep

        # Get grasp references (only needed for non-GT evaluation)
        (target, target_mask,
         inpaint_traj_p2p, inpaint_traj_mask_p2p,
         inpaint_traj_points, inpaint_traj_mask_points,
         inpaint_motion_p2p, inpaint_mask_p2p,
         inpaint_motion_points, inpaint_mask_points,
         inpaint_traj_points_filled) = get_grasp_references(
            motion_gt_kf, key_frames, data.dataset, data_interaction.dataset,
            max_len=n_frames, feat_dim_traj=motion_gt_grasp.shape[1], feat_dim_motion=117)

        model_kwargs_grasp['y']['grasp_model'] = args.traj_only
        model_kwargs['y']['grasp_model'] = args_interaction.traj_only

        # Load grasp model
        grasp_model, grasp_diffusion = load_grasp_model(data, args)
        grasp_model_kwargs = copy.deepcopy(model_kwargs_grasp)
        grasp_model_kwargs['y']['log_name'] = out_path
        grasp_model_kwargs['y']['grasp_model'] = True
        args.do_inpaint = True

        target = target[..., :motion_gt_grasp.shape[1]].to(model_device)
        target_mask = target_mask[..., :motion_gt_grasp.shape[1]].to(model_device)
        model_kwargs['y']['target'] = target
        model_kwargs['y']['target_mask'] = target_mask

        # Add CFG scale
        if args.guidance_param != 1:
            model_kwargs['y']['scale'] = torch.ones(
                args.batch_size, device=dist_util.dev()) * args.guidance_param
            grasp_model_kwargs['y']['scale'] = torch.ones(
                args.batch_size, device=dist_util.dev()) * args.guidance_param

        #####################################################
        # Stage 1: Generate grasp trajectory
        #####################################################
        print("##### Stage 1: Generating grasp trajectory #####")
        grasp_model_kwargs['y']['log_id'] = 0

        # Inpaint with p2p
        grasp_model_kwargs['y']['inpainted_motion'] = inpaint_traj_p2p[:, :motion_gt_grasp.shape[1]].to(model_device)
        grasp_model_kwargs['y']['inpainting_mask'] = inpaint_traj_mask_p2p[:, :motion_gt_grasp.shape[1]].to(model_device)
        grasp_model_kwargs['y']['do_inpainting'] = args.inpainting  # Control whether to do inpainting during sampling

        grasp_model_kwargs['y']['cond_until'] = cond_until
        grasp_model_kwargs['y']['impute_until'] = impute_until_grasp
        grasp_model_kwargs['y']['impute_until_second_stage'] = cond_until
        grasp_model_kwargs['y']['inpainted_motion_second_stage'] = inpaint_traj_points[:, :motion_gt_grasp.shape[1]].to(model_device)
        grasp_model_kwargs['y']['inpainting_mask_second_stage'] = inpaint_traj_mask_points[:, :motion_gt_grasp.shape[1]].to(model_device)

        grasp_diffusion.data_transform_fn = data.dataset.t2m_dataset.transform_th
        grasp_diffusion.data_inv_transform_fn = data.dataset.t2m_dataset.inv_transform_th
        grasp_diffusion.data_get_mean_fn = data.dataset.t2m_dataset.get_std_mean

        # Setup guidance for Stage 1
        if args.guidance:
            CondKeyLocationsClass = get_guidance_class(is_flow_matching)
            if is_flow_matching:
                cond_fn_traj = CondKeyLocationsClass(
                    target=target,
                    target_mask=target_mask,
                    inv_transform=data.dataset.t2m_dataset.inv_transform_th,
                    classifier_scale=args.classifier_scale,
                    use_mse_loss=args.gen_mse_loss,
                    use_rand_projection=False,
                    cut_frame=n_frames,
                    stop_cond_from=grasp_model_kwargs['y'].get('cond_until', 0),
                )
            else:
                cond_fn_traj = CondKeyLocations(
                    target=target,
                    target_mask=target_mask,
                    transform=data.dataset.t2m_dataset.transform_th,
                    inv_transform=data.dataset.t2m_dataset.inv_transform_th,
                    abs_3d=args.abs_3d,
                    classifiler_scale=args.classifier_scale,
                    use_mse_loss=args.gen_mse_loss,
                    use_rand_projection=False,
                )
        else:
            cond_fn_traj = None

        # Sample Stage 1
        shape_grasp = (args.batch_size, grasp_model.njoints, grasp_model.nfeats, n_frames)
        inference_start_time = time.time()
        if is_flow_matching:
            grasp_sample = sample_flow_matching(
                grasp_model, grasp_diffusion, shape_grasp, grasp_model_kwargs, cond_fn=cond_fn_traj)
        else:
            grasp_sample = sample_ddpm(
                grasp_model, grasp_diffusion, shape_grasp, grasp_model_kwargs, args, cond_fn=cond_fn_traj)
        stage1_time = time.time() - inference_start_time
        print(f"Stage 1 inference time: {stage1_time:.4f}s")

        gen_eff_len = min(grasp_sample[0].shape[-1], n_frames)
        print(f'cut the grasp motion length to {gen_eff_len}')
        for j in range(len(grasp_sample)):
            grasp_sample[j] = grasp_sample[j][:, :, :, :gen_eff_len]

        cur_motions_grasp_pose_space, _, _, _ = sample_to_hand_motion(
            grasp_sample, args, model_kwargs, model, gen_eff_len,
            data.dataset.t2m_dataset.inv_transform)

        #####################################################
        # Stage 2: Generate full interaction
        #####################################################
        print("##### Stage 2: Generating full interaction #####")
        model, diffusion = create_model_and_diffusion(args_interaction, data_interaction)
        print(f"Loading checkpoints from [{args_interaction.model_path}]...")
        load_saved_model(model, args_interaction.model_path)

        model.to(dist_util.dev())
        model.eval()

        # Setup subsequence inpainting (following original diffh2o approach)
        model_kwargs['y']['inpainting_mask'] = torch.zeros(
            (args.num_samples, data_interaction.dataset.t2m_dataset.mean.shape[0], 1, n_frames_post),
            dtype=torch.bool).to(model_device)
        # Inpaint hand trajectory (0:108) for grasp frames
        model_kwargs['y']['inpainting_mask'][:, :obj_pose_idcs[0], :, :n_frames] = True
        model_kwargs['y']['inpainted_motion'] = torch.zeros(
            (args.num_samples, data_interaction.dataset.t2m_dataset.mean.shape[0], 1, n_frames_post),
            dtype=torch.float32).to(model_device)
        model_kwargs['y']['do_inpainting'] = args_interaction.inpainting

        # Fill in the known grasp trajectory from Stage 1 (hand trajectory only)
        # Object pose (108-117) is NOT inpainted - the Stage 2 model generates it freely
        # This matches the original diffh2o approach and avoids discontinuity at frame 49-50
        grasp_traj_tensor = torch.tensor(
            np.array(cur_motions_grasp_pose_space)[-1]).permute(0, 3, 1, 2)[:, :obj_pose_idcs[0], :, -n_frames:].to(model_device)
        model_kwargs['y']['inpainted_motion'][:, :obj_pose_idcs[0], :, :n_frames] = grasp_traj_tensor
        # Also set object pose from inpaint_motion_p2p (linearly interpolated GT keyframes)
        # Note: Since inpainting_mask is False for object pose, these values serve as initialization
        # but the model can modify them during generation
        model_kwargs['y']['inpainted_motion'][:, obj_pose_idcs[0]:, :, :n_frames] = \
            inpaint_motion_p2p[:, obj_pose_idcs[0]:, :, :n_frames].to(model_device)
        # Transform the inpainted motion to normalized space (as in original diffh2o)
        model_kwargs['y']['inpainted_motion'] = data_interaction.dataset.t2m_dataset.transform_th(
            model_kwargs['y']['inpainted_motion'].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        # Mark that inpainted_motion is now in normalized space (not pose space)
        model_kwargs['y']['inpainted_in_pose_space'] = False

        # Grasp trajectory for cross-attention conditioning (if model supports it)
        # Shape: [bs, n_frames, grasp_feature_dim] where grasp_feature_dim = 108 (hand trajectory)
        if getattr(args_interaction, 'use_grasp_condition', False):
            # grasp_traj_tensor shape: [bs, 108, 1, n_frames] -> [bs, n_frames, 108]
            grasp_trajectory = grasp_traj_tensor.squeeze(2).permute(0, 2, 1)
            model_kwargs['y']['grasp_trajectory'] = grasp_trajectory
            print(f"[Grasp Conditioning] Using grasp trajectory shape: {grasp_trajectory.shape}")

        if args_interaction.pre_grasp:
            model_kwargs['y']['inpainted_motion'] = inpaint_traj_p2p.to(model_device)
            model_kwargs['y']['inpainting_mask'] = inpaint_traj_mask_p2p.to(model_device)
            # inpaint_traj_p2p is already in normalized space (from get_grasp_references)
            # Override the pose space flag set at line 374
            model_kwargs['y']['inpainted_in_pose_space'] = False
            args.do_inpaint = True

        if not args.do_inpaint and "inpainted_motion" in model_kwargs['y'].keys():
            del model_kwargs['y']['inpainted_motion']
            del model_kwargs['y']['inpainting_mask']

        model_kwargs['y']['log_id'] = rep_i
        model_kwargs['y']['cond_until'] = cond_until
        model_kwargs['y']['impute_until'] = impute_until_interaction

        diffusion.data_get_mean_fn = data_interaction.dataset.t2m_dataset.get_std_mean
        diffusion.data_transform_fn = data_interaction.dataset.t2m_dataset.transform_th
        diffusion.data_inv_transform_fn = data_interaction.dataset.t2m_dataset.inv_transform_th

        # Setup guidance for Stage 2
        if args.guidance:
            target_s2 = torch.zeros(
                (args.num_samples, n_frames_post, 1, obj_pose_idcs[1]),
                dtype=torch.float32).to(model_device)
            model_kwargs['y']['inpainting_mask'] = torch.zeros(
                (args.num_samples, data_interaction.dataset.t2m_dataset.mean.shape[0], 1, n_frames_post),
                dtype=torch.bool).to(model_device)
            model_kwargs['y']['inpainting_mask'][:, :obj_pose_idcs[0], :, :n_frames] = True
            target_s2[:, :n_frames, :, :obj_pose_idcs[0]] = torch.tensor(
                np.array(cur_motions_grasp_pose_space)[-1]).permute(0, 2, 1, 3)[:, -n_frames:, :, :obj_pose_idcs[0]].to(model_device)

            target_mask_s2 = model_kwargs['y']['inpainting_mask'].permute(0, 3, 2, 1)

            CondKeyLocationsClass = get_guidance_class(is_flow_matching)
            if is_flow_matching:
                # Note: use_rand_projection=False for guidance to avoid gradient numerical instability
                # The random projection inverse is not well-conditioned for gradient computation
                cond_fn = CondKeyLocationsClass(
                    target=target_s2,
                    target_mask=target_mask_s2,
                    inv_transform=data_interaction.dataset.t2m_dataset.inv_transform_th,
                    classifier_scale=args_interaction.classifier_scale,
                    use_mse_loss=args_interaction.gen_mse_loss,
                    use_rand_projection=False,  # Disabled for numerical stability in guidance
                    cut_frame=n_frames_post,
                    stop_cond_from=model_kwargs['y'].get('cond_until', 0),
                )
            else:
                cond_fn = CondKeyLocations(
                    target=target_s2,
                    target_mask=target_mask_s2,
                    transform=data_interaction.dataset.t2m_dataset.transform_th,
                    inv_transform=data_interaction.dataset.t2m_dataset.inv_transform_th,
                    abs_3d=args_interaction.abs_3d,
                    classifiler_scale=args_interaction.classifier_scale,
                    use_mse_loss=args_interaction.gen_mse_loss,
                    use_rand_projection=args_interaction.use_random_proj,
                    cut_frame=n_frames_post,
                )
        else:
            cond_fn = None

        # Sample Stage 2
        shape_interaction = (args.batch_size, model.njoints, model.nfeats, n_frames_post)
        stage2_start_time = time.time()
        if is_flow_matching:
            sample = sample_flow_matching(
                model, diffusion, shape_interaction, model_kwargs, cond_fn=cond_fn)
        else:
            sample = sample_ddpm(
                model, diffusion, shape_interaction, model_kwargs, args_interaction, cond_fn=cond_fn)
        stage2_time = time.time() - stage2_start_time
        print(f"Stage 2 inference time: {stage2_time:.4f}s")

        # Record total inference time for this batch
        batch_inference_time = stage1_time + stage2_time
        per_sample_time = batch_inference_time / args.batch_size
        inference_times.append(per_sample_time)
        print(f"Total batch inference time: {batch_inference_time:.4f}s "
              f"({per_sample_time:.4f}s per sample)")

        gen_eff_len = min(sample[0].shape[-1], n_frames_post)
        print(f'cut the interaction motion length to {gen_eff_len}')
        for j in range(len(sample)):
            sample[j] = sample[j][:, :, :, :gen_eff_len]

        args_interaction.num_dump_step = 1

        cur_motions_pose_space, _, cur_lengths, cur_texts = sample_to_hand_motion(
            sample, args_interaction, model_kwargs, model, gen_eff_len,
            data_interaction.dataset.t2m_dataset.inv_transform)

        cur_motions_pose_space = np.array(cur_motions_pose_space)[0]

        # Note: Removed postprocessing that forced object pose to be static for grasp frames.
        # The original diffh2o approach uses linearly interpolated object pose from GT keyframes
        # during inpainting, which provides smoother transitions at the grasp-interaction boundary.

        # Postprocess
        positions_left, positions_right, global_orient_l, global_orient_r, obj_pos = recover_from_ric(
            cur_motions_pose_space, object_rot_relative=False, add_obj_pos=False)
        cur_motions_pose_space[..., :pos_left_idcs[1]] = positions_left.swapaxes(1, 2)
        cur_motions_pose_space[..., pos_right_idcs[0]:pos_right_idcs[1]] = positions_right.swapaxes(1, 2)
        cur_motions_pose_space[..., glob_orient_l_idcs[0]:glob_orient_l_idcs[1]] = global_orient_l[:, np.newaxis]
        cur_motions_pose_space[..., glob_orient_r_idcs[0]:glob_orient_r_idcs[1]] = global_orient_r[:, np.newaxis]

        if args.no_subsequence_inpainting:
            motions_grasp = np.zeros((args.num_samples, 1, n_frames, data_interaction.dataset.t2m_dataset.mean.shape[0]))
            motions_grasp[..., [111, 115]] = 1.0
            motions_grasp[..., :obj_pose_idcs[0]] = np.array(cur_motions_grasp_pose_space)[-1]
            positions_left, positions_right, global_orient_l, global_orient_r = stich_pregrasp(
                cur_motions_pose_space, positions_left, positions_right,
                global_orient_l, global_orient_r, obj_pos, add_obj_pos=True)
            cur_motions_pose_space[..., :pos_left_idcs[1]] = positions_left.swapaxes(1, 2)
            cur_motions_pose_space[..., pos_right_idcs[0]:pos_right_idcs[1]] = positions_right.swapaxes(1, 2)
            cur_motions_pose_space[..., glob_orient_l_idcs[0]:glob_orient_l_idcs[1]] = global_orient_l[:, np.newaxis]
            cur_motions_pose_space[..., glob_orient_r_idcs[0]:glob_orient_r_idcs[1]] = global_orient_r[:, np.newaxis]
            motions_full = np.concatenate((motions_grasp, cur_motions_pose_space), axis=2, dtype=np.float32)
        else:
            motions_full = cur_motions_pose_space

        all_motions.extend(motions_full[:, np.newaxis])
        all_lengths.extend(cur_lengths)
        all_text.extend(cur_texts)
        all_data_id.extend(model_kwargs['y']['data_id'])

        # Downsample for diversity
        for j in range(len(cur_lengths[0])):
            frames_per_pose_input = np.array(cur_lengths[0])[j] // num_downsampled_frames
            if frames_per_pose_input > 0:
                idcs = np.arange(0, np.array(cur_lengths[0])[j], frames_per_pose_input)
                motions_full_ds = motions_full[j, 0, idcs, :6]
                motions_full_ds = motions_full_ds[:num_downsampled_frames]
                all_motions_downsampled.append(motions_full_ds)

        # Evaluate with dataset-specific parameters
        if args.gen_only_interaction:
            # Temporarily disable grasp reference for interaction-only evaluation
            orig_eval_grasp_ref = getattr(args, 'eval_grasp_reference', False)
            args.eval_grasp_reference = False
            res = evaluate_sequences(
                evaluator=evaluator,
                motions=motions_full[:, :, :],
                seq_names=model_kwargs['y']['data_id'],
                seq_lens=cur_lengths,
                args=args,
                samples_kf=None,
                num_reps=num_reps,
            )
            args.eval_grasp_reference = orig_eval_grasp_ref
            extract_metrics_from_results(res, args, metrics)
        elif args.gen_only_grasp:
            res = {}
        else:
            res = evaluate_sequences(
                evaluator=evaluator,
                motions=motions_full[:, :, n_frames - 1:],
                seq_names=model_kwargs['y']['data_id'],
                seq_lens=cur_lengths,
                args=args,
                samples_kf=motion_gt_kf,
                num_reps=num_reps,
            )
            extract_metrics_from_results(res, args, metrics)

        all_gt_kf.extend(motion_gt_kf.swapaxes(2, 3))

    # Finalize results
    total_num_samples = args.num_samples * num_reps * args.num_repetitions

    all_motions = np.concatenate(all_motions, axis=0)
    all_motions_downsampled = np.array(all_motions_downsampled) if all_motions_downsampled else np.array([])
    all_gt_kf = np.concatenate(all_gt_kf, axis=0) if all_gt_kf else np.array([])

    all_motions = all_motions[-total_num_samples:]
    if len(all_gt_kf) > 0:
        all_gt_kf = all_gt_kf[-total_num_samples:]
    all_text = all_text[:total_num_samples]
    all_data_id = all_data_id[:total_num_samples]
    all_lengths = np.concatenate(all_lengths, axis=0)[:total_num_samples]

    # Compute diversity
    if len(all_motions_downsampled) > 0:
        overall_diversity = evaluator.evaluate_overall_diversity(all_motions_downsampled)
    else:
        overall_diversity = 0.0

    # Compute inference time statistics
    if inference_times:
        avg_inference_time = np.mean(inference_times)
        std_inference_time = np.std(inference_times)
        total_inference_time = sum(inference_times) * args.batch_size

        print("=" * 50)
        print("INFERENCE TIME STATISTICS (Two-Stage)")
        print("=" * 50)
        print(f"Total inference time: {total_inference_time:.4f}s")
        print(f"Average time per sample: {avg_inference_time:.4f}s")
        print(f"Std time per sample: {std_inference_time:.4f}s")
        print(f"Throughput: {1.0 / avg_inference_time:.2f} samples/s")
        print("=" * 50)
    else:
        avg_inference_time = 0.0
        std_inference_time = 0.0

    # Save results
    save_results(
        out_path, all_motions, all_text, all_lengths, all_data_id,
        all_gt_kf, metrics, args, n_frames_post, overall_diversity,
        inference_times=inference_times)

    abs_path = os.path.abspath(out_path)
    print(f'[Done] Results are at [{abs_path}]')


if __name__ == "__main__":
    main()
