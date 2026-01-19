"""
Unified single-stage sampling script supporting DDPM and Flow Matching.
Works with any model architecture (UNet, MDM, DiT).
Config is automatically loaded from model_path/args.json.

Usage:
    python -m sample.sample_1stage --model_path <path>

Examples:
    # DDPM (auto-detected from saved args)
    python -m sample.sample_1stage --model_path save/diffh2o_full/model.pt

    # Flow Matching (auto-detected from saved args, velocity prediction)
    python -m sample.sample_1stage --model_path save/diffh2o_unet_flow/model.pt
    python -m sample.sample_1stage --model_path save/diffh2o_mdm_flow/model.pt
    python -m sample.sample_1stage --model_path save/diffh2o_ditv3_flow/model.pt

    # With options
    python -m sample.sample_1stage --model_path save/xxx/model.pt \\
        --num_samples 16 --guidance_param 2.5 --physics_metrics
"""
import os
import time
import numpy as np
import torch

from data_loaders.humanml.utils.data_utils import REPRESENTATION_IDCS
from model.cfg_sampler import ClassifierFreeSampleModel
from sample.condition_hands import get_grasp_references
from utils import dist_util
from utils.fixseed import fixseed
from utils.generation_template import get_template
from utils.model_util import create_model_and_diffusion, load_saved_model
from utils.output_util import sample_to_hand_motion, recover_from_ric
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
    postprocess_motion,
    save_results,
)


def main():
    # Load args from model_path/args.json
    args = generate_args()

    print(args.__dict__)
    print(f"Architecture: {args.arch}")

    # Determine diffusion mode from saved args
    is_flow_matching = getattr(args, 'use_flow_matching', False)
    if is_flow_matching:
        print("##### Mode: Flow Matching #####")
        # Allow overriding num_sampling_steps at sampling time
        override_steps = getattr(args, 'override_sampling_steps', 0)
        if override_steps > 0:
            print(f"##### Overriding sampling steps: {args.num_sampling_steps} -> {override_steps} #####")
            args.num_sampling_steps = override_steps
        print(f"##### Sampling Steps: {args.num_sampling_steps} #####")
    else:
        print("##### Mode: DDPM Diffusion #####")
    print(f"##### Guidance Mode: {args.guidance} #####")

    args = get_template(args, guidance=args.guidance)

    niter = os.path.basename(args.model_path).replace('model', '').replace('.pt', '').replace('_best', '_best')

    fixseed(args.seed)

    # Setup
    max_frames = 200
    max_downsampled_frames = 15
    n_frames = max_frames if not args.pre_grasp else 50
    n_frames_post = n_frames
    print(f'n_frames: {n_frames_post}')

    dist_util.setup_dist(args.device)

    # Handle text prompts
    handle_text_prompts(args)

    assert args.num_samples <= args.batch_size, \
        f'Please either increase batch_size({args.batch_size}) or reduce num_samples({args.num_samples})'
    args.batch_size = args.num_samples

    # Setup output path
    stage_suffix = "1stage_gt_eval" if getattr(args, 'eval_gt', False) else "1stage"
    out_path = setup_output_path(args, niter, stage_suffix)

    print('Loading dataset...')
    data = load_dataset(args, max_frames, n_frames)

    # Determine number of repetitions
    if args.eval_entire_set:
        num_reps = len(data.dataset.t2m_dataset.name_list) // args.batch_size * args.num_repetitions
    else:
        num_reps = args.num_repetitions
    print(f"NUM REPS: {num_reps}")

    # Get conditioning thresholds based on diffusion type and dataset
    cond_until, impute_until, _ = get_conditioning_thresholds(is_flow_matching, args.dataset)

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
        'iv': [], 'id': [], 'id_max': [], 'cr': [], 'ivu': [], 'jp': [], 'ja': [], 'nc': [], 'phy': [],
        # Grasp reference metrics
        't_vels': [], 'handedness': [], 'grasp_error': [],
        # Acceleration metrics (always computed for HOT3D)
        'acc_glob_pos': [], 'acc_loc_pos': [], 'acc_glob_rot': [], 'acc_loc_rot': [],
    }

    # Inference time tracking (excludes model loading time)
    inference_times = []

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
            print(f"Diffusion type: {type(diffusion).__name__}")

            # Load checkpoint
            print(f"Loading checkpoints from [{args.model_path}]...")
            load_saved_model(model, args.model_path)

            # Classifier-free guidance wrapper
            if args.guidance_param != 1:
                model = ClassifierFreeSampleModel(model)
            model.to(dist_util.dev())
            model.eval()
            model_device = next(model.parameters()).device
        else:
            print("##### GT Evaluation Mode: Skipping model loading #####")
            model_device = dist_util.dev()

        # Get data iterators
        iterator_pre = iter(data)
        iterator = iter(data)

        motion_gt_grasp, model_kwargs_grasp = next(iterator_pre)
        texts_pre = model_kwargs_grasp['y']['text']

        motion_gt, model_kwargs = next(iterator)
        texts = model_kwargs['y']['text']

        # Advance to correct repetition
        for _ in range(rep_i):
            motion_gt_grasp, model_kwargs_grasp = next(iterator_pre)
            texts_pre = model_kwargs_grasp['y']['text']
            motion_gt, model_kwargs = next(iterator)
            texts = model_kwargs['y']['text']

        # Fix ambiguous object names (GRAB dataset only)
        texts_pre, texts = fix_ambiguous_object_names(texts_pre, texts, args.dataset)
        model_kwargs_grasp['y']['text'] = texts_pre
        model_kwargs['y']['text'] = texts

        key_frames = [0, 49]

        # Transform into unnormalized space
        motion_gt = data.dataset.t2m_dataset.inv_transform_th(
            motion_gt.cpu().permute(0, 2, 3, 1)).float().permute(0, 1, 3, 2)
        motion_gt_kf = motion_gt[..., key_frames]

        # Get grasp references (only needed for non-GT evaluation)
        if not is_eval_gt:
            (target, target_mask, _, _, _, _, _, _, _, _, _) = get_grasp_references(
                motion_gt_kf, key_frames, data.dataset, data.dataset,
                max_len=n_frames, feat_dim_traj=motion_gt_grasp.shape[1], feat_dim_motion=117)

            model_kwargs_grasp['y']['grasp_model'] = args.traj_only
            model_kwargs['y']['grasp_model'] = args.traj_only

            target = target[..., :motion_gt_grasp.shape[1]].to(model_device)
            target_mask = target_mask[..., :motion_gt_grasp.shape[1]].to(model_device)
            model_kwargs['y']['target'] = target
            model_kwargs['y']['target_mask'] = target_mask

            # Set grasp_pose for models trained with use_grasp_condition=True (v1-v4)
            # Model expects grasp_pose = last frame of grasp phase (frame 49)
            # This matches 2-stage behavior where grasp_pose = Stage 1 last frame
            if getattr(args, 'use_grasp_condition', False):
                grasp_feature_dim = getattr(args, 'grasp_feature_dim', 108)
                # motion_gt shape: [bs, 1, D, T] -> extract frame 49 [bs, grasp_feature_dim]
                grasp_pose = motion_gt[:, 0, :grasp_feature_dim, 49].to(model_device)  # GT frame 49
                model_kwargs['y']['grasp_pose'] = grasp_pose
                print(f"[Grasp Conditioning] Using GT grasp_pose (frame 49) shape: {grasp_pose.shape}")

            # x_start for mask-based pose conditioning (v6+ models)
            # V6 uses x_pose_cond = x_start * (1 - cond_mask), where cond_mask marks unknown frames
            # In 1-stage mode, use GT for conditioned frames
            if getattr(args, 'use_pose_cond', False):
                grasp_frame = getattr(args, 'grasp_frame', 49)
                pose_cond_type = getattr(args, 'pose_cond_type', 'full')
                feature_dim = motion_gt.shape[2]
                n_frames_total = motion_gt.shape[3]

                # Create x_start in pose space [B, D, 1, T]
                x_start_pose = torch.zeros(
                    (args.batch_size, feature_dim, 1, n_frames_total),
                    dtype=torch.float32).to(model_device)

                # Frame 0: from GT initial pose
                x_start_pose[:, :, 0, 0] = motion_gt[:, 0, :, 0]

                # For 'full' mode, also set grasp frame (49) from GT
                if pose_cond_type == 'full':
                    x_start_pose[:, :, 0, grasp_frame] = motion_gt[:, 0, :, grasp_frame]

                # Transform to normalized space
                x_start_normalized = data.dataset.t2m_dataset.transform_th(
                    x_start_pose.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

                model_kwargs['y']['x_start'] = x_start_normalized
                print(f"[Pose Conditioning V6+] Using x_start for mask-based conditioning")
                print(f"  x_start shape: {x_start_normalized.shape}")
                if pose_cond_type == 'full':
                    print(f"  Conditioned frames: 0 and {grasp_frame} (GT)")
                else:
                    print(f"  Conditioned frames: 0 only (GT)")

        # Save args
        save_args(args, out_path)

        # Get representation indices for post-processing
        pos_left_idcs = REPRESENTATION_IDCS['pos_left']
        pos_right_idcs = REPRESENTATION_IDCS['pos_right']
        glob_orient_l_idcs = REPRESENTATION_IDCS['global_orient_l']
        glob_orient_r_idcs = REPRESENTATION_IDCS['global_orient_r']

        # GT evaluation mode: skip sampling and evaluate GT directly
        if getattr(args, 'eval_gt', False):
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
                frames_per_pose_input = np.array(cur_lengths[0])[j] // max_downsampled_frames
                if frames_per_pose_input > 0:
                    idcs = np.arange(0, np.array(cur_lengths[0])[j], frames_per_pose_input)
                    motions_full_ds = motions_full[j, 0, idcs, :6]
                    motions_full_ds = motions_full_ds[:max_downsampled_frames]
                    all_motions_downsampled.append(motions_full_ds)

            # Evaluate GT
            eval_start_frame = 0 if args.pre_grasp else 49
            res = evaluate_sequences(
                evaluator=evaluator,
                motions=motions_full[:, :, eval_start_frame:],
                seq_names=model_kwargs['y']['data_id'],
                seq_lens=cur_lengths,
                args=args,
                samples_kf=motion_gt_kf,
                num_reps=num_reps,
            )
            extract_metrics_from_results(res, args, metrics)

            all_gt_kf.extend(motion_gt_kf.swapaxes(2, 3))
            continue  # Skip to next rep

        # Add CFG scale
        if args.guidance_param != 1:
            model_kwargs['y']['scale'] = torch.ones(
                args.batch_size, device=dist_util.dev()) * args.guidance_param

        # Remove inpainting if not needed
        if not args.do_inpaint and "inpainted_motion" in model_kwargs['y'].keys():
            del model_kwargs['y']['inpainted_motion']
            del model_kwargs['y']['inpainting_mask']

        for inner_rep in range(args.num_repetitions):
            model_kwargs['y']['log_id'] = inner_rep
            model_kwargs['y']['cond_until'] = cond_until
            model_kwargs['y']['impute_until'] = impute_until

            # Set diffusion data functions
            diffusion.data_get_mean_fn = data.dataset.t2m_dataset.get_std_mean
            diffusion.data_transform_fn = data.dataset.t2m_dataset.transform_th
            diffusion.data_inv_transform_fn = data.dataset.t2m_dataset.inv_transform_th
            diffusion.log_trajectory_fn = None

            # Sample based on diffusion type
            shape = (args.batch_size, model.njoints, model.nfeats, n_frames_post)

            # Start timing (excludes model loading, only measures inference)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            inference_start_time = time.time()

            if is_flow_matching:
                sample = sample_flow_matching(
                    model, diffusion, shape, model_kwargs,
                    cond_fn=None)
            else:
                sample = sample_ddpm(
                    model, diffusion, shape, model_kwargs, args, cond_fn=None)

            # End timing
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            inference_end_time = time.time()
            batch_inference_time = inference_end_time - inference_start_time
            per_sample_time = batch_inference_time / args.batch_size
            inference_times.append(per_sample_time)
            print(f"Inference time for this batch: {batch_inference_time:.4f}s "
                  f"({per_sample_time:.4f}s per sample)")

            # Process sample
            gen_eff_len = min(sample[0].shape[-1], n_frames_post)
            print(f'cut the motion length to {gen_eff_len}')
            for j in range(len(sample)):
                sample[j] = sample[j][:, :, :, :gen_eff_len]

            #####################################################
            # DEBUG: 1-Stage Sample Output Analysis
            #####################################################
            print("\n" + "="*70)
            print("[DEBUG 1-STAGE] Sample Output Analysis")
            print("="*70)
            print(f"sample[0] shape: {sample[0].shape}")  # [bs, D, 1, T]
            print(f"sample[0] range: [{sample[0].min().item():.4f}, {sample[0].max().item():.4f}]")

            # Print model_kwargs for comparison
            print(f"\n[Model kwargs]:")
            print(f"  do_inpainting: {model_kwargs['y'].get('do_inpainting', 'NOT SET')}")
            print(f"  inpainted_motion: {'present' if 'inpainted_motion' in model_kwargs['y'] else 'NOT present'}")
            print(f"  inpainting_mask: {'present' if 'inpainting_mask' in model_kwargs['y'] else 'NOT present'}")
            print(f"  impute_until: {model_kwargs['y'].get('impute_until', 'NOT SET')}")
            print(f"  cond_until: {model_kwargs['y'].get('cond_until', 'NOT SET')}")

            # Sample in normalized space at key frames
            print(f"\n[Normalized Space - Sample at Key Frames]:")
            for frame_idx in [0, 49, 50, 100, 150, 199]:
                if frame_idx < sample[0].shape[3]:
                    vals = sample[0][0, :10, 0, frame_idx].cpu().numpy()
                    print(f"  Frame {frame_idx:3d} (dims 0-9): {vals}")

            # Object dims in normalized space
            obj_start, obj_end = 108, 117
            print(f"\n[Normalized Space - Object Pose at Key Frames]:")
            for frame_idx in [0, 49, 50, 100, 150, 199]:
                if frame_idx < sample[0].shape[3] and sample[0].shape[1] > obj_start:
                    vals = sample[0][0, obj_start:obj_end, 0, frame_idx].cpu().numpy()
                    print(f"  Frame {frame_idx:3d} obj: {vals}")
            print("="*70 + "\n")

            num_dump_step = 1
            args.num_dump_step = num_dump_step

            # Convert to hand motion
            cur_motions_pose_space, _, cur_lengths, cur_texts = sample_to_hand_motion(
                sample, args, model_kwargs, model, gen_eff_len,
                data.dataset.t2m_dataset.inv_transform)

            cur_motions_pose_space = np.array(cur_motions_pose_space)[0]

            #####################################################
            # DEBUG: 1-Stage Pose Space Output Analysis
            #####################################################
            print("\n" + "="*70)
            print("[DEBUG 1-STAGE] Pose Space Output Analysis")
            print("="*70)
            print(f"cur_motions_pose_space shape: {cur_motions_pose_space.shape}")  # [bs, 1, T, D]

            # Compare with GT at key frames
            print(f"\n[Pose Space vs GT - Hand Trajectory]:")
            for frame_idx in [0, 49, 50, 100, 150, 199]:
                if frame_idx < cur_motions_pose_space.shape[2] and frame_idx < motion_gt.shape[3]:
                    gt_hand = motion_gt[0, 0, :10, frame_idx].cpu().numpy()
                    pred_hand = cur_motions_pose_space[0, 0, frame_idx, :10]
                    diff = np.abs(pred_hand - gt_hand).max()
                    print(f"  Frame {frame_idx:3d}:")
                    print(f"    GT   (dims 0-9): {gt_hand}")
                    print(f"    Pred (dims 0-9): {pred_hand}")
                    print(f"    Max diff: {diff:.6f}")

            # Object pose comparison
            obj_start, obj_end = 108, 117
            print(f"\n[Pose Space vs GT - Object Pose]:")
            for frame_idx in [0, 49, 50, 100, 150, 199]:
                if frame_idx < cur_motions_pose_space.shape[2] and frame_idx < motion_gt.shape[3]:
                    gt_obj = motion_gt[0, 0, obj_start:obj_end, frame_idx].cpu().numpy()
                    pred_obj = cur_motions_pose_space[0, 0, frame_idx, obj_start:obj_end]
                    diff = np.abs(pred_obj - gt_obj).max()
                    print(f"  Frame {frame_idx:3d}:")
                    print(f"    GT obj:   {gt_obj}")
                    print(f"    Pred obj: {pred_obj}")
                    print(f"    Max diff: {diff:.6f}")
            print("="*70 + "\n")

            # Postprocess motion
            cur_motions_pose_space = postprocess_motion(cur_motions_pose_space)

            motions_full = cur_motions_pose_space
            all_motions.extend(motions_full[:, np.newaxis])
            all_lengths.extend(cur_lengths)
            all_text.extend(cur_texts)
            all_data_id.extend(model_kwargs['y']['data_id'])

            # Downsample for diversity evaluation
            for j in range(len(cur_lengths[0])):
                frames_per_pose_input = np.array(cur_lengths[0])[j] // max_downsampled_frames
                if frames_per_pose_input > 0:
                    idcs = np.arange(0, np.array(cur_lengths[0])[j], frames_per_pose_input)
                    motions_full_ds = motions_full[j, 0, idcs, :6]
                    motions_full_ds = motions_full_ds[:max_downsampled_frames]
                    all_motions_downsampled.append(motions_full_ds)

            # Evaluate with dataset-specific parameters
            # For grasp model (pre_grasp=True), use full motion
            # For full model, skip the grasp phase (first 49 frames)
            eval_start_frame = 0 if args.pre_grasp else 49
            res = evaluate_sequences(
                evaluator=evaluator,
                motions=motions_full[:, :, eval_start_frame:],
                seq_names=model_kwargs['y']['data_id'],
                seq_lens=cur_lengths,
                args=args,
                samples_kf=motion_gt_kf,
                num_reps=num_reps,
            )

            # Extract all metrics from results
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
        print("\n" + "=" * 60)
        print("INFERENCE TIME STATISTICS")
        print("=" * 60)
        print(f"Total samples generated: {total_num_samples}")
        print(f"Total inference time: {total_inference_time:.4f}s")
        print(f"Average time per sample: {avg_inference_time:.4f}s")
        print(f"Std time per sample: {std_inference_time:.4f}s")
        print(f"Throughput: {1.0 / avg_inference_time:.2f} samples/s")
        print("=" * 60)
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
