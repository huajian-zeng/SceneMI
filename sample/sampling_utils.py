"""
Shared utilities for unified sampling scripts.
"""
import os
import json
from datetime import datetime
from typing import Tuple, List, Dict

import numpy as np
import torch

from data_loaders.get_data import DatasetConfig, get_dataset_loader
from data_loaders.humanml.utils.data_utils import OBJECT_LIST_NEW, REPRESENTATION_IDCS
from utils.output_util import recover_from_ric



# Metrics metadata: (arrow, unit, full_name)
# arrow: down = lower is better, up = higher is better
METRICS_INFO = {
    # Physics metrics (penetration/collision)
    'iv': ('down', 'mm^3', 'Inter-penetration Volume'),
    'id': ('down', 'mm', 'Inter-penetration Depth'),
    'id_max': ('down', 'mm', 'Max Inter-penetration Depth'),
    'cr': ('up', '%', 'Contact Ratio'),
    'ivu': ('down', 'cm', 'Inter-penetration Volume per contact Unit'),
    'nc': ('up', 'frames', 'Num Contact Frames'),
    'phy': ('up', '%', 'Physical Plausibility'),

    # Smoothness metrics
    'jp': ('down', 'm/s^3', 'Jerk (Position)'),
    'ja': ('down', 'rad/s^3', 'Jerk (Angular)'),
    't_vels': ('down', 'm/s', 'Transition Velocity'),
    'acc_glob_pos': ('down', 'm/s^2', 'Acc (Global Pos)'),
    'acc_loc_pos': ('down', 'm/s^2', 'Acc (Local Pos)'),
    'acc_glob_rot': ('down', 'rad/s^2', 'Acc (Global Rot)'),
    'acc_loc_rot': ('down', 'rad/s^2', 'Acc (Local Rot)'),

    # Grasp reference metrics
    'handedness': ('up', '%', 'Handedness Accuracy'),
    'grasp_error': ('down', 'm', 'Grasp Reference Error'),

    # Diversity
    'od': ('up', '', 'Overall Diversity'),

    # Inference time metrics
    'inference_time_avg': ('down', 's', 'Avg Inference Time per Sample'),
    'inference_time_std': ('down', 's', 'Std Inference Time per Sample'),
    'throughput': ('up', 'samples/s', 'Throughput'),
}


def get_metric_display(key: str, value: float) -> str:
    """Format metric with arrow and unit for display."""
    if key in METRICS_INFO:
        arrow, unit, name = METRICS_INFO[key]
        arrow_symbol = 'v' if arrow == 'down' else '^'
        unit_str = f' {unit}' if unit else ''
        return f'{name} ({arrow_symbol}): {value:.6f}{unit_str}'
    else:
        return f'{key}: {value:.6f}'


def is_hot3d_dataset(args) -> bool:
    """Check if the dataset is HOT3D."""
    dataset_name = getattr(args, 'dataset', 'grab')
    return 'hot3d' in dataset_name.lower()


def get_dataset_fps(args) -> int:
    """Get FPS for the dataset (HOT3D uses 15fps, GRAB uses 30fps)."""
    return 15 if is_hot3d_dataset(args) else 30


def is_egodex_dataset(args) -> bool:
    """Check if using EgoDex dataset."""
    dataset_name = getattr(args, 'dataset', 'grab')
    return 'egodex' in dataset_name.lower()


def create_evaluator(args):
    """Create the appropriate evaluator based on dataset type.

    Args:
        args: Arguments containing dataset type and model paths

    Returns:
        Evaluator instance (EvalNode for GRAB, EvalNodeHOT3D for HOT3D, EvalNodeEgoDex for EgoDex)
    """
    if is_egodex_dataset(args):
        from eval.eval_egodex import EvalNodeEgoDex
        return EvalNodeEgoDex(mano_model_path=args.mano_model_path)
    elif is_hot3d_dataset(args):
        from eval.eval_hot3d import EvalNodeHOT3D
        return EvalNodeHOT3D(mano_model_path=args.mano_model_path)
    else:
        # Default to GRAB evaluator
        from eval.eval_grab import EvalNode
        return EvalNode(
            args.obj_model_path,
            args.sbj_model_path,
            args.mano_model_path
        )


def evaluate_sequences(
    evaluator,
    motions: np.ndarray,
    seq_names: List,
    seq_lens: List,
    args,
    samples_kf=None,
    num_reps: int = 1,
) -> Dict:
    """Evaluate sequences with dataset-specific parameters.

    Args:
        evaluator: EvalNode or EvalNodeHOT3D instance
        motions: Generated motion samples [N, 1, T, D]
        seq_names: List of sequence names (data_id)
        seq_lens: List of sequence lengths
        args: Arguments containing evaluation flags
        samples_kf: Ground truth keyframes (optional)
        num_reps: Number of repetitions

    Returns:
        Dictionary of evaluation results
    """
    # Build kwargs matching evaluate_seqs signature:
    # evaluate_seqs(samples, seq_names, seq_lens, samples_kf=None,
    #               eval_physics=False, eval_grasp_reference=False,
    #               num_reps=1, num_downsample_frames=15, fps_data=20)
    eval_kwargs = {
        'samples': motions,
        'seq_names': seq_names,
        'seq_lens': seq_lens,
        'eval_grasp_reference': getattr(args, 'eval_grasp_reference', False),
        'eval_physics': getattr(args, 'physics_metrics', False),
        'num_reps': num_reps,
    }

    if samples_kf is not None:
        eval_kwargs['samples_kf'] = samples_kf

    # Dataset-specific FPS (HOT3D: 15fps, GRAB: 20fps default)
    if is_hot3d_dataset(args):
        eval_kwargs['fps_data'] = 15

    return evaluator.evaluate_seqs(**eval_kwargs)


def extract_metrics_from_results(res: Dict, args, metrics: Dict) -> None:
    """Extract metrics from evaluation results into metrics dict.

    Matches the behavior of original generate_2stage.py and generate_2stage_hot3d.py:
    - Acceleration metrics are always extracted when present
    - t_vels is extracted when present (comes from eval_grasp_reference evaluation)
    - handedness/grasp_error are conditional on args.eval_grasp_reference
    - Physics metrics are conditional on args.physics_metrics

    Args:
        res: Evaluation results dictionary
        args: Arguments containing evaluation flags
        metrics: Dictionary to store extracted metrics (modified in place)
    """
    # Acceleration metrics - always extracted when present (original behavior)
    if 'acc_glob_pos' in res:
        metrics['acc_glob_pos'].extend(res["acc_glob_pos"])
    if 'acc_loc_pos' in res:
        metrics['acc_loc_pos'].extend(res["acc_loc_pos"])
    if 'acc_glob_rot' in res:
        metrics['acc_glob_rot'].extend(res["acc_glob_rot"])
    if 'acc_loc_rot' in res:
        metrics['acc_loc_rot'].extend(res["acc_loc_rot"])

    # t_vels - extracted when present (part of normal evaluation path)
    if 't_vels' in res:
        metrics['t_vels'].extend(res["t_vels"])

    # Grasp reference metrics - conditional on eval_grasp_reference flag
    if getattr(args, 'eval_grasp_reference', False):
        if 'handedness' in res:
            metrics['handedness'].extend(res["handedness"])
        if 'grasp_error' in res:
            metrics['grasp_error'].extend(res["grasp_error"])

    # Physics metrics - conditional on physics_metrics flag
    if getattr(args, 'physics_metrics', False):
        if 'inter_volume' in res:
            metrics['iv'].extend(res["inter_volume"])
        if 'inter_depth' in res:
            metrics['id'].extend(res["inter_depth"])
        if 'inter_depth_max' in res:
            metrics['id_max'].extend(res["inter_depth_max"])
        if 'contact_ratio' in res:
            metrics['cr'].extend(res["contact_ratio"])
        if 'ivu' in res:
            metrics['ivu'].extend(res["ivu"])
        if 'jerk_pos' in res:
            metrics['jp'].extend(res["jerk_pos"])
        if 'jerk_ang' in res:
            metrics['ja'].extend(res["jerk_ang"])
        if 'num_contact_frames' in res:
            metrics['nc'].extend(res["num_contact_frames"])
        if 'phy' in res:
            metrics['phy'].extend(res["phy"])


def load_dataset(args, max_frames: int, n_frames: int, shuffle: bool = None):
    """Load dataset with given configuration."""
    if shuffle is None:
        shuffle = getattr(args, 'random_order', False)

    # Auto-detect precomputed text features
    text_type = 'detailed' if getattr(args, 'text_detailed', False) else 'simple'
    text_encoder_type = getattr(args, 'text_encoder_type', 'clip')
    if args.dataset == 'grab':
        clip_features_path = f'dataset/GRAB_HANDS/{text_encoder_type}_features_{text_type}.pt'
    elif args.dataset == 'hot3d':
        clip_features_path = f'dataset/HOT3D_HANDS/{text_encoder_type}_features_{text_type}.pt'
    elif args.dataset == 'egodex':
        clip_features_path = f'dataset/EGODEX_HANDS/{text_encoder_type}_features_{text_type}.pt'
    else:
        clip_features_path = None

    # Auto-detect: use precomputed features if file exists
    if clip_features_path and os.path.exists(clip_features_path):
        use_precomputed_clip = True
        print(f"[Auto-detect] Using precomputed {text_encoder_type.upper()} features from: {clip_features_path}")
    else:
        use_precomputed_clip = False
        if clip_features_path:
            print(f"[Auto-detect] Precomputed features not found at {clip_features_path}, will use on-the-fly encoding")
        clip_features_path = None

    conf = DatasetConfig(
        name=args.dataset,
        batch_size=args.batch_size,
        num_frames=max_frames,
        split=args.gen_split,
        split_set=args.split_set,
        hml_mode='text_only',
        use_abs3d=args.abs_3d,
        traject_only=args.traj_only,
        use_random_projection=args.use_random_proj,
        random_projection_scale=args.random_proj_scale,
        augment_type='none',
        std_scale_shift=args.std_scale_shift,
        drop_redundant=args.drop_redundant,
        use_contacts=getattr(args, 'use_contacts', False),
        data_repr=args.data_repr,
        mean_name=args.mean_name,
        std_name=args.std_name,
        proj_matrix_name=args.proj_matrix_name,
        pre_grasp=args.pre_grasp,
        hands_only=args.hands_only,
        obj_only=args.obj_only,
        text_detailed=getattr(args, 'text_detailed', False),
        wrist_only=getattr(args, 'wrist_only', False),
        motion_enc_frames=getattr(args, 'motion_enc_frames', 0),
        use_precomputed_clip=use_precomputed_clip,
        clip_features_path=clip_features_path,
    )
    data = get_dataset_loader(conf, shuffle=shuffle)
    data.fixed_length = n_frames
    return data


def setup_output_path(args, niter: str, stage_name: str = "1stage") -> str:
    """Setup output directory path."""
    out_path = args.output_dir

    if out_path == '':
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        is_flow = getattr(args, 'use_flow_matching', False)
        mode = 'flow' if is_flow else 'ddpm'
        folder_name = f'samples_{mode}_{stage_name}_{niter}_{timestamp}'
        if args.comment:
            folder_name = f'{args.comment}_{folder_name}'
        out_path = os.path.join(os.path.dirname(args.model_path), folder_name)

    # Create directory (exist_ok=True to handle race conditions)
    os.makedirs(out_path, exist_ok=True)
    print(f"Output directory: {out_path}")

    return out_path


def save_args(args, out_path: str):
    """Save arguments to JSON file."""
    args_path = os.path.join(out_path, 'args.json')
    with open(args_path, 'w') as fw:
        json.dump(vars(args), fw, indent=4, sort_keys=True)


def handle_text_prompts(args) -> bool:
    """Handle text prompt arguments. Returns True if using custom prompts."""
    if args.text_prompt != '':
        args.num_samples = 6
        args.num_repetitions = 1
        return True
    elif args.input_text != '':
        assert os.path.exists(args.input_text)
        with open(args.input_text, 'r') as fr:
            texts = fr.readlines()
        texts = [s.replace('\n', '') for s in texts]
        args.num_samples = len(texts)
        return True
    elif args.action_name:
        args.num_samples = 1
        return True
    elif args.action_file != '':
        assert os.path.exists(args.action_file)
        with open(args.action_file, 'r') as fr:
            action_text = fr.readlines()
        action_text = [s.replace('\n', '') for s in action_text]
        args.num_samples = len(action_text)
        return True
    return False


def fix_ambiguous_object_names(texts_pre: List[str], texts: List[str], dataset: str = "grab") -> Tuple[List[str], List[str]]:
    """Fix ambiguous object names between pre-grasp and post-grasp texts.

    This function is only applicable to GRAB dataset which has ambiguous object names
    like 'phone' vs 'smartphone'. For other datasets (HOT3D, egodex), skip the fix.

    Args:
        texts_pre: Pre-grasp text prompts
        texts: Post-grasp text prompts
        dataset: Dataset name ("grab", "hot3d", "egodex")

    Returns:
        Fixed texts_pre and texts
    """
    # Only apply fix for GRAB dataset
    if dataset.lower() != "grab":
        return texts_pre, texts

    for i in range(len(texts)):
        obj_name = [s for s in OBJECT_LIST_NEW if s in texts_pre[i]]
        obj_name_post = [s for s in OBJECT_LIST_NEW if s in texts[i]]

        # Skip if no object found in text (may happen with custom prompts)
        if len(obj_name) < 1:
            continue

        if len(obj_name) > 1:
            if 'phone' in obj_name:
                obj_name = ['phone']
                obj_name_post = ['phone']
            else:
                obj_name = ['wristwatch']
                obj_name_post = ['wristwatch']

        texts_pre[i] = texts_pre[i].replace(obj_name[0], obj_name_post[0])

    return texts_pre, texts


def get_conditioning_thresholds(is_flow_matching: bool, dataset: str = "grab") -> Tuple[float, float, float]:
    """Get conditioning thresholds based on diffusion type and dataset.

    For Flow Matching: t in [0, 1], t=0 is noise, t=1 is data
        - Stop conditioning when t > threshold (near data)
    For DDPM: t in [1000, 0], t=1000 is noise, t=0 is data
        - Stop conditioning when t < threshold (near data)

    Args:
        is_flow_matching: Whether using flow matching (True) or DDPM (False)
        dataset: Dataset name ("grab" or "hot3d")

    Returns:
        cond_until: threshold for guidance
        impute_until_grasp: threshold for grasp stage inpainting
        impute_until_interaction: threshold for interaction stage inpainting
    """
    dataset_lower = dataset.lower()

    if is_flow_matching:
        # Flow Matching: higher values = closer to data
        if "hot3d" in dataset_lower:
            # HOT3D: longer sequences, more complex scenes
            cond_until = 0.95
            impute_until_grasp = 0.85
            impute_until_interaction = 0.4
        else:
            # GRAB: default values
            cond_until = 0.98
            impute_until_grasp = 0.9
            impute_until_interaction = 0.9
    else:
        # DDPM: lower values = closer to data
        cond_until = 20                # Stop guidance when t < 20
        impute_until_grasp = 100       # Stop inpainting when t < 100
        impute_until_interaction = 100

    return cond_until, impute_until_grasp, impute_until_interaction


def sample_ddpm(
    model,
    diffusion,
    shape: Tuple,
    model_kwargs: Dict,
    args,
    cond_fn=None,
) -> torch.Tensor:
    """Run DDPM sampling."""
    sample = diffusion.p_sample_loop(
        model,
        shape,
        clip_denoised=not getattr(args, 'predict_xstart', False),
        model_kwargs=model_kwargs,
        skip_timesteps=0,
        init_image=None,
        progress=True,
        dump_steps=[999],
        noise=None,
        const_noise=False,
        cond_fn=cond_fn,
    )
    # DDPM returns list
    if isinstance(sample, list):
        return sample
    return [sample]


def sample_flow_matching(
    model,
    diffusion,
    shape: Tuple,
    model_kwargs: Dict,
    cond_fn=None,
    use_guidance: bool = False,
) -> torch.Tensor:
    """Run Flow Matching or SmoothFlow sampling.

    Automatically detects the diffusion type and uses appropriate interface.

    Args:
        model: The model to sample from
        diffusion: FlowMatching or SmoothFlow instance
        shape: Shape of samples to generate
        model_kwargs: Model conditioning kwargs
        cond_fn: Optional conditioning function (for compatibility)
        use_guidance: Whether to use guidance (SmoothFlow only)

    Returns:
        List of generated samples
    """
    # Check diffusion type
    is_smoothflow = hasattr(diffusion, 'get_velocity_for_sampling')  # SmoothFlow has separate train/sample velocity

    if is_smoothflow:
        # SmoothFlow: JiT-style, use Heun sampler (matches ACMDM-JiT myheun2)
        # Heun for all steps except last one (Euler), NO clipping during sampling
        sample = diffusion.p_sample_loop_heun(
            model=model,
            shape=shape,
            noise=None,
            model_kwargs=model_kwargs,
            progress=True,
            use_guidance=use_guidance,
        )
    else:
        # Standard FlowMatching
        sample = diffusion.p_sample_loop(
            model=model,
            shape=shape,
            noise=None,
            model_kwargs=model_kwargs,
            progress=True,
            cond_fn=cond_fn,
        )

    # Flow Matching returns tensor, wrap in list for compatibility
    if isinstance(sample, list):
        return sample
    return [sample]


def postprocess_motion(cur_motions_pose_space: np.ndarray) -> np.ndarray:
    """Postprocess motion by recovering positions from RIC representation."""
    pos_left_idcs = REPRESENTATION_IDCS['pos_left']
    pos_right_idcs = REPRESENTATION_IDCS['pos_right']
    glob_orient_l_idcs = REPRESENTATION_IDCS['global_orient_l']
    glob_orient_r_idcs = REPRESENTATION_IDCS['global_orient_r']

    positions_left, positions_right, global_orient_l, global_orient_r, _ = recover_from_ric(
        cur_motions_pose_space, object_rot_relative=False, add_obj_pos=False)

    cur_motions_pose_space[..., :pos_left_idcs[1]] = positions_left.swapaxes(1, 2)
    cur_motions_pose_space[..., pos_right_idcs[0]:pos_right_idcs[1]] = positions_right.swapaxes(1, 2)
    cur_motions_pose_space[..., glob_orient_l_idcs[0]:glob_orient_l_idcs[1]] = global_orient_l[:, np.newaxis]
    cur_motions_pose_space[..., glob_orient_r_idcs[0]:glob_orient_r_idcs[1]] = global_orient_r[:, np.newaxis]

    return cur_motions_pose_space


def save_results(
    out_path: str,
    all_motions: np.ndarray,
    all_text: List[str],
    all_lengths: np.ndarray,
    all_data_id: List,
    all_gt_kf: np.ndarray,
    metrics: Dict[str, List],
    args,
    n_frames_post: int,
    overall_diversity: float,
    inference_times: List[float] = None,
):
    """Save sampling results to files.

    Args:
        out_path: Output directory path
        all_motions: Generated motions [N, ...]
        all_text: List of text prompts
        all_lengths: Motion lengths
        all_data_id: Data IDs
        all_gt_kf: Ground truth keyframes
        metrics: Dictionary of metrics lists
        args: Arguments
        n_frames_post: Number of frames
        overall_diversity: Overall diversity score
        inference_times: List of inference times per sample
    """
    result_file = f'results_{args.gen_split}_{args.split_set}.npy'
    npy_path = os.path.join(out_path, result_file)

    print(f"saving results file to [{npy_path}]")

    # Build results dict
    results = {
        'motion': all_motions[:, :, :n_frames_post],
        'text': all_text,
        'lengths': all_lengths,
        'num_samples': args.num_samples,
        'num_repetitions': args.num_repetitions,
        'gt_kf': all_gt_kf[:, :n_frames_post] if len(all_gt_kf) > 0 else [],
        'data_id': all_data_id,
        'od': overall_diversity,
    }

    # Add sampling configuration parameters
    is_flow_matching = getattr(args, 'use_flow_matching', False)
    cond_until, impute_until_grasp, impute_until_interaction = get_conditioning_thresholds(
        is_flow_matching, getattr(args, 'dataset', 'grab'))
    results['config'] = {
        'guidance': getattr(args, 'guidance', False),
        'inpainting': getattr(args, 'inpainting', False),
        'classifier_scale': getattr(args, 'classifier_scale', 10.0),
        'use_flow_matching': is_flow_matching,
        'cond_until': cond_until,
        'impute_until_grasp': impute_until_grasp,
        'impute_until_interaction': impute_until_interaction,
        'num_sampling_steps': getattr(args, 'num_sampling_steps', 50),
        'use_initial_pos': getattr(args, 'use_initial_pos', False),
        'use_grasp_condition': getattr(args, 'use_grasp_condition', False),
    }

    # Add inference time metrics
    if inference_times:
        results['inference_times'] = inference_times
        results['inference_time_avg'] = np.mean(inference_times)
        results['inference_time_std'] = np.std(inference_times)
        results['throughput'] = 1.0 / np.mean(inference_times) if np.mean(inference_times) > 0 else 0.0

    # Add metrics with means
    for key, value in metrics.items():
        results[key] = value
        if value and key not in ['od']:
            results[f'{key}_mean'] = np.mean(value)

    np.save(npy_path, results)

    # Save texts
    with open(npy_path.replace('.npy', '.txt'), 'w') as fw:
        fw.write('\n'.join(all_text))
    with open(npy_path.replace('.npy', '_len.txt'), 'w') as fw:
        fw.write('\n'.join([str(l) for l in all_lengths]))

    # Build mean values dict for scores file
    mean_values = {'od': overall_diversity}
    for key, value in metrics.items():
        if value:
            mean_values[key] = np.mean(value)

    # Add inference time to mean values
    if inference_times:
        mean_values['inference_time_avg'] = np.mean(inference_times)
        mean_values['inference_time_std'] = np.std(inference_times)
        mean_values['throughput'] = 1.0 / np.mean(inference_times) if np.mean(inference_times) > 0 else 0.0

    # Save scores (with metadata)
    with open(npy_path.replace('.npy', '_scores.txt'), 'w') as fw:
        # Write sampling config first
        fw.write("# Sampling Configuration\n")
        fw.write(f"guidance: {results['config']['guidance']}\n")
        fw.write(f"inpainting: {results['config']['inpainting']}\n")
        fw.write(f"classifier_scale: {results['config']['classifier_scale']}\n")
        fw.write(f"use_flow_matching: {results['config']['use_flow_matching']}\n")
        fw.write(f"cond_until: {results['config']['cond_until']}\n")
        fw.write(f"impute_until_grasp: {results['config']['impute_until_grasp']}\n")
        fw.write(f"impute_until_interaction: {results['config']['impute_until_interaction']}\n")
        fw.write(f"num_sampling_steps: {results['config']['num_sampling_steps']}\n")
        fw.write(f"use_initial_pos: {results['config']['use_initial_pos']}\n")
        fw.write(f"use_grasp_condition: {results['config']['use_grasp_condition']}\n")
        fw.write("\n# Metrics Summary\n")
        fw.write("# Arrow: v = lower is better, ^ = higher is better\n\n")
        for key, value in mean_values.items():
            if key in METRICS_INFO:
                arrow, unit, name = METRICS_INFO[key]
                arrow_symbol = 'v' if arrow == 'down' else '^'
                unit_str = f' {unit}' if unit else ''
                fw.write(f'{name} ({arrow_symbol}): {value:.6f}{unit_str}\n')
            else:
                fw.write(f'{key}: {value}\n')

    # Print metrics summary
    print("\n" + "=" * 60)
    print("SAMPLING CONFIGURATION")
    print("=" * 60)
    print(f"guidance: {results['config']['guidance']}")
    print(f"inpainting: {results['config']['inpainting']}")
    print(f"classifier_scale: {results['config']['classifier_scale']}")
    print(f"use_flow_matching: {results['config']['use_flow_matching']}")
    print(f"cond_until: {results['config']['cond_until']}")
    print(f"impute_until_grasp: {results['config']['impute_until_grasp']}")
    print(f"impute_until_interaction: {results['config']['impute_until_interaction']}")
    print(f"num_sampling_steps: {results['config']['num_sampling_steps']}")
    print(f"use_initial_pos: {results['config']['use_initial_pos']}")
    print(f"use_grasp_condition: {results['config']['use_grasp_condition']}")
    print("\n" + "=" * 60)
    print("METRICS SUMMARY")
    print("Arrow: v = lower is better, ^ = higher is better")
    print("=" * 60)
    for key, value in mean_values.items():
        if isinstance(value, (int, float, np.floating)):
            print(get_metric_display(key, value))
        else:
            print(f'{key}: {value}')
    print("=" * 60)

    return npy_path
