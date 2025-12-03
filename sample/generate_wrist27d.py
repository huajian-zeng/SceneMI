# This code is based on https://github.com/openai/guided-diffusion
"""
Generate 27D wrist trajectory samples from a trained model.

27D representation:
- pos_left (0-3): Left wrist xyz position
- pos_right (3-6): Right wrist xyz position
- global_orient_l (6-12): Left wrist 6D rotation
- global_orient_r (12-18): Right wrist 6D rotation
- object_pose (18-27): Object 3D position + 6D rotation
"""

import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D

from configs import card
from data_loaders.get_data import DatasetConfig, get_dataset_loader
from model.cfg_sampler import ClassifierFreeSampleModel
from utils import dist_util
from utils.fixseed import fixseed
from utils.model_util import create_model_and_diffusion, load_saved_model
from utils.parser_util import generate_args


# 27D representation indices
WRIST27D_IDCS = {
    'pos_left': (0, 3),
    'pos_right': (3, 6),
    'global_orient_l': (6, 12),
    'global_orient_r': (12, 18),
    'object_pos': (18, 21),
    'object_rot': (21, 27),
}


def plot_trajectory_3d(ax, data, title, annotate_stride=10):
    """3D scatter of left/right wrists and object over time."""
    if data.size == 0:
        ax.set_title(f"{title} (empty)")
        ax.axis("off")
        return

    # coordinate axes at origin
    axis_len = 0.2
    ax.plot([0, axis_len], [0, 0], [0, 0], color="r", linewidth=2, label="X")
    ax.plot([0, 0], [0, axis_len], [0, 0], color="g", linewidth=2, label="Y")
    ax.plot([0, 0], [0, 0], [0, axis_len], color="b", linewidth=2, label="Z")

    t = np.linspace(0.0, 1.0, data.shape[0])
    cmap = plt.cm.plasma

    # Extract positions from 27D representation
    left = data[:, WRIST27D_IDCS['pos_left'][0]:WRIST27D_IDCS['pos_left'][1]]
    right = data[:, WRIST27D_IDCS['pos_right'][0]:WRIST27D_IDCS['pos_right'][1]]
    obj = data[:, WRIST27D_IDCS['object_pos'][0]:WRIST27D_IDCS['object_pos'][1]]

    ax.scatter(left[:, 0], left[:, 1], left[:, 2], c=t, cmap=cmap, s=8, alpha=0.9, label="left wrist")
    ax.scatter(right[:, 0], right[:, 1], right[:, 2], c=t, cmap=cmap, s=8, alpha=0.9, marker="^", label="right wrist")
    ax.scatter(obj[:, 0], obj[:, 1], obj[:, 2], c=t, cmap=cmap, s=10, alpha=0.9, marker="s", label="object")

    # start/end markers
    ax.scatter(left[0, 0], left[0, 1], left[0, 2], c="lime", s=40, edgecolors="k", label="left start")
    ax.scatter(left[-1, 0], left[-1, 1], left[-1, 2], c="red", s=40, edgecolors="k", label="left end")

    ax.scatter(right[0, 0], right[0, 1], right[0, 2], c="cyan", s=40, edgecolors="k", label="right start")
    ax.scatter(right[-1, 0], right[-1, 1], right[-1, 2], c="darkorange", s=40, edgecolors="k", label="right end")

    ax.scatter(obj[0, 0], obj[0, 1], obj[0, 2], c="lime", s=55, edgecolors="k", marker="s", label="obj start")
    ax.scatter(obj[-1, 0], obj[-1, 1], obj[-1, 2], c="red", s=55, edgecolors="k", marker="s", label="obj end")

    # annotate some frame indices
    stride = max(1, annotate_stride)
    ids = list(range(0, data.shape[0], stride))
    if data.shape[0] - 1 not in ids:
        ids.append(data.shape[0] - 1)
    for i in ids:
        ax.text(left[i, 0], left[i, 1], left[i, 2], f"{i}", color="k", fontsize=7)

    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="upper right", fontsize=6)


def plot_trajectory_2d(axes, data, title_prefix):
    """Plot 2D projections of trajectories (XY, XZ, YZ planes)."""
    if data.size == 0:
        for ax in axes:
            ax.set_title(f"{title_prefix} (empty)")
            ax.axis("off")
        return

    t = np.linspace(0.0, 1.0, data.shape[0])
    cmap = plt.cm.plasma

    left = data[:, WRIST27D_IDCS['pos_left'][0]:WRIST27D_IDCS['pos_left'][1]]
    right = data[:, WRIST27D_IDCS['pos_right'][0]:WRIST27D_IDCS['pos_right'][1]]
    obj = data[:, WRIST27D_IDCS['object_pos'][0]:WRIST27D_IDCS['object_pos'][1]]

    projections = [
        (0, 1, "X", "Y"),  # XY plane
        (0, 2, "X", "Z"),  # XZ plane
        (1, 2, "Y", "Z"),  # YZ plane
    ]

    for ax, (i, j, xlabel, ylabel) in zip(axes, projections):
        ax.scatter(left[:, i], left[:, j], c=t, cmap=cmap, s=8, alpha=0.9, label="left")
        ax.scatter(right[:, i], right[:, j], c=t, cmap=cmap, s=8, alpha=0.9, marker="^", label="right")
        ax.scatter(obj[:, i], obj[:, j], c=t, cmap=cmap, s=10, alpha=0.9, marker="s", label="object")

        # start/end markers
        ax.scatter(left[0, i], left[0, j], c="lime", s=40, edgecolors="k")
        ax.scatter(left[-1, i], left[-1, j], c="red", s=40, edgecolors="k")
        ax.scatter(obj[0, i], obj[0, j], c="lime", s=55, edgecolors="k", marker="s")
        ax.scatter(obj[-1, i], obj[-1, j], c="red", s=55, edgecolors="k", marker="s")

        ax.set_xlabel(f"{xlabel} (m)")
        ax.set_ylabel(f"{ylabel} (m)")
        ax.set_title(f"{title_prefix} - {xlabel}{ylabel} plane")
        ax.legend(loc="upper right", fontsize=6)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_aspect('equal', adjustable='box')


def visualize_samples(samples, texts, lengths, out_path, annotate_stride=20, save_video=False):
    """Visualize generated trajectory samples.

    Args:
        samples: Generated samples array (num_samples, 1, num_frames, 27)
        texts: List of text prompts
        lengths: Array of sequence lengths
        out_path: Output directory path
        annotate_stride: Frame annotation stride
        save_video: Whether to save as video (not implemented, saves images)
    """
    vis_dir = os.path.join(out_path, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    num_samples = len(samples)
    print(f"Visualizing {num_samples} samples...")

    for idx in range(num_samples):
        sample = samples[idx, 0]  # (num_frames, 27)
        length = int(lengths[idx]) if idx < len(lengths) else sample.shape[0]
        text = texts[idx] if idx < len(texts) else f"Sample {idx}"

        # Truncate to actual length
        sample = sample[:length]

        # Create figure with 3D plot and 2D projections
        fig = plt.figure(figsize=(16, 10))

        # 3D trajectory plot
        ax_3d = fig.add_subplot(2, 2, 1, projection='3d')
        plot_trajectory_3d(ax_3d, sample, f"Sample {idx}: {text[:50]}...", annotate_stride)

        # 2D projections
        ax_xy = fig.add_subplot(2, 2, 2)
        ax_xz = fig.add_subplot(2, 2, 3)
        ax_yz = fig.add_subplot(2, 2, 4)
        plot_trajectory_2d([ax_xy, ax_xz, ax_yz], sample, f"Sample {idx}")

        fig.suptitle(f"Generated Trajectory - {text}", fontsize=10, wrap=True)
        fig.tight_layout()

        # Save figure
        fig_path = os.path.join(vis_dir, f"sample_{idx:04d}.png")
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        if (idx + 1) % 10 == 0:
            print(f"  Saved {idx + 1}/{num_samples} visualizations")

    print(f"Visualizations saved to {vis_dir}")


def load_dataset(args, max_frames, n_frames):
    """Load dataset for generation."""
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
        use_contacts=args.use_contacts,
        data_repr=args.data_repr,
        mean_name=args.mean_name,
        std_name=args.std_name,
        proj_matrix_name=args.proj_matrix_name,
        pre_grasp=args.pre_grasp,
        hands_only=args.hands_only,
        obj_only=args.obj_only,
        text_detailed=args.text_detailed,
        wrist_only=getattr(args, 'wrist_only', True),
    )
    data = get_dataset_loader(conf, shuffle=args.random_order)
    data.fixed_length = n_frames
    return data


def main():
    args = generate_args()
    print("=" * 60)
    print("Wrist 27D Trajectory Generation")
    print("=" * 60)
    print(f"Model path: {args.model_path}")
    print(f"Architecture: {args.arch}")

    niter = os.path.basename(args.model_path).replace('model', '').replace('.pt', '')

    fixseed(args.seed)

    max_frames = 200
    n_frames = max_frames if not args.pre_grasp else 50
    print(f"Generating sequences with {n_frames} frames")

    dist_util.setup_dist(args.device)

    # Setup output path
    out_path = args.output_dir
    if out_path == '':
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        folder_name = f'samples_wrist27d_{niter}_{timestamp}'
        if args.comment:
            folder_name = f'{args.comment}_{folder_name}'
        out_path = os.path.join(os.path.dirname(args.model_path), folder_name)

    os.makedirs(out_path, exist_ok=True)

    # Handle text prompts
    if args.text_prompt != '':
        texts = [args.text_prompt]
        args.num_samples = 3
        args.num_repetitions = 1
    elif args.input_text != '':
        assert os.path.exists(args.input_text)
        with open(args.input_text, 'r') as fr:
            texts = fr.readlines()
        texts = [s.strip() for s in texts]
        args.num_samples = len(texts)
    else:
        texts = None  # Will use dataset texts

    args.batch_size = args.num_samples

    print("Loading dataset...")
    data = load_dataset(args, max_frames, n_frames)

    print("Creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(args, data)

    print(f"Loading checkpoint from [{args.model_path}]...")
    load_saved_model(model, args.model_path)

    if args.guidance_param != 1:
        model = ClassifierFreeSampleModel(model)
    model.to(dist_util.dev())
    model.eval()

    # Setup diffusion transform functions
    diffusion.data_get_mean_fn = data.dataset.t2m_dataset.get_std_mean
    diffusion.data_transform_fn = data.dataset.t2m_dataset.transform_th
    diffusion.data_inv_transform_fn = data.dataset.t2m_dataset.inv_transform_th

    # Access inner model for parameter count if wrapped in ClassifierFreeSampleModel
    base_model = model.model if isinstance(model, ClassifierFreeSampleModel) else model
    print(f'Total params: {sum(p.numel() for p in base_model.parameters_wo_clip()) / 1e6:.2f}M')

    all_motions = []
    all_lengths = []
    all_texts = []

    num_reps = args.num_repetitions
    iterator = iter(data)

    for rep_i in range(num_reps):
        print(f"\nRepetition {rep_i + 1}/{num_reps}")

        # Get batch from dataset
        try:
            motion_gt, model_kwargs = next(iterator)
        except StopIteration:
            iterator = iter(data)
            motion_gt, model_kwargs = next(iterator)

        batch_texts = model_kwargs['y']['text'] if texts is None else texts

        # Setup model kwargs
        model_kwargs['y']['log_id'] = rep_i

        if args.guidance_param != 1:
            model_kwargs['y']['scale'] = torch.ones(
                args.batch_size, device=dist_util.dev()) * args.guidance_param

        # Check if using flow matching
        use_flow_matching = getattr(args, 'use_flow_matching', False)

        if use_flow_matching:
            # Flow Matching sampling
            print("Using Flow Matching sampling...")
            sample = diffusion.sample(
                model,
                (args.batch_size, model.njoints, model.nfeats, n_frames),
                model_kwargs=model_kwargs,
                progress=True,
            )
            sample = [sample]  # Wrap in list for consistency
        else:
            # DDPM sampling
            print("Using DDPM sampling...")
            sample = diffusion.p_sample_loop(
                model,
                (args.batch_size, model.njoints, model.nfeats, n_frames),
                clip_denoised=not args.predict_xstart,
                model_kwargs=model_kwargs,
                skip_timesteps=0,
                init_image=None,
                progress=True,
                dump_steps=[999],
                noise=None,
                const_noise=False,
                cond_fn=None,
            )

        # Process samples
        sample_np = sample[0].cpu().numpy()  # (batch, njoints, 1, n_frames)

        # Inverse transform to original space
        sample_np = sample_np.squeeze(2).transpose(0, 2, 1)  # (batch, n_frames, njoints)
        sample_np = data.dataset.t2m_dataset.inv_transform(sample_np)

        # Get lengths
        cur_lengths = [n_frames] * args.batch_size
        if 'lengths' in model_kwargs['y']:
            cur_lengths = model_kwargs['y']['lengths'].cpu().numpy().tolist()

        all_motions.append(sample_np)
        all_lengths.extend(cur_lengths)
        all_texts.extend(batch_texts)

    # Concatenate all samples
    all_motions = np.concatenate(all_motions, axis=0)  # (total_samples, n_frames, 27)
    all_lengths = np.array(all_lengths)

    # Reshape for visualization: (num_samples, 1, n_frames, 27)
    all_motions = all_motions[:, np.newaxis, :, :]

    print(f"\nGenerated {len(all_motions)} samples")
    print(f"Sample shape: {all_motions.shape}")

    # Save results
    result_file = f'results_{args.gen_split}_{args.split_set}.npy'
    npy_path = os.path.join(out_path, result_file)

    print(f"Saving results to [{npy_path}]")
    np.save(npy_path, {
        'motion': all_motions,
        'text': all_texts,
        'lengths': all_lengths,
        'num_samples': args.num_samples,
        'num_repetitions': args.num_repetitions,
    })

    # Save texts
    with open(npy_path.replace('.npy', '.txt'), 'w') as fw:
        fw.write('\n'.join(all_texts))

    # Save args
    args_path = os.path.join(out_path, 'args.json')
    with open(args_path, 'w') as fw:
        json.dump(vars(args), fw, indent=4, sort_keys=True)

    # Visualize samples
    print("\nVisualizing generated trajectories...")
    visualize_samples(
        all_motions,
        all_texts,
        all_lengths,
        out_path,
        annotate_stride=20,
    )

    print(f"\n[Done] Results saved to [{os.path.abspath(out_path)}]")


if __name__ == "__main__":
    main()
