"""
Unified training script supporting all configs (DDPM and Flow Matching).
Supports both GRAB and HOT3D datasets.

Usage:
    python -m train.train --config <config_name>

Examples:
    # GRAB dataset - DDPM
    python -m train.train --config diffh2o_full
    python -m train.train --config diffh2o_full_detailed
    python -m train.train --config diffh2o_dit_full_detailed

    # GRAB dataset - Flow Matching
    python -m train.train --config diffh2o_full_dit_flow
    python -m train.train --config diffh2o_full_dit_smoothflow

    # HOT3D dataset
    python -m train.train --config hot3d_full
    python -m train.train --config hot3d_full_dit_flow
    python -m train.train --config hot3d_full_dit_smoothflow

    # GRAB Grasp phase training
    python -m train.train --config diffh2o_grasp
    python -m train.train --config diffh2o_grasp_dit_flow
    python -m train.train --config diffh2o_grasp_dit_smoothflow

    # HOT3D Grasp phase training
    python -m train.train --config hot3d_grasp
    python -m train.train --config hot3d_grasp_dit_flow
    python -m train.train --config hot3d_grasp_dit_smoothflow

    # With additional options
    python -m train.train --config diffh2o_mdm_flow --device 0 --batch_size 32

    # With timestamp in save directory
    python -m train.train --config diffh2o_full --add_timestamp
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
import json
import argparse
from datetime import datetime
from pprint import pprint
from utils.fixseed import fixseed
from utils.parser_util import train_args
from utils import dist_util
from train.training_loop import TrainLoop
from data_loaders.get_data import DatasetConfig, get_dataset_loader
from utils.model_util import create_model_and_diffusion
from train.train_platforms import ClearmlPlatform, TensorboardPlatform, WandbPlatform, NoPlatform
from configs import card


def is_experiment_config(name: str) -> bool:
    """Check if a name represents an experiment config (not base classes)."""
    prefixes = ('diffh2o_', 'hot3d_', 'mdm_', 'egodex_')
    return any(name.startswith(p) for p in prefixes)


def get_config_class(config_name: str):
    """Get config class from card module by name."""
    if not hasattr(card, config_name):
        # List only experiment configs (those starting with known prefixes)
        available = [name for name in dir(card)
                     if is_experiment_config(name)]
        raise ValueError(
            f"Config '{config_name}' not found in configs/card.py.\n"
            f"Available configs: {sorted(available)}"
        )
    return getattr(card, config_name)


def parse_config_arg():
    """Parse --config argument before full argument parsing."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', type=str, required=True,
                        help='Config name from configs/card.py')
    parser.add_argument('--add_timestamp', action='store_true',
                        help='Add timestamp to save directory')
    parser.add_argument('--comment', type=str, default='',
                        help='Optional comment prefix for save directory')
    args, remaining = parser.parse_known_args()
    # Remove parsed args from sys.argv for subsequent parsing
    sys.argv = [sys.argv[0]] + remaining
    return args.config, args.add_timestamp, args.comment


def main():
    # First parse --config to get the config class
    config_name, add_timestamp, comment = parse_config_arg()
    config_cls = get_config_class(config_name)

    print(f"Using config: {config_name}")

    # Now parse all arguments using the config class as base
    args = train_args(base_cls=config_cls)

    # Add comment prefix and timestamp to save_dir if requested
    if args.save_dir:
        # Extract base name from save_dir (e.g., "save/diffh2o_full" -> "diffh2o_full")
        save_dir_parts = args.save_dir.rsplit('/', 1)
        if len(save_dir_parts) == 2:
            save_parent, save_name = save_dir_parts
        else:
            save_parent, save_name = '.', save_dir_parts[0]

        # Add comment prefix
        if comment:
            save_name = f"{comment}_{save_name}"

        # Add timestamp suffix
        if add_timestamp:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_name = f"{save_name}_{timestamp}"

        args.save_dir = f"{save_parent}/{save_name}"

    # Show diffusion type
    if getattr(args, 'use_flow_matching', False):
        print("Mode: Flow Matching")
    else:
        print("Mode: DDPM Diffusion")

    pprint(args.__dict__)
    fixseed(args.seed)

    train_platform_type = eval(args.train_platform_type)
    train_platform = train_platform_type(args.save_dir)
    train_platform.report_args(args, name='Args')

    if args.save_dir is None:
        raise FileNotFoundError('save_dir was not specified.')
    elif not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    args_path = os.path.join(args.save_dir, 'args.json')
    with open(args_path, 'w') as fw:
        json.dump(vars(args), fw, indent=4, sort_keys=True)

    dist_util.setup_dist(args.device)

    print("creating data loader...")
    # Determine text features path if using precomputed text embeddings
    use_precomputed_clip = getattr(args, 'use_precomputed_clip', False)
    clip_features_path = None
    if use_precomputed_clip:
        text_type = 'detailed' if getattr(args, 'text_detailed', False) else 'simple'
        text_encoder_type = getattr(args, 'text_encoder_type', 'clip')
        if args.dataset == 'grab':
            clip_features_path = f'dataset/GRAB_HANDS/{text_encoder_type}_features_{text_type}.pt'
        elif args.dataset == 'hot3d':
            clip_features_path = f'dataset/HOT3D_HANDS/{text_encoder_type}_features_{text_type}.pt'
        elif args.dataset == 'egodex':
            clip_features_path = f'dataset/EGODEX_HANDS/{text_encoder_type}_features_{text_type}.pt'
        print(f"Using precomputed {text_encoder_type.upper()} features from: {clip_features_path}")

    data_conf = DatasetConfig(
        name=args.dataset,
        batch_size=args.batch_size,
        num_frames=args.num_frames,
        use_abs3d=args.abs_3d,
        traject_only=args.traj_only,
        use_random_projection=args.use_random_proj,
        random_projection_scale=args.random_proj_scale,
        std_scale_shift=args.std_scale_shift,
        drop_redundant=args.drop_redundant,
        use_pca=args.use_pca,
        hands_only=args.hands_only,
        pre_grasp=args.pre_grasp,
        obj_only=args.obj_only,
        use_contacts=getattr(args, 'use_contacts', False),
        data_repr=args.data_repr,
        mean_name=args.mean_name,
        std_name=args.std_name,
        proj_matrix_name=args.proj_matrix_name,
        motion_enc_frames=args.motion_enc_frames,
        text_detailed=getattr(args, 'text_detailed', False),
        wrist_only=getattr(args, 'wrist_only', False),
        use_precomputed_clip=use_precomputed_clip,
        clip_features_path=clip_features_path,
        # Scene point cloud options (auto-load when scene_local is enabled)
        use_scene_local=getattr(args, 'use_scene_local', False),
        scene_data_root=getattr(args, 'scene_data_root', '/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed'),
        max_scene_points=getattr(args, 'scene_data_max_points', 10000),
        scene_feature_dim=getattr(args, 'scene_feature_dim', 771),
        scene_downsample=getattr(args, 'scene_downsample', 10000),
        use_precomputed_local_scenes=getattr(args, 'use_precomputed_local_scenes', False),
        local_scenes_path=getattr(args, 'local_scenes_path', None),
        # Occupancy map options (auto-load when scene_global is enabled)
        use_scene_global=getattr(args, 'use_scene_global', False),
        occ_maps_path=getattr(args, 'occ_maps_path', None),
    )
    data = get_dataset_loader(data_conf)

    print("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(args, data)
    model.to(dist_util.dev())

    # ==========================================================================
    # Staged Training Support for V14
    # ==========================================================================
    # Stage 2: Load V12 weights and freeze main network
    if hasattr(args, 'pretrained_v12_path') and args.pretrained_v12_path:
        from utils.model_util import load_v12_and_freeze
        freeze_main = getattr(args, 'freeze_main_network', True)
        print(f"\n=== Stage 2: Loading V12 weights ===")
        model = load_v12_and_freeze(model, args.pretrained_v12_path, freeze_main)
        model.to(dist_util.dev())

    # Stage 3: Load Stage 2 checkpoint and unfreeze all parameters
    if hasattr(args, 'pretrained_stage2_path') and args.pretrained_stage2_path:
        from utils.model_util import load_stage2_checkpoint
        print(f"\n=== Stage 3: Loading Stage 2 checkpoint ===")
        model = load_stage2_checkpoint(model, args.pretrained_stage2_path)
        model.to(dist_util.dev())
    # ==========================================================================

    # Set data transform function for diffusion (needed for HOT3D and other datasets)
    diffusion.data_inv_transform_fn = data.dataset.t2m_dataset.inv_transform_th

    # # Print model architecture
    # print("\n" + "="*80)
    # print("MODEL ARCHITECTURE")
    # print("="*80)
    # print(model)
    # print("="*80 + "\n")

    # Count parameters (excluding frozen CLIP if available)
    if hasattr(model, 'parameters_wo_clip'):
        total_params = sum(p.numel() for p in model.parameters_wo_clip())
    else:
        total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params / 1e6:.2f}M")

    print("Training...")
    TrainLoop(
        args=args,
        train_platform=train_platform,
        model=model,
        diffusion=diffusion,
        data=data,
    ).run_loop()

    train_platform.close()


if __name__ == "__main__":
    main()
