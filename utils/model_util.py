# Copyright (c) Meta Platforms, Inc. and affiliates.

import re
from typing import Union

import torch
from torch import nn
from data_loaders.humanml.data.dataset import Text2MotionDatasetV2, HumanML3D

from diffusion import gaussian_diffusion as gd
from diffusion.respace import DiffusionConfig, SpacedDiffusion, space_timesteps
from diffusion.flow_matching import create_flow_matching
from diffusion.smoothflow import create_smoothflow
from model.mdm import MDM
from model.mdm_unet import MDM_UNET
from utils.parser_util import DataOptions, DiffusionOptions, ModelOptions, TrainingOptions
from torch.utils.data import DataLoader


def get_dit_model_class(dit_version: str):
    """Get the MDM_DiT class based on version string.

    Args:
        dit_version: Version string ('v0', 'v1', ..., 'v14')

    Returns:
        MDM_DiT class from the corresponding module
    """
    if dit_version == 'v15':
        from model.mdm_dit_v15 import MDM_DiT_v15 as MDM_DiT
    elif dit_version == 'v14':
        from model.mdm_dit_v14 import MDM_DiT_v14 as MDM_DiT
    elif dit_version == 'v13':
        from model.mdm_dit_v13 import MDM_DiT_v13 as MDM_DiT
    elif dit_version == 'v12':
        from model.mdm_dit_v12 import MDM_DiT_v12 as MDM_DiT
    elif dit_version == 'v11':
        from model.mdm_dit_v11 import MDM_DiT_v11 as MDM_DiT
    elif dit_version == 'v10':
        from model.mdm_dit_v10 import MDM_DiT_v10 as MDM_DiT
    elif dit_version == 'v9':
        from model.mdm_dit_v9 import MDM_DiT_v9 as MDM_DiT
    elif dit_version == 'v8':
        from model.mdm_dit_v8 import MDM_DiT_v8 as MDM_DiT
    elif dit_version == 'v7':
        from model.mdm_dit_v7 import MDM_DiT_v7 as MDM_DiT
    elif dit_version == 'v6':
        from model.mdm_dit_v6 import MDM_DiT_v6 as MDM_DiT
    elif dit_version == 'v5':
        from model.mdm_dit_v5 import MDM_DiT
    elif dit_version == 'v4':
        from model.mdm_dit_v4 import MDM_DiT
    elif dit_version == 'v3':
        from model.mdm_dit_v3 import MDM_DiT
    elif dit_version == 'v2':
        from model.mdm_dit_v2 import MDM_DiT
    elif dit_version == 'v1':
        from model.mdm_dit_v1 import MDM_DiT
    elif dit_version == 'v0':
        from model.mdm_dit_v0 import MDM_DiT
    else:
        # Default to base version (same as v0)
        from model.mdm_dit import MDM_DiT
    return MDM_DiT

FullModelOptions = Union[DataOptions, ModelOptions, DiffusionOptions, TrainingOptions]
Datasets = Union[Text2MotionDatasetV2, HumanML3D]


def load_model_wo_clip(model: nn.Module, state_dict, allow_new_modules: bool = True):
    """Load model state dict without text encoder weights (CLIP or SigLIP).

    Args:
        model: Target model to load weights into
        state_dict: Source state dict from checkpoint
        allow_new_modules: If True, allow missing keys for new conditioning modules
                          (scene_token_encoder, grasp_encoder, embed_initial_pos).
                          This enables fine-tuning a prior model with new conditioning.
    """
    # Filter out text encoder keys from checkpoint before loading
    # This allows loading checkpoints with full CLIP into models using precomputed features
    # Filter out text encoder keys (loaded separately or frozen)
    text_encoder_prefixes = ('clip_model.', 'text_model.')
    filtered_state_dict = {
        k: v for k, v in state_dict.items()
        if not any(k.startswith(p) for p in text_encoder_prefixes)
    }
    n_filtered = len(state_dict) - len(filtered_state_dict)
    if n_filtered > 0:
        print(f'Filtered out {n_filtered} text encoder keys from checkpoint')

    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict,
                                                          strict=False)
    print('missing', missing_keys)

    # TMR alignment components (motion_encoder, text_pooler, tmr_loss) are only
    # used during training for contrastive learning - ignore them during inference
    tmr_prefixes = ('motion_encoder.', 'text_pooler.', 'tmr_loss.')
    unexpected_keys_filtered = [
        k for k in unexpected_keys
        if not any(k.startswith(p) for p in tmr_prefixes)
    ]
    n_tmr_ignored = len(unexpected_keys) - len(unexpected_keys_filtered)
    if n_tmr_ignored > 0:
        print(f'Ignored {n_tmr_ignored} TMR alignment keys (training-only)')

    assert len(unexpected_keys_filtered) == 0, f'unexpected keys: {unexpected_keys_filtered}'

    # Allowed missing key prefixes:
    # - clip_model.*, text_model.*: Text encoders (loaded separately or frozen)
    # - scene_token_encoder.*: Scene conditioning (for fine-tuning with scene)
    # - scene_perceiver.*: Perceiver scene encoder (v2/v3)
    # - grasp_encoder.*: Grasp sequence encoder (v1)
    # - embed_grasp_pose.*: Grasp pose encoder (v2/v3)
    # - embed_initial_pos.*: Initial position embedding (for fine-tuning)
    # - embed_scene_global.*: Global scene encoder (v2/v3)
    # - embed_object.*: Object BPS encoder (v3)
    # - text_token_encoder.*: Text token encoder for cross-attention (v1/v3)
    # - adaln_cond_proj.*: AdaLN condition projection (v1/v3)
    # - pos_proj.*: Position projection (v2)
    allowed_missing_prefixes = ['clip_model.', 'text_model.']
    if allow_new_modules:
        allowed_missing_prefixes.extend([
            'scene_token_encoder.',
            'scene_perceiver.',
            'grasp_encoder.',
            'embed_grasp_pose.',
            'embed_initial_pos.',
            'embed_scene_global.',
            'embed_object.',
            'text_token_encoder.',
            'adaln_cond_proj.',
            'pos_proj.',
        ])

    unexpected_missing = [
        k for k in missing_keys
        if not any(k.startswith(p) for p in allowed_missing_prefixes)
    ]

    if unexpected_missing:
        raise AssertionError(f'unexpected missing keys: {unexpected_missing}')


def create_model_and_diffusion(args: FullModelOptions, data: DataLoader):
    if args.arch.startswith('dit'):
        # NOTE: adding 'two_head' in the args.arch would imply two_head=True
        # the model would predict both eps and x0.
        # Extract version from arch name (e.g., 'dit_v6_prenorm' -> 'v6')
        # or fall back to dit_version attribute
        dit_version = getattr(args, 'dit_version', 'v0')
        # Check if version is encoded in arch name (e.g., dit_v6_prenorm, dit_v3_prenorm)
        arch_version_match = re.search(r'dit_(v\d+)', args.arch)
        if arch_version_match:
            dit_version = arch_version_match.group(1)
        MDM_DiT = get_dit_model_class(dit_version)
        print(f'Using MDM_DiT {dit_version}')
        model = MDM_DiT(**get_model_args(args, data))
    elif args.arch.startswith('unet'):
        assert 'two_head' not in args.arch, 'unet does not support two_head'
        model = MDM_UNET(**get_model_args(args, data))
    else:
        model = MDM(**get_model_args(args, data))

    # Choose diffusion method: DDPM or Flow Matching
    use_flow_matching = getattr(args, 'use_flow_matching', False)
    if use_flow_matching:
        diffusion = create_flow_matching_diffusion(args, data)
    else:
        diffusion = create_gaussian_diffusion(args, data)

    return model, diffusion


def get_model_args(args: FullModelOptions, data: DataLoader):
    # default args
    clip_version = 'ViT-B/32'
    action_emb = 'tensor'
    if args.unconstrained:
        cond_mode = 'no_cond'
    elif args.dataset in ['kit', 'humanml', 'grab', 'hot3d', 'egodex']:
        cond_mode = 'text'
    else:
        cond_mode = 'action'
    if hasattr(data.dataset, 'num_actions'):
        num_actions = data.dataset.num_actions
    else:
        num_actions = 1

    # SMPL defaults
    data_rep = 'rot6d'
    njoints = 25
    nfeats = 6

    if args.dataset in ['humanml', 'grab', 'hot3d', 'egodex']:
        data_rep = 'hml_vec'
        nfeats = 1
        if getattr(args, 'wrist_only', False):
            # 27D wrist-only representation
            njoints = 27
        elif args.drop_redundant:
            njoints =  81 #67 # 4 + 21 * 3
        else:
            njoints = 117
            if args.use_contacts:
                njoints += 42
    elif args.dataset == 'kit':
        data_rep = 'hml_vec'
        njoints = 251
        nfeats = 1

    # Only produce trajectory (4 values: rot, x, z, y)
    if args.traj_only:
        if args.hands_only or args.pre_grasp:
            njoints = 108
        elif args.obj_only:
            njoints = 9
        else:
            njoints = 99
        nfeats = 1

    # whether to predict xstart and eps at the same time
    two_head = 'two_head' in args.arch

    # if args.drop_redundant:
    #     import trimesh
    #     sbj_vtemp_l = trimesh.load(os.path.join(args.sbj_template_path, gender, sbj_name + '_lhand.ply'),process=False)
    #     sbj_vtemp_r = trimesh.load(os.path.join(args.sbj_template_path, gender, sbj_name + '_rhand.ply'),process=False)

    return {
        'modeltype': '',
        'njoints': njoints,
        'nfeats': nfeats,
        'num_actions': num_actions,
        'translation': True,
        'pose_rep': 'rot6d',
        'glob': True,
        'glob_rot': True,
        'latent_dim': args.latent_dim,
        'ff_size': args.ff_size,
        'num_layers': args.layers,
        'num_heads': getattr(args, 'heads', 4),
        'dropout': getattr(args, 'dropout', 0.1),
        'activation': "gelu",
        'data_rep': data_rep,
        'cond_mode': cond_mode,
        'cond_mask_prob': args.cond_mask_prob,
        'action_emb': action_emb,
        'arch': args.arch,
        'emb_trans_dec': args.emb_trans_dec,
        'clip_version': clip_version,
        'dataset': args.dataset,
        'two_head': two_head,
        'dim_mults': args.dim_mults,
        'adagn': args.unet_adagn,
        'zero': args.unet_zero,
        'unet_out_mult': args.out_mult,
        'tf_out_mult': args.out_mult,
        'obj_enc': args.obj_enc,
        'obj_enc_dim': getattr(args, 'obj_enc_dim', 3072),  # BPS encoding dim (1024 * 3)
        'motion_enc_frames': args.motion_enc_frames,
        'use_precomputed_clip': getattr(args, 'use_precomputed_clip', False),
        # Text encoder options (DiT only)
        'text_encoder_type': getattr(args, 'text_encoder_type', 'clip'),
        'text_feature_dim': getattr(args, 'text_feature_dim', None),
        'siglip_model_name': getattr(args, 'siglip_model_name', 'google/siglip2-base-patch16-512'),
        # Initial position condition (DiT only)
        'use_initial_pos': getattr(args, 'use_initial_pos', False),
        'initial_pos_dim': getattr(args, 'initial_pos_dim', 117),
        'pos_embed_dim': getattr(args, 'pos_embed_dim', 512),
        # Scene cross-attention condition (DiT only)
        'use_scene_local': getattr(args, 'use_scene_local', False),
        'scene_feature_dim': getattr(args, 'scene_feature_dim', 771),  # 3 (xyz) + 768 (langfeat)
        'scene_semantic_dim': getattr(args, 'scene_semantic_dim', 768),  # v15: semantic dim from SceneSplat
        'cross_attn_layers': getattr(args, 'cross_attn_layers', 'all'),
        'max_scene_points': getattr(args, 'max_scene_points', 10000),
        'use_scene_xyz': getattr(args, 'use_scene_xyz', False),  # v15: whether to use xyz coordinates
        # Scene Perceiver bottleneck (compress N points to K tokens)
        'use_scene_perceiver': getattr(args, 'use_scene_perceiver', True),
        'perceiver_num_latents': getattr(args, 'perceiver_num_latents', 64),
        'perceiver_num_layers': getattr(args, 'perceiver_num_layers', 2),
        'perceiver_num_heads': getattr(args, 'perceiver_num_heads', 8),
        # Grasp conditioning (AdaLN with last frame for 2-stage generation)
        'use_grasp_condition': getattr(args, 'use_grasp_condition', False),
        'grasp_feature_dim': getattr(args, 'grasp_feature_dim', 108),
        # Global scene encoding (ViT on occupancy map, SceneMI style)
        'use_scene_global': getattr(args, 'use_scene_global', False),
        'scene_size': getattr(args, 'scene_size', 48),
        'scene_channels': getattr(args, 'scene_channels', 24),
        'vit_dim': getattr(args, 'vit_dim', 1024),
        'vit_depth': getattr(args, 'vit_depth', 6),
        'vit_heads': getattr(args, 'vit_heads', 16),
        'vit_mlp_dim': getattr(args, 'vit_mlp_dim', 2048),
        # BPS object encoding (CHOIS style, v6+)
        'use_bps': getattr(args, 'use_bps', False),
        'bps_dim': getattr(args, 'bps_dim', 3072),
        'bps_hidden_dim': getattr(args, 'bps_hidden_dim', 256),
        # Pose conditioning (v6+)
        'use_pose_cond': getattr(args, 'use_pose_cond', False),
        'pose_cond_type': getattr(args, 'pose_cond_type', 'full'),
        'grasp_frame': getattr(args, 'grasp_frame', 49),
        # Text token options (v9+)
        'num_text_tokens': getattr(args, 'num_text_tokens', 4),
        # T5 encoder options (v11+)
        't5_model_name': getattr(args, 't5_model_name', 'google/flan-t5-large'),
        'text_max_length': getattr(args, 'text_max_length', 77),
        # TMR alignment options (v12+)
        'use_tmr_alignment': getattr(args, 'use_tmr_alignment', False),
        'tmr_align_dim': getattr(args, 'tmr_align_dim', 512),
        'tmr_temperature': getattr(args, 'tmr_temperature', 0.7),
        'tmr_loss_weight': getattr(args, 'tmr_loss_weight', 0.1),
        'tmr_motion_encoder_layers': getattr(args, 'tmr_motion_encoder_layers', 4),
    }


def create_gaussian_diffusion(args: FullModelOptions, data: DataLoader):
    steps = 1000
    scale_beta = 1.  # no scaling
    if args.use_ddim:
        timestep_respacing = 'ddim100' # 'ddim100'  # can be used for ddim sampling, we don't use it.
    else:
        timestep_respacing = ''  # can be used for ddim sampling, we don't use it.
    learn_sigma = False
    rescale_timesteps = False

    betas = gd.get_named_beta_schedule(args.noise_schedule, steps, scale_beta)
    loss_type = gd.LossType.MSE

    if not timestep_respacing:
        timestep_respacing = [steps]

    return SpacedDiffusion(
        use_timesteps=space_timesteps(steps, timestep_respacing),
        conf=DiffusionConfig(
            betas=betas,
            model_mean_type=(gd.ModelMeanType.EPSILON
                             if not args.predict_xstart else
                             gd.ModelMeanType.START_X),
            model_var_type=(
                (gd.ModelVarType.FIXED_LARGE
                 if not args.sigma_small else gd.ModelVarType.FIXED_SMALL)
                if not learn_sigma else gd.ModelVarType.LEARNED_RANGE),
            loss_type=loss_type,
            rescale_timesteps=rescale_timesteps,
            lambda_vel=args.lambda_vel,
            lambda_rcxyz=args.lambda_rcxyz,
            lambda_fc=args.lambda_fc,
            clip_range=args.clip_range,
            use_random_proj=args.use_random_proj,
            fp16=args.use_fp16,
            traj_only=args.traj_only,
            abs_3d=args.abs_3d,
            apply_zero_mask=args.apply_zero_mask,
            traj_extra_weight=args.traj_extra_weight,
            time_weighted_loss=args.time_weighted_loss,
            train_x0_as_eps=args.train_x0_as_eps,
            mano_path=args.mano_model_path,
            batch_size=args.batch_size,
            max_motion_length=data.dataset.t2m_dataset.max_motion_length,
            device=args.device,
        ),
    )


def create_flow_matching_diffusion(args: FullModelOptions, data: DataLoader):
    """Create Flow Matching or SmoothFlow instance.

    Args:
        args: Model configuration
        data: Data loader (unused, for API compatibility)

    Returns:
        FlowMatching or SmoothFlow instance
    """
    del data  # unused
    num_sampling_steps = getattr(args, 'num_sampling_steps', 50)
    sigma_min = getattr(args, 'sigma_min', 1e-4)
    use_smoothflow = getattr(args, 'use_smoothflow', False)

    if use_smoothflow:
        # SmoothFlow: JiT-style x-prediction with v-loss, no clipping at sampling
        return create_smoothflow(
            num_sampling_steps=num_sampling_steps,
            sigma_min=sigma_min,
            clip_tau=getattr(args, 'clip_tau', 0.05),
            time_mu=getattr(args, 'time_mu', -0.8),
            time_sigma=getattr(args, 'time_sigma', 0.8),
            guidance_scale=getattr(args, 'guidance_scale', 2.5),
            # Ablation flags
            use_uniform_time=getattr(args, 'use_uniform_time', False),
            same_clip_for_sample=getattr(args, 'same_clip_for_sample', False),
            traj_extra_weight=getattr(args, 'traj_extra_weight', 1.0),
            drop_redundant=getattr(args, 'drop_redundant', False),
        )
    else:
        # Standard Flow Matching: predicts velocity
        # Pass all loss-related args to match DDPM behavior
        return create_flow_matching(
            num_sampling_steps=num_sampling_steps,
            sigma_min=sigma_min,
            traj_extra_weight=getattr(args, 'traj_extra_weight', 1.0),
            drop_redundant=getattr(args, 'drop_redundant', False),
            lambda_vel=getattr(args, 'lambda_vel', 0.0),
        )


def load_saved_model(model, model_path, use_avg: bool=True):  # use_avg_model
    state_dict = torch.load(model_path, map_location='cpu')
    # Use average model when possible
    if use_avg and 'model_avg' in state_dict.keys():
    # if use_avg_model:
        print('loading avg model')
        state_dict = state_dict['model_avg']
    else:
        if 'model' in state_dict:
            print('loading model without avg')
            state_dict = state_dict['model']
        else:
            print('checkpoint has no avg model')
    load_model_wo_clip(model, state_dict)
    return model


# =============================================================================
# Staged Training Functions for V14
# =============================================================================

def load_v12_and_freeze(model: nn.Module, v12_checkpoint_path: str, freeze_main: bool = True):
    """
    Load V12 weights into V14 model and optionally freeze non-scene parameters.

    V12 -> V14 (Global Only) weight mapping:
    - DiT blocks: direct mapping
    - Text encoder/projection: direct mapping
    - TMR modules: direct mapping
    - embed_scene_global (ViT): V14-specific, not loaded, randomly initialized

    Args:
        model: V14 model instance
        v12_checkpoint_path: Path to V12 checkpoint
        freeze_main: Whether to freeze non-scene parameters

    Returns:
        model: Model with V12 weights loaded
    """
    print(f"Loading V12 checkpoint: {v12_checkpoint_path}")

    v12_state = torch.load(v12_checkpoint_path, map_location='cpu')

    # Handle different checkpoint formats
    if 'model_avg' in v12_state:
        print("Using average model from V12 checkpoint")
        v12_state = v12_state['model_avg']
    elif 'model' in v12_state:
        print("Using model from V12 checkpoint")
        v12_state = v12_state['model']
    elif 'model_state_dict' in v12_state:
        print("Using model_state_dict from V12 checkpoint")
        v12_state = v12_state['model_state_dict']

    v14_state = model.state_dict()

    loaded_keys = []
    skipped_keys = []

    for key, value in v12_state.items():
        if key in v14_state:
            if v14_state[key].shape == value.shape:
                v14_state[key] = value
                loaded_keys.append(key)
            else:
                skipped_keys.append(f"{key} (shape mismatch: {value.shape} vs {v14_state[key].shape})")
        else:
            skipped_keys.append(f"{key} (not in v14)")

    # Also track V14-specific keys that were not loaded
    v14_only_keys = []
    for key in v14_state.keys():
        if key not in v12_state:
            v14_only_keys.append(key)

    model.load_state_dict(v14_state)

    print(f"Loaded {len(loaded_keys)} keys from V12")
    print(f"Skipped {len(skipped_keys)} V12 keys")
    print(f"V14-specific keys (randomly initialized): {len(v14_only_keys)}")

    if v14_only_keys:
        print("V14-specific modules (will be trained):")
        # Group by module prefix
        prefixes = set()
        for key in v14_only_keys:
            prefix = key.split('.')[0]
            prefixes.add(prefix)
        for prefix in sorted(prefixes):
            count = sum(1 for k in v14_only_keys if k.startswith(prefix))
            print(f"  - {prefix}: {count} parameters")

    if freeze_main:
        freeze_non_scene_parameters(model)

    return model


def freeze_non_scene_parameters(model: nn.Module):
    """
    Freeze all parameters except Global Scene ViT (embed_scene_global).

    This is used in Stage 2 training where we only train the scene encoder
    while keeping the pretrained V12 weights frozen.

    Args:
        model: V14 model instance
    """
    # Only Global Scene ViT should be trainable
    scene_keywords = ['embed_scene_global']

    frozen_count = 0
    trainable_count = 0
    trainable_params = 0
    frozen_params = 0

    for name, param in model.named_parameters():
        is_scene_param = any(kw in name for kw in scene_keywords)

        if is_scene_param:
            param.requires_grad = True
            trainable_count += 1
            trainable_params += param.numel()
        else:
            param.requires_grad = False
            frozen_count += 1
            frozen_params += param.numel()

    print(f"\n=== Parameter Freeze Summary ===")
    print(f"Frozen: {frozen_count} parameter groups ({frozen_params:,} params)")
    print(f"Trainable: {trainable_count} parameter groups ({trainable_params:,} params)")
    print(f"Trainable ratio: {trainable_params / (trainable_params + frozen_params) * 100:.2f}%")


def load_stage2_checkpoint(model: nn.Module, stage2_checkpoint_path: str):
    """
    Load Stage 2 checkpoint for Stage 3 fine-tuning.

    All parameters will be unfrozen for fine-tuning.

    Args:
        model: V14 model instance
        stage2_checkpoint_path: Path to Stage 2 checkpoint

    Returns:
        model: Model with Stage 2 weights loaded
    """
    print(f"Loading Stage 2 checkpoint: {stage2_checkpoint_path}")

    state = torch.load(stage2_checkpoint_path, map_location='cpu')

    # Handle different checkpoint formats
    if 'model_avg' in state:
        print("Using average model from Stage 2 checkpoint")
        state_dict = state['model_avg']
    elif 'model' in state:
        print("Using model from Stage 2 checkpoint")
        state_dict = state['model']
    elif 'model_state_dict' in state:
        print("Using model_state_dict from Stage 2 checkpoint")
        state_dict = state['model_state_dict']
    else:
        state_dict = state

    model.load_state_dict(state_dict)

    # Ensure all parameters are trainable for Stage 3
    for param in model.parameters():
        param.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    print(f"All {total_params:,} parameters are now trainable for Stage 3 fine-tuning")

    return model
