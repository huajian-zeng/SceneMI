# Copyright (c) Meta Platforms, Inc. and affiliates.

from dataclasses import dataclass
from typing import Tuple
from utils.parser_util import DataOptions, ModelOptions, DiffusionOptions, TrainingOptions, EvaluationOptions


@dataclass
class _motion(ModelOptions, DataOptions, DiffusionOptions, TrainingOptions,
              EvaluationOptions):
    num_frames: int = 196
    predict_xstart: bool = True
    grad_clip: float = 1.
    avg_model_beta: float = 0.9999
    batch_size: int = 128
    save_interval: int = 10_000
    num_steps: int = 200_000

    # Evaluation during training
    eval_during_training: bool = False
    eval_num_samples: int = 32
    eval_batch_size: int = 16

    # Early stopping
    early_stop_patience: int = 0  # Set to 0 to disable
    early_stop_metric: str = 'mse_corr_combined'  # Combined: low MSE + high correlation
    early_stop_min_delta: float = 0.0
    early_stop_mode: str = 'min'  # 'min' for mse_corr_combined


@dataclass
class _traj(ModelOptions, DataOptions, DiffusionOptions, TrainingOptions,
            EvaluationOptions):
    num_frames: int = 196
    predict_xstart: bool = False
    grad_clip: float = 1.
    avg_model_beta: float = 0.9999
    batch_size: int = 128
    save_interval: int = 10_000
    num_steps: int = 500_000

    # Evaluation during training
    eval_during_training: bool = False
    eval_num_samples: int = 32
    eval_batch_size: int = 16

    # Early stopping
    early_stop_patience: int = 0  # Set to 0 to disable
    early_stop_metric: str = 'mse_corr_combined'  # Combined: low MSE + high correlation
    early_stop_min_delta: float = 0.0
    early_stop_mode: str = 'min'  # 'min' for mse_corr_combined


@dataclass
class _motion_unet(_motion):
    # all UNETs use 224 as the training max length
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'unet'
    latent_dim: int = 512
    unet_adagn: bool = True
    unet_zero: bool = True

    ff_size: int = 1024


@dataclass
class _traj_unet(_traj):
    # all UNETs use 224 as the training max length
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'unet'
    latent_dim: int = 256
    unet_adagn: bool = True
    unet_zero: bool = True

    ff_size: int = 512


@dataclass
class motion_mdm(_motion):
    arch: str = 'trans_enc'
    latent_dim: int = 512
    ff_size: int = 1024
    weight_decay: float = 0
    eval_use_avg: bool = False  # MDM doesn't use avg model during inference

@dataclass
class traj_mdm(_traj):
    pass


@dataclass
class motion_unet_adagn_xl(_motion_unet):
    dim_mults: Tuple[float] = (2, 2, 2, 2)

@dataclass
class motion_unet_obj_adagn_xl(_motion_unet):
    dim_mults: Tuple[float] = (0.125, 0.25, 0.5)


@dataclass
class motion_unet_adagn_xl_loss2(_motion_unet):
    dim_mults: Tuple[float] = (2, 2, 2, 2)
    traj_extra_weight: float = 2


@dataclass
class motion_unet_adagn_xl_loss5(_motion_unet):
    dim_mults: Tuple[float] = (2, 2, 2, 2)
    traj_extra_weight: float = 5


@dataclass
class motion_unet_adagn_xl_loss10(_motion_unet):
    dim_mults: Tuple[float] = (2, 2, 2, 2)
    traj_extra_weight: float = 10


@dataclass
class traj_unet_adagn_swx(_traj_unet):
    dim_mults: Tuple[float] = (2, 2, 2, 2)

@dataclass
class traj_unet_obj_adagn_swx(_traj_unet):
    dim_mults: Tuple[float] = (1, 1, 1)

@dataclass
class traj_unet_xxs(_traj_unet):
    dim_mults: Tuple[float] = (0.0625, 0.125, 0.25, 0.5)
    unet_adagn: bool = False
    unet_zero: bool = False


# ============================================================================
# DiT (Diffusion Transformer) Model Configurations
# ============================================================================

@dataclass
class _motion_dit(_motion):
    """Base DiT motion model configuration."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_concatv2'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1


@dataclass
class _traj_dit(_traj):
    """Base DiT trajectory model configuration."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_concatv2'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

@dataclass
class motion_dit_prenorm(_motion_dit):
    """Standard DiT with pre-norm (original DiT architecture).

    Uses DiTBlockPreNorm with AdaLN modulation before attention/FFN.
    This matches the original DiT paper architecture.
    """
    arch: str = 'dit_prenorm'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8


@dataclass
class motion_dit_prenorm_xl(_motion_dit):
    """Large DiT with pre-norm."""
    arch: str = 'dit_prenorm'
    layers: int = 12
    latent_dim: int = 512
    ff_size: int = 1024
    heads: int = 8


@dataclass
class traj_dit_prenorm(_traj_dit):
    """Standard DiT with pre-norm for grasp/trajectory.

    Uses DiTBlockPreNorm with AdaLN modulation before attention/FFN.
    """
    arch: str = 'dit_prenorm'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4


# ============================================================================
# DiT Version Aliases (V0-V5)
# V0: Baseline with text AdaLN only
# V1: Text cross-attn + Scene cross-attn
# V2: Text AdaLN + Scene Perceiver + Grasp pose AdaLN
# V3: Text cross-attn + Scene Perceiver + BPS object encoding
# V4: Text cross-attn + Scene Perceiver (no BPS)
# V5: Text cross-attn + Scene Perceiver (no BPS, no grasp conditioning)
# ============================================================================

@dataclass
class motion_dit_v0(_motion_dit):
    """V0: Baseline DiT with text AdaLN only."""
    arch: str = 'dit_prenorm'


@dataclass
class traj_dit_v0(_traj_dit):
    """V0: Baseline trajectory DiT with text AdaLN only."""
    arch: str = 'dit_prenorm'


@dataclass
class motion_dit_v1(_motion_dit):
    """V1: DiT with text cross-attn + scene cross-attn."""
    arch: str = 'dit_prenorm'


@dataclass
class traj_dit_v1(_traj_dit):
    """V1: Trajectory DiT with text cross-attn."""
    arch: str = 'dit_prenorm'


@dataclass
class motion_dit_v2(_motion_dit):
    """V2: DiT with text AdaLN + scene Perceiver + grasp pose AdaLN."""
    arch: str = 'dit_prenorm'


@dataclass
class traj_dit_v2(_traj_dit):
    """V2: Trajectory DiT with text AdaLN."""
    arch: str = 'dit_prenorm'


@dataclass
class motion_dit_v3(_motion_dit):
    """V3: DiT with text cross-attn + scene Perceiver + BPS object encoding."""
    arch: str = 'dit_prenorm'


@dataclass
class traj_dit_v3(_traj_dit):
    """V3: Trajectory DiT with BPS object encoding."""
    arch: str = 'dit_prenorm'


@dataclass
class motion_dit_v4(_motion_dit):
    """V4: DiT with text cross-attn + scene Perceiver (no BPS)."""
    arch: str = 'dit_prenorm'


@dataclass
class motion_dit_v5(_motion_dit):
    """V5: DiT with text cross-attn + scene Perceiver (no BPS, no grasp)."""
    arch: str = 'dit_prenorm'


# ============================================================================
# DiT v6: CHOIS-Style Conditioning
# - Text + timestep addition (like mdm_unet/CHOIS)
# - Mask-based pose conditioning (frame 0 for grasp, frames 0+49 for full)
# - BPS concatenation per-frame (CHOIS style)
# ============================================================================

@dataclass
class _motion_dit_v6(_motion):
    """Base DiT v6 motion model configuration with CHOIS-style conditioning."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v6_prenorm'
    dit_version: str = 'v6'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v6: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'  # 'grasp' (frame 0) or 'full' (frames 0 + grasp_frame)
    grasp_frame: int = 49  # Frame index for grasp pose in 'full' mode
    use_bps: bool = True
    bps_dim: int = 3072  # 1024 * 3
    bps_hidden_dim: int = 256


@dataclass
class _traj_dit_v6(_traj):
    """Base DiT v6 trajectory model configuration with CHOIS-style conditioning."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v6_prenorm'
    dit_version: str = 'v6'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v6: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'  # 'grasp' (frame 0 only) for trajectory model
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class motion_dit_v6(_motion_dit_v6):
    """DiT v6 for full motion generation.

    CHOIS-style conditioning:
    - Text embedding added to timestep (AdaLN modulation)
    - Mask-based pose: frames 0 and grasp_frame are known
    - BPS concatenated per-frame
    """
    pass


@dataclass
class motion_dit_v6_xl(_motion_dit_v6):
    """Large DiT v6 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v6(_traj_dit_v6):
    """DiT v6 for grasp/trajectory generation.

    CHOIS-style conditioning:
    - Text embedding added to timestep (AdaLN modulation)
    - Mask-based pose: only frame 0 is known
    - BPS concatenated per-frame
    """
    pass


@dataclass
class motion_dit_v6_no_bps(_motion_dit_v6):
    """DiT v6 without BPS (for ablation study)."""
    use_bps: bool = False


@dataclass
class motion_dit_v6_no_pose(_motion_dit_v6):
    """DiT v6 without pose conditioning (for ablation study)."""
    use_pose_cond: bool = False


# ============================================================================
# DiT v7: Text Cross-Attention + CHOIS-Style Pose/BPS Conditioning
# - Text: Cross-attention (like v5, more expressive)
# - Mask-based pose conditioning (frame 0 for grasp, frames 0+49 for full)
# - BPS concatenation per-frame (CHOIS style)
# ============================================================================

@dataclass
class _motion_dit_v7(_motion):
    """Base DiT v7 motion model configuration with cross-attention text + CHOIS-style conditioning."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v7_prenorm'
    dit_version: str = 'v7'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v7: Text cross-attention options
    num_text_tokens: int = 4  # Number of text tokens for cross-attention

    # v7: CHOIS-style conditioning options (same as v6)
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'  # 'grasp' (frame 0) or 'full' (frames 0 + grasp_frame)
    grasp_frame: int = 49  # Frame index for grasp pose in 'full' mode
    use_bps: bool = True
    bps_dim: int = 3072  # 1024 * 3
    bps_hidden_dim: int = 256


@dataclass
class _traj_dit_v7(_traj):
    """Base DiT v7 trajectory model configuration with cross-attention text + CHOIS-style conditioning."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v7_prenorm'
    dit_version: str = 'v7'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v7: Text cross-attention options
    num_text_tokens: int = 4

    # v7: CHOIS-style conditioning options (same as v6)
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'  # 'grasp' (frame 0 only) for trajectory model
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class motion_dit_v7(_motion_dit_v7):
    """DiT v7 for full motion generation.

    Combines:
    - Text: Cross-attention (more expressive than AdaLN)
    - Mask-based pose: frames 0 and grasp_frame are known
    - BPS concatenated per-frame
    """
    pass


@dataclass
class motion_dit_v7_xl(_motion_dit_v7):
    """Large DiT v7 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v7(_traj_dit_v7):
    """DiT v7 for grasp/trajectory generation.

    Combines:
    - Text: Cross-attention (more expressive than AdaLN)
    - Mask-based pose: only frame 0 is known
    - BPS concatenated per-frame
    """
    pass


@dataclass
class motion_dit_v7_no_bps(_motion_dit_v7):
    """DiT v7 without BPS (for ablation study)."""
    use_bps: bool = False


@dataclass
class motion_dit_v7_no_pose(_motion_dit_v7):
    """DiT v7 without pose conditioning (for ablation study)."""
    use_pose_cond: bool = False


# ============================================================================
# DiT v8: V7 + Local Scene Cross-Attention (NO Perceiver)
# - Text: Cross-attention (from v7)
# - Mask-based pose conditioning (from v7/CHOIS)
# - BPS concatenation per-frame (from v7/CHOIS)
# - Local scene: Direct cross-attention on scene points (NO Perceiver)
# ============================================================================

@dataclass
class _motion_dit_v8(_motion):
    """Base DiT v8 motion model: V7 + local scene cross-attention (NO Perceiver)."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v8_prenorm'
    dit_version: str = 'v8'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v8: Text cross-attention options (from v7)
    num_text_tokens: int = 4

    # v8: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v8: Local scene cross-attention (NO Perceiver)
    use_scene_local: bool = True
    scene_feature_dim: int = 771  # 3 (xyz) + 768 (langfeat)
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000  # Matches local_scenes_5000 folder
    use_precomputed_local_scenes: bool = True


@dataclass
class _traj_dit_v8(_traj):
    """Base DiT v8 trajectory model: V7 + local scene cross-attention (NO Perceiver)."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v8_prenorm'
    dit_version: str = 'v8'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v8: Text cross-attention options (from v7)
    num_text_tokens: int = 4

    # v8: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v8: Local scene cross-attention (NO Perceiver)
    use_scene_local: bool = True
    scene_feature_dim: int = 771
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000  # Matches local_scenes_5000 folder
    use_precomputed_local_scenes: bool = True


@dataclass
class motion_dit_v8(_motion_dit_v8):
    """DiT v8 for full motion generation with local scene (NO Perceiver)."""
    pass


@dataclass
class motion_dit_v8_xl(_motion_dit_v8):
    """Large DiT v8 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v8(_traj_dit_v8):
    """DiT v8 for grasp/trajectory generation with local scene (NO Perceiver)."""
    pass


@dataclass
class motion_dit_v8_no_scene(_motion_dit_v8):
    """DiT v8 without scene conditioning (for ablation study)."""
    use_scene_local: bool = False


# ============================================================================
# DiT v9: V7 + Global Scene (ViT) + Local Scene (Perceiver)
# - Text: Cross-attention (from v7)
# - Mask-based pose conditioning (from v7/CHOIS)
# - BPS concatenation per-frame (from v7/CHOIS)
# - Local scene: Cross-attention with Perceiver bottleneck
# - Global scene: ViT on occupancy map -> AdaLN
# ============================================================================

@dataclass
class _motion_dit_v9(_motion):
    """Base DiT v9 motion model: V7 + global scene (ViT) + local scene (Perceiver)."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v9_prenorm'
    dit_version: str = 'v9'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v9: Text cross-attention options (from v7)
    num_text_tokens: int = 4

    # v9: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v9: Local scene with Perceiver
    use_scene_local: bool = True
    scene_feature_dim: int = 771
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000  # Matches local_scenes_5000 folder
    use_precomputed_local_scenes: bool = True
    perceiver_num_latents: int = 64
    perceiver_num_layers: int = 2
    perceiver_num_heads: int = 8

    # v9: Global scene with ViT
    use_scene_global: bool = True
    scene_size: int = 48
    scene_channels: int = 24
    vit_dim: int = 1024
    vit_depth: int = 6
    vit_heads: int = 16
    vit_mlp_dim: int = 2048
    occ_maps_path: str = './dataset/HOT3D_HANDS/occ_maps_48x24'


@dataclass
class _traj_dit_v9(_traj):
    """Base DiT v9 trajectory model: V7 + global scene (ViT) + local scene (Perceiver)."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v9_prenorm'
    dit_version: str = 'v9'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v9: Text cross-attention options (from v7)
    num_text_tokens: int = 4

    # v9: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v9: Local scene with Perceiver
    use_scene_local: bool = True
    scene_feature_dim: int = 771
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000  # Matches local_scenes_5000 folder
    use_precomputed_local_scenes: bool = True
    perceiver_num_latents: int = 64
    perceiver_num_layers: int = 2
    perceiver_num_heads: int = 8

    # v9: Global scene with ViT
    use_scene_global: bool = True
    scene_size: int = 48
    scene_channels: int = 24
    vit_dim: int = 1024
    vit_depth: int = 6
    vit_heads: int = 16
    vit_mlp_dim: int = 2048
    occ_maps_path: str = './dataset/HOT3D_HANDS/occ_maps_48x24'


@dataclass
class motion_dit_v9(_motion_dit_v9):
    """DiT v9 for full motion generation with global + local scene."""
    pass


@dataclass
class motion_dit_v9_xl(_motion_dit_v9):
    """Large DiT v9 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v9(_traj_dit_v9):
    """DiT v9 for grasp/trajectory generation with global + local scene."""
    pass


@dataclass
class motion_dit_v9_local_only(_motion_dit_v9):
    """DiT v9 with local scene only (for ablation study)."""
    use_scene_global: bool = False


@dataclass
class motion_dit_v9_global_only(_motion_dit_v9):
    """DiT v9 with global scene only (for ablation study)."""
    use_scene_local: bool = False
