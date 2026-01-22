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


# ============================================================================
# DiT v10: CLIP Full Sequence Cross-Attention (77 tokens)
# - Text: Full CLIP token sequence (77 tokens) for real multi-token cross-attention
# - Mask-based pose conditioning (from v7/CHOIS)
# - BPS concatenation per-frame (from v7/CHOIS)
# ============================================================================

@dataclass
class _motion_dit_v10(_motion):
    """Base DiT v10 motion model: CLIP full sequence (77 tokens) cross-attention."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v10_prenorm'
    dit_version: str = 'v10'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v10: CLIP full sequence cross-attention
    text_encoder_type: str = 'clip_full'
    clip_version: str = 'ViT-B/32'

    # v10: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class _traj_dit_v10(_traj):
    """Base DiT v10 trajectory model: CLIP full sequence cross-attention."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v10_prenorm'
    dit_version: str = 'v10'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v10: CLIP full sequence cross-attention
    text_encoder_type: str = 'clip_full'
    clip_version: str = 'ViT-B/32'

    # v10: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class motion_dit_v10(_motion_dit_v10):
    """DiT v10 for full motion generation.

    Uses CLIP full token sequence (77 tokens) for real multi-token cross-attention,
    providing richer text understanding than pooled embeddings.
    """
    pass


@dataclass
class motion_dit_v10_xl(_motion_dit_v10):
    """Large DiT v10 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v10(_traj_dit_v10):
    """DiT v10 for grasp/trajectory generation."""
    pass


# ============================================================================
# DiT v11: T5-Large Cross-Attention (MoLingo-style)
# - Text: T5-large encoder (1024-dim, better compositional understanding)
# - Mask-based pose conditioning (from v7/CHOIS)
# - BPS concatenation per-frame (from v7/CHOIS)
# ============================================================================

@dataclass
class _motion_dit_v11(_motion):
    """Base DiT v11 motion model: T5-large cross-attention (MoLingo-style)."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v11_prenorm'
    dit_version: str = 'v11'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v11: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v11: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class _traj_dit_v11(_traj):
    """Base DiT v11 trajectory model: T5-large cross-attention."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v11_prenorm'
    dit_version: str = 'v11'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v11: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v11: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class motion_dit_v11(_motion_dit_v11):
    """DiT v11 for full motion generation.

    Uses T5-large encoder (like MoLingo paper) for better compositional
    understanding of complex text descriptions.
    """
    pass


@dataclass
class motion_dit_v11_xl(_motion_dit_v11):
    """Large DiT v11 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v11(_traj_dit_v11):
    """DiT v11 for grasp/trajectory generation."""
    pass


# ============================================================================
# DiT v12: T5-Large + TMR Contrastive Alignment Loss
# - Text: T5-large encoder (1024-dim)
# - TMR: Contrastive alignment loss for explicit text-motion alignment
# - Mask-based pose conditioning (from v7/CHOIS)
# - BPS concatenation per-frame (from v7/CHOIS)
# ============================================================================

@dataclass
class _motion_dit_v12(_motion):
    """Base DiT v12 motion model: T5-large + TMR contrastive alignment."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v12_prenorm'
    dit_version: str = 'v12'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v12: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v12: TMR contrastive alignment
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7  # Same as original TMR paper
    tmr_loss_weight: float = 0.1

    # v12: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class _traj_dit_v12(_traj):
    """Base DiT v12 trajectory model: T5-large + TMR contrastive alignment."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v12_prenorm'
    dit_version: str = 'v12'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v12: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v12: TMR contrastive alignment
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7  # Same as original TMR paper
    tmr_loss_weight: float = 0.1

    # v12: CHOIS-style conditioning options (from v7)
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256


@dataclass
class motion_dit_v12(_motion_dit_v12):
    """DiT v12 for full motion generation.

    Uses T5-large encoder with TMR contrastive alignment loss to explicitly
    align text and motion embeddings in a shared space, improving text-motion
    correspondence.
    """
    pass


@dataclass
class motion_dit_v12_xl(_motion_dit_v12):
    """Large DiT v12 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v12(_traj_dit_v12):
    """DiT v12 for grasp/trajectory generation."""
    pass


@dataclass
class motion_dit_v12_no_tmr(_motion_dit_v12):
    """DiT v12 without TMR loss (for ablation study)."""
    use_tmr_alignment: bool = False


# ============================================================================
# DiT v13: V12 (T5-Large + TMR) + Direct Scene Cross-Attention
# - Text: T5-large encoder (1024-dim)
# - TMR: Contrastive alignment loss
# - Scene: Direct cross-attention on scene points (from v8, NO Perceiver)
# - Mask-based pose conditioning (from v7/CHOIS)
# - BPS concatenation per-frame (from v7/CHOIS)
# ============================================================================

@dataclass
class _motion_dit_v13(_motion):
    """Base DiT v13 motion model: T5-large + TMR + direct scene cross-attention."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v13_prenorm'
    dit_version: str = 'v13'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v13: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v13: TMR contrastive alignment
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7
    tmr_loss_weight: float = 0.1

    # v13: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v13: Local scene cross-attention (from v8, NO Perceiver)
    use_scene_local: bool = True
    scene_feature_dim: int = 771  # 3 (xyz) + 768 (langfeat)
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000
    use_precomputed_local_scenes: bool = True


@dataclass
class _traj_dit_v13(_traj):
    """Base DiT v13 trajectory model: T5-large + TMR + direct scene cross-attention."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v13_prenorm'
    dit_version: str = 'v13'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v13: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v13: TMR contrastive alignment
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7
    tmr_loss_weight: float = 0.1

    # v13: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v13: Local scene cross-attention (from v8, NO Perceiver)
    use_scene_local: bool = True
    scene_feature_dim: int = 771
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000
    use_precomputed_local_scenes: bool = True


@dataclass
class motion_dit_v13(_motion_dit_v13):
    """DiT v13 for full motion generation.

    Combines T5-large text encoder with TMR contrastive alignment
    and direct scene cross-attention (from v8).
    """
    pass


@dataclass
class motion_dit_v13_xl(_motion_dit_v13):
    """Large DiT v13 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v13(_traj_dit_v13):
    """DiT v13 for grasp/trajectory generation."""
    pass


@dataclass
class motion_dit_v13_no_scene(_motion_dit_v13):
    """DiT v13 without scene conditioning (for ablation study)."""
    use_scene_local: bool = False


@dataclass
class motion_dit_v13_no_tmr(_motion_dit_v13):
    """DiT v13 without TMR loss (for ablation study)."""
    use_tmr_alignment: bool = False


# ============================================================================
# DiT v14: V12 (T5-Large + TMR) + Perceiver Local Scene + ViT Global Scene
# - Text: T5-large encoder (1024-dim)
# - TMR: Contrastive alignment loss
# - Local scene: Perceiver-compressed cross-attention (from v9)
# - Global scene: ViT on occupancy map -> AdaLN (from v9)
# - Mask-based pose conditioning (from v7/CHOIS)
# - BPS concatenation per-frame (from v7/CHOIS)
# ============================================================================

@dataclass
class _motion_dit_v14(_motion):
    """Base DiT v14 motion model: T5-large + TMR + Perceiver + ViT global scene."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v14_prenorm'
    dit_version: str = 'v14'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v14: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v14: TMR contrastive alignment
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7
    tmr_loss_weight: float = 0.1

    # v14: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v14: Local scene with Perceiver (from v9)
    use_scene_local: bool = True
    scene_feature_dim: int = 771
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000
    use_precomputed_local_scenes: bool = True
    perceiver_num_latents: int = 64
    perceiver_num_layers: int = 2
    perceiver_num_heads: int = 8

    # v14: Global scene with ViT (from v9)
    use_scene_global: bool = True
    scene_size: int = 48
    scene_channels: int = 24
    vit_dim: int = 1024
    vit_depth: int = 6
    vit_heads: int = 16
    vit_mlp_dim: int = 2048
    occ_maps_path: str = './dataset/HOT3D_HANDS/occ_maps_48x24'


@dataclass
class _traj_dit_v14(_traj):
    """Base DiT v14 trajectory model: T5-large + TMR + Perceiver + ViT global scene."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v14_prenorm'
    dit_version: str = 'v14'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v14: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v14: TMR contrastive alignment
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7
    tmr_loss_weight: float = 0.1

    # v14: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v14: Local scene with Perceiver (from v9)
    use_scene_local: bool = True
    scene_feature_dim: int = 771
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000
    use_precomputed_local_scenes: bool = True
    perceiver_num_latents: int = 64
    perceiver_num_layers: int = 2
    perceiver_num_heads: int = 8

    # v14: Global scene with ViT (from v9)
    use_scene_global: bool = True
    scene_size: int = 48
    scene_channels: int = 24
    vit_dim: int = 1024
    vit_depth: int = 6
    vit_heads: int = 16
    vit_mlp_dim: int = 2048
    occ_maps_path: str = './dataset/HOT3D_HANDS/occ_maps_48x24'


@dataclass
class motion_dit_v14(_motion_dit_v14):
    """DiT v14 for full motion generation.

    Combines T5-large text encoder with TMR contrastive alignment,
    Perceiver-compressed local scene cross-attention, and
    ViT global scene encoding with AdaLN injection.
    """
    pass


@dataclass
class motion_dit_v14_xl(_motion_dit_v14):
    """Large DiT v14 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v14(_traj_dit_v14):
    """DiT v14 for grasp/trajectory generation."""
    pass


@dataclass
class motion_dit_v14_local_only(_motion_dit_v14):
    """DiT v14 with local scene only (for ablation study)."""
    use_scene_global: bool = False


@dataclass
class motion_dit_v14_global_only(_motion_dit_v14):
    """DiT v14 with global scene only (for ablation study)."""
    use_scene_local: bool = False


@dataclass
class motion_dit_v14_no_scene(_motion_dit_v14):
    """DiT v14 without scene conditioning (for ablation study)."""
    use_scene_local: bool = False
    use_scene_global: bool = False


@dataclass
class motion_dit_v14_no_tmr(_motion_dit_v14):
    """DiT v14 without TMR loss (for ablation study)."""
    use_tmr_alignment: bool = False


@dataclass
class motion_dit_v14_global_stage2(_motion_dit_v14):
    """V14 Stage 2: Global scene only, freeze V12, train ViT only.

    Training strategy:
    1. Load pretrained V12 weights (no scene conditioning)
    2. Freeze all V12 parameters (DiT blocks, text encoder, TMR)
    3. Only train GlobalSceneEncoder (ViT)
    4. Scene is injected via addition: emb = timestep_emb + scene_emb
    """
    # Disable local scene (avoid cross-attention issues)
    use_scene_local: bool = False
    use_scene_global: bool = True

    # Stage 2 specific settings
    freeze_main_network: bool = True
    pretrained_v12_path: str = ''
    lr: float = 1e-4


@dataclass
class motion_dit_v14_global_stage3(_motion_dit_v14):
    """V14 Stage 3: Global scene only, fine-tune all parameters.

    Training strategy:
    1. Load Stage 2 checkpoint (V12 + trained ViT)
    2. Unfreeze all parameters
    3. Fine-tune with lower learning rate
    """
    # Disable local scene (avoid cross-attention issues)
    use_scene_local: bool = False
    use_scene_global: bool = True

    # Stage 3 specific settings
    freeze_main_network: bool = False
    pretrained_stage2_path: str = ''
    lr: float = 1e-5


# ============================================================================
# DiT v15: V13 + Simplified Scene Cross-Attention (Semantic Only)
# - Text: T5-large encoder (1024-dim)
# - TMR: Contrastive alignment loss
# - Local scene: Direct cross-attention with SEMANTIC FEATURES ONLY
#   (Simple linear projection instead of MLP, preserves pre-trained semantics)
# - No xyz coordinates (semantic-only for stability)
# - Mask-based pose conditioning (from CHOIS)
# - BPS concatenation per-frame (from CHOIS)
#
# Key hypothesis: V13's MLP destroyed pre-trained semantic structure from SceneSplat.
# V15 uses simple linear projection (like T5 text_proj) to preserve semantics.
# ============================================================================

@dataclass
class _motion_dit_v15(_motion):
    """Base DiT v15 motion model: T5-large + TMR + semantic-only scene cross-attention."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v15_semantic'
    dit_version: str = 'v15'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1

    # v15: T5-large cross-attention (same as v12/v13)
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v15: TMR contrastive alignment (same as v12/v13)
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7
    tmr_loss_weight: float = 0.1

    # v15: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'full'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v15: Simplified scene cross-attention (semantic only)
    use_scene_local: bool = True
    scene_feature_dim: int = 771  # 3 (xyz) + 768 (semantic), but only use semantic
    scene_semantic_dim: int = 768  # SceneSplat language feature dimension
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000
    use_precomputed_local_scenes: bool = True
    use_scene_xyz: bool = False  # v15: disable xyz, semantic only


@dataclass
class _traj_dit_v15(_traj):
    """Base DiT v15 trajectory model: T5-large + TMR + semantic-only scene cross-attention."""
    num_frames: int = 224
    weight_decay: float = 0.01
    use_fp16: bool = True
    arch: str = 'dit_v15_semantic'
    dit_version: str = 'v15'
    latent_dim: int = 256
    ff_size: int = 512
    layers: int = 8
    heads: int = 4
    dropout: float = 0.1

    # v15: T5-large cross-attention
    text_encoder_type: str = 't5'
    t5_model_name: str = 'google/flan-t5-large'
    text_max_length: int = 77

    # v15: TMR contrastive alignment
    use_tmr_alignment: bool = True
    tmr_align_dim: int = 512
    tmr_temperature: float = 0.7
    tmr_loss_weight: float = 0.1

    # v15: CHOIS-style conditioning options
    use_pose_cond: bool = True
    pose_cond_type: str = 'grasp'
    grasp_frame: int = 49
    use_bps: bool = True
    bps_dim: int = 3072
    bps_hidden_dim: int = 256

    # v15: Simplified scene cross-attention (semantic only)
    use_scene_local: bool = True
    scene_feature_dim: int = 771
    scene_semantic_dim: int = 768
    cross_attn_layers: str = 'all'
    max_scene_points: int = 5000
    scene_downsample: int = 5000
    use_precomputed_local_scenes: bool = True
    use_scene_xyz: bool = False


@dataclass
class motion_dit_v15(_motion_dit_v15):
    """DiT v15 for full motion generation.

    Key improvement over v13:
    - Uses simple linear projection for scene features (preserves pre-trained semantics)
    - Only uses 768D semantic features from SceneSplat (discards xyz)
    - Analogous to how T5 text features are projected
    """
    pass


@dataclass
class motion_dit_v15_xl(_motion_dit_v15):
    """Large DiT v15 for full motion generation."""
    layers: int = 12


@dataclass
class traj_dit_v15(_traj_dit_v15):
    """DiT v15 for grasp/trajectory generation."""
    pass


@dataclass
class motion_dit_v15_with_xyz(_motion_dit_v15):
    """DiT v15 with xyz coordinates (semantic + position).

    Uses fourier encoding for xyz + simple projection for semantics.
    For ablation study to see if xyz helps.
    """
    use_scene_xyz: bool = True


@dataclass
class motion_dit_v15_no_scene(_motion_dit_v15):
    """DiT v15 without scene conditioning (for ablation study)."""
    use_scene_local: bool = False


@dataclass
class motion_dit_v15_no_tmr(_motion_dit_v15):
    """DiT v15 without TMR loss (for ablation study)."""
    use_tmr_alignment: bool = False
