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
    batch_size: int = 64
    save_interval: int = 10_000
    num_steps: int = 200_000

    # Evaluation during training
    eval_during_training: bool = False
    eval_num_samples: int = 32
    eval_batch_size: int = 16

    # Early stopping
    early_stop_patience: int = 5  # Set to 0 to disable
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
class motion_dit(_motion_dit):
    """Standard DiT motion model."""
    pass


@dataclass
class motion_dit_xl(_motion_dit):
    """Large DiT motion model with more layers."""
    layers: int = 12


@dataclass
class motion_dit_xxl(_motion_dit):
    """Extra large DiT motion model."""
    layers: int = 16
    latent_dim: int = 768
    ff_size: int = 1536
    heads: int = 12


@dataclass
class traj_dit(_traj_dit):
    """Standard DiT trajectory model for grasp phase."""
    pass


@dataclass
class traj_dit_xl(_traj_dit):
    """Large DiT trajectory model."""
    layers: int = 12
    latent_dim: int = 384
    ff_size: int = 768
    heads: int = 6


# ============================================================================
# Flow Matching Specific Model Configurations
# ============================================================================

@dataclass
class motion_mdm_flow(_motion):
    """Basic MDM for Flow Matching experiments.

    Vanilla Transformer encoder without DiT modifications.
    Same architecture as motionfm's MDM_Flow.
    """
    arch: str = 'trans_enc'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    weight_decay: float = 0.0
    use_fp16: bool = True
    num_frames: int = 224


@dataclass
class motion_dit_concatv3(_motion_dit):
    """DiT without skip connections for Flow Matching.

    Uses DiTBlockConcatV2 with AdaLN but no skip connection
    in the output module. Cleaner architecture for flow matching.
    """
    arch: str = 'dit_concatv3'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8


@dataclass
class motion_dit_concatv3_xl(_motion_dit):
    """Large DiT without skip connections."""
    arch: str = 'dit_concatv3'
    layers: int = 12
    latent_dim: int = 512
    ff_size: int = 1024
    heads: int = 8
