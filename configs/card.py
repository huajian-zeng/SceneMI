# Copyright (c) Meta Platforms, Inc. and affiliates.

from utils.parser_util import *
from dataclasses import dataclass
from configs import data, model

## Grasping
# Only hand motion prediction
@dataclass
class diffh2o_grasp(
        data.diffh2o_grasp,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/diffh2o_grasp'

# Grasp with Flow Matching
@dataclass
class diffh2o_grasp_flow(
        data.diffh2o_grasp,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/diffh2o_grasp_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

## Interaction
# Coupled hand and object motion
@dataclass
class diffh2o_interaction(
        data.diffh2o_interaction,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_interaction'

### Full model simple texts (Grasp + Interaction)
@dataclass
class diffh2o_full(
        data.diffh2o_full,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_full'

### Full model detailed texts (Grasp + Interaction)
@dataclass
class diffh2o_full_detailed(
        data.diffh2o_full_detailed,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_full_detailed'

### Full model detailed texts with DiT (DDPM)
@dataclass
class diffh2o_dit_full_detailed(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3,
):
    save_dir: str = 'save/diffh2o_dit_full_detailed'

###  Baseline
@dataclass
class mdm_full(
        data.mdm_full,
        model.motion_mdm,
):
    save_dir: str = 'save/mdm_full'

### Flow Matching variants
# Interaction with Flow Matching
@dataclass
class diffh2o_interaction_flow(
        data.diffh2o_interaction,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_interaction_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# Full model with Flow Matching (simple text)
@dataclass
class diffh2o_full_flow(
        data.diffh2o_full,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_full_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# Full model with Flow Matching (detailed text)
@dataclass
class diffh2o_full_detailed_flow(
        data.diffh2o_full_detailed,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_full_detailed_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

### Wrist-only 27D model
@dataclass
class diffh2o_wrist27d(
        data.diffh2o_wrist27d,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/diffh2o_wrist27d'

# Wrist-only 27D with Flow Matching
@dataclass
class diffh2o_wrist27d_flow(
        data.diffh2o_wrist27d,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/diffh2o_wrist27d_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# ============================================================================
# HOT3D Experiment Configurations
# ============================================================================

## HOT3D Grasping
@dataclass
class hot3d_grasp(
        data.hot3d_grasp,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/hot3d_grasp'

# HOT3D Grasp with Flow Matching
@dataclass
class hot3d_grasp_flow(
        data.hot3d_grasp,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/hot3d_grasp_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

## HOT3D Interaction
@dataclass
class hot3d_interaction(
        data.hot3d_interaction,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_interaction'

# HOT3D Interaction with Flow Matching
@dataclass
class hot3d_interaction_flow(
        data.hot3d_interaction,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_interaction_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

## HOT3D Full model
@dataclass
class hot3d_full(
        data.hot3d_full,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_full'

# HOT3D Full with Flow Matching
@dataclass
class hot3d_full_flow(
        data.hot3d_full,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_full_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# ============================================================================
# DiT + Flow Matching Experiment Configurations
# ============================================================================

# Full model with DiT + Flow Matching
@dataclass
class diffh2o_full_dit_flow(
        data.diffh2o_full,
        model.motion_dit_xl,
):
    save_dir: str = 'save/diffh2o_full_dit_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# ============================================================================
# Flow Matching Architecture Comparison Experiments (GRAB dataset, detailed text)
# ============================================================================

# Experiment 1: UNet + Flow Matching (baseline)
@dataclass
class diffh2o_unet_flow(
        data.diffh2o_full_detailed,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_unet_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# Experiment 2: Basic MDM + Flow Matching (vanilla Transformer)
@dataclass
class diffh2o_mdm_flow(
        data.diffh2o_full_detailed,
        model.motion_mdm_flow,
):
    save_dir: str = 'save/diffh2o_mdm_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# Experiment 3: DiT (no skip connection) + Flow Matching
@dataclass
class diffh2o_ditv3_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3,
):
    save_dir: str = 'save/diffh2o_ditv3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# DiT + Flow Matching with velocity loss (reduced jerk)
@dataclass
class diffh2o_ditv3_flow_smooth(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3,
):
    save_dir: str = 'save/diffh2o_ditv3_flow_smooth'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    lambda_vel: float = 1.0


# Larger DiT variant for comparison
@dataclass
class diffh2o_ditv3_xl_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3_xl,
):
    save_dir: str = 'save/diffh2o_ditv3_xl_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# ============================================================================
# FlowMotion: Target-Predictive CFM (predicts x1 instead of velocity)
# ============================================================================

# FlowMotion with DiT backbone (same as diffh2o_ditv3_flow but uses FlowMotion)
@dataclass
class diffh2o_ditv3_flowmotion(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3,
):
    save_dir: str = 'save/diffh2o_ditv3_flowmotion'
    use_flow_matching: bool = True
    use_flowmotion: bool = True  # Use FlowMotion (x1 prediction)
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    guidance_scale: float = 2.5


# ============================================================================
# MotionFM: Full motionfm implementation with ODE solvers and inpainting
# ============================================================================

# MotionFM with DiT backbone - full motionfm features
@dataclass
class diffh2o_ditv3_motionfm(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3,
):
    save_dir: str = 'save/diffh2o_ditv3_motionfm'
    use_flow_matching: bool = True
    use_motionfm: bool = True  # Use full MotionFM implementation
    num_sampling_steps: int = 50
    sigma_min: float = 1e-4
    # Loss weights (matching motionfm defaults)
    lambda_vel: float = 1.0
    lambda_rcxyz: float = 0.0
    lambda_fc: float = 0.0
    # ODE solver settings
    ode_method: str = 'dopri5'  # euler, dopri5, euler_raw, euler_replacement_edit_till
    ode_rtol: float = 1e-5
    ode_atol: float = 1e-5


# ============================================================================
# SmoothFlow: JiT-style x-prediction with v-loss (no clipping at sampling)
# Based on "JiT for Motion Diffusion Models" blog
# Key: x-pred + v-loss + logit-normal time + clip only during training
# ============================================================================

# SmoothFlow with DiT backbone - JiT-style for jitter-free motion
@dataclass
class diffh2o_ditv3_smoothflow(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3,
):
    save_dir: str = 'save/diffh2o_ditv3_smoothflow'
    use_flow_matching: bool = True
    use_smoothflow: bool = True  # Use SmoothFlow (JiT-style)
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    # JiT-specific settings
    clip_tau: float = 0.05  # Clip (1-t) to this value during training
    time_mu: float = -0.8   # Logit-normal mean (avoids t near 1)
    time_sigma: float = 0.8 # Logit-normal std
    guidance_scale: float = 2.5


# SmoothFlow with temporal velocity regularization
@dataclass
class diffh2o_ditv3_smoothflow_velreg(
        data.diffh2o_full_detailed,
        model.motion_dit_concatv3,
):
    save_dir: str = 'save/diffh2o_ditv3_smoothflow_velreg'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 100
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    guidance_scale: float = 2.5
    lambda_vel: float = 0.1  # Temporal velocity regularization
