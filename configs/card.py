# Copyright (c) Meta Platforms, Inc. and affiliates.

from utils.parser_util import *
from dataclasses import dataclass
from configs import data, model


# ============================================================================
# GRAB (DiffH2O) Experiment Configurations
# ============================================================================

# ----------------------------------------------------------------------------
# Grasp Phase (Hand trajectory only)
# ----------------------------------------------------------------------------

# Grasp with UNet (DDPM)
@dataclass
class diffh2o_grasp(
        data.diffh2o_grasp,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/diffh2o_grasp'

# Grasp with DiT (DDPM)
@dataclass
class diffh2o_grasp_dit(
        data.diffh2o_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/diffh2o_grasp_dit'

# Grasp with DiT + Flow Matching
@dataclass
class diffh2o_grasp_dit_flow(
        data.diffh2o_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/diffh2o_grasp_dit_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# Grasp with DiT + SmoothFlow
@dataclass
class diffh2o_grasp_dit_smoothflow(
        data.diffh2o_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/diffh2o_grasp_dit_smoothflow'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    guidance_scale: float = 2.5

# ----------------------------------------------------------------------------
# Interaction Phase (Coupled hand and object motion)
# ----------------------------------------------------------------------------

@dataclass
class diffh2o_interaction(
        data.diffh2o_interaction,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_interaction'

# ----------------------------------------------------------------------------
# Full Model (Grasp + Interaction)
# ----------------------------------------------------------------------------

# Full model with UNet (DDPM) - simple text
@dataclass
class diffh2o_full(
        data.diffh2o_full,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_full'

# Full model with UNet (DDPM) - detailed text
@dataclass
class diffh2o_full_detailed(
        data.diffh2o_full_detailed,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/diffh2o_full_detailed'

# Full model with DiT (DDPM) - detailed text
@dataclass
class diffh2o_dit_full_detailed(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    save_dir: str = 'save/diffh2o_dit_full_detailed'

# Full model with DiT + Flow Matching
@dataclass
class diffh2o_full_dit_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    save_dir: str = 'save/diffh2o_full_dit_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# Full model with DiT + SmoothFlow
@dataclass
class diffh2o_full_dit_smoothflow(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    save_dir: str = 'save/diffh2o_full_dit_smoothflow'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    guidance_scale: float = 2.5

# Full model with DiT + SmoothFlow + velocity regularization
@dataclass
class diffh2o_full_dit_smoothflow_velreg(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    save_dir: str = 'save/diffh2o_full_dit_smoothflow_velreg'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 100
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    guidance_scale: float = 2.5
    lambda_vel: float = 0.1


# ----------------------------------------------------------------------------
# SmoothFlow Ablation Experiments
# Keep x-prediction + v-loss, vary other settings
# ----------------------------------------------------------------------------

# V1: Baseline SmoothFlow (same as diffh2o_full_dit_smoothflow)
@dataclass
class diffh2o_smoothflow_ablation_v1(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    """V1: Baseline - logit-normal time, different clipping, no traj weight"""
    save_dir: str = 'save/ablation/smoothflow_v1_baseline'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8


# V2: Uniform time sampling (like FlowMatching)
@dataclass
class diffh2o_smoothflow_ablation_v2(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    """V2: Uniform time sampling instead of logit-normal"""
    save_dir: str = 'save/ablation/smoothflow_v2_uniform_time'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    use_uniform_time: bool = True  # Key difference


# V3: Same clipping for train and sample
@dataclass
class diffh2o_smoothflow_ablation_v3(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    """V3: Same clipping at sampling as training (tau=0.05)"""
    save_dir: str = 'save/ablation/smoothflow_v3_same_clip'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    same_clip_for_sample: bool = True  # Key difference


# V4: Trajectory weighting (like FlowMatching)
@dataclass
class diffh2o_smoothflow_ablation_v4(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    """V4: Add trajectory weighting for hand/object positions"""
    save_dir: str = 'save/ablation/smoothflow_v4_traj_weight'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    traj_extra_weight: float = 10.0  # Key difference


# V5: Uniform time + same clipping
@dataclass
class diffh2o_smoothflow_ablation_v5(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    """V5: Uniform time + same clipping (closer to FlowMatching)"""
    save_dir: str = 'save/ablation/smoothflow_v5_uniform_sameclip'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    use_uniform_time: bool = True
    same_clip_for_sample: bool = True


# V6: Full FlowMatching-style (but with v-loss)
@dataclass
class diffh2o_smoothflow_ablation_v6(
        data.diffh2o_full_detailed,
        model.motion_dit_prenorm,
):
    """V6: FlowMatching-style but with v-loss"""
    save_dir: str = 'save/ablation/smoothflow_v6_fm_style'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    use_uniform_time: bool = True
    same_clip_for_sample: bool = True
    traj_extra_weight: float = 10.0


# ============================================================================
# HOT3D Experiment Configurations
# ============================================================================

# ----------------------------------------------------------------------------
# Grasp Phase (Hand trajectory only)
# ----------------------------------------------------------------------------

# Grasp with UNet (DDPM)
@dataclass
class hot3d_grasp(
        data.hot3d_grasp,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/hot3d_grasp'

# Grasp with DiT + Flow Matching
@dataclass
class hot3d_grasp_dit_flow(
        data.hot3d_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/hot3d_grasp_dit_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# Grasp with DiT + SmoothFlow
@dataclass
class hot3d_grasp_dit_smoothflow(
        data.hot3d_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/hot3d_grasp_dit_smoothflow'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    guidance_scale: float = 2.5

# ----------------------------------------------------------------------------
# Interaction Phase (Coupled hand and object motion)
# ----------------------------------------------------------------------------

@dataclass
class hot3d_interaction(
        data.hot3d_interaction,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_interaction'

# Interaction with Flow Matching
@dataclass
class hot3d_interaction_flow(
        data.hot3d_interaction,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_interaction_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# ----------------------------------------------------------------------------
# Full Model (Grasp + Interaction)
# ----------------------------------------------------------------------------

# Full model with UNet (DDPM)
@dataclass
class hot3d_full(
        data.hot3d_full,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_full'

# Full model with DiT + Flow Matching
@dataclass
class hot3d_full_dit_flow(
        data.hot3d_full,
        model.motion_dit_prenorm,
):
    save_dir: str = 'save/hot3d_full_dit_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# Full model with DiT + SmoothFlow
@dataclass
class hot3d_full_dit_smoothflow(
        data.hot3d_full,
        model.motion_dit_prenorm,
):
    save_dir: str = 'save/hot3d_full_dit_smoothflow'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    guidance_scale: float = 2.5


# ============================================================================
# EgoDex Experiment Configurations (Grasp only - EgoDex has no full/interaction data)
# ============================================================================

# Grasp with UNet (DDPM)
@dataclass
class egodex_grasp(
        data.egodex_grasp,
        model.traj_unet_adagn_swx,
):
    save_dir: str = 'save/egodex_grasp'

# Grasp with DiT (DDPM)
@dataclass
class egodex_grasp_dit(
        data.egodex_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/egodex_grasp_dit'

# Grasp with DiT + Flow Matching
@dataclass
class egodex_grasp_dit_flow(
        data.egodex_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/egodex_grasp_dit_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50

# Grasp with DiT + SmoothFlow
@dataclass
class egodex_grasp_dit_smoothflow(
        data.egodex_grasp,
        model.traj_dit_prenorm,
):
    save_dir: str = 'save/egodex_grasp_dit_smoothflow'
    use_flow_matching: bool = True
    use_smoothflow: bool = True
    num_sampling_steps: int = 50
    sigma_min: float = 0.0
    clip_tau: float = 0.05
    time_mu: float = -0.8
    time_sigma: float = 0.8
    guidance_scale: float = 2.5

# ----------------------------------------------------------------------------
# Full Model (Grasp + Interaction)
# ----------------------------------------------------------------------------

# Full model with DiT + Flow Matching
@dataclass
class egodex_full_dit_flow(
        data.egodex_full,
        model.motion_dit_prenorm,
):
    save_dir: str = 'save/egodex_full_dit_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
