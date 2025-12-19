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
