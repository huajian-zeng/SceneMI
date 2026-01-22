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


# ============================================================================
# DiT Version-Specific Configurations (V0, V1, V2, V3)
# ============================================================================

# ----------------------------------------------------------------------------
# V3: Text cross-attn + Scene Perceiver + BPS object encoding
# ----------------------------------------------------------------------------

# GRAB Grasp with V3
@dataclass
class diffh2o_grasp_dit_v3_flow(
        data.diffh2o_grasp,
        model.traj_dit_v3,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# GRAB Full with V3
@dataclass
class diffh2o_full_dit_v3_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v3,
):
    save_dir: str = 'save/diffh2o_full_dit_v3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# GRAB Full with V4 (no BPS object encoding)
@dataclass
class diffh2o_full_dit_v4_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v4,
):
    save_dir: str = 'save/diffh2o_full_dit_v4_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# GRAB Full with V5 (no BPS, no grasp conditioning)
@dataclass
class diffh2o_full_dit_v5_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v5,
):
    save_dir: str = 'save/diffh2o_full_dit_v5_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# HOT3D Full with V3
@dataclass
class hot3d_full_dit_v3_flow(
        data.hot3d_full,
        model.motion_dit_v3,
):
    save_dir: str = 'save/hot3d_full_dit_v3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    # V3 features
    obj_enc: bool = True

# HOT3D Grasp with V3
@dataclass
class hot3d_grasp_dit_v3_flow(
        data.hot3d_grasp,
        model.traj_dit_v3,
):
    save_dir: str = 'save/hot3d_grasp_dit_v3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Grasp with V3
@dataclass
class egodex_grasp_dit_v3_flow(
        data.egodex_grasp,
        model.traj_dit_v3,
):
    save_dir: str = 'save/egodex_grasp_dit_v3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Full with V3
@dataclass
class egodex_full_dit_v3_flow(
        data.egodex_full,
        model.motion_dit_v3,
):
    save_dir: str = 'save/egodex_full_dit_v3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True
    use_scene_local: bool = True
    use_scene_perceiver: bool = True


# ----------------------------------------------------------------------------
# V1: Text cross-attn + Scene cross-attn + Grasp sequence cross-attn
# ----------------------------------------------------------------------------

# GRAB Grasp with V1
@dataclass
class diffh2o_grasp_dit_v1_flow(
        data.diffh2o_grasp,
        model.traj_dit_v1,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v1_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# GRAB Full with V1
@dataclass
class diffh2o_full_dit_v1_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v1,
):
    save_dir: str = 'save/diffh2o_full_dit_v1_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# HOT3D Full with V1
@dataclass
class hot3d_full_dit_v1_flow(
        data.hot3d_full,
        model.motion_dit_v1,
):
    save_dir: str = 'save/hot3d_full_dit_v1_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    use_scene_local: bool = True  # Scene cross-attention (no Perceiver)
    use_scene_perceiver: bool = False


# HOT3D Grasp with V1
@dataclass
class hot3d_grasp_dit_v1_flow(
        data.hot3d_grasp,
        model.traj_dit_v1,
):
    save_dir: str = 'save/hot3d_grasp_dit_v1_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# EgoDex Grasp with V1
@dataclass
class egodex_grasp_dit_v1_flow(
        data.egodex_grasp,
        model.traj_dit_v1,
):
    save_dir: str = 'save/egodex_grasp_dit_v1_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# EgoDex Full with V1
@dataclass
class egodex_full_dit_v1_flow(
        data.egodex_full,
        model.motion_dit_v1,
):
    save_dir: str = 'save/egodex_full_dit_v1_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    use_scene_local: bool = True
    use_scene_perceiver: bool = False


# ----------------------------------------------------------------------------
# V2: Text AdaLN + Scene Perceiver + Grasp pose AdaLN
# ----------------------------------------------------------------------------

# GRAB Grasp with V2
@dataclass
class diffh2o_grasp_dit_v2_flow(
        data.diffh2o_grasp,
        model.traj_dit_v2,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# GRAB Full with V2
@dataclass
class diffh2o_full_dit_v2_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v2,
):
    save_dir: str = 'save/diffh2o_full_dit_v2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# HOT3D Full with V2
@dataclass
class hot3d_full_dit_v2_flow(
        data.hot3d_full,
        model.motion_dit_v2,
):
    save_dir: str = 'save/hot3d_full_dit_v2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    use_scene_local: bool = True
    use_scene_perceiver: bool = True


# HOT3D Interaction with V2 (for 2-stage generation)
@dataclass
class hot3d_interaction_dit_v2_flow(
        data.hot3d_interaction,
        model.motion_dit_v2,
):
    save_dir: str = 'save/hot3d_interaction_dit_v2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    use_grasp_condition: bool = True


# HOT3D Grasp with V2
@dataclass
class hot3d_grasp_dit_v2_flow(
        data.hot3d_grasp,
        model.traj_dit_v2,
):
    save_dir: str = 'save/hot3d_grasp_dit_v2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# EgoDex Grasp with V2
@dataclass
class egodex_grasp_dit_v2_flow(
        data.egodex_grasp,
        model.traj_dit_v2,
):
    save_dir: str = 'save/egodex_grasp_dit_v2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# EgoDex Full with V2
@dataclass
class egodex_full_dit_v2_flow(
        data.egodex_full,
        model.motion_dit_v2,
):
    save_dir: str = 'save/egodex_full_dit_v2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    use_scene_local: bool = True
    use_scene_perceiver: bool = True


# ----------------------------------------------------------------------------
# V0: Baseline with text AdaLN only
# ----------------------------------------------------------------------------

# GRAB Grasp with V0 (baseline)
@dataclass
class diffh2o_grasp_dit_v0_flow(
        data.diffh2o_grasp,
        model.traj_dit_v0,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v0_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# GRAB Full with V0 (baseline)
@dataclass
class diffh2o_full_dit_v0_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v0,
):
    save_dir: str = 'save/diffh2o_full_dit_v0_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# HOT3D Full with V0 (baseline)
@dataclass
class hot3d_full_dit_v0_flow(
        data.hot3d_full,
        model.motion_dit_v0,
):
    save_dir: str = 'save/hot3d_full_dit_v0_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# HOT3D Grasp with V0 (baseline)
@dataclass
class hot3d_grasp_dit_v0_flow(
        data.hot3d_grasp,
        model.traj_dit_v0,
):
    save_dir: str = 'save/hot3d_grasp_dit_v0_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50


# ----------------------------------------------------------------------------
# V6: CHOIS-Style Conditioning (Text+Timestep AdaLN, Mask-based pose, BPS concat)
# ----------------------------------------------------------------------------

# GRAB Grasp with V6
@dataclass
class diffh2o_grasp_dit_v6_flow(
        data.diffh2o_grasp,
        model.traj_dit_v6,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v6_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# GRAB Full with V6
@dataclass
class diffh2o_full_dit_v6_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v6,
):
    save_dir: str = 'save/diffh2o_full_dit_v6_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Grasp with V6
@dataclass
class hot3d_grasp_dit_v6_flow(
        data.hot3d_grasp,
        model.traj_dit_v6,
):
    save_dir: str = 'save/hot3d_grasp_dit_v6_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Full with V6
@dataclass
class hot3d_full_dit_v6_flow(
        data.hot3d_full,
        model.motion_dit_v6,
):
    save_dir: str = 'save/hot3d_full_dit_v6_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Grasp with V6
@dataclass
class egodex_grasp_dit_v6_flow(
        data.egodex_grasp,
        model.traj_dit_v6,
):
    save_dir: str = 'save/egodex_grasp_dit_v6_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Full with V6
@dataclass
class egodex_full_dit_v6_flow(
        data.egodex_full,
        model.motion_dit_v6,
):
    save_dir: str = 'save/egodex_full_dit_v6_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True


# ----------------------------------------------------------------------------
# V7: Text Cross-Attention + CHOIS-Style Pose/BPS Conditioning
# ----------------------------------------------------------------------------

# GRAB Grasp with V7
@dataclass
class diffh2o_grasp_dit_v7_flow(
        data.diffh2o_grasp,
        model.traj_dit_v7,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v7_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# GRAB Full with V7
@dataclass
class diffh2o_full_dit_v7_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v7,
):
    save_dir: str = 'save/diffh2o_full_dit_v7_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Grasp with V7
@dataclass
class hot3d_grasp_dit_v7_flow(
        data.hot3d_grasp,
        model.traj_dit_v7,
):
    save_dir: str = 'save/hot3d_grasp_dit_v7_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Full with V7
@dataclass
class hot3d_full_dit_v7_flow(
        data.hot3d_full,
        model.motion_dit_v7,
):
    save_dir: str = 'save/hot3d_full_dit_v7_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Grasp with V7
@dataclass
class egodex_grasp_dit_v7_flow(
        data.egodex_grasp,
        model.traj_dit_v7,
):
    save_dir: str = 'save/egodex_grasp_dit_v7_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Full with V7
@dataclass
class egodex_full_dit_v7_flow(
        data.egodex_full,
        model.motion_dit_v7,
):
    save_dir: str = 'save/egodex_full_dit_v7_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True

# ============================================================================
# DiT V8 Configs: V7 + Local Scene Cross-Attention (NO Perceiver)
# ============================================================================

# HOT3D Full with V8
@dataclass
class hot3d_full_dit_v8_flow(
        data.hot3d_full,
        model.motion_dit_v8,
):
    save_dir: str = 'save/hot3d_full_dit_v8_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True

# HOT3D Grasp with V8
@dataclass
class hot3d_grasp_dit_v8_flow(
        data.hot3d_grasp,
        model.traj_dit_v8,
):
    save_dir: str = 'save/hot3d_grasp_dit_v8_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True

# EgoDex Full with V8
@dataclass
class egodex_full_dit_v8_flow(
        data.egodex_full,
        model.motion_dit_v8,
):
    save_dir: str = 'save/egodex_full_dit_v8_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True

# EgoDex Grasp with V8
@dataclass
class egodex_grasp_dit_v8_flow(
        data.egodex_grasp,
        model.traj_dit_v8,
):
    save_dir: str = 'save/egodex_grasp_dit_v8_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True

# ============================================================================
# DiT V9 Configs: V7 + Global Scene (ViT) + Local Scene (Perceiver)
# ============================================================================

# HOT3D Full with V9
@dataclass
class hot3d_full_dit_v9_flow(
        data.hot3d_full,
        model.motion_dit_v9,
):
    save_dir: str = 'save/hot3d_full_dit_v9_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True

# HOT3D Grasp with V9
@dataclass
class hot3d_grasp_dit_v9_flow(
        data.hot3d_grasp,
        model.traj_dit_v9,
):
    save_dir: str = 'save/hot3d_grasp_dit_v9_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True

# EgoDex Full with V9
@dataclass
class egodex_full_dit_v9_flow(
        data.egodex_full,
        model.motion_dit_v9,
):
    save_dir: str = 'save/egodex_full_dit_v9_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True

# EgoDex Grasp with V9
@dataclass
class egodex_grasp_dit_v9_flow(
        data.egodex_grasp,
        model.traj_dit_v9,
):
    save_dir: str = 'save/egodex_grasp_dit_v9_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True

# V9 Ablation: Local scene only (no global ViT)
@dataclass
class hot3d_full_dit_v9_local_only_flow(
        data.hot3d_full,
        model.motion_dit_v9_local_only,
):
    save_dir: str = 'save/hot3d_full_dit_v9_local_only_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True

# V9 Ablation: Global scene only (no local Perceiver)
@dataclass
class hot3d_full_dit_v9_global_only_flow(
        data.hot3d_full,
        model.motion_dit_v9_global_only,
):
    save_dir: str = 'save/hot3d_full_dit_v9_global_only_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# ============================================================================
# DiT V10 Configs: CLIP Full Sequence Cross-Attention (77 tokens)
# Better text-motion alignment via real multi-token cross-attention
# ============================================================================

# GRAB Full with V10
@dataclass
class diffh2o_full_dit_v10_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v10,
):
    save_dir: str = 'save/diffh2o_full_dit_v10_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# GRAB Grasp with V10
@dataclass
class diffh2o_grasp_dit_v10_flow(
        data.diffh2o_grasp,
        model.traj_dit_v10,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v10_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Full with V10
@dataclass
class hot3d_full_dit_v10_flow(
        data.hot3d_full,
        model.motion_dit_v10,
):
    save_dir: str = 'save/hot3d_full_dit_v10_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Grasp with V10
@dataclass
class hot3d_grasp_dit_v10_flow(
        data.hot3d_grasp,
        model.traj_dit_v10,
):
    save_dir: str = 'save/hot3d_grasp_dit_v10_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Full with V10
@dataclass
class egodex_full_dit_v10_flow(
        data.egodex_full,
        model.motion_dit_v10,
):
    save_dir: str = 'save/egodex_full_dit_v10_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True


# EgoDex Grasp with V10
@dataclass
class egodex_grasp_dit_v10_flow(
        data.egodex_grasp,
        model.traj_dit_v10,
):
    save_dir: str = 'save/egodex_grasp_dit_v10_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# ============================================================================
# DiT V11 Configs: T5-Large Cross-Attention (MoLingo-style)
# Better compositional understanding of complex text descriptions
# ============================================================================

# GRAB Full with V11
@dataclass
class diffh2o_full_dit_v11_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v11,
):
    save_dir: str = 'save/diffh2o_full_dit_v11_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# GRAB Grasp with V11
@dataclass
class diffh2o_grasp_dit_v11_flow(
        data.diffh2o_grasp,
        model.traj_dit_v11,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v11_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Full with V11
@dataclass
class hot3d_full_dit_v11_flow(
        data.hot3d_full,
        model.motion_dit_v11,
):
    save_dir: str = 'save/hot3d_full_dit_v11_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# HOT3D Grasp with V11
@dataclass
class hot3d_grasp_dit_v11_flow(
        data.hot3d_grasp,
        model.traj_dit_v11,
):
    save_dir: str = 'save/hot3d_grasp_dit_v11_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# EgoDex Full with V11
@dataclass
class egodex_full_dit_v11_flow(
        data.egodex_full,
        model.motion_dit_v11,
):
    save_dir: str = 'save/egodex_full_dit_v11_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True


# EgoDex Grasp with V11
@dataclass
class egodex_grasp_dit_v11_flow(
        data.egodex_grasp,
        model.traj_dit_v11,
):
    save_dir: str = 'save/egodex_grasp_dit_v11_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# ============================================================================
# DiT V12 Configs: T5-Large + TMR Contrastive Alignment Loss
# Explicit text-motion alignment in shared embedding space
# ============================================================================

# GRAB Full with V12
@dataclass
class diffh2o_full_dit_v12_flow(
        data.diffh2o_full_detailed,
        model.motion_dit_v12,
):
    save_dir: str = 'save/diffh2o_full_dit_v12_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default


# GRAB Grasp with V12
@dataclass
class diffh2o_grasp_dit_v12_flow(
        data.diffh2o_grasp,
        model.traj_dit_v12,
):
    save_dir: str = 'save/diffh2o_grasp_dit_v12_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default


# HOT3D Full with V12
@dataclass
class hot3d_full_dit_v12_flow(
        data.hot3d_full,
        model.motion_dit_v12,
):
    save_dir: str = 'save/hot3d_full_dit_v12_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default


# HOT3D Grasp with V12
@dataclass
class hot3d_grasp_dit_v12_flow(
        data.hot3d_grasp,
        model.traj_dit_v12,
):
    save_dir: str = 'save/hot3d_grasp_dit_v12_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default


# EgoDex Full with V12
@dataclass
class egodex_full_dit_v12_flow(
        data.egodex_full,
        model.motion_dit_v12,
):
    save_dir: str = 'save/egodex_full_dit_v12_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    num_steps: int = 500_000
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default


# EgoDex Grasp with V12
@dataclass
class egodex_grasp_dit_v12_flow(
        data.egodex_grasp,
        model.traj_dit_v12,
):
    save_dir: str = 'save/egodex_grasp_dit_v12_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default


# V12 Ablation: Without TMR loss
@dataclass
class hot3d_full_dit_v12_no_tmr_flow(
        data.hot3d_full,
        model.motion_dit_v12_no_tmr,
):
    save_dir: str = 'save/hot3d_full_dit_v12_no_tmr_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# ============================================================================
# V13: T5-Large + TMR + Direct Scene Cross-Attention (from V8)
# ============================================================================

# HOT3D Full with V13
@dataclass
class hot3d_full_dit_v13_flow(
        data.hot3d_full,
        model.motion_dit_v13,
):
    save_dir: str = 'save/hot3d_full_dit_v13_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# HOT3D Grasp with V13
@dataclass
class hot3d_grasp_dit_v13_flow(
        data.hot3d_grasp,
        model.traj_dit_v13,
):
    save_dir: str = 'save/hot3d_grasp_dit_v13_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V13 XL variant
@dataclass
class hot3d_full_dit_v13_xl_flow(
        data.hot3d_full,
        model.motion_dit_v13_xl,
):
    save_dir: str = 'save/hot3d_full_dit_v13_xl_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V13 Ablation: Without scene conditioning
@dataclass
class hot3d_full_dit_v13_no_scene_flow(
        data.hot3d_full,
        model.motion_dit_v13_no_scene,
):
    save_dir: str = 'save/hot3d_full_dit_v13_no_scene_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V13 Ablation: Without TMR loss
@dataclass
class hot3d_full_dit_v13_no_tmr_flow(
        data.hot3d_full,
        model.motion_dit_v13_no_tmr,
):
    save_dir: str = 'save/hot3d_full_dit_v13_no_tmr_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# ============================================================================
# V14: T5-Large + TMR + Perceiver Local Scene + ViT Global Scene (from V9)
# ============================================================================

# HOT3D Full with V14
@dataclass
class hot3d_full_dit_v14_flow(
        data.hot3d_full,
        model.motion_dit_v14,
):
    save_dir: str = 'save/hot3d_full_dit_v14_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# HOT3D Grasp with V14
@dataclass
class hot3d_grasp_dit_v14_flow(
        data.hot3d_grasp,
        model.traj_dit_v14,
):
    save_dir: str = 'save/hot3d_grasp_dit_v14_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V14 XL variant
@dataclass
class hot3d_full_dit_v14_xl_flow(
        data.hot3d_full,
        model.motion_dit_v14_xl,
):
    save_dir: str = 'save/hot3d_full_dit_v14_xl_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V14 Ablation: Local scene only
@dataclass
class hot3d_full_dit_v14_local_only_flow(
        data.hot3d_full,
        model.motion_dit_v14_local_only,
):
    save_dir: str = 'save/hot3d_full_dit_v14_local_only_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V14 Ablation: Global scene only
@dataclass
class hot3d_full_dit_v14_global_only_flow(
        data.hot3d_full,
        model.motion_dit_v14_global_only,
):
    save_dir: str = 'save/hot3d_full_dit_v14_global_only_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V14 Ablation: Without scene conditioning
@dataclass
class hot3d_full_dit_v14_no_scene_flow(
        data.hot3d_full,
        model.motion_dit_v14_no_scene,
):
    save_dir: str = 'save/hot3d_full_dit_v14_no_scene_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True  # Override MRO default

# V14 Ablation: Without TMR loss
@dataclass
class hot3d_full_dit_v14_no_tmr_flow(
        data.hot3d_full,
        model.motion_dit_v14_no_tmr,
):
    save_dir: str = 'save/hot3d_full_dit_v14_no_tmr_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True


# =============================================================================
# V14 Staged Training: Global Scene Only
# =============================================================================

# Stage 2: Freeze V12, train Global Scene ViT only
@dataclass
class hot3d_full_dit_v14_global_stage2_flow(
        data.hot3d_full,
        model.motion_dit_v14_global_stage2,
):
    """V14 Stage 2: Load V12 weights, freeze main network, train ViT only."""
    save_dir: str = 'save/hot3d_full_dit_v14_global_stage2_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    # V12 checkpoint path
    pretrained_v12_path: str = 'save/v12_hot3d_full_dit_v12_flow_20260119_212546/model000200000.pt'


# Stage 3: Fine-tune all parameters
@dataclass
class hot3d_full_dit_v14_global_stage3_flow(
        data.hot3d_full,
        model.motion_dit_v14_global_stage3,
):
    """V14 Stage 3: Load Stage 2 checkpoint, fine-tune all parameters."""
    save_dir: str = 'save/hot3d_full_dit_v14_global_stage3_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    # Stage 2 checkpoint path
    pretrained_stage2_path: str = 'save/hot3d_full_dit_v14_global_stage2_flow/model000030000.pt'


# ============================================================================
# V15: T5-Large + TMR + Simplified Scene Cross-Attention (Semantic Only)
#
# Key improvement over V13:
# - Uses simple linear projection for scene features (preserves pre-trained semantics)
# - Only uses 768D semantic features from SceneSplat (discards xyz)
# - Analogous to how T5 text features are projected
#
# Hypothesis: V13's MLP destroyed pre-trained semantic structure. V15 preserves it.
# ============================================================================

# HOT3D Full with V15
@dataclass
class hot3d_full_dit_v15_flow(
        data.hot3d_full,
        model.motion_dit_v15,
):
    """V15: Semantic-only scene cross-attention (simple linear projection)."""
    save_dir: str = 'save/hot3d_full_dit_v15_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True


# HOT3D Grasp with V15
@dataclass
class hot3d_grasp_dit_v15_flow(
        data.hot3d_grasp,
        model.traj_dit_v15,
):
    """V15 for grasp/trajectory generation."""
    save_dir: str = 'save/hot3d_grasp_dit_v15_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True


# V15 XL variant
@dataclass
class hot3d_full_dit_v15_xl_flow(
        data.hot3d_full,
        model.motion_dit_v15_xl,
):
    """Large V15 for full motion generation."""
    save_dir: str = 'save/hot3d_full_dit_v15_xl_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True


# V15 with xyz (ablation study)
@dataclass
class hot3d_full_dit_v15_with_xyz_flow(
        data.hot3d_full,
        model.motion_dit_v15_with_xyz,
):
    """V15 with xyz coordinates (semantic + fourier position encoding)."""
    save_dir: str = 'save/hot3d_full_dit_v15_with_xyz_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True


# V15 Ablation: Without scene conditioning
@dataclass
class hot3d_full_dit_v15_no_scene_flow(
        data.hot3d_full,
        model.motion_dit_v15_no_scene,
):
    """V15 without scene conditioning (for ablation study)."""
    save_dir: str = 'save/hot3d_full_dit_v15_no_scene_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
    use_tmr_alignment: bool = True


# V15 Ablation: Without TMR loss
@dataclass
class hot3d_full_dit_v15_no_tmr_flow(
        data.hot3d_full,
        model.motion_dit_v15_no_tmr,
):
    """V15 without TMR loss (for ablation study)."""
    save_dir: str = 'save/hot3d_full_dit_v15_no_tmr_flow'
    use_flow_matching: bool = True
    num_sampling_steps: int = 50
    obj_enc: bool = True
