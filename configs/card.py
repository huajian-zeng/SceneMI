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
