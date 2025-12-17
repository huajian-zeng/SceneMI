"""Flow Matching specific conditioning and inpainting.

This module provides guidance and inpainting classes designed for Flow Matching,
using continuous time t in [0, 1] where t=1 is noise and t=0 is data.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional


def get_grasp_references(gt_motions, sampled_keyframes, dataset, dataset_post=None, feat_dim_traj=117, feat_dim_motion=117, max_len=200):
    """Prepare grasp reference targets and inpainting masks.

    Args:
        gt_motions: Ground truth motions [bs, 1, features, sampled_keyframes]
        sampled_keyframes: List of keyframe indices
        dataset: Dataset for transform functions
        dataset_post: Post dataset (unused, kept for compatibility)
        feat_dim_traj: Feature dimension for trajectory
        feat_dim_motion: Feature dimension for full motion
        max_len: Maximum sequence length

    Returns:
        Tuple of targets and masks for guidance and inpainting
    """
    del dataset_post  # Unused
    batch_size = gt_motions.shape[0]
    data_device = gt_motions.device

    target = torch.zeros([batch_size, max_len, 1, feat_dim_traj], device=data_device)
    target_mask = torch.zeros_like(target, dtype=torch.bool)

    traj_only_idcs = np.arange(0, feat_dim_traj)

    for idx in range(batch_size):
        key_posi = gt_motions[idx, 0, :, :].permute(1, 0)
        for kframe_idx, kframe in enumerate(sampled_keyframes):
            target[idx, kframe, 0] = key_posi[kframe_idx, traj_only_idcs]
            target_mask[idx, kframe, 0] = True

    # For inpainting
    inpaint_traj = torch.zeros([batch_size, feat_dim_traj, 1, max_len], device=data_device)
    inpaint_traj_mask = torch.zeros_like(inpaint_traj, dtype=torch.bool)
    inpaint_traj_points = torch.zeros_like(inpaint_traj)
    inpaint_traj_mask_points = torch.zeros_like(inpaint_traj_mask)
    inpaint_traj_points_filled = torch.zeros_like(inpaint_traj)

    inpaint_motion = torch.zeros([batch_size, feat_dim_motion, 1, max_len], device=data_device)
    inpaint_mask = torch.zeros_like(inpaint_motion, dtype=torch.bool)
    inpaint_motion_points = torch.zeros_like(inpaint_motion)
    inpaint_mask_points = torch.zeros_like(inpaint_mask)

    # Draw point-to-point line between key locations
    for idx in range(batch_size):
        key_positions = gt_motions[idx, 0, :, :].permute(1, 0)
        cur_key_pos = key_positions[0]
        last_kframe = 0

        for kframe_id, kframe_t in enumerate(sampled_keyframes):
            diff = kframe_t - last_kframe
            key_pos = key_positions[kframe_id, traj_only_idcs]

            for i in range(diff):
                inpaint_traj[idx, :, 0, last_kframe + i] = cur_key_pos + (key_pos - cur_key_pos) * i / diff
                inpaint_traj_mask[idx, :, 0, last_kframe + i] = True

                if i > 0:
                    inpaint_traj_points_filled[idx, :, 0, last_kframe + i] = cur_key_pos + (key_pos - cur_key_pos) * i / diff

            inpaint_traj_points[idx, :, 0, kframe_t] = key_pos
            inpaint_traj_mask_points[idx, :, 0, kframe_t] = True
            inpaint_traj_points_filled[idx, :, 0, kframe_t] = key_pos

            cur_key_pos = key_pos
            last_kframe = kframe_t

            if kframe_id == len(sampled_keyframes) - 1:
                inpaint_traj[idx, :, 0, kframe_t] = key_pos
                inpaint_traj_mask[idx, :, 0, kframe_t] = True
                inpaint_traj_points_filled[idx, :, 0, kframe_t] = key_pos

    # Copy traj values into inpainted motion
    inpaint_motion[:, traj_only_idcs, :, :] = inpaint_traj[:, :, :, :]
    inpaint_motion_points[:, traj_only_idcs, :, :] = inpaint_traj_points[:, :, :, :]
    inpaint_mask[:, traj_only_idcs, :, :] = inpaint_traj_mask[:, :, :, :]
    inpaint_mask_points[:, traj_only_idcs, :, :] = inpaint_traj_mask_points[:, :, :, :]

    # Transform to normalized space
    inpaint_traj = dataset.t2m_dataset.transform_th(
        inpaint_traj[:, :feat_dim_traj].permute(0, 2, 3, 1),
        use_rand_proj=False
    ).permute(0, 3, 1, 2)

    inpaint_traj_points = dataset.t2m_dataset.transform_th(
        inpaint_traj_points[:, :feat_dim_traj].permute(0, 2, 3, 1),
        use_rand_proj=False
    ).permute(0, 3, 1, 2)

    return (
        target, target_mask,
        inpaint_traj, inpaint_traj_mask,
        inpaint_traj_points, inpaint_traj_mask_points,
        inpaint_motion, inpaint_mask,
        inpaint_motion_points, inpaint_mask_points,
        inpaint_traj_points_filled
    )


class CondKeyLocationsFlowMatching:
    """Classifier guidance for Flow Matching.

    Computes gradient to steer predicted x0 toward target keyframes.

    Time convention: t in [0, 1] where t=1 is noise, t=0 is data.
    """

    def __init__(
        self,
        target: torch.Tensor,
        target_mask: torch.Tensor,
        inv_transform,
        classifier_scale: float = 50.0,
        use_mse_loss: bool = False,
        use_rand_projection: bool = False,
        cut_frame: int = 200,
        stop_cond_from: float = 0.0,
    ):
        """
        Args:
            target: Target keyframe values [bs, max_len, 1, feat_dim]
            target_mask: Boolean mask for targets [bs, max_len, 1, feat_dim]
            inv_transform: Function to transform normalized to pose space
            classifier_scale: Gradient scale factor
            use_mse_loss: Use MSE (True) or L1 (False) loss
            use_rand_projection: Whether random projection is used
            cut_frame: Maximum frame index
            stop_cond_from: Stop guidance when t < this value
        """
        self.target = target
        self.target_mask = target_mask
        self.inv_transform = inv_transform
        self.classifier_scale = classifier_scale
        self.use_mse_loss = use_mse_loss
        self.use_rand_projection = use_rand_projection
        self.cut_frame = cut_frame
        self.stop_cond_from = stop_cond_from

    def __call__(self, x, t, pred_xstart, y=None):
        """Compute guidance gradient.

        Args:
            x: Current noisy sample x_t [bs, feat, 1, seq_len]
            t: Current time in [0, 1]
            pred_xstart: Predicted clean sample [bs, feat, 1, seq_len]
            y: Conditioning dict

        Returns:
            Gradient scaled by classifier_scale
        """
        t_val = t[0].item() if t.dim() > 0 else t.item()

        if t_val < self.stop_cond_from:
            return torch.zeros_like(x)

        if y is None:
            y = {}

        with torch.enable_grad():
            # Determine if using random projection
            is_grasp_model = y.get('grasp_model', False)
            use_rand_proj = False if is_grasp_model else self.use_rand_projection

            # Transform to pose space
            x_pose = self.inv_transform(
                pred_xstart.permute(0, 2, 3, 1),
                traject_only=is_grasp_model,
                use_rand_proj=use_rand_proj
            )  # [bs, 1, seq_len, feat_dim]

            trajec = x_pose.permute(0, 2, 1, 3)  # [bs, seq_len, 1, feat_dim]
            batch_size = trajec.shape[0]
            trajec = trajec[:, :, 0]  # [bs, seq_len, feat_dim]

            # Compute loss
            if self.use_mse_loss:
                loss = F.mse_loss(
                    trajec,
                    self.target[:, :self.cut_frame, 0, :],
                    reduction='none'
                ) * self.target_mask[:, :self.cut_frame, 0, :]
            else:
                loss = F.l1_loss(
                    trajec,
                    self.target[:, :self.cut_frame, 0, :],
                    reduction='none'
                ) * self.target_mask[:, :self.cut_frame, 0, :]

            loss_sum = loss.sum()
            num_masked = self.target_mask[:, :self.cut_frame, 0, :].sum()
            if num_masked > 0:
                loss_sum = loss_sum / num_masked * batch_size

            grad = torch.autograd.grad(-loss_sum, x)[0]

            return grad * self.classifier_scale


class FlowMatchingInpainter:
    """Inpainting for Flow Matching.

    Replaces masked regions with properly noised target values during sampling.
    Uses pre-sampled fixed noise for consistent trajectories.

    In Flow Matching at time t:
        x_t = (1-t)*x0 + t*noise
    """

    def __init__(
        self,
        inpainted_motion: torch.Tensor,
        inpainting_mask: torch.Tensor,
        impute_until: float = 0.0,
        second_stage_motion: Optional[torch.Tensor] = None,
        second_stage_mask: Optional[torch.Tensor] = None,
        second_stage_until: float = 0.0,
    ):
        """
        Args:
            inpainted_motion: Target motion [bs, feat, 1, seq_len]
            inpainting_mask: Boolean mask [bs, feat, 1, seq_len]
            impute_until: Stop first-stage inpainting when t < this
            second_stage_motion: Optional second-stage target
            second_stage_mask: Optional second-stage mask
            second_stage_until: Stop second-stage inpainting when t < this
        """
        self.inpainted_motion = inpainted_motion
        self.inpainting_mask = inpainting_mask
        self.impute_until = impute_until
        self.second_stage_motion = second_stage_motion
        self.second_stage_mask = second_stage_mask
        self.second_stage_until = second_stage_until

        # Pre-sample fixed noise for consistent inpainting
        self.inpaint_noise = torch.randn_like(inpainted_motion)
        if second_stage_motion is not None:
            self.second_stage_noise = torch.randn_like(second_stage_motion)
        else:
            self.second_stage_noise = None

    @classmethod
    def from_model_kwargs(cls, model_kwargs: dict) -> Optional["FlowMatchingInpainter"]:
        """Create inpainter from model_kwargs if inpainting params exist."""
        y = model_kwargs.get('y', {})

        inpainted_motion = y.get('inpainted_motion', None)
        inpainting_mask = y.get('inpainting_mask', None)

        if inpainted_motion is None or inpainting_mask is None:
            return None

        impute_until = y.get('impute_until', 0.0)
        second_stage_until = y.get('impute_until_second_stage', 0.0)

        return cls(
            inpainted_motion=inpainted_motion,
            inpainting_mask=inpainting_mask,
            impute_until=impute_until,
            second_stage_motion=y.get('inpainted_motion_second_stage', None),
            second_stage_mask=y.get('inpainting_mask_second_stage', None),
            second_stage_until=second_stage_until,
        )

    def apply(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """Apply inpainting at time t.

        Args:
            x: Current sample [bs, feat, 1, seq_len]
            t: Current time in [0, 1]

        Returns:
            Sample with inpainted regions replaced
        """
        # Determine which stage to use
        if t >= self.impute_until:
            target = self.inpainted_motion
            mask = self.inpainting_mask
            noise = self.inpaint_noise
        elif self.second_stage_motion is not None and t >= self.second_stage_until:
            target = self.second_stage_motion
            mask = self.second_stage_mask if self.second_stage_mask is not None else self.inpainting_mask
            noise = self.second_stage_noise if self.second_stage_noise is not None else self.inpaint_noise
        else:
            return x

        if target is None or mask is None:
            return x

        # Compute noised target: x_t = (1-t)*x0 + t*noise
        inpainted_x_t = (1.0 - t) * target + t * noise

        # Replace masked regions
        return x * (~mask) + inpainted_x_t * mask
