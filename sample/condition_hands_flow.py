"""Flow Matching specific conditioning and inpainting.

This module provides guidance and inpainting classes designed for Flow Matching,
using continuous time t in [0, 1] where t=0 is noise and t=1 is data.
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

    # DEBUG: Input info
    print(f"\n{'='*60}")
    print(f"[DEBUG get_grasp_references] INPUT")
    print(f"  gt_motions shape: {gt_motions.shape}")
    print(f"  gt_motions range: [{gt_motions.min().item():.4f}, {gt_motions.max().item():.4f}]")
    print(f"  gt_motions[0, 0, :10, 0] (first 10 dims, frame 0): {gt_motions[0, 0, :10, 0].cpu().numpy()}")
    print(f"  sampled_keyframes: {sampled_keyframes}")
    print(f"  feat_dim_traj: {feat_dim_traj}, feat_dim_motion: {feat_dim_motion}")
    print(f"  dataset.t2m_dataset.use_rand_proj: {dataset.t2m_dataset.use_rand_proj}")
    print(f"{'='*60}")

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

    # Also fill object pose dims (108-117) if present in gt_motions
    # Object pose should be interpolated between keyframes just like hand trajectory
    if feat_dim_motion > feat_dim_traj and gt_motions.shape[2] > feat_dim_traj:
        obj_dim_start = feat_dim_traj  # 108
        obj_dim_end = min(feat_dim_motion, gt_motions.shape[2])  # 117
        obj_idcs = np.arange(obj_dim_start, obj_dim_end)

        for idx in range(batch_size):
            # Get object pose at keyframes
            obj_positions = gt_motions[idx, 0, obj_dim_start:obj_dim_end, :].permute(1, 0)  # [num_kf, obj_dims]
            cur_obj_pos = obj_positions[0]
            last_kframe = 0

            for kframe_id, kframe_t in enumerate(sampled_keyframes):
                diff = kframe_t - last_kframe
                obj_pos = obj_positions[kframe_id]

                # Interpolate object pose between keyframes
                for i in range(diff):
                    interp_obj = cur_obj_pos + (obj_pos - cur_obj_pos) * i / diff
                    inpaint_motion[idx, obj_idcs, 0, last_kframe + i] = interp_obj
                    inpaint_mask[idx, obj_idcs, 0, last_kframe + i] = True

                # Set keyframe values
                inpaint_motion_points[idx, obj_idcs, 0, kframe_t] = obj_pos
                inpaint_mask_points[idx, obj_idcs, 0, kframe_t] = True

                cur_obj_pos = obj_pos
                last_kframe = kframe_t

                # Handle last keyframe
                if kframe_id == len(sampled_keyframes) - 1:
                    inpaint_motion[idx, obj_idcs, 0, kframe_t] = obj_pos
                    inpaint_mask[idx, obj_idcs, 0, kframe_t] = True

        print(f"[DEBUG get_grasp_references] Filled object pose dims {obj_dim_start}:{obj_dim_end}")
        print(f"  Object pose frame 0: {inpaint_motion[0, obj_dim_start:obj_dim_end, 0, 0].cpu().numpy()}")
        print(f"  Object pose frame 49: {inpaint_motion[0, obj_dim_start:obj_dim_end, 0, 49].cpu().numpy()}")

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
    """
    Correct FM guidance:
        grad = ∂(-loss) / ∂x_t

    Supports:
        - traject_only (grasp stage)
        - full motion (interaction stage)
    """

    def __init__(
        self,
        target,
        target_mask,
        inv_transform,
        classifier_scale=50.0,
        use_mse_loss=False,
        use_rand_projection=False,
        cut_frame=200,
        stop_cond_from=0.0,
    ):
        self.target = target
        self.target_mask = target_mask
        self.inv_transform = inv_transform
        self.classifier_scale = classifier_scale
        self.use_mse_loss = use_mse_loss
        self.use_rand_projection = use_rand_projection
        self.cut_frame = cut_frame
        self.stop_cond_from = stop_cond_from

    def __call__(self, x_t, t, y=None):
        """
        x_t: noisy sample (requires_grad=True)
        t: time in [0, 1], where t=0 is noise and t=1 is data
        y: dict, may contain:
            - grasp_model: whether running in trajectory-only mode

        Note: For Flow Matching, we STOP guidance when t > stop_cond_from (near data)
        This is opposite to DDPM where we stop when t < threshold
        """
        t_val = t[0].item() if t.dim() > 0 else float(t)
        # Stop guidance when t > stop_cond_from (near clean data)
        if t_val > self.stop_cond_from:
            return torch.zeros_like(x_t)

        if y is None:
            y = {}

        # if this is from grasp model → trajectory-only mode
        traject_only = bool(y.get("grasp_model", False))

        # random projection only allowed in interaction stage
        use_rand_proj = False if traject_only else self.use_rand_projection

        # ---------------------------------------------------------
        # 1. Transform x_t → pose-space
        # ---------------------------------------------------------
        # x_t is [B, C, 1, T] → permute to [B, 1, T, C]
        x_pose = self.inv_transform(
            x_t.permute(0, 2, 3, 1),
            traject_only=traject_only,
            use_rand_proj=use_rand_proj,
        )
        # → traj shape [B, T, D]
        traj = x_pose.permute(0, 2, 1, 3)[:, :, 0]

        # ---------------------------------------------------------
        # 2. Compute masked target loss
        # ---------------------------------------------------------
        target = self.target[:, :self.cut_frame, 0, :]
        mask   = self.target_mask[:, :self.cut_frame, 0, :]

        if self.use_mse_loss:
            loss = (traj - target) ** 2
        else:
            loss = (traj - target).abs()

        loss = (loss * mask).sum()

        # ---------------------------------------------------------
        # 3. Compute guidance gradient wrt x_t
        # ---------------------------------------------------------
        grad = torch.autograd.grad(-loss, x_t)[0]

        return grad * self.classifier_scale




class FlowMatchingInpainter:
    """Inpainting for Flow Matching.

    Replaces masked regions with properly noised target values during sampling.
    Uses pre-sampled fixed noise for consistent trajectories.

    Time convention (consistent with flow_matching.py and smoothflow.py):
        - t=0 is pure noise, t=1 is clean data
        - Sampling integrates from t=0 to t=1
        - OT path: x_t = t*x1 + (1-t)*noise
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

        Time convention: t in [0, 1], t=0 is noise, t=1 is data
        Inpainting should be active early (small t) and stop near data (large t)
        - impute_until: apply first stage when t <= impute_until
        - second_stage_until: apply second stage when impute_until < t <= second_stage_until

        Args:
            x: Current sample [bs, feat, 1, seq_len]
            t: Current time in [0, 1]

        Returns:
            Sample with inpainted regions replaced
        """
        # Determine which stage to use
        # Check second stage first (higher threshold, finer inpainting near data)
        if self.second_stage_motion is not None and self.impute_until < t <= self.second_stage_until:
            target = self.second_stage_motion
            mask = self.second_stage_mask if self.second_stage_mask is not None else self.inpainting_mask
            noise = self.second_stage_noise if self.second_stage_noise is not None else self.inpaint_noise
        # First stage: coarse inpainting early in sampling
        elif t <= self.impute_until:
            target = self.inpainted_motion
            mask = self.inpainting_mask
            noise = self.inpaint_noise
        else:
            return x

        if target is None or mask is None:
            return x

        # Compute noised target: x_t = t*x1 + (1-t)*noise
        # At t=0 (start): inpainted_x_t = noise
        # At t=1 (end): inpainted_x_t = target (clean)
        inpainted_x_t = t * target + (1.0 - t) * noise

        # Replace masked regions
        return x * (~mask) + inpainted_x_t * mask
