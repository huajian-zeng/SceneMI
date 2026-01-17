"""SmoothFlow: JiT-style Flow Matching for Jitter-Free Motion Generation

Based on the JiT paper "Back to Basics: Let Denoising Generative Models Denoise"
and the blog post "JiT for Motion Diffusion Models".

Key differences from standard Flow Matching:
1. x-prediction with v-loss (not x-loss)
2. Logit-normal time sampling instead of uniform
3. Clipping (1-t) during training only (tau=0.05)
4. NO clipping during sampling - this is critical for removing jitter

The critical insight from JiT:
- Clipping during sampling ruins the final denoising steps
- This leaves residual high-frequency noise -> visible jitter
- Solution: clip during training for stability, but sample unclipped

OT path formulation:
    z_t = t * x + (1 - t) * epsilon,  where t ~ logit-normal

Velocity field:
    v = x - epsilon

JiT loss (x-pred + v-loss):
    v_pred = (x_pred - z_t) / max(1-t, tau)  # clipped for training
    L = ||v_pred - v_true||^2

Time convention:
    - t in [0, 1] where t=0 is pure noise, t=1 is clean data
    - Sampling integrates from t=0 to t=1
"""

from typing import Optional, Dict

import torch
import torch.nn as nn
from tqdm import tqdm

from diffusion.nn import sum_flat


class SmoothFlow:
    """JiT-style Flow Matching for jitter-free motion generation.

    Key features:
    - Model predicts clean data x1
    - Loss is computed in velocity space (JiT's key insight)
    - Logit-normal time sampling avoids t near 1
    - Clipping only during training, NOT during sampling

    Args:
        num_sampling_steps: Number of Heun steps for sampling (default: 50, matches ACMDM-JiT)
        sigma_min: Minimum noise level (default: 0.0)
        clip_tau: Clipping threshold for (1-t) during training (default: 0.05)
        time_mu: Mean for logit-normal time sampling (default: -0.8)
        time_sigma: Std for logit-normal time sampling (default: 0.8)
        guidance_scale: Classifier-free guidance scale (default: 2.5)
        use_uniform_time: Use uniform time sampling instead of logit-normal (ablation)
        same_clip_for_sample: Use same clipping at sampling as training (ablation)
        traj_extra_weight: Extra weight for trajectory features (ablation)
        drop_redundant: Whether using drop_redundant representation (for traj weighting)
    """

    def __init__(
        self,
        num_sampling_steps: int = 50,
        sigma_min: float = 0.0,
        clip_tau: float = 0.05,
        time_mu: float = -0.8,
        time_sigma: float = 0.8,
        guidance_scale: float = 2.5,
        # Ablation flags
        use_uniform_time: bool = False,
        same_clip_for_sample: bool = False,
        traj_extra_weight: float = 1.0,
        drop_redundant: bool = False,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.sigma_min = sigma_min
        self.clip_tau = clip_tau
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.guidance_scale = guidance_scale
        # Ablation settings
        self.use_uniform_time = use_uniform_time
        self.same_clip_for_sample = same_clip_for_sample
        self.traj_extra_weight = traj_extra_weight
        self.drop_redundant = drop_redundant
        self.l2_loss = lambda a, b: (a - b) ** 2

    def masked_l2(self, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute masked L2 loss."""
        loss = self.l2_loss(a, b)
        loss = sum_flat(loss * mask.float())
        n_entries = a.shape[1] * a.shape[2]
        non_zero_elements = sum_flat(mask) * n_entries
        non_zero_elements = torch.clamp(non_zero_elements, min=1.0)
        return loss / non_zero_elements

    def masked_l2_weighted(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        mask: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted masked L2 loss (for trajectory weighting ablation).

        Args:
            a: Target tensor [bs, J, Jdim, seqlen]
            b: Prediction tensor [bs, J, Jdim, seqlen]
            mask: Mask tensor [bs, 1, 1, seqlen]
            weights: Feature weights [bs, J, Jdim, 1]

        Returns:
            Weighted masked MSE loss
        """
        loss = self.l2_loss(a, b)

        # Normalize weights
        weights = weights / weights.sum(dim=[1, 2], keepdims=True)
        loss = loss * weights

        loss = sum_flat(loss * mask.float())
        non_zero_elements = sum_flat(mask)
        non_zero_elements = torch.clamp(non_zero_elements, min=1.0)
        return loss / non_zero_elements

    def _get_traj_weights(
        self,
        target: torch.Tensor,
        model_kwargs: dict = None,
    ) -> torch.Tensor:
        """Get trajectory weights for hand/object position features.

        Args:
            target: Target tensor [bs, njoints, nfeats, seqlen]
            model_kwargs: Model kwargs

        Returns:
            Weights tensor [bs, njoints, nfeats, 1]
        """
        weights = torch.ones(
            *target.shape[:-1], 1,
            device=target.device,
            dtype=target.dtype
        )

        if self.traj_extra_weight == 1.0:
            return weights

        w2 = self.traj_extra_weight ** 2

        has_motion_target = (
            model_kwargs is not None and
            'y' in model_kwargs and
            'motion_target' in model_kwargs['y']
        )

        if has_motion_target or self.drop_redundant:
            # Drop redundant mode (81D representation)
            weights[:, :6] *= w2
            weights[:, -9:] *= w2
        else:
            # Standard mode (117D representation)
            weights[:, :3] *= w2
            weights[:, 63:66] *= w2
            weights[:, -15:-6] *= w2

        return weights

    def sample_time_logit_normal(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Sample time using logit-normal distribution (JiT Trick 2).

        This avoids drawing t too close to 1, where 1/(1-t) explodes.
        logit(t) ~ N(mu, sigma^2), so t = sigmoid(normal_sample)

        Args:
            batch_size: Number of samples
            device: Target device
            dtype: Data type

        Returns:
            Time values t in (0, 1)
        """
        normal_samples = torch.randn(batch_size, device=device, dtype=dtype)
        normal_samples = normal_samples * self.time_sigma + self.time_mu
        t = torch.sigmoid(normal_samples)
        return t

    def sample_time_uniform(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Sample time uniformly (standard approach)."""
        return torch.rand(batch_size, device=device, dtype=dtype)

    def get_z_t(
        self,
        x_start: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute z_t using OT interpolation.

        z_t = t * x + (1 - t) * epsilon

        Args:
            x_start: Clean data x [B, C, J, T]
            noise: Gaussian noise epsilon [B, C, J, T]
            t: Time values [B] or [B, 1, 1, 1]

        Returns:
            Interpolated z_t
        """
        if t.dim() == 1:
            t = t[:, None, None, None]

        # OT path: z_t = t * x + (1 - t) * epsilon
        # Note: sigma_min=0 for simplicity (JiT uses this)
        z_t = t * x_start + (1 - t) * noise
        return z_t

    def get_velocity_for_training(
        self,
        x1_pred: torch.Tensor,
        z_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Derive velocity from x1 prediction WITH clipping (for training).

        JiT Trick 1: Clip (1-t) to prevent gradient explosion.
        v_pred = (x1_pred - z_t) / max(1-t, tau)

        Args:
            x1_pred: Predicted clean data [B, C, J, T]
            z_t: Current noisy state [B, C, J, T]
            t: Time values [B] or [B, 1, 1, 1]

        Returns:
            Clipped velocity field for training
        """
        if t.dim() == 1:
            t = t[:, None, None, None]

        # Clip (1-t) for training stability
        denom = 1 - t
        denom = torch.clamp(denom, min=self.clip_tau)

        v_pred = (x1_pred - z_t) / denom
        return v_pred

    def get_velocity_for_sampling(
        self,
        x1_pred: torch.Tensor,
        z_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Derive velocity from x1 prediction for sampling.

        By default (JiT): Do NOT clip during sampling!
        Clipping during sampling weakens final denoising steps -> jitter.

        With same_clip_for_sample=True (ablation): Use same clipping as training.

        v = (x1_pred - z_t) / (1 - t)

        Args:
            x1_pred: Predicted clean data [B, C, J, T]
            z_t: Current noisy state [B, C, J, T]
            t: Time values [B] or [B, 1, 1, 1]

        Returns:
            Velocity field for sampling
        """
        if t.dim() == 1:
            t = t[:, None, None, None]

        denom = 1 - t
        if self.same_clip_for_sample:
            # Ablation: use same clipping as training
            denom = torch.clamp(denom, min=self.clip_tau)
        else:
            # Default JiT: NO clipping during sampling - only prevent division by zero
            denom = torch.clamp(denom, min=1e-8)

        v = (x1_pred - z_t) / denom
        return v

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        model_kwargs: Optional[dict] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute JiT-style training loss: x-prediction with v-loss.

        Key difference from standard Flow Matching:
        - Model still predicts x1 (clean data)
        - But loss is computed on velocity, not x1 directly
        - This makes the model more accurate at high t values

        Ablation support:
        - use_uniform_time: Use uniform instead of logit-normal time sampling
        - traj_extra_weight: Add trajectory weighting (like FlowMatching)

        Loss: E[||v_pred - v_true||^2]
        where v_pred = (x1_pred - z_t) / max(1-t, tau)
              v_true = x - epsilon

        Args:
            model: Network that predicts x1 from (z_t, t)
            x_start: Clean data x [B, C, J, T]
            model_kwargs: Conditioning dict
            noise: Optional noise tensor

        Returns:
            Dict with 'loss', 'v_mse', 'x_mse' (for monitoring)
        """
        if model_kwargs is None:
            model_kwargs = {}

        mask = model_kwargs.get('y', {}).get('mask', None)
        if mask is None:
            mask = torch.ones(x_start.shape[0], 1, 1, x_start.shape[-1],
                            device=x_start.device, dtype=x_start.dtype)

        B = x_start.shape[0]
        device = x_start.device
        dtype = x_start.dtype

        if noise is None:
            noise = torch.randn_like(x_start)

        # Sample time: use uniform if ablation flag set, otherwise logit-normal
        if self.use_uniform_time:
            t = self.sample_time_uniform(B, device, dtype)
        else:
            # Default JiT: logit-normal to avoid t near 1
            t = self.sample_time_logit_normal(B, device, dtype)

        t_expanded = t[:, None, None, None]

        # OT interpolation: z_t = t * x + (1 - t) * epsilon
        z_t = self.get_z_t(x_start, noise, t_expanded)

        # True velocity: v = x - epsilon (constant along OT path)
        v_true = x_start - noise

        # Pass x_start to model for pose conditioning (v6 uses this for mask-based inpainting)
        if 'y' in model_kwargs:
            model_kwargs['y']['x_start'] = x_start

        # Model predicts x1 (clean data)
        x1_pred = model(z_t, t, **model_kwargs)

        # Derive velocity WITH clipping (JiT Trick 1)
        v_pred = self.get_velocity_for_training(x1_pred, z_t, t_expanded)

        # JiT loss: v-space MSE with optional trajectory weighting
        if self.traj_extra_weight > 1.0:
            weights = self._get_traj_weights(v_pred, model_kwargs)
            v_mse = self.masked_l2_weighted(v_pred, v_true, mask, weights)
        else:
            v_mse = self.masked_l2(v_pred, v_true, mask)

        # Also compute x-space MSE for monitoring (not used in loss)
        x_mse = self.masked_l2(x1_pred, x_start, mask)

        return {
            'loss': v_mse,
            'v_mse': v_mse,
            'x_mse': x_mse,  # For monitoring only
            'rot_mse': v_mse,  # Alias for compatibility
        }

    def training_losses_with_velocity_reg(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        model_kwargs: Optional[dict] = None,
        noise: Optional[torch.Tensor] = None,
        lambda_vel: float = 0.1,
        use_logit_normal_time: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """JiT loss with additional temporal smoothness regularization.

        Adds a term that penalizes frame-to-frame velocity inconsistency
        in the predicted motion.

        Args:
            model: Network that predicts x1
            x_start: Clean data x [B, C, J, T]
            model_kwargs: Conditioning dict
            noise: Optional noise tensor
            lambda_vel: Weight for temporal velocity loss
            use_logit_normal_time: Use logit-normal time sampling

        Returns:
            Dict with loss terms
        """
        if model_kwargs is None:
            model_kwargs = {}

        mask = model_kwargs.get('y', {}).get('mask', None)
        if mask is None:
            mask = torch.ones(x_start.shape[0], 1, 1, x_start.shape[-1],
                            device=x_start.device, dtype=x_start.dtype)

        B = x_start.shape[0]
        device = x_start.device
        dtype = x_start.dtype

        if noise is None:
            noise = torch.randn_like(x_start)

        # Sample time
        if use_logit_normal_time:
            t = self.sample_time_logit_normal(B, device, dtype)
        else:
            t = self.sample_time_uniform(B, device, dtype)

        t_expanded = t[:, None, None, None]

        # OT interpolation
        z_t = self.get_z_t(x_start, noise, t_expanded)

        # True velocity
        v_true = x_start - noise

        # Model predicts x1
        x1_pred = model(z_t, t, **model_kwargs)

        # Derive velocity with clipping
        v_pred = self.get_velocity_for_training(x1_pred, z_t, t_expanded)

        # Main JiT loss
        v_mse = self.masked_l2(v_pred, v_true, mask)

        terms = {
            'v_mse': v_mse,
            'x_mse': self.masked_l2(x1_pred, x_start, mask),
        }

        # Temporal velocity regularization
        if lambda_vel > 0.0:
            # Frame-to-frame velocity in predicted motion
            target_temporal_vel = x_start[..., 1:] - x_start[..., :-1]
            pred_temporal_vel = x1_pred[..., 1:] - x1_pred[..., :-1]
            temporal_vel_mse = self.masked_l2(
                pred_temporal_vel, target_temporal_vel, mask[..., 1:]
            )
            terms['temporal_vel_mse'] = temporal_vel_mse
            terms['loss'] = v_mse + lambda_vel * temporal_vel_mse
        else:
            terms['loss'] = v_mse

        terms['rot_mse'] = terms['loss']  # Alias for compatibility

        return terms

    @torch.no_grad()
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: tuple,
        noise: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        progress: bool = False,
        cond_fn=None,
        use_guidance: bool = False,
    ) -> torch.Tensor:
        """Generate samples using Euler integration WITHOUT clipping.

        Critical: No clipping during sampling! This is the key to removing jitter.

        Args:
            model: Network that predicts x1
            shape: Output shape (B, C, J, T)
            noise: Optional initial noise
            model_kwargs: Conditioning dict
            device: Target device
            progress: Show progress bar
            cond_fn: Optional conditioning function
            use_guidance: Use classifier-free guidance

        Returns:
            Generated samples [B, C, J, T]
        """
        if device is None:
            device = next(model.parameters()).device
        if model_kwargs is None:
            model_kwargs = {}

        # Initialize from pure noise
        if noise is None:
            z = torch.randn(*shape, device=device)
        else:
            z = noise.to(device)

        B = z.shape[0]
        dt = 1.0 / self.num_sampling_steps

        iterator = range(self.num_sampling_steps)
        if progress:
            iterator = tqdm(iterator, desc="SmoothFlow Sampling")

        # Euler integration from t=0 (noise) to t=1 (data)
        for i in iterator:
            t_val = i / self.num_sampling_steps
            t = torch.ones(B, device=device) * t_val
            t_expanded = t[:, None, None, None]

            # Model predicts x1 (clean data)
            if use_guidance and self.guidance_scale != 1.0:
                x1_pred = self._guided_prediction(model, z, t, model_kwargs)
            else:
                x1_pred = model(z, t, **model_kwargs)

            # Derive velocity WITHOUT clipping (critical for jitter-free results)
            v = self.get_velocity_for_sampling(x1_pred, z, t_expanded)

            # Euler step
            z = z + v * dt

        return z

    @torch.no_grad()
    def p_sample_loop_heun(
        self,
        model: nn.Module,
        shape: tuple,
        noise: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        progress: bool = False,
        use_guidance: bool = False,
    ) -> torch.Tensor:
        """Generate samples using Heun's method (2nd order) for better accuracy.

        Uses Heun's method for all steps except the last one (Euler).
        This matches the JiT blog's experimental setup (ACMDM-JiT myheun2).
        Supports inpainting via model_kwargs['y']['inpainted_motion'] and
        model_kwargs['y']['inpainting_mask'].

        Args:
            model: Network that predicts x1
            shape: Output shape (B, C, J, T)
            noise: Optional initial noise
            model_kwargs: Conditioning dict (may contain inpainting params)
            device: Target device
            progress: Show progress bar
            use_guidance: Use classifier-free guidance

        Returns:
            Generated samples [B, C, J, T]
        """
        if device is None:
            device = next(model.parameters()).device
        if model_kwargs is None:
            model_kwargs = {}

        if noise is None:
            z = torch.randn(*shape, device=device)
        else:
            z = noise.to(device)

        B = z.shape[0]
        N = self.num_sampling_steps
        dt = 1.0 / N

        # Check for inpainting parameters
        y = model_kwargs.get('y', {})
        inpainted_motion = y.get('inpainted_motion', None)
        inpainting_mask = y.get('inpainting_mask', None)
        impute_until = y.get('impute_until', 0.0)

        # Second stage inpainting (for 2-stage sampling)
        inpainted_motion_s2 = y.get('inpainted_motion_second_stage', None)
        inpainting_mask_s2 = y.get('inpainting_mask_second_stage', None)
        impute_until_s2 = y.get('impute_until_second_stage', 0.0)

        # Check if inpainting is enabled via flag (default: False)
        # If do_inpainting flag is False, inpainted_motion is only passed as condition to model
        inpainting_enabled = y.get('do_inpainting', False)
        do_inpainting = inpainting_enabled and inpainted_motion is not None and inpainting_mask is not None

        # Check if inpainted_motion is in pose space (needs transformation) or normalized space (use directly)
        # - Stage 1: inpaint_traj_p2p is already in normalized space -> inpainted_in_pose_space = False
        # - Stage 2: cur_motions_grasp_pose_space is in pose space -> inpainted_in_pose_space = True
        inpainted_in_pose_space = y.get('inpainted_in_pose_space', False)

        # DEBUG: Print inpainting setup
        print(f"[DEBUG SmoothFlow] do_inpainting: {do_inpainting}, inpainting_enabled: {inpainting_enabled}")
        print(f"[DEBUG SmoothFlow] inpainted_in_pose_space: {inpainted_in_pose_space}")
        print(f"[DEBUG SmoothFlow] impute_until: {impute_until}")
        print(f"[DEBUG SmoothFlow] has transform_fn: {hasattr(self, 'data_transform_fn') and self.data_transform_fn is not None}")
        if inpainted_motion is not None:
            print(f"[DEBUG SmoothFlow] inpainted_motion shape: {inpainted_motion.shape}, mask shape: {inpainting_mask.shape}")
            print(f"[DEBUG SmoothFlow] mask True count: {inpainting_mask.sum().item()}, total: {inpainting_mask.numel()}")

        # Pre-sample fixed noise for consistent inpainting trajectory
        if do_inpainting:
            inpaint_noise = torch.randn_like(inpainted_motion)
            if inpainted_motion_s2 is not None:
                inpaint_noise_s2 = torch.randn_like(inpainted_motion_s2)
            else:
                inpaint_noise_s2 = None

        # Helper to get inpaint params
        # Time convention: t in [0, 1], t=0 is noise, t=1 is data
        # DDPM applies inpainting EARLY (when t >= 100 out of 1000, i.e., first 90%) and stops near clean data
        # For Flow Matching: apply when t <= 0.9 (first 90%), stop when t > 0.9 (last 10%)
        def get_inpaint_params(t_val):
            if not do_inpainting:
                return None, None, None
            # Check second stage (applies in middle phase, between first stage and no-inpainting)
            if inpainted_motion_s2 is not None and impute_until < t_val <= impute_until_s2:
                mask = inpainting_mask_s2 if inpainting_mask_s2 is not None else inpainting_mask
                noise = inpaint_noise_s2 if inpaint_noise_s2 is not None else inpaint_noise
                return inpainted_motion_s2, mask, noise
            # First stage: apply inpainting early in sampling (t <= threshold)
            elif t_val <= impute_until:
                return inpainted_motion, inpainting_mask, inpaint_noise
            return None, None, None

        def apply_inpainting(z_curr, next_t_val, step_idx):
            """Apply inpainting to z_curr at next_t_val.

            Following DDPM approach: do inpainting in normalized space.
            - If inpainted_motion is in pose space, transform to normalized first
            - Then inpaint directly in normalized space
            """
            target, mask, fixed_noise = get_inpaint_params(next_t_val)

            # DEBUG: Print on first and last steps
            if step_idx == 0 or step_idx == N - 1:
                print(f"[DEBUG SmoothFlow] Step {step_idx}, next_t_val: {next_t_val:.3f}, target is None: {target is None}")

            if target is None:
                return z_curr

            # Check if inpainted_motion is in pose space and needs transformation
            # inpainted_in_pose_space=True means target is in pose space (Stage 2)
            # inpainted_in_pose_space=False means target is already in normalized space (Stage 1)
            inpainted_in_pose_space = y.get('inpainted_in_pose_space', False)

            if inpainted_in_pose_space and hasattr(self, 'data_transform_fn') and self.data_transform_fn is not None:
                # Transform target from pose space to normalized space
                target_normalized = self.data_transform_fn(
                    target.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                # NOTE: Do NOT transform noise! Noise should remain standard Gaussian.
                # The OT path z_t = t * x1 + (1-t) * noise expects x1 in normalized space
                # and noise as standard Gaussian.
            else:
                # Target is already in normalized space
                target_normalized = target

            # Use the original fixed_noise (standard Gaussian) - do NOT transform it
            noise_for_inpaint = fixed_noise

            next_t_expanded = torch.ones(B, 1, 1, 1, device=device) * next_t_val
            # Compute noised target in normalized space: z_t = t * x1 + (1-t) * noise
            inpainted_z_next = self.get_z_t(target_normalized, noise_for_inpaint, next_t_expanded)

            # Inpaint directly in normalized space (like DDPM)
            z_curr = z_curr * (~mask) + inpainted_z_next * mask

            # DEBUG: Verify inpainting worked at this step
            if step_idx == N - 2:
                diff_at_step = (z_curr[mask] - inpainted_z_next[mask]).abs()
                print(f"[DEBUG SmoothFlow] Step {step_idx} inpaint check - max diff: {diff_at_step.max().item():.6f}")

            return z_curr

        iterator = range(N)
        if progress:
            iterator = tqdm(iterator, desc="SmoothFlow Heun Sampling")

        for i in iterator:
            t_val = i / N
            t = torch.ones(B, device=device) * t_val
            t_expanded = t[:, None, None, None]

            # First evaluation (with optional CFG)
            if use_guidance and self.guidance_scale != 1.0:
                x1_pred = self._guided_prediction(model, z, t, model_kwargs)
            else:
                x1_pred = model(z, t, **model_kwargs)
            v1 = self.get_velocity_for_sampling(x1_pred, z, t_expanded)

            if i < N - 1:
                # Heun's method: use midpoint
                z_mid = z + v1 * dt
                t_next = torch.ones(B, device=device) * (i + 1) / N
                t_next_expanded = t_next[:, None, None, None]

                # Second evaluation (with optional CFG)
                if use_guidance and self.guidance_scale != 1.0:
                    x1_pred_next = self._guided_prediction(model, z_mid, t_next, model_kwargs)
                else:
                    x1_pred_next = model(z_mid, t_next, **model_kwargs)
                v2 = self.get_velocity_for_sampling(x1_pred_next, z_mid, t_next_expanded)

                # Average velocity
                v = (v1 + v2) / 2
            else:
                # Last step: simple Euler
                v = v1

            z = z + v * dt

            # Apply inpainting AFTER step (like DDPM/FlowMatching)
            if do_inpainting:
                next_t_val = (i + 1) / N
                z = apply_inpainting(z, next_t_val, i)

        # DEBUG: Verify inpainting consistency at the end of sampling
        if do_inpainting and inpainted_motion is not None:
            # Check if inpainted_motion is in pose space
            inpainted_in_pose_space = y.get('inpainted_in_pose_space', False)

            if inpainted_in_pose_space and hasattr(self, 'data_transform_fn') and self.data_transform_fn is not None:
                # Transform target from pose to normalized space for comparison
                target_normalized = self.data_transform_fn(
                    inpainted_motion.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            else:
                # Target is already in normalized space
                target_normalized = inpainted_motion

            # Compare in normalized space
            z_masked = z[inpainting_mask]
            target_masked = target_normalized[inpainting_mask]

            diff = (z_masked - target_masked).abs()
            max_diff = diff.max().item()
            mean_diff = diff.mean().item()

            print(f"[DEBUG SmoothFlow Inpainting] Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}")
            if max_diff > 0.01:
                print(f"[WARNING SmoothFlow] Inpainting mismatch! Max diff {max_diff:.6f} > 0.01")
                print(f"  z_masked sample: {z_masked[:5].tolist()}")
                print(f"  target_masked sample: {target_masked[:5].tolist()}")

        return z

    def _guided_prediction(
        self,
        model: nn.Module,
        z_t: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: dict,
    ) -> torch.Tensor:
        """Apply classifier-free guidance.

        G(z_t, t, c) = x_uncond + s * (x_cond - x_uncond)

        Args:
            model: Network that predicts x1
            z_t: Current noisy state
            t: Time values
            model_kwargs: Conditioning dict

        Returns:
            Guided x1 prediction
        """
        # Unconditional prediction
        uncond_kwargs = model_kwargs.copy()
        if 'y' in uncond_kwargs:
            uncond_y = uncond_kwargs['y'].copy()
            if 'text' in uncond_y:
                uncond_y['text'] = [''] * len(uncond_y['text'])
            if 'uncond' in uncond_y:
                uncond_y['uncond'] = True
            uncond_kwargs['y'] = uncond_y

        x1_uncond = model(z_t, t, **uncond_kwargs)
        x1_cond = model(z_t, t, **model_kwargs)

        # Guided prediction
        x1_guided = x1_uncond + self.guidance_scale * (x1_cond - x1_uncond)
        return x1_guided

    @torch.no_grad()
    def p_sample_loop_with_inpainting(
        self,
        model: nn.Module,
        shape: tuple,
        inpainting_mask: torch.Tensor,
        inpainted_motion: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        progress: bool = False,
        edit_till: float = 1.0,
    ) -> torch.Tensor:
        """Generate samples with inpainting support.

        Args:
            model: Network that predicts x1
            shape: Output shape
            inpainting_mask: Mask for regions to keep (True = keep original)
            inpainted_motion: Motion to inpaint
            noise: Optional initial noise
            model_kwargs: Conditioning dict
            device: Target device
            progress: Show progress bar
            edit_till: Fraction of steps to apply inpainting (0-1)

        Returns:
            Generated samples with inpainting
        """
        if device is None:
            device = next(model.parameters()).device
        if model_kwargs is None:
            model_kwargs = {}

        if noise is None:
            z = torch.randn(*shape, device=device)
        else:
            z = noise.to(device)

        inpainting_mask = inpainting_mask.to(device)
        inpainted_motion = inpainted_motion.to(device)

        B = z.shape[0]
        N = self.num_sampling_steps
        dt = 1.0 / N

        iterator = range(N)
        if progress:
            iterator = tqdm(iterator, desc="SmoothFlow Inpainting")

        for i in iterator:
            t_val = i / N
            t = torch.ones(B, device=device) * t_val
            t_expanded = t[:, None, None, None]

            # Replace masked regions with interpolated inpainted motion
            if t_val <= edit_till:
                inpainted_at_t = self.get_z_t(inpainted_motion, z, t_expanded)
                z = z * (~inpainting_mask) + inpainted_at_t * inpainting_mask

            # Model predicts x1
            x1_pred = model(z, t, **model_kwargs)

            # Velocity WITHOUT clipping
            v = self.get_velocity_for_sampling(x1_pred, z, t_expanded)

            z = z + v * dt

        return z

    @torch.no_grad()
    def p_sample_loop_with_ode(
        self,
        model: nn.Module,
        shape: tuple,
        noise: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        rtol: float = 1e-5,
        atol: float = 1e-5,
    ) -> torch.Tensor:
        """Generate samples using adaptive ODE solver (dopri5).

        Args:
            model: Network that predicts x1
            shape: Output shape
            noise: Optional initial noise
            model_kwargs: Conditioning dict
            device: Target device
            rtol: Relative tolerance
            atol: Absolute tolerance

        Returns:
            Generated samples
        """
        try:
            from torchdiffeq import odeint_adjoint as odeint
        except ImportError:
            print("torchdiffeq not installed, using Euler sampling")
            return self.p_sample_loop(model, shape, noise, model_kwargs, device)

        if device is None:
            device = next(model.parameters()).device
        if model_kwargs is None:
            model_kwargs = {}

        if noise is None:
            z = torch.randn(*shape, device=device)
        else:
            z = noise.to(device)

        def func(t_scalar, z):
            t_batch = t_scalar.expand(z.shape[0])
            t_expanded = t_batch[:, None, None, None]

            x1_pred = model(z, t_batch, **model_kwargs)
            # NO clipping during sampling
            v = self.get_velocity_for_sampling(x1_pred, z, t_expanded)
            return v

        result = odeint(
            func, z,
            torch.tensor([0.0, 1.0], device=device, dtype=z.dtype),
            rtol=rtol, atol=atol,
            method='dopri5',
            adjoint_params=(),
        )

        return result[-1]

    @torch.no_grad()
    def estimate_x1(
        self,
        model: nn.Module,
        z_t: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: Optional[dict] = None,
    ) -> torch.Tensor:
        """Estimate clean data x1 from noisy z_t.

        Args:
            model: Network that predicts x1
            z_t: Noisy data at time t
            t: Time values
            model_kwargs: Conditioning dict

        Returns:
            Estimated x1
        """
        if model_kwargs is None:
            model_kwargs = {}
        return model(z_t, t, **model_kwargs)


def create_smoothflow(
    num_sampling_steps: int = 50,  # 50 steps to match ACMDM-JiT
    sigma_min: float = 0.0,
    clip_tau: float = 0.05,
    time_mu: float = -0.8,
    time_sigma: float = 0.8,
    guidance_scale: float = 2.5,
    # Ablation flags
    use_uniform_time: bool = False,
    same_clip_for_sample: bool = False,
    traj_extra_weight: float = 1.0,
    drop_redundant: bool = False,
) -> SmoothFlow:
    """Create SmoothFlow instance with JiT-style settings.

    Args:
        num_sampling_steps: Number of Heun steps (default: 50, matches ACMDM-JiT)
        sigma_min: Minimum noise level (default: 0.0)
        clip_tau: Clipping threshold for training (default: 0.05, from JiT)
        time_mu: Mean for logit-normal time sampling (default: -0.8, from JiT)
        time_sigma: Std for logit-normal time sampling (default: 0.8, from JiT)
        guidance_scale: CFG scale (default: 2.5)
        use_uniform_time: Use uniform time sampling (ablation)
        same_clip_for_sample: Use same clipping at sampling (ablation)
        traj_extra_weight: Trajectory weighting (ablation)
        drop_redundant: For trajectory weighting indices

    Returns:
        SmoothFlow instance
    """
    return SmoothFlow(
        num_sampling_steps=num_sampling_steps,
        sigma_min=sigma_min,
        clip_tau=clip_tau,
        time_mu=time_mu,
        time_sigma=time_sigma,
        guidance_scale=guidance_scale,
        use_uniform_time=use_uniform_time,
        same_clip_for_sample=same_clip_for_sample,
        traj_extra_weight=traj_extra_weight,
        drop_redundant=drop_redundant,
    )
