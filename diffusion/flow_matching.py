"""Flow Matching for DiffH2O (x1-prediction variant)

Implements target-predictive flow matching where the model predicts clean data x1.
Based on FlowMotion approach for jitter-reduced motion generation.

Flow Matching uses straight-line interpolation between noise (x0) and data (x1):
    x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0,  where t ~ U(0, 1)

The model learns to predict the clean target x1 directly.
Velocity is derived during sampling:
    v = (x1 - (1 - sigma_min) * x_t) / (1 - (1 - sigma_min) * t)

Time convention:
    - t in [0, 1] where t=0 is pure noise, t=1 is clean data
    - Sampling integrates from t=0 to t=1

Loss components (matching DiffH2O DDPM):
    - Trajectory weighting (traj_extra_weight): Extra weight for hand/object positions
    - Velocity loss (lambda_vel): Penalizes frame-to-frame velocity inconsistency
"""

from typing import Optional, Dict

import torch
import torch.nn as nn
from tqdm import tqdm

from diffusion.nn import sum_flat


class FlowMatching:
    """Flow Matching with x1-prediction (target-predictive approach).

    Instead of predicting velocity, the model directly predicts the clean target x1.
    The velocity is then derived from the prediction during sampling.

    Args:
        num_sampling_steps: Number of Euler steps for sampling
        sigma_min: Minimum noise level for numerical stability
        traj_extra_weight: Extra weight for trajectory features (hand/object positions)
        drop_redundant: Whether using drop_redundant representation (81D vs 117D)
        lambda_vel: Weight for velocity consistency loss
    """

    def __init__(
        self,
        num_sampling_steps: int = 50,
        sigma_min: float = 0.0,
        traj_extra_weight: float = 1.0,
        drop_redundant: bool = False,
        lambda_vel: float = 0.0,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.sigma_min = sigma_min
        self.traj_extra_weight = traj_extra_weight
        self.drop_redundant = drop_redundant
        self.lambda_vel = lambda_vel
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
        time_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute weighted masked L2 loss (matching DiffH2O DDPM).

        Args:
            a: Target tensor [bs, J, Jdim, seqlen]
            b: Prediction tensor [bs, J, Jdim, seqlen]
            mask: Mask tensor [bs, 1, 1, seqlen]
            weights: Feature weights [bs, J, Jdim, 1]
            time_weights: Time weights [bs, J, Jdim, seqlen] (optional)

        Returns:
            Weighted masked MSE loss
        """
        loss = self.l2_loss(a, b)

        # Normalize weights (matching DDPM behavior)
        weights = weights / weights.sum(dim=[1, 2], keepdims=True)
        loss = loss * weights  # [bs, J, Jdim, seqlen]

        # Apply time weights if provided
        if time_weights is not None:
            loss = loss * time_weights

        loss = sum_flat(loss * mask.float())

        # Average over the length
        non_zero_elements = sum_flat(mask)
        non_zero_elements = torch.clamp(non_zero_elements, min=1.0)
        return loss / non_zero_elements

    def _get_traj_weights(
        self,
        target: torch.Tensor,
        model_kwargs: Optional[Dict] = None,
    ) -> torch.Tensor:
        """Get trajectory weights for hand/object position features.

        Matches DiffH2O DDPM weighting scheme:
        - Standard (117D): weight positions at [:3], [63:66], [-15:-6]
        - Drop redundant (81D): weight positions at [:6], [-9:]

        Args:
            target: Target tensor [bs, njoints, nfeats, seqlen]
            model_kwargs: Model kwargs (to check for motion_target)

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

        # Weight squared because applied outside squared loss
        w2 = self.traj_extra_weight ** 2

        # Check if using motion_target (drop_redundant mode with different indexing)
        has_motion_target = (
            model_kwargs is not None and
            'y' in model_kwargs and
            'motion_target' in model_kwargs['y']
        )

        if has_motion_target or self.drop_redundant:
            # Drop redundant mode (81D representation)
            weights[:, :6] *= w2       # Left hand position + rotation
            weights[:, -9:] *= w2      # Object position + rotation
        else:
            # Standard mode (117D representation)
            weights[:, :3] *= w2       # Left hand position
            weights[:, 63:66] *= w2    # Right hand position
            weights[:, -15:-6] *= w2   # Object position

        return weights

    def get_x_t(
        self,
        x_start: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute x_t using OT interpolation.

        x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0

        Args:
            x_start: Clean data x1 [B, C, J, T]
            noise: Noise x0 [B, C, J, T]
            t: Time values [B] or [B, 1, 1, 1]

        Returns:
            Interpolated x_t
        """
        if t.dim() == 1:
            t = t[:, None, None, None]

        x_t = t * x_start + (1 - (1 - self.sigma_min) * t) * noise
        return x_t

    def get_velocity_from_x1(
        self,
        x1_pred: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Derive velocity from predicted x1.

        Conditional vector field:
            v = (x1 - (1 - sigma_min) * x_t) / (1 - (1 - sigma_min) * t)

        Args:
            x1_pred: Predicted clean data [B, C, J, T]
            x_t: Current state [B, C, J, T]
            t: Time values [B] or [B, 1, 1, 1]

        Returns:
            Velocity field v_t
        """
        if t.dim() == 1:
            t = t[:, None, None, None]

        # Avoid division by zero at t=1
        denom = 1 - (1 - self.sigma_min) * t
        denom = torch.clamp(denom, min=1e-6)

        v_t = (x1_pred - (1 - self.sigma_min) * x_t) / denom
        return v_t

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        model_kwargs: Optional[dict] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute flow matching training loss with x1-prediction.

        Model predicts clean data x1 directly. Loss is computed in x1 space.

        Matches DiffH2O DDPM loss components:
        - Trajectory weighting for hand/object positions
        - Optional velocity consistency loss

        Args:
            model: Target predictor model (predicts x1)
            x_start: Clean data [B, C, J, T]
            model_kwargs: Conditioning dict
            noise: Optional noise tensor

        Returns:
            Dict with 'loss', 'rot_mse', and optionally 'vel_mse'
        """
        if model_kwargs is None:
            model_kwargs = {}

        mask = model_kwargs.get('y', {}).get('mask', None)
        if mask is None:
            mask = torch.ones(x_start.shape[0], 1, 1, x_start.shape[-1],
                            device=x_start.device, dtype=x_start.dtype)

        B = x_start.shape[0]
        device = x_start.device

        if noise is None:
            noise = torch.randn_like(x_start)

        # Sample t ~ U(0, 1)
        t = torch.rand(B, device=device, dtype=x_start.dtype)
        t_expanded = t[:, None, None, None]

        # OT interpolation: x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0
        x_t = self.get_x_t(x_start, noise, t_expanded)

        # Target is the clean data x1 (NOT velocity!)
        target = x_start

        # Pass x_start to model for pose conditioning (v6 uses this for mask-based inpainting)
        if 'y' in model_kwargs:
            model_kwargs['y']['x_start'] = x_start

        # Model prediction (predicts x1)
        model_output = model(x_t, t, **model_kwargs)

        # Handle tuple output from v12 (with TMR alignment loss)
        tmr_loss_dict = None
        if isinstance(model_output, tuple):
            # Check if last element is a dict (TMR loss)
            if len(model_output) >= 2 and isinstance(model_output[-1], dict):
                if len(model_output) == 2:
                    model_output, tmr_loss_dict = model_output
                elif len(model_output) == 3:
                    # two_head model with TMR
                    model_output, output2, tmr_loss_dict = model_output
            else:
                # two_head model without TMR
                model_output = model_output[0]

        # Get trajectory weights (for hand/object positions)
        weights = self._get_traj_weights(target, model_kwargs)

        # Time weights (matching DDPM behavior)
        time_weights = torch.ones(
            *target.shape,
            device=target.device,
            dtype=target.dtype
        )

        terms = {}

        # Primary loss: ||model(x_t, t) - x1||^2 with trajectory weighting
        terms["rot_mse"] = self.masked_l2_weighted(
            target, model_output, mask, weights, time_weights
        )

        # Velocity consistency loss (temporal smoothness)
        if self.lambda_vel > 0.0:
            target_vel = x_start[..., 1:] - x_start[..., :-1]
            model_output_vel = model_output[..., 1:] - model_output[..., :-1]
            terms["vel_mse"] = self.masked_l2(
                target_vel,
                model_output_vel,
                mask[:, :, :, 1:],
            )

        # Total loss
        terms["loss"] = terms["rot_mse"] + self.lambda_vel * terms.get("vel_mse", 0.0)

        # Add TMR alignment loss (v12)
        if tmr_loss_dict is not None:
            terms["tmr_loss"] = tmr_loss_dict.get("tmr_loss", 0.0)
            terms["tmr_acc_t2m"] = tmr_loss_dict.get("acc_t2m", 0.0)
            terms["tmr_acc_m2t"] = tmr_loss_dict.get("acc_m2t", 0.0)
            # tmr_loss already has weight applied in model
            terms["loss"] = terms["loss"] + terms["tmr_loss"]

        return terms

    def p_sample_loop(
        self,
        model: nn.Module,
        shape: tuple,
        noise: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        progress: bool = False,
        cond_fn=None,
    ) -> torch.Tensor:
        """Generate samples using Euler integration.

        The model predicts x1, then velocity is derived for integration.
        Supports inpainting via model_kwargs['y']['inpainted_motion'] and
        model_kwargs['y']['inpainting_mask'].

        Args:
            model: Target predictor (predicts x1)
            shape: Output shape (B, C, J, T)
            noise: Optional initial noise
            model_kwargs: Conditioning (may contain inpainting params)
            device: Target device
            progress: Show progress bar
            cond_fn: Optional conditioning function for classifier guidance

        Returns:
            Generated samples [B, C, J, T]
        """
        # Use gradient context only when guidance is needed
        use_guidance = cond_fn is not None

        if device is None:
            device = next(model.parameters()).device
        if model_kwargs is None:
            model_kwargs = {}

        # Initialize from noise
        with torch.no_grad():
            if noise is None:
                x = torch.randn(*shape, device=device)
            else:
                x = noise.to(device)

        B = x.shape[0]
        dt = 1.0 / self.num_sampling_steps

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
        print(f"[DEBUG FlowMatching] do_inpainting: {do_inpainting}, inpainting_enabled: {inpainting_enabled}")
        print(f"[DEBUG FlowMatching] inpainted_in_pose_space: {inpainted_in_pose_space}")
        print(f"[DEBUG FlowMatching] impute_until: {impute_until}")
        print(f"[DEBUG FlowMatching] has transform_fn: {hasattr(self, 'data_transform_fn') and self.data_transform_fn is not None}")
        if inpainted_motion is not None:
            print(f"[DEBUG FlowMatching] inpainted_motion shape: {inpainted_motion.shape}, mask shape: {inpainting_mask.shape}")
            print(f"[DEBUG FlowMatching] mask True count: {inpainting_mask.sum().item()}, total: {inpainting_mask.numel()}")

        # Pre-sample fixed noise for consistent inpainting trajectory
        if do_inpainting:
            inpaint_noise = torch.randn_like(inpainted_motion)
            if inpainted_motion_s2 is not None:
                inpaint_noise_s2 = torch.randn_like(inpainted_motion_s2)
            else:
                inpaint_noise_s2 = None

        N = self.num_sampling_steps
        iterator = range(N)
        if progress:
            iterator = tqdm(iterator, desc="Flow Matching Sampling")

        # Helper to get inpaint params
        # Time convention: t in [0, 1], t=0 is noise, t=1 is data
        # Inpainting should be active early (small t) and stop near data (large t)
        # impute_until = 0.9 means: apply inpainting when t <= 0.9, stop when t > 0.9
        # impute_until_s2 = 0.98 means: apply second stage when 0.9 < t <= 0.98
        def get_inpaint_params(t_val):
            if not do_inpainting:
                return None, None, None
            # Check second stage first (higher threshold, finer inpainting near data)
            if inpainted_motion_s2 is not None and impute_until < t_val <= impute_until_s2:
                mask = inpainting_mask_s2 if inpainting_mask_s2 is not None else inpainting_mask
                noise = inpaint_noise_s2 if inpaint_noise_s2 is not None else inpaint_noise
                return inpainted_motion_s2, mask, noise
            # First stage: coarse inpainting early in sampling
            elif t_val <= impute_until:
                return inpainted_motion, inpainting_mask, inpaint_noise
            return None, None, None

        def apply_inpainting(x_curr, next_t_val, step_idx):
            """Apply inpainting to x_curr at next_t_val.

            Following SmoothFlow approach: do inpainting in normalized space.
            - If inpainted_motion is in pose space, transform to normalized first
            - Then inpaint directly in normalized space
            """
            target, mask, fixed_noise = get_inpaint_params(next_t_val)

            # DEBUG: Print on first and last steps
            if step_idx == 0 or step_idx == N - 1:
                print(f"[DEBUG FlowMatching] Step {step_idx}, next_t_val: {next_t_val:.3f}, target is None: {target is None}")

            if target is None:
                return x_curr

            # Check if inpainted_motion is in pose space and needs transformation
            # inpainted_in_pose_space=True means target is in pose space (Stage 2)
            # inpainted_in_pose_space=False means target is already in normalized space (Stage 1)
            if inpainted_in_pose_space and hasattr(self, 'data_transform_fn') and self.data_transform_fn is not None:
                # Transform target from pose space to normalized space
                target_normalized = self.data_transform_fn(
                    target.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                # NOTE: Do NOT transform noise! Noise should remain standard Gaussian.
                # The OT path x_t = t * x1 + (1-t) * noise expects x1 in normalized space
                # and noise as standard Gaussian.
            else:
                # Target is already in normalized space
                target_normalized = target

            # Use the original fixed_noise (standard Gaussian) - do NOT transform it
            noise_for_inpaint = fixed_noise

            next_t_expanded = torch.ones(B, 1, 1, 1, device=device) * next_t_val
            # Compute noised target in normalized space: x_t = t * x1 + (1-t) * noise
            inpainted_x_next = self.get_x_t(target_normalized, noise_for_inpaint, next_t_expanded)

            # Inpaint directly in normalized space
            x_curr = x_curr * (~mask) + inpainted_x_next * mask

            # DEBUG: Verify inpainting worked at this step
            if step_idx == N - 2:
                diff_at_step = (x_curr[mask] - inpainted_x_next[mask]).abs()
                print(f"[DEBUG FlowMatching] Step {step_idx} inpaint check - max diff: {diff_at_step.max().item():.6f}")

            return x_curr

        # Euler integration from t=0 (noise) to t=1 (data)
        for i in iterator:
            t_val = i / N
            t = torch.ones(B, device=device) * t_val
            t_expanded = t[:, None, None, None]

            # Model forward (no grad needed for model itself)
            with torch.no_grad():
                x1_pred = model(x, t, **model_kwargs)
                v = self.get_velocity_from_x1(x1_pred, x, t_expanded)

            # Apply classifier guidance if provided
            if use_guidance:
                # Enable grad for x to compute guidance gradient
                x = x.detach().requires_grad_(True)
                with torch.enable_grad():
                    grad = cond_fn(x, t, y=y)
                if grad is not None:
                    # Time-dependent scaling: reduce guidance as we approach clean data (t->1)
                    # At t=0 (noise): full guidance, at t=1 (data): no guidance
                    # This matches the intuition that we need more guidance early in sampling
                    guidance_scale = (1.0 - t_val)

                    # DEBUG: Print gradient statistics
                    grad_norm = grad.norm().item()
                    grad_max = grad.abs().max().item()
                    if i == 0 or i == N // 2 or i == N - 1:
                        print(f"[DEBUG Guidance] Step {i}, t={t_val:.3f}, scale={guidance_scale:.3f}, "
                              f"grad_norm={grad_norm:.4f}, grad_max={grad_max:.4f}")

                    # Clip gradient to prevent numerical instability
                    grad = torch.clamp(grad, -1.0, 1.0)
                    v = v + grad.detach() * guidance_scale
                x = x.detach()

            # Euler step
            x = x + v * dt

            # Apply inpainting AFTER Euler step to enforce constraint (like SmoothFlow)
            if do_inpainting:
                next_t_val = (i + 1) / N
                x = apply_inpainting(x, next_t_val, i)

        # DEBUG: Verify inpainting consistency at the end of sampling
        if do_inpainting and inpainted_motion is not None:
            # Check if inpainted_motion is in pose space
            if inpainted_in_pose_space and hasattr(self, 'data_transform_fn') and self.data_transform_fn is not None:
                # Transform target from pose to normalized space for comparison
                target_normalized = self.data_transform_fn(
                    inpainted_motion.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            else:
                # Target is already in normalized space
                target_normalized = inpainted_motion

            # Compare in normalized space
            x_masked = x[inpainting_mask]
            target_masked = target_normalized[inpainting_mask]

            diff = (x_masked - target_masked).abs()
            max_diff = diff.max().item()
            mean_diff = diff.mean().item()

            print(f"[DEBUG FlowMatching Inpainting] Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}")
            if max_diff > 0.01:
                print(f"[WARNING FlowMatching] Inpainting mismatch! Max diff {max_diff:.6f} > 0.01")
                print(f"  x_masked sample: {x_masked[:5].tolist()}")
                print(f"  target_masked sample: {target_masked[:5].tolist()}")

        return x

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
            model: Target predictor (predicts x1)
            shape: Output shape
            noise: Optional initial noise
            model_kwargs: Conditioning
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
            x = torch.randn(*shape, device=device)
        else:
            x = noise.to(device)

        def func(t_scalar, x):
            t_batch = t_scalar.expand(x.shape[0])
            t_expanded = t_batch[:, None, None, None]

            # Model predicts x1
            x1_pred = model(x, t_batch, **model_kwargs)

            # Derive velocity
            v = self.get_velocity_from_x1(x1_pred, x, t_expanded)
            return v

        result = odeint(
            func, x,
            torch.tensor([0.0, 1.0], device=device, dtype=x.dtype),
            rtol=rtol, atol=atol,
            method='dopri5',
            adjoint_params=(),
        )

        return result[-1]

    @torch.no_grad()
    def cal_curveness(
        self,
        model: nn.Module,
        noise: torch.Tensor,
        N: int,
        model_kwargs: Optional[dict] = None,
    ) -> float:
        """Calculate curveness metric (path straightness).

        Lower = straighter trajectories.
        """
        try:
            from torchdiffeq import odeint_adjoint as odeint
        except ImportError:
            print("torchdiffeq not installed")
            return 0.0

        if model_kwargs is None:
            model_kwargs = {}

        B = noise.shape[0]
        device = noise.device
        dtype = noise.dtype

        def func(t_scalar, x):
            t_batch = t_scalar.expand(B)
            t_expanded = t_batch[:, None, None, None]
            x1_pred = model(x, t_batch, **model_kwargs)
            return self.get_velocity_from_x1(x1_pred, x, t_expanded)

        # Exact solution with dopri5
        target = odeint(
            func, noise,
            torch.tensor([0.0, 1.0], device=device, dtype=dtype),
            rtol=1e-5, atol=1e-5, method='dopri5', adjoint_params=(),
        )[-1].detach()

        # Compare with Euler predictions
        dt = 1.0 / N
        z = noise.clone()
        preds = []

        for i in range(N):
            t = torch.ones(B, device=device) * i / N
            t_expanded = t[:, None, None, None]

            x1_pred = model(z, t, **model_kwargs).detach()
            v = self.get_velocity_from_x1(x1_pred, z, t_expanded)

            preds.append((v - target).pow(2).mean().item())
            z = z + v * dt

        return sum(preds) / len(preds)

    @torch.no_grad()
    def estimate_x1(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: Optional[dict] = None,
    ) -> torch.Tensor:
        """Estimate clean data x1 from noisy x_t.

        Useful for visualization during sampling.

        Args:
            model: Target predictor
            x_t: Noisy data at time t
            t: Time values
            model_kwargs: Conditioning

        Returns:
            Estimated x1
        """
        if model_kwargs is None:
            model_kwargs = {}

        # Model directly predicts x1
        return model(x_t, t, **model_kwargs)


def create_flow_matching(
    num_sampling_steps: int = 50,
    sigma_min: float = 0.0,
    traj_extra_weight: float = 1.0,
    drop_redundant: bool = False,
    lambda_vel: float = 0.0,
) -> FlowMatching:
    """Create FlowMatching instance with x1-prediction.

    Args:
        num_sampling_steps: Number of Euler steps for sampling
        sigma_min: Minimum noise level (default: 0.0 for cleaner OT path)
        traj_extra_weight: Extra weight for trajectory features (hand/object positions)
        drop_redundant: Whether using drop_redundant representation (81D vs 117D)
        lambda_vel: Weight for velocity consistency loss

    Returns:
        FlowMatching instance
    """
    return FlowMatching(
        num_sampling_steps=num_sampling_steps,
        sigma_min=sigma_min,
        traj_extra_weight=traj_extra_weight,
        drop_redundant=drop_redundant,
        lambda_vel=lambda_vel,
    )
