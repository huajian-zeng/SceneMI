"""FlowMotion: Target-Predictive Conditional Flow Matching

Based on the paper "FlowMotion: Target-Predictive Conditional Flow Matching
for Jitter-Reduced Text-Driven Human Motion Generation" (arXiv:2504.01338)

Key difference from standard CFM:
- Standard CFM: Model predicts velocity v = x1 - (1-sigma_min)*x0
- FlowMotion: Model predicts clean target x1 directly

This approach reduces jitter by directly predicting the target motion,
resulting in more stable and smoother generated sequences.

OT path formulation:
    x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0,  where t ~ U(0, 1)

Conditional vector field (derived from x1 prediction):
    u_t(x_t|x1) = (x1 - (1 - sigma_min) * x_t) / (1 - (1 - sigma_min) * t)

Time convention:
    - t in [0, 1] where t=0 is pure noise, t=1 is clean data
    - Sampling integrates from t=0 to t=1
"""

from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from diffusion.nn import sum_flat


class FlowMotion:
    """FlowMotion with target-predictive CFM for jitter-reduced motion generation.

    Instead of predicting velocity, the model directly predicts the clean target x1.
    The velocity is then derived from the prediction during sampling.

    Args:
        num_sampling_steps: Number of Euler steps for sampling (default: 100)
        sigma_min: Minimum noise level (default: 0.0, empirically better per paper)
        guidance_scale: Classifier-free guidance scale (default: 2.5)
    """

    def __init__(
        self,
        num_sampling_steps: int = 100,
        sigma_min: float = 0.0,
        guidance_scale: float = 2.5,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.sigma_min = sigma_min
        self.guidance_scale = guidance_scale
        self.l2_loss = lambda a, b: (a - b) ** 2

    def masked_l2(self, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute masked L2 loss."""
        loss = self.l2_loss(a, b)
        loss = sum_flat(loss * mask.float())
        n_entries = a.shape[1] * a.shape[2]
        non_zero_elements = sum_flat(mask) * n_entries
        non_zero_elements = torch.clamp(non_zero_elements, min=1.0)
        return loss / non_zero_elements

    def get_x_t(
        self,
        x_start: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute x_t using OT interpolation.

        Args:
            x_start: Clean data x1 [B, C, J, T]
            noise: Noise x0 [B, C, J, T]
            t: Time values [B] or [B, 1, 1, 1]

        Returns:
            Interpolated x_t
        """
        if t.dim() == 1:
            t = t[:, None, None, None]

        # OT path: x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0
        x_t = t * x_start + (1 - (1 - self.sigma_min) * t) * noise
        return x_t

    def get_velocity_from_x1(
        self,
        x1_pred: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Derive velocity from predicted x1.

        Conditional vector field (Eq. 4 in the paper):
            u_t(x_t|x1) = (x1 - (1 - sigma_min) * x_t) / (1 - (1 - sigma_min) * t)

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
        """Compute FlowMotion training loss.

        Key difference: Model predicts x1 (clean data) directly.
        Loss: E[||model(x_t, t) - x1||^2]

        Args:
            model: Target predictor model (predicts x1)
            x_start: Clean data x1 [B, C, J, T]
            model_kwargs: Conditioning dict
            noise: Optional noise tensor

        Returns:
            Dict with 'loss' and 'rot_mse'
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

        # Model prediction (predicts x1)
        model_output = model(x_t, t, **model_kwargs)

        # Loss: ||model(x_t, t) - x1||^2
        rot_mse = self.masked_l2(target, model_output, mask)

        return {
            'loss': rot_mse,
            'rot_mse': rot_mse,
        }

    def training_losses_with_velocity_reg(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        model_kwargs: Optional[dict] = None,
        noise: Optional[torch.Tensor] = None,
        lambda_vel: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """Compute FlowMotion loss with velocity regularization.

        Adds temporal smoothness regularization to reduce jitter further.

        Args:
            model: Target predictor model
            x_start: Clean data x1 [B, C, J, T]
            model_kwargs: Conditioning dict
            noise: Optional noise tensor
            lambda_vel: Weight for velocity loss

        Returns:
            Dict with losses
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

        # OT interpolation
        x_t = self.get_x_t(x_start, noise, t_expanded)

        # Model prediction (predicts x1)
        model_output = model(x_t, t, **model_kwargs)

        # Main loss: ||model(x_t, t) - x1||^2
        rot_mse = self.masked_l2(x_start, model_output, mask)

        terms = {
            'rot_mse': rot_mse,
        }

        # Velocity regularization (temporal smoothness)
        if lambda_vel > 0.0:
            target_vel = x_start[..., 1:] - x_start[..., :-1]
            model_vel = model_output[..., 1:] - model_output[..., :-1]
            vel_mse = self.masked_l2(target_vel, model_vel, mask[..., 1:])
            terms['vel_mse'] = vel_mse
            terms['loss'] = rot_mse + lambda_vel * vel_mse
        else:
            terms['loss'] = rot_mse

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
        """Generate samples using Euler integration.

        The model predicts x1, then velocity is derived for integration.

        Args:
            model: Target predictor (predicts x1)
            shape: Output shape (B, C, J, T)
            noise: Optional initial noise
            model_kwargs: Conditioning
            device: Target device
            progress: Show progress bar
            cond_fn: Optional conditioning function
            use_guidance: Whether to use classifier-free guidance

        Returns:
            Generated samples [B, C, J, T]
        """
        if device is None:
            device = next(model.parameters()).device
        if model_kwargs is None:
            model_kwargs = {}

        # Initialize from noise
        if noise is None:
            x = torch.randn(*shape, device=device)
        else:
            x = noise.to(device)

        B = x.shape[0]
        dt = 1.0 / self.num_sampling_steps

        iterator = range(self.num_sampling_steps)
        if progress:
            iterator = tqdm(iterator, desc="FlowMotion Sampling")

        # Euler integration from t=0 (noise) to t=1 (data)
        for i in iterator:
            t = torch.ones(B, device=device) * i / self.num_sampling_steps
            t_expanded = t[:, None, None, None]

            # Model predicts x1
            if use_guidance and self.guidance_scale != 1.0:
                x1_pred = self._guided_prediction(model, x, t, model_kwargs)
            else:
                x1_pred = model(x, t, **model_kwargs)

            # Derive velocity from predicted x1
            v = self.get_velocity_from_x1(x1_pred, x, t_expanded)

            # Euler step
            x = x + v * dt

        return x

    def _guided_prediction(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: dict,
    ) -> torch.Tensor:
        """Apply classifier-free guidance.

        G(x_t, t, c) = G_p(x_t, t, empty) + s * (G_p(x_t, t, c) - G_p(x_t, t, empty))

        Args:
            model: Target predictor
            x_t: Current state
            t: Time values
            model_kwargs: Conditioning dict

        Returns:
            Guided prediction
        """
        # Unconditional prediction (null condition)
        uncond_kwargs = model_kwargs.copy()
        if 'y' in uncond_kwargs:
            uncond_y = uncond_kwargs['y'].copy()
            # Set text/condition to null
            if 'text' in uncond_y:
                uncond_y['text'] = [''] * len(uncond_y['text'])
            if 'uncond' in uncond_y:
                uncond_y['uncond'] = True
            uncond_kwargs['y'] = uncond_y

        x1_uncond = model(x_t, t, **uncond_kwargs)

        # Conditional prediction
        x1_cond = model(x_t, t, **model_kwargs)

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
            model: Target predictor
            shape: Output shape
            inpainting_mask: Mask for inpainting regions (True = keep original)
            inpainted_motion: Motion to inpaint
            noise: Optional initial noise
            model_kwargs: Conditioning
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

        # Initialize from noise
        if noise is None:
            x = torch.randn(*shape, device=device)
        else:
            x = noise.to(device)

        inpainting_mask = inpainting_mask.to(device)
        inpainted_motion = inpainted_motion.to(device)

        B = x.shape[0]
        N = self.num_sampling_steps
        dt = 1.0 / N

        iterator = range(N)
        if progress:
            iterator = tqdm(iterator, desc="FlowMotion Inpainting")

        for i in iterator:
            t_val = i / N
            t = torch.ones(B, device=device) * t_val
            t_expanded = t[:, None, None, None]

            # Replace masked regions with interpolated inpainted motion
            if t_val <= edit_till:
                # Interpolate inpainted motion along the OT path
                inpainted_at_t = self.get_x_t(inpainted_motion, x, t_expanded)
                x = x * (~inpainting_mask) + inpainted_at_t * inpainting_mask

            # Model predicts x1
            x1_pred = model(x, t, **model_kwargs)

            # Derive velocity
            v = self.get_velocity_from_x1(x1_pred, x, t_expanded)

            # Euler step
            x = x + v * dt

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
            model: Target predictor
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
        """Calculate curveness metric (OT path straightness).

        Lower = straighter trajectories = better OT approximation.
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


def create_flow_motion(
    num_sampling_steps: int = 100,
    sigma_min: float = 0.0,
    guidance_scale: float = 2.5,
) -> FlowMotion:
    """Create FlowMotion instance.

    Args:
        num_sampling_steps: Number of Euler steps (default: 100 per paper)
        sigma_min: Minimum noise level (default: 0.0 per paper)
        guidance_scale: CFG scale (default: 2.5 per paper)

    Returns:
        FlowMotion instance
    """
    return FlowMotion(
        num_sampling_steps=num_sampling_steps,
        sigma_min=sigma_min,
        guidance_scale=guidance_scale,
    )


# Backward compatibility alias
FlowMotionMatching = FlowMotion
