"""Flow Matching for DiffH2O

Flow Matching uses a simple straight-line interpolation between data (x0) and noise (x1):
    x_t = (1 - t) * x0 + t * x1,  where t ~ U(0, 1)

The model learns to predict the constant velocity field:
    v = x1 - x0

This is simpler and more stable than DDPM, with faster sampling (10-50 steps vs 1000).

Reference:
- Flow Matching for Generative Modeling (Lipman et al. 2023)
- Conditional Flow Matching (Tong et al. 2023)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Callable


class FlowMatching:
    """Flow Matching training and sampling.

    Args:
        num_sampling_steps: Number of Euler steps for sampling (default: 50)
        sigma_min: Minimum noise level for stability (default: 1e-4)
    """

    def __init__(
        self,
        num_sampling_steps: int = 50,
        sigma_min: float = 1e-4,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.sigma_min = sigma_min
        self.data_inv_transform_fn = None  # Set externally for denormalization

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
        dataset=None,
    ) -> dict:
        """Compute flow matching training loss.

        Args:
            model: The velocity predictor model
            x_start: Clean data [B, C, J, T] or [B, C, T]
            t: Continuous time in [0, 1]. If None, sample uniformly
            model_kwargs: Conditioning information (y dict, etc.)
            dataset: Dataset object (for compatibility, not used)

        Returns:
            Dictionary with 'loss' and other metrics
        """
        if model_kwargs is None:
            model_kwargs = {}

        B = x_start.shape[0]
        device = x_start.device

        # 1. Sample time t ~ U(0, 1)
        if t is None:
            t = torch.rand(B, device=device)

        # Ensure t is in [0, 1]
        t = torch.clamp(t, 0.0, 1.0)
        t_expanded = t.view(-1, 1, 1, 1) if x_start.dim() == 4 else t.view(-1, 1, 1)

        # 2. Sample noise endpoint x1 ~ N(0, I)
        x1 = torch.randn_like(x_start)

        # 3. Linear interpolation: x_t = (1-t)*x0 + t*x1
        x_t = (1.0 - t_expanded) * x_start + t_expanded * x1

        # 4. Target velocity: v = x1 - x0
        v_target = x1 - x_start

        # 5. Predict velocity
        # Model expects (x, timesteps, **conditions)
        # Convert continuous t to integer timesteps for compatibility
        # We'll use t directly if model supports it, otherwise scale to [0, 999]
        v_pred = model(x_t, t, **model_kwargs)

        # 6. Compute MSE loss
        loss = torch.nn.functional.mse_loss(v_pred, v_target, reduction='mean')

        # 7. Optional: Endpoint reconstruction loss (helps stability)
        # x0_hat = x_t - t * v_pred
        # x1_hat = x_t + (1-t) * v_pred
        x0_hat = x_t - t_expanded * v_pred
        x1_hat = x_t + (1.0 - t_expanded) * v_pred

        endpoint_loss_x0 = torch.nn.functional.mse_loss(x0_hat, x_start, reduction='mean')
        endpoint_loss_x1 = torch.nn.functional.mse_loss(x1_hat, x1, reduction='mean')
        endpoint_loss = 0.5 * (endpoint_loss_x0 + endpoint_loss_x1)

        # Total loss (can weight endpoint loss)
        lambda_endpoint = 0.1
        total_loss = loss + lambda_endpoint * endpoint_loss

        return {
            'loss': total_loss,
            'flow_mse': loss.detach(),
            'endpoint_mse': endpoint_loss.detach(),
            'rot_mse': loss.detach(),  # For compatibility with logging
        }

    @torch.no_grad()
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: tuple,
        noise: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        progress: bool = False,
        # DDPM compatibility args (ignored for Flow Matching)
        skip_timesteps: int = 0,
        init_image: Optional[torch.Tensor] = None,
        dump_steps: Optional[list] = None,
        const_noise: bool = False,
        cond_fn: Optional[Callable] = None,
    ) -> list:
        """Generate samples using Euler ODE integration.

        Args:
            model: The velocity predictor model
            shape: Output shape [B, C, J, T] or [B, C, T]
            noise: Initial noise (if None, sample from N(0,I))
            clip_denoised: Whether to clip final output (not typically used in flow matching)
            model_kwargs: Conditioning information
            device: Device to run on
            progress: Whether to show progress bar
            skip_timesteps: (DDPM compat, ignored)
            init_image: (DDPM compat, ignored)
            dump_steps: (DDPM compat, ignored)
            const_noise: (DDPM compat, ignored)
            cond_fn: Optional guidance function

        Returns:
            List containing final sample (for DDPM compatibility)
        """
        if device is None:
            device = next(model.parameters()).device

        if model_kwargs is None:
            model_kwargs = {}

        # Start from noise at t=1
        if noise is None:
            x = torch.randn(shape, device=device)
        else:
            x = noise

        # Euler integration from t=1 to t=0
        timesteps = torch.linspace(1.0, 0.0, self.num_sampling_steps + 1, device=device)

        indices = range(self.num_sampling_steps)
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices, desc='Flow Matching Sampling')

        for i in indices:
            t_current = timesteps[i]
            t_next = timesteps[i + 1]
            dt = (t_next - t_current).abs()

            # Batch time for model
            t_batch = t_current.expand(shape[0])

            # Predict velocity
            v = model(x, t_batch, **model_kwargs)

            # Optional: apply guidance
            if cond_fn is not None:
                # Guidance modifies the velocity
                grad = cond_fn(x, t_batch, **model_kwargs)
                if grad is not None:
                    v = v + grad

            # Euler step: x = x - dt * v
            x = x - dt.view(-1, 1, 1, 1) * v if x.dim() == 4 else x - dt.view(-1, 1, 1) * v

        # Optional: clip final output
        if clip_denoised:
            x = x.clamp(-1, 1)

        # Return as list for DDPM compatibility
        return [x]

    @torch.no_grad()
    def ddim_sample_loop(
        self,
        model: nn.Module,
        shape: tuple,
        noise: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        eta: float = 0.0,
        progress: bool = False,
    ) -> torch.Tensor:
        """DDIM-style sampling (actually same as Euler for flow matching).

        Kept for interface compatibility with DDPM.
        """
        return self.p_sample_loop(
            model, shape, noise, clip_denoised, model_kwargs, device, progress
        )


def create_flow_matching(
    num_sampling_steps: int = 50,
    sigma_min: float = 1e-4,
) -> FlowMatching:
    """Create a FlowMatching instance.

    Args:
        num_sampling_steps: Number of ODE integration steps (default: 50)
        sigma_min: Minimum noise level for numerical stability

    Returns:
        FlowMatching instance
    """
    return FlowMatching(
        num_sampling_steps=num_sampling_steps,
        sigma_min=sigma_min,
    )
