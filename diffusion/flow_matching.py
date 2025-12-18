"""Flow Matching for DiffH2O

Based on motionfm implementation with Optimal Transport (OT) path formulation.

Flow Matching uses straight-line interpolation between noise (x0) and data (x1):
    x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0,  where t ~ U(0, 1)

The model learns to predict the constant velocity field:
    v = x1 - (1 - sigma_min) * x0

Time convention (motionfm):
    - t in [0, 1] where t=0 is pure noise, t=1 is clean data
    - Sampling integrates from t=0 to t=1
"""

from typing import Optional, Dict

import torch
import torch.nn as nn
from tqdm import tqdm

from diffusion.nn import sum_flat


class FlowMatching:
    """Flow Matching with Optimal Transport path formulation.

    Args:
        num_sampling_steps: Number of Euler steps for sampling
        sigma_min: Minimum noise level for numerical stability
    """

    def __init__(
        self,
        num_sampling_steps: int = 50,
        sigma_min: float = 1e-4,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.sigma_min = sigma_min
        self.l2_loss = lambda a, b: (a - b) ** 2

    def masked_l2(self, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute masked L2 loss."""
        loss = self.l2_loss(a, b)
        loss = sum_flat(loss * mask.float())
        n_entries = a.shape[1] * a.shape[2]
        non_zero_elements = sum_flat(mask) * n_entries
        non_zero_elements = torch.clamp(non_zero_elements, min=1.0)
        return loss / non_zero_elements

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        model_kwargs: Optional[dict] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute flow matching training loss.

        Args:
            model: Velocity predictor model
            x_start: Clean data [B, C, J, T]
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

        # OT interpolation: x_t = t * x_start + (1 - (1 - sigma_min) * t) * noise
        x_t = t_expanded * x_start + (1 - (1 - self.sigma_min) * t_expanded) * noise

        # Target velocity: v = x_start - (1 - sigma_min) * noise
        target = x_start - (1 - self.sigma_min) * noise

        # Model prediction
        model_output = model(x_t, t, **model_kwargs)

        # Loss
        rot_mse = self.masked_l2(target, model_output, mask)

        return {
            'loss': rot_mse,
            'rot_mse': rot_mse,
        }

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
    ) -> torch.Tensor:
        """Generate samples using Euler integration.

        Args:
            model: Velocity predictor
            shape: Output shape (B, C, J, T)
            noise: Optional initial noise
            model_kwargs: Conditioning
            device: Target device
            progress: Show progress bar
            cond_fn: Optional conditioning function for classifier guidance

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
            iterator = tqdm(iterator, desc="Flow Matching Sampling")

        # Euler integration from t=0 (noise) to t=1 (data)
        for i in iterator:
            t = torch.ones(B, device=device) * i / self.num_sampling_steps
            v = model(x, t, **model_kwargs)

            # cond_fn is accepted for compatibility but not applied yet
            # TODO: implement classifier guidance for flow matching if needed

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
            model: Velocity predictor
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

        def func(t, x):
            t_batch = t.expand(x.shape[0])
            return model(x, t_batch, **model_kwargs)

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

        def func(t, x):
            return model(x, t.expand(B), **model_kwargs)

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
            pred = model(z, t, **model_kwargs).detach()
            preds.append((pred - target).pow(2).mean().item())
            z = z + pred * dt

        return sum(preds) / len(preds)


def create_flow_matching(
    num_sampling_steps: int = 50,
    sigma_min: float = 1e-4,
) -> FlowMatching:
    """Create FlowMatching instance."""
    return FlowMatching(
        num_sampling_steps=num_sampling_steps,
        sigma_min=sigma_min,
    )
