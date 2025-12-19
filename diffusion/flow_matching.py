"""Flow Matching for DiffH2O

Based on motionfm implementation with straight-line path formulation.
Supports text conditioning via model_kwargs (same as DDPM).

Flow Matching uses straight-line interpolation between noise (x0) and data (x1):
    x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0,  where t ~ U(0, 1)

The model learns to predict the constant velocity field:
    v = x1 - (1 - sigma_min) * x0

Time convention (motionfm):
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
    """Flow Matching with straight-line path formulation.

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
        sigma_min: float = 1e-4,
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

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        model_kwargs: Optional[dict] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute flow matching training loss with trajectory weighting.

        Matches DiffH2O DDPM loss components:
        - Trajectory weighting for hand/object positions
        - Optional velocity consistency loss

        Args:
            model: Velocity predictor model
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

        # Straight-line interpolation: x_t = t * x_start + (1 - (1 - sigma_min) * t) * noise
        x_t = t_expanded * x_start + (1 - (1 - self.sigma_min) * t_expanded) * noise

        # Target velocity: v = x_start - (1 - sigma_min) * noise
        target = x_start - (1 - self.sigma_min) * noise

        # Model prediction
        model_output = model(x_t, t, **model_kwargs)

        # Get trajectory weights (for hand/object positions)
        weights = self._get_traj_weights(target, model_kwargs)

        # Time weights (matching DDPM behavior)
        time_weights = torch.ones(
            *target.shape,
            device=target.device,
            dtype=target.dtype
        )

        terms = {}

        # Primary loss with trajectory weighting
        terms["rot_mse"] = self.masked_l2_weighted(
            target, model_output, mask, weights, time_weights
        )

        # Velocity consistency loss
        if self.lambda_vel > 0.0:
            target_vel = target[..., 1:] - target[..., :-1]
            model_output_vel = model_output[..., 1:] - model_output[..., :-1]
            terms["vel_mse"] = self.masked_l2(
                target_vel,
                model_output_vel,
                mask[:, :, :, 1:],
            )

        # Total loss
        terms["loss"] = terms["rot_mse"] + self.lambda_vel * terms.get("vel_mse", 0.0)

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
    traj_extra_weight: float = 1.0,
    drop_redundant: bool = False,
    lambda_vel: float = 0.0,
) -> FlowMatching:
    """Create FlowMatching instance.

    Args:
        num_sampling_steps: Number of Euler steps for sampling
        sigma_min: Minimum noise level for numerical stability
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
