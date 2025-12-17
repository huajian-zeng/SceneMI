"""Flow Matching for DiffH2O

Flow Matching uses a simple straight-line interpolation between data (x0) and noise (x1):
    x_t = (1 - t) * x0 + t * x1,  where t ~ U(0, 1)

The model learns to predict the constant velocity field:
    v = x1 - x0

This is simpler and more stable than DDPM, with faster sampling (10-50 steps vs 1000).

Time convention:
    - t in [0, 1] where t=1 is pure noise, t=0 is clean data
    - Sampling integrates from t=1 to t=0

Reference:
- Flow Matching for Generative Modeling (Lipman et al. 2023)
- Conditional Flow Matching (Tong et al. 2023)
"""

import torch
import torch.nn as nn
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

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
    ) -> dict:
        """Compute flow matching training loss.

        Args:
            model: The velocity predictor model
            x_start: Clean data [B, C, J, T]
            t: Continuous time in [0, 1]. If None, sample uniformly
            model_kwargs: Conditioning information (y dict, etc.)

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

        t = torch.clamp(t, 0.0, 1.0)
        t_expanded = t.view(-1, 1, 1, 1)

        # 2. Sample noise endpoint x1 ~ N(0, I)
        x1 = torch.randn_like(x_start)

        # 3. Linear interpolation: x_t = (1-t)*x0 + t*x1
        x_t = (1.0 - t_expanded) * x_start + t_expanded * x1

        # 4. Target velocity: v = x1 - x0
        v_target = x1 - x_start

        # 5. Predict velocity
        v_pred = model(x_t, t, **model_kwargs)

        # 6. MSE loss
        loss = torch.nn.functional.mse_loss(v_pred, v_target, reduction='mean')

        # Endpoint reconstruction loss (helps stability)
        x0_hat = x_t - t_expanded * v_pred
        x1_hat = x_t + (1.0 - t_expanded) * v_pred

        endpoint_loss_x0 = torch.nn.functional.mse_loss(x0_hat, x_start, reduction='mean')
        endpoint_loss_x1 = torch.nn.functional.mse_loss(x1_hat, x1, reduction='mean')
        endpoint_loss = 0.5 * (endpoint_loss_x0 + endpoint_loss_x1)

        lambda_endpoint = 0.1
        total_loss = loss + lambda_endpoint * endpoint_loss

        return {
            'loss': total_loss,
            'flow_mse': loss.detach(),
            'endpoint_mse': endpoint_loss.detach(),
            'rot_mse': loss.detach(),
        }

    def p_sample_loop(
        self,
        model: nn.Module,
        shape: tuple,
        noise: Optional[torch.Tensor] = None,
        clip_denoised: bool = False,
        model_kwargs: Optional[dict] = None,
        device: Optional[torch.device] = None,
        progress: bool = False,
        cond_fn: Optional[Callable] = None,
        inpainter: Optional["FlowMatchingInpainter"] = None,
    ) -> list:
        """Generate samples using Euler ODE integration.

        Args:
            model: The velocity predictor model
            shape: Output shape [B, C, J, T]
            noise: Initial noise (if None, sample from N(0,I))
            clip_denoised: Whether to clip final output to [-1, 1]
            model_kwargs: Conditioning dict with 'y' sub-dict
            device: Device to run on
            progress: Whether to show progress bar
            cond_fn: Guidance function (CondKeyLocationsFlowMatching)
            inpainter: FlowMatchingInpainter instance for inpainting

        Returns:
            List containing final sample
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

        # Get control parameters from model_kwargs
        y_dict = model_kwargs.get('y', {})
        cond_until = y_dict.get('cond_until', 0.0)

        # Create inpainter from model_kwargs if not provided
        if inpainter is None:
            inpainter = FlowMatchingInpainter.from_model_kwargs(model_kwargs)

        # Euler integration from t=1 to t=0
        timesteps = torch.linspace(1.0, 0.0, self.num_sampling_steps + 1, device=device)

        indices = range(self.num_sampling_steps)
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices, desc='Flow Matching Sampling')

        for i in indices:
            t_current = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t_current  # Negative (t goes from 1 to 0)

            t_val = t_current.item()
            t_batch = t_current.expand(shape[0])
            t_exp = t_current.view(1, 1, 1, 1).expand(shape[0], 1, 1, 1)

            with torch.no_grad():
                # Predict velocity
                v = model(x, t_batch, **model_kwargs)

                # Compute pred_xstart: x0 = x_t - t * v
                pred_xstart = x - t_exp * v

            # Apply guidance
            if cond_fn is not None and t_val >= cond_until:
                with torch.enable_grad():
                    x_grad = x.detach().requires_grad_(True)
                    v_grad = model(x_grad, t_batch, **model_kwargs)
                    pred_xstart_grad = x_grad - t_exp * v_grad

                    grad = cond_fn(x_grad, t_batch, pred_xstart_grad, **model_kwargs)

                    if grad is not None and not torch.all(grad == 0):
                        pred_xstart_guided = pred_xstart + grad.detach()
                        if t_val > 1e-6:
                            v = (x - pred_xstart_guided) / t_exp
                        pred_xstart = pred_xstart_guided

            # Euler step
            x_next = x + dt * v

            # Apply inpainting
            if inpainter is not None:
                x_next = inpainter.apply(x_next, t_next.item())

            x = x_next

        if clip_denoised:
            x = x.clamp(-1, 1)

        return [x]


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


def create_flow_matching(
    num_sampling_steps: int = 50,
    sigma_min: float = 1e-4,
) -> FlowMatching:
    """Create a FlowMatching instance."""
    return FlowMatching(
        num_sampling_steps=num_sampling_steps,
        sigma_min=sigma_min,
    )
