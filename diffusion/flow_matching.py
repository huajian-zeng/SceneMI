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
from typing import Optional, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from sample.condition_hands_flow import FlowMatchingInpainter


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
        noise: Optional[torch.Tensor] = None,
        dataset=None,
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
        if noise is None:
            x1 = torch.randn_like(x_start)
        else:
            x1 = noise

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

        lambda_endpoint = 0.5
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
        model_kwargs: Optional[dict] = None,
        device=None,
        progress=False,
        cond_fn: Optional[Callable] = None,
        inpainter=None,
    ):

        if device is None:
            device = next(model.parameters()).device
        if model_kwargs is None:
            model_kwargs = {}

        # Initial x1
        x = torch.randn(shape, device=device) if noise is None else noise

        timesteps = torch.linspace(1.0, 0.0, self.num_sampling_steps + 1, device=device)
        iterator = range(self.num_sampling_steps)

        if progress:
            from tqdm.auto import tqdm
            iterator = tqdm(iterator)

        for i in iterator:
            t = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t  # negative

            t_batch = t.expand(shape[0])

            # ---------------------------------
            # 1. Base velocity v_theta(x_t, t)
            # ---------------------------------
            with torch.no_grad():
                v = model(x, t_batch, **model_kwargs)

            # ---------------------------------
            # 2. Add gradient guidance
            #    g = ∂ log p(y|x_t) / ∂ x_t
            # ---------------------------------
            if cond_fn is not None:
                x_req = x.detach().requires_grad_(True)
                t_req = t.expand(shape[0])

                v_req = model(x_req, t_req, **model_kwargs)

                # cond_fn MUST return gradient wrt x_t
                grad = cond_fn(x_req, t_req, **model_kwargs)

                if grad is not None:
                    grad = grad.detach()
                    v = v + grad     # core FM guidance rule

            # ---------------------------------
            # 3. Euler step for FM ODE
            # ---------------------------------
            x_next = x + dt * v

            # inpainting
            if inpainter is not None:
                x_next = inpainter.apply(x_next, t_next.item())

            x = x_next

        return [x]

def create_flow_matching(
    num_sampling_steps: int = 50,
    sigma_min: float = 1e-4,
) -> FlowMatching:
    """Create a FlowMatching instance."""
    return FlowMatching(
        num_sampling_steps=num_sampling_steps,
        sigma_min=sigma_min,
    )
