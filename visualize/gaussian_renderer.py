"""
Gaussian splatting renderer using gsplat.

This module provides the render function that can be used with nerfview.Viewer
to display Gaussian splats in a web-based viewer.
"""

from typing import Callable, Tuple, Optional

import numpy as np
import torch

try:
    from gsplat.rendering import rasterization
    HAS_GSPLAT = True
except ImportError:
    HAS_GSPLAT = False

try:
    import nerfview
    HAS_NERFVIEW = True
except ImportError:
    HAS_NERFVIEW = False

from visualize.gaussian_utils import GaussianSplatData


def check_render_dependencies():
    """Check that rendering dependencies are available."""
    if not HAS_GSPLAT:
        raise ImportError("gsplat is required for Gaussian rendering. Install with: pip install gsplat")
    if not HAS_NERFVIEW:
        raise ImportError("nerfview is required for Gaussian viewing. Install with: pip install nerfview")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Gaussian rendering")


def create_gaussian_render_fn(
    splat_data: GaussianSplatData,
    device: str = "cuda:0",
    background_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    fov_override: Optional[float] = None,
) -> Callable:
    """Create a render function compatible with nerfview.Viewer.

    The returned function takes a camera state and image resolution,
    and returns an RGB image as uint8 numpy array.

    Args:
        splat_data: Gaussian splat data on GPU
        device: Device for rendering
        background_color: RGB background color (default white)
        fov_override: Override FOV in radians (None to use camera FOV)

    Returns:
        Callable[[CameraState, Tuple[int, int]], np.ndarray]
    """
    check_render_dependencies()

    # Pre-compute background tensor
    bg = torch.tensor(background_color, device=device, dtype=torch.float32).reshape(1, 3)

    @torch.no_grad()
    def render_fn(camera_state, img_wh: Tuple[int, int]) -> np.ndarray:
        """Render Gaussians from the given camera viewpoint.

        Args:
            camera_state: nerfview.CameraState with c2w, fov, aspect
            img_wh: (width, height) of output image

        Returns:
            RGB image as uint8 numpy array [H, W, 3]
        """
        width, height = img_wh

        # Get camera parameters
        c2w = torch.from_numpy(camera_state.c2w).float().to(device)

        # Use override FOV if provided
        if fov_override is not None:
            fov = fov_override
        else:
            fov = camera_state.fov

        # Compute intrinsics
        focal_length = height / 2.0 / np.tan(fov / 2.0)
        K = torch.tensor([
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32, device=device)

        # Compute view matrix
        viewmat = c2w.inverse()

        # Rasterize
        render_colors, render_alphas, meta = rasterization(
            means=splat_data.means,
            quats=splat_data.quats,
            scales=splat_data.scales,
            opacities=splat_data.opacities,
            colors=splat_data.colors,
            viewmats=viewmat[None],  # [1, 4, 4]
            Ks=K[None],              # [1, 3, 3]
            width=width,
            height=height,
            sh_degree=splat_data.sh_degree,
            backgrounds=bg,
            render_mode="RGB",
            # Skip far-away Gaussians for performance
            radius_clip=3.0,
        )

        # Convert to uint8 numpy
        rgb = render_colors[0, ..., :3]  # [H, W, 3]
        rgb = torch.clamp(rgb, 0.0, 1.0)
        rgb_uint8 = (rgb * 255).to(torch.uint8).cpu().numpy()

        return rgb_uint8

    return render_fn


def create_gaussian_render_fn_with_depth(
    splat_data: GaussianSplatData,
    device: str = "cuda:0",
    background_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Callable:
    """Create a render function that returns both RGB and depth.

    Useful for more advanced visualization or compositing.

    Args:
        splat_data: Gaussian splat data on GPU
        device: Device for rendering
        background_color: RGB background color

    Returns:
        Callable that returns (rgb_image, depth_image)
    """
    check_render_dependencies()

    bg = torch.tensor(background_color, device=device, dtype=torch.float32).reshape(1, 3)

    @torch.no_grad()
    def render_fn(camera_state, img_wh: Tuple[int, int]):
        width, height = img_wh
        c2w = torch.from_numpy(camera_state.c2w).float().to(device)
        fov = camera_state.fov

        focal_length = height / 2.0 / np.tan(fov / 2.0)
        K = torch.tensor([
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32, device=device)

        viewmat = c2w.inverse()

        render_colors, render_alphas, meta = rasterization(
            means=splat_data.means,
            quats=splat_data.quats,
            scales=splat_data.scales,
            opacities=splat_data.opacities,
            colors=splat_data.colors,
            viewmats=viewmat[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=splat_data.sh_degree,
            backgrounds=bg,
            render_mode="RGB+D",
            radius_clip=3.0,
        )

        rgb = render_colors[0, ..., :3]
        rgb = torch.clamp(rgb, 0.0, 1.0)
        rgb_uint8 = (rgb * 255).to(torch.uint8).cpu().numpy()

        depth = render_colors[0, ..., 3].cpu().numpy()

        return rgb_uint8, depth

    return render_fn
