import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import clip
from typing import Optional, Tuple

# ViT for global scene encoding (SceneMI style)
try:
    from vit_pytorch import ViT
    VIT_AVAILABLE = True
except ImportError:
    VIT_AVAILABLE = False
    print("Warning: vit_pytorch not installed. Global scene encoding with ViT will not be available.")


def modulate(x, shift, scale):
    # support shift and without shift
    return x * (1 + scale) + (shift if shift is not None else 0)


class DiTBlockConcat(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu"):
        super().__init__()
        self.linear0 = nn.Linear(d_model * 2, d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm0 = nn.LayerNorm(d_model * 2)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True))
        # set adaLN's parameters to zero (adaLN-Zero)
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                skip,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None):
        """
        Args:
            src: [t, bs, d_model]
            c: [1, bs, d_model]
        """
        assert len(c.shape) == 3
        # [1, bs, d_model * 2]
        scale_in0, scale_in1, shift_msa, scale_msa, gate_msa, gate_mlp = self.adaLN_modulation(
            c).chunk(6, dim=-1)

        # concat skip connection and input
        # [t, bs, d_model * 2]
        src = torch.cat([src, skip], dim=-1)
        src = modulate(self.norm0(src), None,
                       torch.cat([scale_in0, scale_in1], dim=-1))
        # [t, bs, d_model]
        src = self.linear0(src)

        x = gate_msa * self.attn(src,
                                 src,
                                 src,
                                 attn_mask=src_mask,
                                 key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)
        src = modulate(self.norm1(src), shift_msa, scale_msa)

        x = gate_mlp * self.linear2(
            self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(x)
        # NOTE: modulation is not applied to the output because it is already applied to the input
        # this model is a kind of pre-norm
        return src


class DiTBlockConcatV2(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 scale_only=False):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # combines skip connection and input
        self.linear1 = nn.Linear(d_model * 2, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        self.scale_only = scale_only
        adaLN_width = 4 * d_model if self.scale_only else 6 * d_model
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, adaLN_width, bias=True))
        # set adaLN's parameters to zero (adaLN-Zero)
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                skip,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None):
        """
        Args:
            src: [t, bs, d_model]
            c: [1, bs, d_model]
        """
        assert len(c.shape) == 3
        if self.scale_only:
            # [1, bs, d_model * 2]
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(
                c).chunk(4, dim=-1)
            shift_msa = shift_mlp = None
        else:
            # [1, bs, d_model * 2]
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
                c).chunk(6, dim=-1)

        x = gate_msa * self.attn(src,
                                 src,
                                 src,
                                 attn_mask=src_mask,
                                 key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)
        src = modulate(self.norm1(src), shift_msa, scale_msa)

        # combines skip connection and input
        x = gate_mlp * self.linear2(
            self.dropout(
                self.activation(self.linear1(torch.cat([src, skip], dim=-1)))))
        src = src + self.dropout2(x)
        src = modulate(self.norm2(src), shift_mlp, scale_mlp)
        return src


class DiTBlockPostNorm(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    following PyTorch's TransformerEncoderLayer.
    """
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu"):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True))
        # set adaLN's parameters to zero (adaLN-Zero)
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                **kwargs):
        """
        Args:
            src: [t, bs, d_model]
            c: [1, bs, d_model]
        """
        assert len(c.shape) == 3
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c).chunk(6, dim=-1)

        x = gate_msa * self.attn(src,
                                 src,
                                 src,
                                 attn_mask=src_mask,
                                 key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)
        src = modulate(self.norm1(src), shift_msa, scale_msa)

        x = gate_mlp * self.linear2(
            self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(x)
        src = modulate(self.norm2(src), shift_mlp, scale_mlp)
        return src


class DiTBlockPreNorm(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    following PyTorch's TransformerEncoderLayer.
    """
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu"):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True))
        # set adaLN's parameters to zero (adaLN-Zero)
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                **kwargs):
        """
        Args:
            src: [t, bs, d_model]
            c: [1, bs, d_model]
        """
        assert len(c.shape) == 3
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c).chunk(6, dim=-1)

        x = modulate(self.norm1(src), shift_msa, scale_msa)
        x = gate_msa * self.attn(
            x, x, x, attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)

        x = modulate(self.norm2(src), shift_mlp, scale_mlp)
        x = gate_mlp * self.linear2(
            self.dropout(self.activation(self.linear1(x))))
        src = src + self.dropout2(x)
        return src


class DiTBlockPreNormWithCrossAttn(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning
    and optional cross-attention for text/scene conditioning.
    """
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 use_cross_attn=False):
        super().__init__()
        self.use_cross_attn = use_cross_attn

        # Self-attention
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # Cross-attention (optional)
        if use_cross_attn:
            self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
            self.norm_ca = nn.LayerNorm(d_model)
            self.dropout_ca = nn.Dropout(dropout)

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        # AdaLN modulation: 6 params for self-attn + MLP, 3 more for cross-attn
        adaln_dim = 9 * d_model if use_cross_attn else 6 * d_model
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, adaln_dim, bias=True))
        # set adaLN's parameters to zero (adaLN-Zero)
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                scene_tokens: Optional[Tensor] = None,
                scene_mask: Optional[Tensor] = None,
                **kwargs):
        """
        Args:
            src: [T, B, d_model] - motion sequence
            c: [1, B, d_model] - condition embedding
            src_mask: attention mask for self-attention
            src_key_padding_mask: key padding mask for self-attention
            scene_tokens: [N, B, d_model] - encoded scene tokens (optional)
            scene_mask: [B, N] - scene validity mask (optional, True=valid)
        """
        assert len(c.shape) == 3

        # Get AdaLN parameters
        if self.use_cross_attn:
            (shift_msa, scale_msa, gate_msa,
             shift_ca, scale_ca, gate_ca,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(c).chunk(9, dim=-1)
        else:
            (shift_msa, scale_msa, gate_msa,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(c).chunk(6, dim=-1)

        # Self-attention with AdaLN (pre-norm)
        x = modulate(self.norm1(src), shift_msa, scale_msa)
        x = gate_msa * self.attn(
            x, x, x, attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)

        # Cross-attention (optional)
        if self.use_cross_attn and scene_tokens is not None:
            x = modulate(self.norm_ca(src), shift_ca, scale_ca)
            # Note: scene_mask should be inverted for key_padding_mask
            # PyTorch expects True=ignore, but we use True=valid
            ca_key_padding_mask = ~scene_mask if scene_mask is not None else None
            x = gate_ca * self.cross_attn(
                x, scene_tokens, scene_tokens,
                key_padding_mask=ca_key_padding_mask)[0]
            src = src + self.dropout_ca(x)

        # FFN with AdaLN (pre-norm)
        x = modulate(self.norm2(src), shift_mlp, scale_mlp)
        x = gate_mlp * self.linear2(
            self.dropout(self.activation(self.linear1(x))))
        src = src + self.dropout2(x)

        return src


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError(
        "activation should be relu/gelu, not {}".format(activation))


class InitialPosEncoder(nn.Module):
    """Encoder for initial position (frame 0) condition.

    Takes the first frame of the motion sequence and projects it to an embedding.
    Used for anchoring generated trajectories to a specific starting pose.
    """
    def __init__(self, input_dim: int = 117, embed_dim: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [B, input_dim] - initial position (frame 0)

        Returns:
            [B, embed_dim] - encoded initial position
        """
        return self.encoder(x)


class SceneTokenEncoder(nn.Module):
    """Encoder for scene tokens (cross-attention injection).

    Projects scene point cloud to hidden dimension for use as K/V in cross-attention.
    """
    def __init__(self, input_dim: int = 3, hidden_dim: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )

    def forward(self, scene_points: Tensor) -> Tensor:
        """
        Args:
            scene_points: [B, N, input_dim] - scene point cloud

        Returns:
            [B, N, hidden_dim] - encoded scene tokens
        """
        return self.encoder(scene_points)


class ScenePerceiver(nn.Module):
    """Perceiver-style scene encoder that preserves semantic features.

    Compresses N scene points to K latent tokens while preserving
    both geometric (xyz) and semantic (language) features through
    learned cross-attention compression.

    This is more efficient than direct cross-attention on all N points:
    - Original: O(T * N) per layer, where N can be 10000+
    - Perceiver: O(K * N) once + O(T * K) per layer, where K << N (e.g., 64)

    The key insight is that semantic features participate in the attention
    computation, so the learned latent queries can aggregate both geometric
    and semantic information from the scene point cloud.
    """
    def __init__(
        self,
        num_latents: int = 64,
        latent_dim: int = 512,
        scene_feature_dim: int = 771,  # 3 (xyz) + 768 (langfeat)
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.scene_feature_dim = scene_feature_dim
        self.num_layers = num_layers

        # Learnable latent queries
        self.latents = nn.Parameter(torch.randn(num_latents, latent_dim) * 0.02)

        # Project scene features to latent dimension
        self.scene_proj = nn.Sequential(
            nn.Linear(scene_feature_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Cross-attention layers (latents query scene)
        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(latent_dim, num_heads, dropout=dropout, batch_first=False)
            for _ in range(num_layers)
        ])
        self.cross_attn_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim) for _ in range(num_layers)
        ])

        # Self-attention layers (latents refine themselves)
        self.self_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(latent_dim, num_heads, dropout=dropout, batch_first=False)
            for _ in range(num_layers)
        ])
        self.self_attn_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim) for _ in range(num_layers)
        ])

        # FFN layers
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, latent_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(latent_dim * 4, latent_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_layers)
        ])
        self.ffn_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim) for _ in range(num_layers)
        ])

    def forward(
        self,
        scene_points: Tensor,
        scene_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            scene_points: [B, N, F] scene point cloud with semantic features
                          F = 3 (xyz) + 768 (language features) = 771
            scene_mask: [B, N] validity mask (True=valid, False=padding)

        Returns:
            latents: [K, B, d] compressed scene tokens for cross-attention
            latent_mask: [B, K] all True (latents are always valid)
        """
        B, N, F = scene_points.shape
        device = scene_points.device

        # Project scene features: [B, N, F] -> [B, N, d] -> [N, B, d]
        scene_emb = self.scene_proj(scene_points)
        scene_emb = scene_emb.permute(1, 0, 2)  # [N, B, d]

        # Expand latents for batch: [K, d] -> [K, B, d]
        latents = self.latents.unsqueeze(1).expand(-1, B, -1).clone()

        # Prepare mask for cross-attention
        # PyTorch MultiheadAttention expects True=ignore, but we use True=valid
        if scene_mask is not None:
            key_padding_mask = ~scene_mask  # [B, N], True = ignore
        else:
            key_padding_mask = None

        # Perceiver layers: cross-attn -> self-attn -> FFN
        for i in range(self.num_layers):
            # Cross-attention: latents attend to scene (pre-norm)
            latents_norm = self.cross_attn_norms[i](latents)
            cross_out, _ = self.cross_attn_layers[i](
                query=latents_norm,
                key=scene_emb,
                value=scene_emb,
                key_padding_mask=key_padding_mask,
            )
            latents = latents + cross_out

            # Self-attention: latents refine themselves (pre-norm)
            latents_norm = self.self_attn_norms[i](latents)
            self_out, _ = self.self_attn_layers[i](
                query=latents_norm,
                key=latents_norm,
                value=latents_norm,
            )
            latents = latents + self_out

            # FFN (pre-norm)
            latents = latents + self.ffn_layers[i](self.ffn_norms[i](latents))

        # Latent mask: all valid since latents are learned parameters
        latent_mask = torch.ones(B, self.num_latents, dtype=torch.bool, device=device)

        return latents, latent_mask  # [K, B, d], [B, K]


class GraspPoseEncoder(nn.Module):
    """Encoder for grasp pose (last frame of grasp trajectory).

    Projects the final grasp pose to an embedding for AdaLN injection.
    This is more robust than cross-attention on full trajectory, as it only
    depends on the target grasp pose rather than the entire trajectory quality.

    Used in two-stage generation where Stage 1 generates grasp trajectory
    and Stage 2 generates interaction. The grasp pose provides semantic
    information about the grasp target without tight coupling to trajectory noise.
    """
    def __init__(self, input_dim: int = 108, embed_dim: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, grasp_pose: Tensor) -> Tensor:
        """
        Args:
            grasp_pose: [B, input_dim] - grasp pose (last frame of Stage 1 output)

        Returns:
            [B, embed_dim] - encoded grasp pose embedding
        """
        return self.encoder(grasp_pose)


class GlobalSceneEncoder(nn.Module):
    """ViT-based global scene encoder (SceneMI style).

    Takes occupancy map as input and outputs a global scene embedding for AdaLN injection.
    Uses Vision Transformer to capture spatial layout of the scene.

    Input: [B, C, H, W] occupancy map where C=Z layers (height slices)
    Output: [B, embed_dim] global scene embedding

    Based on SceneMI's scene encoder design:
    - Input: 48x48 spatial with 24 height channels
    - Patch size: 12 (results in 4x4=16 patches)
    - ViT with 6 layers, 16 heads, dim=1024
    """
    def __init__(
        self,
        scene_size: int = 48,
        scene_channels: int = 24,
        embed_dim: int = 512,
        vit_dim: int = 1024,
        vit_depth: int = 6,
        vit_heads: int = 16,
        vit_mlp_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.scene_size = scene_size
        self.scene_channels = scene_channels
        self.embed_dim = embed_dim

        if not VIT_AVAILABLE:
            raise ImportError(
                "vit_pytorch is required for GlobalSceneEncoder. "
                "Install with: pip install vit-pytorch"
            )

        # ViT for occupancy map processing
        # Patch size = scene_size // 4 to get 4x4 = 16 patches
        patch_size = scene_size // 4

        self.vit = ViT(
            image_size=scene_size,
            patch_size=patch_size,
            channels=scene_channels,
            num_classes=embed_dim,  # Output dimension
            dim=vit_dim,
            depth=vit_depth,
            heads=vit_heads,
            mlp_dim=vit_mlp_dim,
            dropout=dropout,
            emb_dropout=dropout,
        )

    def forward(self, occ_map: Tensor) -> Tensor:
        """
        Args:
            occ_map: [B, C, H, W] occupancy map
                     C = scene_channels (height layers)
                     H, W = scene_size (spatial dimensions)

        Returns:
            [B, embed_dim] - global scene embedding
        """
        return self.vit(occ_map)


def get_cross_attn_layer_indices(cross_attn_layers: str, num_layers: int) -> list:
    """Parse cross-attention layer specification.

    Args:
        cross_attn_layers: "all", "even", "odd", or comma-separated indices like "0,2,4,6"
        num_layers: total number of layers

    Returns:
        List of layer indices where cross-attention should be applied
    """
    if cross_attn_layers == "all":
        return list(range(num_layers))
    elif cross_attn_layers == "even":
        return list(range(0, num_layers, 2))
    elif cross_attn_layers == "odd":
        return list(range(1, num_layers, 2))
    else:
        # Custom: "0,2,4,6"
        return [int(x.strip()) for x in cross_attn_layers.split(",")]


class DiTEncoder(nn.Module):
    r"""TransformerEncoder is a stack of N encoder layers

    Args:
        encoder_layer: an instance of the TransformerEncoderLayer() class (required).
            Can also be None if encoder_layers list is provided.
        num_layers: the number of sub-encoder-layers in the encoder (required).
        norm: the layer normalization component (optional).
        encoder_layers: optional list of pre-created encoder layers. If provided,
            encoder_layer and num_layers are ignored.

    Examples::
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        >>> src = torch.rand(10, 32, 512)
        >>> out = transformer_encoder(src)
    """
    __constants__ = ['norm']

    def __init__(self, encoder_layer, num_layers, norm=None, encoder_layers=None):
        super(DiTEncoder, self).__init__()
        if encoder_layers is not None:
            # Use pre-created layers directly
            self.layers = nn.ModuleList(encoder_layers)
            self.num_layers = len(encoder_layers)
        else:
            self.layers = _get_clones(encoder_layer, num_layers)
            self.num_layers = num_layers
        self.norm = norm

    def forward(self,
                src: Tensor,
                c: Tensor,
                skip: Tensor = None,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                scene_tokens: Optional[Tensor] = None,
                scene_mask: Optional[Tensor] = None) -> Tensor:
        r"""Pass the input through the encoder layers in turn.

        Args:
            src: the sequence to the encoder (required).
            c: condition embedding [1, B, d_model].
            skip: skip connection tensor (optional).
            mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            scene_tokens: [N, B, d_model] encoded scene tokens for cross-attention (optional).
            scene_mask: [B, N] scene validity mask (optional, True=valid).

        Shape:
            see the docs in Transformer class.
        """
        output = src

        for mod in self.layers:
            output = mod(output,
                         c=c,
                         skip=skip,
                         src_mask=mask,
                         src_key_padding_mask=src_key_padding_mask,
                         scene_tokens=scene_tokens,
                         scene_mask=scene_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class MDM_DiT(nn.Module):
    """
    DiT-style MDM with:
    - Text conditioning via cross-attention (from old version)
    - Scene conditioning via Perceiver + cross-attention (from new version)
    - Grasp conditioning via AdaLN with last frame (from new version)
    - Global scene conditioning via ViT + AdaLN (from new version)
    """
    def __init__(self,
                 modeltype,
                 njoints,
                 nfeats,
                 num_actions,
                 translation,
                 pose_rep,
                 glob,
                 glob_rot,
                 latent_dim=256,
                 ff_size=1024,
                 num_layers=8,
                 num_heads=4,
                 dropout=0.1,
                 ablation=None,
                 activation="gelu",
                 legacy=False,
                 data_rep='rot6d',
                 dataset='amass',
                 clip_dim=512,
                 arch='trans_enc',
                 emb_trans_dec=False,
                 clip_version=None,
                 two_head=False,
                 use_precomputed_clip=False,
                 # Text encoder options
                 text_encoder_type="clip",
                 text_feature_dim=None,
                 siglip_model_name="google/siglip2-base-patch16-512",
                 # Initial position condition
                 use_initial_pos=False,
                 initial_pos_dim=117,
                 pos_embed_dim=512,
                 # Scene cross-attention condition (with Perceiver from new version)
                 use_scene_local=False,
                 scene_feature_dim=771,  # 3 (xyz) + 768 (langfeat) for HOT3D
                 cross_attn_layers="all",
                 max_scene_points=10000,
                 # Scene Perceiver bottleneck (compress N points to K tokens)
                 use_scene_perceiver=True,  # Use perceiver by default for efficiency
                 perceiver_num_latents=64,  # K: number of compressed tokens
                 perceiver_num_layers=2,  # Depth of perceiver
                 perceiver_num_heads=8,  # Attention heads in perceiver
                 # Object BPS encoding (AdaLN injection, from DiffH2O)
                 obj_enc=True,  # Always enabled by default (like mdm_unet)
                 obj_enc_dim=3072,  # BPS encoding dim (1024 basis points * 3)
                 # Grasp conditioning (AdaLN injection with last frame, from new version)
                 use_grasp_condition=False,
                 grasp_feature_dim=108,  # grasp pose dim (hand trajectory, excluding object)
                 # Global scene conditioning (ViT on occupancy map, SceneMI style, from new version)
                 use_scene_global=False,
                 scene_size=48,  # occupancy map spatial resolution
                 scene_channels=24,  # occupancy map height channels
                 vit_dim=1024,  # ViT internal dimension
                 vit_depth=6,  # ViT number of layers
                 vit_heads=16,  # ViT number of attention heads
                 vit_mlp_dim=2048,  # ViT MLP dimension
                 **kargs):
        super().__init__()

        self.use_precomputed_clip = use_precomputed_clip

        # Text encoder settings
        self.text_encoder_type = text_encoder_type
        self.siglip_model_name = siglip_model_name
        # Auto-set text feature dimension based on encoder type
        if text_feature_dim is None:
            from model.text_encoders import get_text_feature_dim
            self.text_feature_dim = get_text_feature_dim(text_encoder_type)
        else:
            self.text_feature_dim = text_feature_dim

        # Initial position condition
        self.use_initial_pos = use_initial_pos
        self.initial_pos_dim = initial_pos_dim
        self.pos_embed_dim = pos_embed_dim

        # Scene conditioning (cross-attention with optional Perceiver)
        self.use_scene_local = use_scene_local
        self.scene_feature_dim = scene_feature_dim
        self.cross_attn_layers = cross_attn_layers
        self.max_scene_points = max_scene_points

        # Scene Perceiver bottleneck settings
        self.use_scene_perceiver = use_scene_perceiver
        self.perceiver_num_latents = perceiver_num_latents
        self.perceiver_num_layers = perceiver_num_layers
        self.perceiver_num_heads = perceiver_num_heads

        # Object BPS encoding (AdaLN injection, from DiffH2O)
        self.obj_enc = obj_enc
        self.obj_enc_dim = obj_enc_dim

        # Grasp conditioning (AdaLN injection with last frame)
        self.use_grasp_condition = use_grasp_condition
        self.grasp_feature_dim = grasp_feature_dim

        # Global scene conditioning (ViT on occupancy map, SceneMI style)
        self.use_scene_global = use_scene_global
        self.scene_size = scene_size
        self.scene_channels = scene_channels
        self.vit_dim = vit_dim
        self.vit_depth = vit_depth
        self.vit_heads = vit_heads
        self.vit_mlp_dim = vit_mlp_dim

        self.legacy = legacy
        self.modeltype = modeltype
        self.njoints = njoints
        self.nfeats = nfeats
        self.num_actions = num_actions
        self.data_rep = data_rep
        self.dataset = dataset

        self.pose_rep = pose_rep
        self.glob = glob
        self.glob_rot = glob_rot
        self.translation = translation

        self.latent_dim = latent_dim

        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

        self.two_head = two_head
        if two_head:
            print('Using two head MDM')

        self.ablation = ablation
        self.activation = activation
        self.clip_dim = clip_dim
        self.action_emb = kargs.get('action_emb', None)

        self.input_feats = self.njoints * self.nfeats

        self.normalize_output = kargs.get('normalize_encoder_output', False)

        self.cond_mode = kargs.get('cond_mode', 'no_cond')
        self.cond_mask_prob = kargs.get('cond_mask_prob', 0.)
        self.arch = arch
        self.gru_emb_dim = self.latent_dim if self.arch == 'gru' else 0
        self.input_process = InputProcess(self.data_rep,
                                          self.input_feats + self.gru_emb_dim,
                                          self.latent_dim)

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim,
                                                       self.dropout)
        self.emb_trans_dec = emb_trans_dec

        scale_only = 'scale' in self.arch

        # Determine which layers should have cross-attention
        # Cross-attention is used for: text (always), scene (if enabled)
        self.use_text_cross_attention = 'text' in kargs.get('cond_mode', 'no_cond')
        self.use_cross_attention = self.use_text_cross_attention or self.use_scene_local
        if self.use_cross_attention:
            cross_attn_layer_indices = get_cross_attn_layer_indices(
                self.cross_attn_layers, self.num_layers)
            cond_types = []
            if self.use_text_cross_attention:
                cond_types.append("text")
            if self.use_scene_local:
                cond_types.append("scene")
            print(f"Cross-attention ({'+'.join(cond_types)}) enabled on layers: {cross_attn_layer_indices}")
        else:
            cross_attn_layer_indices = []

        if self.arch.startswith('dit_prenorm'):
            print("DiT prenorm")
            if self.use_cross_attention:
                print(f"  -> Cross-attention enabled for: text={self.use_text_cross_attention}, "
                      f"scene={self.use_scene_local}")
                # Create layers individually with cross-attention on selected layers
                encoder_layers = []
                for i in range(self.num_layers):
                    use_cross_attn = i in cross_attn_layer_indices
                    layer = DiTBlockPreNormWithCrossAttn(
                        d_model=self.latent_dim,
                        nhead=self.num_heads,
                        dim_feedforward=self.ff_size,
                        dropout=self.dropout,
                        activation=self.activation,
                        use_cross_attn=use_cross_attn)
                    encoder_layers.append(layer)
                seqTransEncoderLayer = None  # Will use encoder_layers directly
            else:
                seqTransEncoderLayer = DiTBlockPreNorm(
                    d_model=self.latent_dim,
                    nhead=self.num_heads,
                    dim_feedforward=self.ff_size,
                    dropout=self.dropout,
                    activation=self.activation)
            add_norm_before_pred = True
            use_skip_connection = False
        elif self.arch.startswith('dit_postnorm'):
            print("DiT postnorm")
            if self.use_cross_attention:
                print("WARNING: dit_postnorm does not support cross-attention. "
                      "Text/scene conditions will be IGNORED.")
            seqTransEncoderLayer = DiTBlockPostNorm(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_size,
                dropout=self.dropout,
                activation=self.activation)
            add_norm_before_pred = False
            use_skip_connection = False
        elif self.arch.startswith('dit_concatv2'):
            # needs to be before dit_concat due to the common prefix
            print(f"DiT concat v2 (scale only: {scale_only})")
            # supports 'dit_concatv2_scale'
            seqTransEncoderLayer = DiTBlockConcatV2(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_size,
                dropout=self.dropout,
                activation=self.activation,
                scale_only=scale_only)
            add_norm_before_pred = False
            use_skip_connection = True
        elif self.arch.startswith('dit_concatv3'):
            # the same as V2 but doesn't use the skip connection at the output module
            # needs to be before dit_concat due to the common prefix
            print(f"DiT concat v3 (scale only: {scale_only})")
            # supports 'dit_concatv2_scale'
            seqTransEncoderLayer = DiTBlockConcatV2(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_size,
                dropout=self.dropout,
                activation=self.activation,
                scale_only=scale_only)
            add_norm_before_pred = False
            use_skip_connection = False
        elif self.arch.startswith('dit_concat'):
            print("DiT concat")
            seqTransEncoderLayer = DiTBlockConcat(d_model=self.latent_dim,
                                                  nhead=self.num_heads,
                                                  dim_feedforward=self.ff_size,
                                                  dropout=self.dropout,
                                                  activation=self.activation)
            add_norm_before_pred = True
            use_skip_connection = True
        else:
            raise ValueError(
                'Please choose correct architecture [trans_enc, trans_dec, gru]'
            )

        # for predicting eps
        self.output_process = OutputProcess(self.data_rep,
                                            self.input_feats,
                                            self.latent_dim,
                                            self.njoints,
                                            self.nfeats,
                                            norm=add_norm_before_pred,
                                            zero=True,
                                            skip=use_skip_connection,
                                            scale_only=scale_only)
        if self.two_head:
            # predicting x0
            self.output_process2 = OutputProcess(self.data_rep,
                                                 self.input_feats,
                                                 self.latent_dim,
                                                 self.njoints,
                                                 self.nfeats,
                                                 norm=add_norm_before_pred,
                                                 zero=True,
                                                 skip=use_skip_connection,
                                                 scale_only=scale_only)

        # Create encoder - use pre-created layers if cross-attention is enabled
        if self.use_cross_attention and self.arch.startswith('dit_prenorm'):
            self.seqTransEncoder = DiTEncoder(
                encoder_layer=None,
                num_layers=self.num_layers,
                encoder_layers=encoder_layers)
        else:
            self.seqTransEncoder = DiTEncoder(
                seqTransEncoderLayer,
                num_layers=self.num_layers)

        self.embed_timestep = TimestepEmbedder(self.latent_dim,
                                               self.sequence_pos_encoder)

        # ============================================================
        # AdaLN conditions: timestep + initial_pos + grasp_pose + scene_global
        # These are concatenated and projected for DiT modulation
        # ============================================================
        adaln_cond_dim = self.latent_dim  # Base: timestep embedding

        # Initial position encoder (for AdaLN)
        if self.use_initial_pos:
            self.embed_initial_pos = InitialPosEncoder(
                input_dim=self.initial_pos_dim,
                embed_dim=self.pos_embed_dim
            )
            adaln_cond_dim += self.pos_embed_dim
            print(f'[AdaLN] EMBED INITIAL POS (dim={self.initial_pos_dim} -> {self.pos_embed_dim})')

        # Object BPS encoder (AdaLN injection, from DiffH2O)
        if self.obj_enc:
            self.embed_object = nn.Linear(self.obj_enc_dim, self.latent_dim)
            adaln_cond_dim += self.latent_dim
            print(f'[AdaLN] EMBED OBJECT BPS (dim={self.obj_enc_dim} -> {self.latent_dim})')

        # Grasp pose encoder (AdaLN injection with last frame, from new version)
        if self.use_grasp_condition:
            self.embed_grasp_pose = GraspPoseEncoder(
                input_dim=self.grasp_feature_dim,
                embed_dim=self.latent_dim,
            )
            adaln_cond_dim += self.latent_dim
            print(f'[AdaLN] EMBED GRASP POSE (dim={self.grasp_feature_dim} -> {self.latent_dim})')

        # Global scene encoder (ViT on occupancy map, AdaLN injection, from new version)
        if self.use_scene_global:
            self.embed_scene_global = GlobalSceneEncoder(
                scene_size=self.scene_size,
                scene_channels=self.scene_channels,
                embed_dim=self.latent_dim,
                vit_dim=self.vit_dim,
                vit_depth=self.vit_depth,
                vit_heads=self.vit_heads,
                vit_mlp_dim=self.vit_mlp_dim,
                dropout=self.dropout,
            )
            adaln_cond_dim += self.latent_dim
            print(f'[AdaLN] EMBED SCENE GLOBAL (ViT: {self.scene_size}x{self.scene_size}x{self.scene_channels} -> {self.latent_dim})')

        # AdaLN condition projection: concatenated global conditions -> latent_dim
        self.adaln_cond_proj = nn.Sequential(
            nn.Linear(adaln_cond_dim, self.latent_dim),
            nn.SiLU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )
        print(f'[AdaLN] COND PROJ (dim={adaln_cond_dim} -> {self.latent_dim})')

        # ============================================================
        # Cross-attention conditions: text + scene_local
        # These are projected to tokens for cross-attention
        # ============================================================
        if self.cond_mode != 'no_cond':
            if 'text' in self.cond_mode:
                # Text token encoder for cross-attention (from old version)
                # Projects text embedding to latent_dim tokens
                self.text_token_encoder = nn.Sequential(
                    nn.Linear(self.text_feature_dim, self.latent_dim),
                    nn.LayerNorm(self.latent_dim),
                    nn.GELU(),
                )
                print(f'[CrossAttn] TEXT TOKEN ENCODER ({self.text_encoder_type}, dim={self.text_feature_dim} -> {self.latent_dim})')
                self.clip_version = clip_version
                if self.use_precomputed_clip:
                    print('Using precomputed text features - skipping text model loading')
                    self.text_model = None
                else:
                    print(f'Loading {self.text_encoder_type.upper()} text encoder...')
                    self.text_model = self.load_and_freeze_text_encoder()
            if 'action' in self.cond_mode:
                self.embed_action = EmbedAction(self.num_actions, self.latent_dim)
                print('[AdaLN] EMBED ACTION')

        # Scene token encoder (cross-attention injection, with Perceiver from new version)
        if self.use_scene_local:
            if self.use_scene_perceiver:
                # Use Perceiver bottleneck: compress N points to K tokens
                # Preserves semantic features while reducing cross-attention cost
                self.scene_perceiver = ScenePerceiver(
                    num_latents=self.perceiver_num_latents,
                    latent_dim=self.latent_dim,
                    scene_feature_dim=self.scene_feature_dim,
                    num_heads=self.perceiver_num_heads,
                    num_layers=self.perceiver_num_layers,
                    dropout=self.dropout,
                )
                print(f'[CrossAttn] SCENE PERCEIVER (N points -> {self.perceiver_num_latents} tokens, '
                      f'{self.perceiver_num_layers} layers, preserves semantics)')
            else:
                # Direct encoding: project each point independently (original behavior)
                self.scene_token_encoder = SceneTokenEncoder(
                    input_dim=self.scene_feature_dim,
                    hidden_dim=self.latent_dim
                )
                print(f'[CrossAttn] SCENE TOKENS (dim={self.scene_feature_dim} -> {self.latent_dim})')

    def parameters_wo_clip(self):
        """Get all parameters excluding text encoders (CLIP or SigLIP)."""
        return [
            p for name, p in self.named_parameters()
            if not name.startswith('clip_model.') and not name.startswith('text_model.')
        ]

    def load_and_freeze_text_encoder(self):
        """Load and freeze text encoder based on text_encoder_type."""
        from model.text_encoders import get_text_encoder

        text_encoder = get_text_encoder(
            encoder_type=self.text_encoder_type,
            clip_version=self.clip_version,
            model_name=self.siglip_model_name,
            device="cpu"  # Will be moved to correct device later
        )

        # Freeze weights (already done in get_text_encoder, but make sure)
        text_encoder.eval()
        for p in text_encoder.parameters():
            p.requires_grad = False

        return text_encoder

    def load_and_freeze_clip(self, clip_version):
        """Legacy method for backward compatibility."""
        clip_model, clip_preprocess = clip.load(
            clip_version, device='cpu',
            jit=False)  # Must set jit=False for training
        clip.model.convert_weights(
            clip_model
        )  # Actually this line is unnecessary since clip by default already on float16

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model

    def mask_cond(self, cond, force_mask=False):
        bs, d = cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_mask_prob > 0.:
            mask = torch.bernoulli(
                torch.ones(bs, device=cond.device) * self.cond_mask_prob).view(
                    bs, 1)  # 1-> use null_cond, 0-> use real cond
            return cond * (1. - mask)
        else:
            return cond

    def encode_text(self, raw_text):
        """Encode text using the loaded text encoder (CLIP or SigLIP)."""
        # raw_text - list (batch_size length) of strings with input text prompts
        device = next(self.parameters()).device

        # Use the unified text encoder interface
        if self.text_model is not None:
            # Move text encoder to correct device if needed
            text_model_device = next(self.text_model.parameters()).device
            if text_model_device != device:
                self.text_model = self.text_model.to(device)
            return self.text_model.encode_text(raw_text)
        else:
            raise RuntimeError("Text model not loaded. Set use_precomputed_clip=False or provide clip_emb.")

    def forward(self, x, timesteps, y=None):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        y: dict containing:
            - 'text': list of strings (optional)
            - 'clip_emb': [B, 512] precomputed CLIP embeddings (optional)
            - 'action': [B] action indices (optional)
            - 'initial_pos': [B, initial_pos_dim] initial position (optional)
            - 'object_bps': list of [obj_enc_dim] BPS encodings (optional, for object geometry)
            - 'scene_points': [B, N, scene_feature_dim] scene point cloud (optional, for cross-attn)
                              If use_scene_perceiver=True, N points are compressed to K tokens
                              via learned cross-attention, preserving semantic features.
            - 'scene_mask': [B, N] scene validity mask (optional, True=valid)
            - 'occ_map': [B, C, H, W] occupancy map (optional, for global scene via ViT)
            - 'grasp_pose': [B, grasp_feature_dim] grasp pose (optional, last frame of grasp)
            - 'uncond': bool, force unconditional generation (optional)
        """
        bs, njoints, nfeats, nframes = x.shape
        device = next(self.parameters()).device
        force_mask = y.get('uncond', False)

        # ============================================================
        # AdaLN conditions: timestep + initial_pos + grasp_pose + scene_global
        # ============================================================
        adaln_cond_features = []

        # 1. Timestep embedding (always present)
        t_emb = self.embed_timestep(timesteps)  # [1, bs, latent_dim]
        adaln_cond_features.append(t_emb.squeeze(0))  # [bs, latent_dim]

        # 2. Initial position condition (AdaLN)
        if self.use_initial_pos:
            if 'initial_pos' in y and y['initial_pos'] is not None:
                initial_pos = y['initial_pos'].to(device).float()  # [B, initial_pos_dim]
                pos_emb = self.embed_initial_pos(initial_pos)  # [B, pos_embed_dim]
            else:
                # Provide zero embedding when condition is enabled but input is missing
                pos_emb = torch.zeros(bs, self.pos_embed_dim, device=device)
            adaln_cond_features.append(pos_emb)

        # 3. Object BPS condition (AdaLN, from DiffH2O)
        if self.obj_enc:
            if 'object_bps' in y and y['object_bps'] is not None:
                # object_bps is a list of tensors or numpy arrays, concatenate and reshape
                obj_bps_list = [torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in y['object_bps']]
                obj_bps = torch.cat(obj_bps_list).view(bs, -1).to(device).float()  # [B, obj_enc_dim]
                obj_emb = self.embed_object(self.mask_cond(obj_bps, force_mask=force_mask))  # [B, latent_dim]
            else:
                # Provide zero embedding when condition is enabled but input is missing
                obj_emb = torch.zeros(bs, self.latent_dim, device=device)
            adaln_cond_features.append(obj_emb)

        # 4. Grasp pose condition (AdaLN, from new version)
        if self.use_grasp_condition:
            if 'grasp_pose' in y and y['grasp_pose'] is not None:
                grasp_pose = y['grasp_pose'].to(device).float()  # [B, grasp_feature_dim]
                grasp_emb = self.embed_grasp_pose(grasp_pose)  # [B, latent_dim]
            else:
                # Provide zero embedding when condition is enabled but input is missing
                grasp_emb = torch.zeros(bs, self.latent_dim, device=device)
            adaln_cond_features.append(grasp_emb)

        # 5. Global scene condition (AdaLN, ViT on occupancy map, from new version)
        if self.use_scene_global:
            if 'occ_map' in y and y['occ_map'] is not None:
                occ_map = y['occ_map'].to(device).float()  # [B, C, H, W]
                scene_global_emb = self.embed_scene_global(occ_map)  # [B, latent_dim]
                # Apply classifier-free guidance masking (same as text)
                scene_global_emb = self.mask_cond(scene_global_emb, force_mask=force_mask)
            else:
                scene_global_emb = torch.zeros(bs, self.latent_dim, device=device)
            adaln_cond_features.append(scene_global_emb)

        # Concatenate AdaLN conditions and project
        adaln_combined = torch.cat(adaln_cond_features, dim=-1)  # [bs, adaln_cond_dim]
        emb = self.adaln_cond_proj(adaln_combined)  # [bs, latent_dim]
        emb = emb.unsqueeze(0)  # [1, bs, latent_dim] for transformer

        # ============================================================
        # Cross-attention conditions: text + scene_local
        # ============================================================
        cross_attn_tokens = None
        cross_attn_mask = None

        # 1. Text tokens (cross-attention, from old version)
        if self.use_text_cross_attention:
            # Use precomputed text embeddings if available
            if 'clip_emb' in y and y['clip_emb'] is not None:
                enc_text = y['clip_emb'].to(device).float()  # [B, text_feature_dim]
            else:
                # Fallback: load text model if not already loaded
                if self.text_model is None:
                    print(f'Loading {self.text_encoder_type.upper()} on-the-fly...')
                    self.text_model = self.load_and_freeze_text_encoder()
                    self.text_model = self.text_model.to(device)
                enc_text = self.encode_text(y['text'])
            # Apply conditioning mask for CFG
            enc_text = self.mask_cond(enc_text, force_mask=force_mask)
            # Project to tokens: [B, latent_dim] -> [1, B, latent_dim]
            text_tokens = self.text_token_encoder(enc_text).unsqueeze(0)  # [1, B, latent_dim]
            cross_attn_tokens = text_tokens
            # Text token is always valid
            cross_attn_mask = torch.ones(bs, 1, dtype=torch.bool, device=device)

        # 2. Scene tokens (cross-attention, with Perceiver from new version)
        if self.use_scene_local and 'scene_points' in y and y['scene_points'] is not None:
            scene_points = y['scene_points'].to(device).float()  # [B, N, F]
            scene_mask = y.get('scene_mask')
            if scene_mask is not None:
                scene_mask = scene_mask.to(device)  # [B, N]

            if self.use_scene_perceiver:
                # Use Perceiver: compress N points to K tokens
                # Returns: [K, B, d], [B, K]
                scene_tokens, scene_token_mask = self.scene_perceiver(
                    scene_points, scene_mask
                )
                # scene_tokens is already [K, B, d], scene_token_mask is [B, K] all True
            else:
                # Direct encoding: project each point independently
                scene_tokens = self.scene_token_encoder(scene_points)  # [B, N, latent_dim]
                scene_tokens = scene_tokens.permute(1, 0, 2)  # [N, B, latent_dim]
                if scene_mask is None:
                    scene_token_mask = torch.ones(bs, scene_tokens.shape[0], dtype=torch.bool, device=device)
                else:
                    scene_token_mask = scene_mask  # [B, N]

            # Concatenate with existing tokens
            if cross_attn_tokens is not None:
                cross_attn_tokens = torch.cat([cross_attn_tokens, scene_tokens], dim=0)
                cross_attn_mask = torch.cat([cross_attn_mask, scene_token_mask], dim=1)
            else:
                cross_attn_tokens = scene_tokens
                cross_attn_mask = scene_token_mask

        # Use unified naming for cross-attention
        scene_tokens_for_attn = cross_attn_tokens
        scene_mask_for_attn = cross_attn_mask

        x = self.input_process(x)

        # adding the timestep embed
        skip = x = self.sequence_pos_encoder(x)  # [seqlen, bs, d]
        x = self.seqTransEncoder(
            x, c=emb,
            skip=skip,
            scene_tokens=scene_tokens_for_attn,
            scene_mask=scene_mask_for_attn)  # [seqlen, bs, d]
        output = self.output_process(
            x, c=emb, skip=skip)  # [bs, njoints, nfeats, nframes]
        if self.two_head:
            # will also predict x0
            output2 = self.output_process2(x, c=emb, skip=skip)
            return output, output2
        else:
            return output

    def _apply(self, fn):
        super()._apply(fn)
        return self

    def train(self, *args, **kwargs):
        super().train(*args, **kwargs)
        return self


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, latent_dim, sequence_pos_encoder):
        super().__init__()
        self.latent_dim = latent_dim
        self.sequence_pos_encoder = sequence_pos_encoder

        time_embed_dim = self.latent_dim
        self.time_embed = nn.Sequential(
            nn.Linear(self.latent_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, timesteps):
        from diffusion.nn import timestep_embedding

        if timesteps.dtype in [torch.float32, torch.float64, torch.float16]:
            t_emb = timestep_embedding(timesteps, self.latent_dim)
            t_emb = t_emb.unsqueeze(1)
        else:
            t_emb = self.sequence_pos_encoder.pe[timesteps]

        return self.time_embed(t_emb).permute(1, 0, 2)


class InputProcess(nn.Module):
    def __init__(self, data_rep, input_feats, latent_dim):
        super().__init__()
        self.data_rep = data_rep
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)
        if self.data_rep == 'rot_vel':
            self.velEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        bs, njoints, nfeats, nframes = x.shape
        x = x.permute((3, 0, 1, 2)).reshape(nframes, bs, njoints * nfeats)

        if self.data_rep in ['rot6d', 'xyz', 'hml_vec']:
            x = self.poseEmbedding(x)  # [seqlen, bs, d]
            return x
        elif self.data_rep == 'rot_vel':
            first_pose = x[[0]]  # [1, bs, 150]
            first_pose = self.poseEmbedding(first_pose)  # [1, bs, d]
            vel = x[1:]  # [seqlen-1, bs, 150]
            vel = self.velEmbedding(vel)  # [seqlen-1, bs, d]
            return torch.cat((first_pose, vel), axis=0)  # [seqlen, bs, d]
        else:
            raise ValueError


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 cond_channels,
                 norm=True,
                 zero=True,
                 scale_only=False):
        super().__init__()
        self.norm_final = nn.LayerNorm(in_channels,
                                       elementwise_affine=False,
                                       eps=1e-6) if norm else nn.Identity()
        self.linear = nn.Linear(in_channels, out_channels, bias=True)

        self.scale_only = scale_only
        adaLN_width = in_channels if self.scale_only else 2 * in_channels
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(cond_channels, adaLN_width, bias=True))
        if zero:
            # zero init the output layer
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
            nn.init.zeros_(self.adaLN_modulation[1].weight)
            nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x, c):
        """
        Args:
            x: [seqlen, bs, d]
            c: [1, bs, d]
        """
        assert len(c.shape) == 3
        if self.scale_only:
            scale = self.adaLN_modulation(c)
            shift = None
        else:
            shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class OutputProcess(nn.Module):
    def __init__(self,
                 data_rep,
                 input_feats,
                 latent_dim,
                 njoints,
                 nfeats,
                 norm,
                 zero,
                 skip=False,
                 scale_only=False):
        super().__init__()
        self.data_rep = data_rep
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.njoints = njoints
        self.nfeats = nfeats
        self.skip = skip

        # with skip connection the output dimension is doubled
        self.effective_dim = self.latent_dim * 2 if self.skip else self.latent_dim
        self.poseFinal = FinalLayer(self.effective_dim,
                                    self.input_feats,
                                    self.latent_dim,
                                    norm,
                                    zero=zero,
                                    scale_only=scale_only)
        if self.data_rep == 'rot_vel':
            self.velFinal = FinalLayer(self.effective_dim,
                                       self.input_feats,
                                       self.latent_dim,
                                       norm,
                                       zero=zero,
                                       scale_only=scale_only)

    def forward(self, output, c, skip=None):
        if self.skip:
            # concat output with skip connection
            output = torch.cat([output, skip], dim=-1)

        nframes, bs, d = output.shape
        if self.data_rep in ['rot6d', 'xyz', 'hml_vec']:
            output = self.poseFinal(output, c=c)  # [seqlen, bs, 150]
        elif self.data_rep == 'rot_vel':
            first_pose = output[[0]]  # [1, bs, d]
            first_pose = self.poseFinal(first_pose, c=c)  # [1, bs, 150]
            vel = output[1:]  # [seqlen-1, bs, d]
            vel = self.velFinal(vel, c=c)  # [seqlen-1, bs, 150]
            output = torch.cat((first_pose, vel), axis=0)  # [seqlen, bs, 150]
        else:
            raise ValueError
        output = output.reshape(nframes, bs, self.njoints, self.nfeats)
        output = output.permute(1, 2, 3, 0)  # [bs, njoints, nfeats, nframes]
        return output


class EmbedAction(nn.Module):
    def __init__(self, num_actions, latent_dim):
        super().__init__()
        self.action_embedding = nn.Parameter(
            torch.randn(num_actions, latent_dim))

    def forward(self, input):
        idx = input[:, 0].to(torch.long)  # an index array must be long
        output = self.action_embedding[idx]
        return output
