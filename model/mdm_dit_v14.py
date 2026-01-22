"""
MDM_DiT_v14: V12 (T5-Large + TMR) + Perceiver Local Scene + ViT Global Scene

Key features:
1. Text conditioning: T5-large token sequence with cross-attention (from V12)
2. TMR alignment: Contrastive loss for text-motion correspondence (from V12)
3. Local scene: Perceiver-compressed cross-attention (from V9)
4. Global scene: ViT on occupancy map -> AdaLN injection (from V9)
5. Pose conditioning: Mask-based concatenation (from V12/CHOIS)
6. BPS object encoding: Concatenation per-frame (from V12/CHOIS)

This version combines:
- V12's T5-large text encoding with TMR alignment
- V9's Perceiver for local scene (compress N points to K tokens)
- V9's ViT for global scene (occupancy map -> AdaLN injection)

Complexity:
- Local: O(K * N) for Perceiver + O(T * K) per cross-attention layer (K << N)
- Global: O(P^2) for ViT where P = number of patches
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, List, Dict

# ViT for global scene encoding
try:
    from vit_pytorch import ViT
    VIT_AVAILABLE = True
except ImportError:
    VIT_AVAILABLE = False
    print("Warning: vit_pytorch not installed. Global scene encoding with ViT will not be available.")


def modulate(x, shift, scale):
    return x * (1 + scale) + (shift if shift is not None else 0)


class TMRAlignmentLoss(nn.Module):
    """
    TMR-style contrastive alignment loss for text-motion correspondence.

    Uses InfoNCE loss to align text and motion embeddings in a shared space.
    """
    def __init__(self, temperature: float = 0.7, learnable_temp: bool = True):
        super().__init__()
        if learnable_temp:
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / temperature))
        else:
            self.register_buffer('logit_scale', torch.ones([]) * np.log(1 / temperature))

    def forward(self, text_emb: torch.Tensor, motion_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute symmetric InfoNCE loss.

        Args:
            text_emb: [B, D] normalized text embeddings
            motion_emb: [B, D] normalized motion embeddings

        Returns:
            Dict with 'loss', 'loss_t2m', 'loss_m2t', 'acc_t2m', 'acc_m2t'
        """
        text_emb = F.normalize(text_emb, dim=-1)
        motion_emb = F.normalize(motion_emb, dim=-1)

        logit_scale = self.logit_scale.exp().clamp(max=100)
        logits = logit_scale * torch.matmul(text_emb, motion_emb.T)

        bs = logits.shape[0]
        labels = torch.arange(bs, device=logits.device)

        loss_t2m = F.cross_entropy(logits, labels)
        loss_m2t = F.cross_entropy(logits.T, labels)
        loss = (loss_t2m + loss_m2t) / 2

        with torch.no_grad():
            acc_t2m = (logits.argmax(dim=-1) == labels).float().mean()
            acc_m2t = (logits.T.argmax(dim=-1) == labels).float().mean()

        return {
            'loss': loss,
            'loss_t2m': loss_t2m,
            'loss_m2t': loss_m2t,
            'acc_t2m': acc_t2m,
            'acc_m2t': acc_m2t,
        }


class MotionEncoder(nn.Module):
    """
    Motion encoder for TMR alignment.

    Encodes motion sequences into fixed-size embeddings for contrastive learning.
    """
    def __init__(self,
                 input_dim: int,
                 latent_dim: int = 256,
                 output_dim: int = 512,
                 num_layers: int = 4,
                 num_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        self.input_proj = nn.Linear(input_dim, latent_dim)
        self.pos_encoder = PositionalEncoding(latent_dim, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=latent_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, output_dim),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_dim))

    def forward(self, motion: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode motion sequence to embedding.

        Args:
            motion: [B, D, T] or [B, J, F, T] motion sequence
            mask: [B, T] padding mask (1=valid, 0=padding)

        Returns:
            [B, output_dim] motion embedding
        """
        if motion.dim() == 4:
            bs, njoints, nfeats, nframes = motion.shape
            motion = motion.reshape(bs, njoints * nfeats, nframes)
        else:
            bs, d, nframes = motion.shape

        motion = motion.permute(2, 0, 1)
        x = self.input_proj(motion)

        cls_tokens = self.cls_token.expand(-1, bs, -1)
        x = torch.cat([cls_tokens, x], dim=0)
        x = self.pos_encoder(x)

        if mask is not None:
            cls_mask = torch.ones(bs, 1, device=mask.device)
            mask = torch.cat([cls_mask, mask], dim=1)
            src_key_padding_mask = (mask == 0)
        else:
            src_key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        cls_output = x[0]
        output = self.output_proj(cls_output)

        return output


class TextPooler(nn.Module):
    """Pool T5 token sequence to single embedding for alignment."""
    def __init__(self, input_dim: int, output_dim: int = 512, pool_type: str = 'mean'):
        super().__init__()
        self.pool_type = pool_type
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, text_tokens: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Pool text tokens to single embedding.

        Args:
            text_tokens: [B, S, D] text token sequence
            mask: [B, S] attention mask (1=valid, 0=padding)

        Returns:
            [B, output_dim] pooled embedding
        """
        if self.pool_type == 'mean':
            if mask is not None:
                mask = mask.unsqueeze(-1)
                pooled = (text_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                pooled = text_tokens.mean(dim=1)
        elif self.pool_type == 'first':
            pooled = text_tokens[:, 0]
        elif self.pool_type == 'last':
            if mask is not None:
                lengths = mask.sum(dim=1).long() - 1
                pooled = text_tokens[torch.arange(text_tokens.size(0)), lengths]
            else:
                pooled = text_tokens[:, -1]
        else:
            raise ValueError(f"Unknown pool_type: {self.pool_type}")

        return self.proj(pooled)


class ScenePerceiver(nn.Module):
    """Perceiver-style scene encoder that compresses N scene points to K latent tokens.

    Preserves both geometric (xyz) and semantic (language) features through
    learned cross-attention compression.
    """
    def __init__(
        self,
        num_latents: int = 64,
        latent_dim: int = 512,
        scene_feature_dim: int = 771,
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
            scene_mask: [B, N] validity mask (True=valid, False=padding)

        Returns:
            latents: [K, B, d] compressed scene tokens
            latent_mask: [B, K] all True
        """
        B, N, F = scene_points.shape
        device = scene_points.device

        # Project scene features: [B, N, F] -> [N, B, d]
        scene_emb = self.scene_proj(scene_points)
        scene_emb = scene_emb.permute(1, 0, 2)

        # Expand latents for batch: [K, d] -> [K, B, d]
        latents = self.latents.unsqueeze(1).expand(-1, B, -1).clone()

        # Prepare mask for cross-attention
        if scene_mask is not None:
            key_padding_mask = ~scene_mask
        else:
            key_padding_mask = None

        # Perceiver layers
        for i in range(self.num_layers):
            # Cross-attention
            latents_norm = self.cross_attn_norms[i](latents)
            cross_out, _ = self.cross_attn_layers[i](
                query=latents_norm,
                key=scene_emb,
                value=scene_emb,
                key_padding_mask=key_padding_mask,
            )
            latents = latents + cross_out

            # Self-attention
            latents_norm = self.self_attn_norms[i](latents)
            self_out, _ = self.self_attn_layers[i](
                query=latents_norm,
                key=latents_norm,
                value=latents_norm,
            )
            latents = latents + self_out

            # FFN
            latents = latents + self.ffn_layers[i](self.ffn_norms[i](latents))

        latent_mask = torch.ones(B, self.num_latents, dtype=torch.bool, device=device)

        return latents, latent_mask


class GlobalSceneEncoder(nn.Module):
    """ViT-based global scene encoder.

    Takes occupancy map as input and outputs a global scene embedding for AdaLN injection.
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

        patch_size = scene_size // 4

        self.vit = ViT(
            image_size=scene_size,
            patch_size=patch_size,
            channels=scene_channels,
            num_classes=embed_dim,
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

        Returns:
            [B, embed_dim] - global scene embedding
        """
        return self.vit(occ_map)


class DiTBlockPreNormCrossAttnWithScene(nn.Module):
    """
    DiT block with:
    - Self-attention with AdaLN modulation
    - Text cross-attention (T5 tokens)
    - Scene cross-attention (optional, Perceiver-compressed tokens)
    - FFN with AdaLN modulation
    """
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 use_scene_cross_attn=False):
        super().__init__()
        self.use_scene_cross_attn = use_scene_cross_attn

        # Self-attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # Text cross-attention
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_ca = nn.LayerNorm(d_model)
        self.dropout_ca = nn.Dropout(dropout)

        # Scene cross-attention (optional)
        if use_scene_cross_attn:
            self.scene_cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
            self.norm_scene = nn.LayerNorm(d_model)
            self.dropout_scene = nn.Dropout(dropout)

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        # AdaLN modulation: 9 base (self + text + FFN) + 3 for scene if used
        num_adaln_params = 9  # self-attn(3) + text-attn(3) + FFN(3)
        if use_scene_cross_attn:
            num_adaln_params += 3  # scene-attn(3)

        self.num_adaln_params = num_adaln_params
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, num_adaln_params * d_model, bias=True))
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                text_tokens=None,
                text_key_padding_mask=None,
                scene_tokens=None,
                scene_mask=None,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                **kwargs):
        """
        Args:
            src: [T, B, d_model] - motion sequence
            c: [1, B, d_model] - AdaLN condition (timestep + global scene)
            text_tokens: [S, B, d_model] - T5 text tokens for cross-attention
            text_key_padding_mask: [B, S] - text padding mask
            scene_tokens: [K, B, d_model] - Perceiver-compressed scene tokens
            scene_mask: [B, K] - scene validity mask (True=valid)
        """
        assert len(c.shape) == 3

        mod_params = self.adaLN_modulation(c).chunk(self.num_adaln_params, dim=-1)

        idx = 0
        shift_sa, scale_sa, gate_sa = mod_params[idx], mod_params[idx+1], mod_params[idx+2]
        idx += 3

        shift_ca, scale_ca, gate_ca = mod_params[idx], mod_params[idx+1], mod_params[idx+2]
        idx += 3

        if self.use_scene_cross_attn:
            shift_scene, scale_scene, gate_scene = mod_params[idx], mod_params[idx+1], mod_params[idx+2]
            idx += 3

        shift_ff, scale_ff, gate_ff = mod_params[idx], mod_params[idx+1], mod_params[idx+2]

        # Self-attention
        x = modulate(self.norm1(src), shift_sa, scale_sa)
        x = gate_sa * self.self_attn(x, x, x, attn_mask=src_mask,
                                      key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)

        # Text cross-attention
        if text_tokens is not None:
            x = modulate(self.norm_ca(src), shift_ca, scale_ca)
            x = gate_ca * self.cross_attn(
                x, text_tokens, text_tokens,
                key_padding_mask=text_key_padding_mask)[0]
            src = src + self.dropout_ca(x)

        # Scene cross-attention (Perceiver-compressed tokens)
        if self.use_scene_cross_attn and scene_tokens is not None:
            x = modulate(self.norm_scene(src), shift_scene, scale_scene)
            ca_key_padding_mask = ~scene_mask if scene_mask is not None else None
            x = gate_scene * self.scene_cross_attn(
                x, scene_tokens, scene_tokens,
                key_padding_mask=ca_key_padding_mask)[0]
            src = src + self.dropout_scene(x)

        # FFN
        x = modulate(self.norm2(src), shift_ff, scale_ff)
        x = gate_ff * self.linear2(self.dropout(self.activation(self.linear1(x))))
        src = src + self.dropout2(x)

        return src


class DiTEncoderCrossAttnWithScene(nn.Module):
    """Encoder stack for DiT blocks with text and scene cross-attention."""
    def __init__(self, encoder_layer, num_layers, norm=None, encoder_layers=None):
        super().__init__()
        if encoder_layers is not None:
            self.layers = nn.ModuleList(encoder_layers)
        else:
            self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self,
                src: Tensor,
                c: Tensor,
                text_tokens: Tensor = None,
                text_key_padding_mask: Tensor = None,
                scene_tokens: Tensor = None,
                scene_mask: Tensor = None,
                skip: Tensor = None,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        output = src

        for mod in self.layers:
            output = mod(output,
                         c=c,
                         text_tokens=text_tokens,
                         text_key_padding_mask=text_key_padding_mask,
                         scene_tokens=scene_tokens,
                         scene_mask=scene_mask,
                         skip=skip,
                         src_mask=mask,
                         src_key_padding_mask=src_key_padding_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}")


def get_cross_attn_layer_indices(cross_attn_layers: str, num_layers: int) -> list:
    """Parse cross-attention layer specification."""
    if cross_attn_layers == "all":
        return list(range(num_layers))
    elif cross_attn_layers == "even":
        return list(range(0, num_layers, 2))
    elif cross_attn_layers == "odd":
        return list(range(1, num_layers, 2))
    else:
        return [int(x.strip()) for x in cross_attn_layers.split(",")]


class MDM_DiT_v14(nn.Module):
    """
    DiT-style MDM with T5-Large + TMR + Perceiver Local Scene + ViT Global Scene:
    - Text: T5-large token sequence with cross-attention
    - Alignment: TMR-style contrastive loss during training
    - Local Scene: Perceiver-compressed cross-attention
    - Global Scene: ViT on occupancy map -> AdaLN injection
    - Pose/BPS: CHOIS-style concatenation conditioning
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
                 arch='dit_v14_prenorm',
                 emb_trans_dec=False,
                 clip_version=None,
                 two_head=False,
                 use_precomputed_clip=False,
                 # T5 encoder options
                 text_encoder_type="t5",
                 t5_model_name="google/flan-t5-large",
                 text_feature_dim=None,
                 text_max_length=77,
                 # TMR alignment options
                 use_tmr_alignment=True,
                 tmr_align_dim=512,
                 tmr_temperature=0.7,
                 tmr_loss_weight=0.1,
                 tmr_motion_encoder_layers=4,
                 # Mask-based pose conditioning
                 use_pose_cond=True,
                 pose_cond_type='grasp',
                 grasp_frame=49,
                 # BPS object encoding
                 use_bps=False,
                 bps_dim=3072,
                 bps_hidden_dim=256,
                 # Local scene with Perceiver (from V9)
                 use_scene_local=False,
                 scene_feature_dim=771,  # 3 (xyz) + 768 (langfeat)
                 cross_attn_layers="all",
                 max_scene_points=10000,
                 perceiver_num_latents=64,
                 perceiver_num_layers=2,
                 perceiver_num_heads=8,
                 # Global scene with ViT (from V9)
                 use_scene_global=False,
                 scene_size=48,
                 scene_channels=24,
                 vit_dim=1024,
                 vit_depth=6,
                 vit_heads=16,
                 vit_mlp_dim=2048,
                 **kargs):
        super().__init__()

        self.use_precomputed_clip = use_precomputed_clip

        # T5 encoder settings
        self.text_encoder_type = "t5"
        self.t5_model_name = t5_model_name
        self.text_max_length = text_max_length

        # Set text feature dimension based on T5 model
        if "large" in t5_model_name:
            self.text_feature_dim = 1024
        elif "base" in t5_model_name:
            self.text_feature_dim = 768
        elif "small" in t5_model_name:
            self.text_feature_dim = 512
        elif "xl" in t5_model_name:
            self.text_feature_dim = 2048
        else:
            self.text_feature_dim = 1024

        # TMR alignment settings
        self.use_tmr_alignment = use_tmr_alignment
        self.tmr_align_dim = tmr_align_dim
        self.tmr_loss_weight = tmr_loss_weight

        # Mask-based pose conditioning
        self.use_pose_cond = use_pose_cond
        self.pose_cond_type = pose_cond_type
        self.grasp_frame = grasp_frame

        # BPS object encoding
        self.use_bps = use_bps
        self.bps_dim = bps_dim
        self.bps_hidden_dim = bps_hidden_dim

        # Local scene with Perceiver (from V9)
        self.use_scene_local = use_scene_local
        self.scene_feature_dim = scene_feature_dim
        self.cross_attn_layers = cross_attn_layers
        self.max_scene_points = max_scene_points
        self.perceiver_num_latents = perceiver_num_latents
        self.perceiver_num_layers = perceiver_num_layers
        self.perceiver_num_heads = perceiver_num_heads

        # Global scene with ViT (from V9)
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

        # Calculate concatenated input dimension
        concat_input_dim = self.input_feats + self.gru_emb_dim
        if self.use_pose_cond:
            concat_input_dim += self.input_feats
        if self.use_bps:
            concat_input_dim += self.bps_hidden_dim

        self.input_process = InputProcessConcat(
            self.data_rep,
            concat_input_dim,
            self.latent_dim
        )
        print(f'[v14 Input] Concat dim: {concat_input_dim} (motion={self.input_feats}, '
              f'pose_cond={self.input_feats if self.use_pose_cond else 0}, '
              f'bps={self.bps_hidden_dim if self.use_bps else 0})')

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)
        self.emb_trans_dec = emb_trans_dec

        # Determine which layers should have scene cross-attention
        if self.use_scene_local:
            scene_cross_attn_layer_indices = get_cross_attn_layer_indices(
                self.cross_attn_layers, self.num_layers)
            print(f"Scene cross-attention (Perceiver) enabled on layers: {scene_cross_attn_layer_indices}")
        else:
            scene_cross_attn_layer_indices = []

        # Build DiT encoder with scene cross-attention
        print(f"DiT v14 prenorm (T5-large + TMR + Perceiver + ViT: {t5_model_name})")
        encoder_layers = []
        for i in range(self.num_layers):
            use_scene_ca = i in scene_cross_attn_layer_indices
            layer = DiTBlockPreNormCrossAttnWithScene(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_size,
                dropout=self.dropout,
                activation=self.activation,
                use_scene_cross_attn=use_scene_ca)
            encoder_layers.append(layer)
        add_norm_before_pred = True
        use_skip_connection = False

        # Output process
        self.output_process = OutputProcess(self.data_rep,
                                            self.input_feats,
                                            self.latent_dim,
                                            self.njoints,
                                            self.nfeats,
                                            norm=add_norm_before_pred,
                                            zero=True,
                                            skip=use_skip_connection,
                                            scale_only=False)
        if self.two_head:
            self.output_process2 = OutputProcess(self.data_rep,
                                                 self.input_feats,
                                                 self.latent_dim,
                                                 self.njoints,
                                                 self.nfeats,
                                                 norm=add_norm_before_pred,
                                                 zero=True,
                                                 skip=use_skip_connection,
                                                 scale_only=False)

        self.seqTransEncoder = DiTEncoderCrossAttnWithScene(
            encoder_layer=None,
            num_layers=self.num_layers,
            encoder_layers=encoder_layers)

        self.embed_timestep = TimestepEmbedder(self.latent_dim, self.sequence_pos_encoder)

        # ============================================================
        # Text: T5 projection for cross-attention
        # ============================================================
        if self.cond_mode != 'no_cond':
            if 'text' in self.cond_mode:
                self.text_proj = nn.Sequential(
                    nn.Linear(self.text_feature_dim, self.latent_dim),
                    nn.LayerNorm(self.latent_dim),
                )
                print(f'[v14 CrossAttn] T5: {t5_model_name} ({self.text_feature_dim} -> {self.latent_dim})')
                self.clip_version = clip_version
                if self.use_precomputed_clip:
                    print('Using precomputed T5 features - skipping T5 loading')
                    self.text_model = None
                else:
                    print(f'Loading T5 encoder: {t5_model_name}...')
                    self.text_model = self.load_and_freeze_text_encoder()
            if 'action' in self.cond_mode:
                self.embed_action = EmbedAction(self.num_actions, self.latent_dim)
                print('[AdaLN] EMBED ACTION')

        # ============================================================
        # TMR Alignment Components
        # ============================================================
        if self.use_tmr_alignment:
            self.motion_encoder = MotionEncoder(
                input_dim=self.input_feats,
                latent_dim=self.latent_dim,
                output_dim=self.tmr_align_dim,
                num_layers=tmr_motion_encoder_layers,
                num_heads=self.num_heads,
                dropout=self.dropout
            )
            print(f'[v14 TMR] Motion Encoder: {self.input_feats} -> {self.tmr_align_dim}')

            self.text_pooler = TextPooler(
                input_dim=self.text_feature_dim,
                output_dim=self.tmr_align_dim,
                pool_type='mean'
            )
            print(f'[v14 TMR] Text Pooler: {self.text_feature_dim} -> {self.tmr_align_dim}')

            self.tmr_loss = TMRAlignmentLoss(
                temperature=tmr_temperature,
                learnable_temp=True
            )
            print(f'[v14 TMR] Contrastive Loss: temp={tmr_temperature}, weight={tmr_loss_weight}')

        # ============================================================
        # Local Scene Perceiver (from V9)
        # ============================================================
        if self.use_scene_local:
            self.scene_perceiver = ScenePerceiver(
                num_latents=self.perceiver_num_latents,
                latent_dim=self.latent_dim,
                scene_feature_dim=self.scene_feature_dim,
                num_heads=self.perceiver_num_heads,
                num_layers=self.perceiver_num_layers,
                dropout=self.dropout,
            )
            print(f'[v14 CrossAttn] SCENE PERCEIVER (N points -> {self.perceiver_num_latents} tokens, '
                  f'{self.perceiver_num_layers} layers)')

        # ============================================================
        # Global Scene Encoder with ViT (from V9)
        # ============================================================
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
            # Zero-init ViT output for smooth transition from V12
            # Initial scene_emb = 0, so emb = timestep_emb (same as V12)
            self._zero_init_global_scene()
            print(f'[v14 AdaLN] GLOBAL SCENE ViT ({self.scene_size}x{self.scene_size}x{self.scene_channels} -> {self.latent_dim}) [zero-init]')

        # Pose and BPS conditioning
        if self.use_pose_cond:
            if self.pose_cond_type == 'grasp':
                print(f'[Concat] POSE COND: frame 0 (grasp model)')
            else:
                print(f'[Concat] POSE COND: frames 0 and {self.grasp_frame} (full model)')

        if self.use_bps:
            self.bps_encoder = nn.Sequential(
                nn.Linear(self.bps_dim, 512),
                nn.ReLU(),
                nn.Linear(512, self.bps_hidden_dim),
            )
            print(f'[Concat] BPS ENCODER ({self.bps_dim} -> 512 -> {self.bps_hidden_dim})')

    def _zero_init_global_scene(self):
        """Zero-init the ViT output projection so initial scene_emb = 0.

        This ensures smooth transition from V12 weights during staged training.
        Initial behavior: emb = timestep_emb + 0 = timestep_emb (same as V12)
        The ViT gradually learns meaningful scene embeddings during training.
        """
        if hasattr(self.embed_scene_global, 'vit') and hasattr(self.embed_scene_global.vit, 'mlp_head'):
            # vit_pytorch ViT has mlp_head as the final classification head
            mlp_head = self.embed_scene_global.vit.mlp_head
            if isinstance(mlp_head, nn.Sequential):
                # Find the last Linear layer
                for layer in reversed(list(mlp_head.children())):
                    if isinstance(layer, nn.Linear):
                        nn.init.zeros_(layer.weight)
                        nn.init.zeros_(layer.bias)
                        break
            elif isinstance(mlp_head, nn.Linear):
                nn.init.zeros_(mlp_head.weight)
                nn.init.zeros_(mlp_head.bias)

    def parameters_wo_clip(self):
        """Get all parameters excluding text encoders."""
        return [
            p for name, p in self.named_parameters()
            if not name.startswith('clip_model.') and not name.startswith('text_model.')
        ]

    def load_and_freeze_text_encoder(self):
        """Load T5 encoder."""
        from model.text_encoders import get_text_encoder

        text_encoder = get_text_encoder(
            encoder_type="t5",
            model_name=self.t5_model_name,
            max_length=self.text_max_length,
            device="cpu"
        )

        text_encoder.eval()
        for p in text_encoder.parameters():
            p.requires_grad = False

        return text_encoder

    def mask_cond(self, cond, force_mask=False):
        """Mask conditioning for classifier-free guidance."""
        bs = cond.shape[0]
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_mask_prob > 0.:
            mask = torch.bernoulli(
                torch.ones(bs, device=cond.device) * self.cond_mask_prob)
            if cond.dim() == 3:
                mask = mask.view(bs, 1, 1)
            else:
                mask = mask.view(bs, 1)
            return cond * (1. - mask)
        else:
            return cond

    def encode_text(self, raw_text):
        """Encode text using T5."""
        device = next(self.parameters()).device

        if self.text_model is not None:
            text_model_device = next(self.text_model.parameters()).device
            if text_model_device != device:
                self.text_model = self.text_model.to(device)
            return self.text_model.encode_text(raw_text)
        else:
            raise RuntimeError("Text model not loaded.")

    def encode_text_with_mask(self, raw_text):
        """Encode text and return attention mask."""
        device = next(self.parameters()).device

        if self.text_model is not None:
            text_model_device = next(self.text_model.parameters()).device
            if text_model_device != device:
                self.text_model = self.text_model.to(device)
            return self.text_model.encode_text_with_mask(raw_text)
        else:
            raise RuntimeError("Text model not loaded.")

    def create_cond_mask(self, bs, nframes, device):
        """Create conditioning mask for pose inpainting."""
        cond_mask = torch.ones(bs, nframes, device=device)

        if self.pose_cond_type == 'grasp':
            cond_mask[:, 0] = 0
        else:
            cond_mask[:, 0] = 0
            if self.grasp_frame < nframes:
                cond_mask[:, self.grasp_frame] = 0

        return cond_mask

    def compute_tmr_loss(self, x_start: torch.Tensor, text_emb: torch.Tensor,
                         text_mask: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """
        Compute TMR contrastive alignment loss.

        Args:
            x_start: [B, J, F, T] clean motion
            text_emb: [B, S, D] T5 text embeddings
            text_mask: [B, S] attention mask

        Returns:
            Dict with alignment loss and metrics
        """
        if not self.use_tmr_alignment:
            return {'tmr_loss': torch.tensor(0.0, device=x_start.device)}

        motion_emb = self.motion_encoder(x_start)
        text_pooled = self.text_pooler(text_emb, text_mask)
        loss_dict = self.tmr_loss(text_pooled, motion_emb)
        loss_dict['tmr_loss'] = loss_dict['loss'] * self.tmr_loss_weight

        return loss_dict

    def forward(self, x, timesteps, y=None):
        """
        x: [B, njoints, nfeats, T] - noisy motion
        timesteps: [B] - diffusion timesteps
        y: dict with:
            - 'text': list of strings
            - 't5_emb': [B, S, D] precomputed T5 embeddings
            - 't5_mask': [B, S] attention mask
            - 'x_start': [B, njoints, nfeats, T] clean motion
            - 'object_bps': [B, bps_dim] BPS encoding
            - 'scene_points': [B, N, scene_feature_dim] scene point cloud
            - 'scene_mask': [B, N] scene validity mask
            - 'occ_map': [B, C, H, W] occupancy map
            - 'uncond': bool

        Returns:
            If training with TMR: (output, tmr_loss_dict)
            Otherwise: output
        """
        bs, njoints, nfeats, nframes = x.shape
        device = next(self.parameters()).device
        force_mask = y.get('uncond', False)

        # ============================================================
        # Timestep embedding
        # ============================================================
        emb = self.embed_timestep(timesteps)

        if 'action' in self.cond_mode:
            action_emb = self.embed_action(y['action'])
            emb = emb + self.mask_cond(action_emb, force_mask=force_mask).unsqueeze(0)

        # ============================================================
        # Global scene condition (ViT on occupancy map -> AdaLN)
        # ============================================================
        if self.use_scene_global and 'occ_map' in y and y['occ_map'] is not None:
            occ_map = y['occ_map'].to(device).float()
            scene_global_emb = self.embed_scene_global(occ_map)
            scene_global_emb = self.mask_cond(scene_global_emb, force_mask=force_mask)
            emb = emb + scene_global_emb.unsqueeze(0)

        # ============================================================
        # Text: T5 sequence cross-attention
        # ============================================================
        text_tokens = None
        text_key_padding_mask = None
        enc_text_raw = None
        text_mask_raw = None

        if 'text' in self.cond_mode:
            if 't5_emb' in y and y['t5_emb'] is not None:
                enc_text = y['t5_emb'].to(device).float()
                text_mask = y.get('t5_mask', None)
                if text_mask is not None:
                    text_mask = text_mask.to(device)
                enc_text_raw = enc_text
                text_mask_raw = text_mask
                if text_mask is not None:
                    text_key_padding_mask = (text_mask == 0).to(device)
            else:
                if self.text_model is None:
                    print(f'Loading T5 encoder on-the-fly: {self.t5_model_name}...')
                    self.text_model = self.load_and_freeze_text_encoder()
                    self.text_model = self.text_model.to(device)
                enc_text, text_mask = self.encode_text_with_mask(y['text'])
                enc_text = enc_text.to(device)
                text_mask = text_mask.to(device)
                enc_text_raw = enc_text
                text_mask_raw = text_mask
                text_key_padding_mask = (text_mask == 0).to(device)

            enc_text = self.mask_cond(enc_text, force_mask=force_mask)
            text_tokens = self.text_proj(enc_text)
            text_tokens = text_tokens.permute(1, 0, 2)

        # ============================================================
        # Local scene tokens (Perceiver-compressed)
        # ============================================================
        scene_tokens = None
        scene_mask = None
        if self.use_scene_local and 'scene_points' in y and y['scene_points'] is not None:
            scene_points = y['scene_points'].to(device).float()
            scene_mask_input = y.get('scene_mask')
            if scene_mask_input is not None:
                scene_mask_input = scene_mask_input.to(device)

            # Compress N points to K tokens via Perceiver
            scene_tokens, scene_mask = self.scene_perceiver(
                scene_points, scene_mask_input
            )
            # scene_tokens: [K, B, d], scene_mask: [B, K]

        # ============================================================
        # Concatenation conditions: pose_cond + BPS
        # ============================================================
        if self.use_pose_cond:
            if 'x_start' in y and y['x_start'] is not None:
                x_start = y['x_start'].to(device).float()

                if 'cond_mask' in y and y['cond_mask'] is not None:
                    cond_mask = y['cond_mask'].to(device).float()
                else:
                    cond_mask = self.create_cond_mask(bs, nframes, device)

                cond_mask_expanded = cond_mask.unsqueeze(1).unsqueeze(2)
                x_pose_cond = x_start * (1 - cond_mask_expanded)
            else:
                x_pose_cond = torch.zeros_like(x)

        if self.use_bps:
            if 'object_bps' in y and y['object_bps'] is not None:
                if isinstance(y['object_bps'], list):
                    obj_bps = torch.stack([
                        torch.from_numpy(b) if isinstance(b, np.ndarray) else b
                        for b in y['object_bps']
                    ]).to(device).float()
                else:
                    obj_bps = y['object_bps'].to(device).float()

                if obj_bps.dim() == 1:
                    obj_bps = obj_bps.unsqueeze(0)
                if obj_bps.dim() > 2:
                    obj_bps = obj_bps.reshape(obj_bps.shape[0], -1)

                bps_feat = self.bps_encoder(obj_bps)
                bps_feat = bps_feat.unsqueeze(-1).unsqueeze(-1)
                bps_feat = bps_feat.expand(-1, -1, 1, nframes)
            else:
                bps_feat = torch.zeros(bs, self.bps_hidden_dim, 1, nframes, device=device)

        # Concatenate features
        x_flat = x.reshape(bs, njoints * nfeats, nframes)
        concat_flat = [x_flat]

        if self.use_pose_cond:
            x_pose_cond_flat = x_pose_cond.reshape(bs, njoints * nfeats, nframes)
            concat_flat.append(x_pose_cond_flat)

        if self.use_bps:
            bps_flat = bps_feat.reshape(bs, self.bps_hidden_dim, nframes)
            concat_flat.append(bps_flat)

        x_concat = torch.cat(concat_flat, dim=1)
        x_concat = x_concat.unsqueeze(1)

        x = self.input_process(x_concat)

        # DiT encoder with text and scene cross-attention
        skip = x = self.sequence_pos_encoder(x)
        x = self.seqTransEncoder(x, c=emb, text_tokens=text_tokens,
                                  text_key_padding_mask=text_key_padding_mask,
                                  scene_tokens=scene_tokens, scene_mask=scene_mask, skip=skip)
        output = self.output_process(x, c=emb, skip=skip)

        # ============================================================
        # TMR Alignment Loss (training only)
        # ============================================================
        tmr_loss_dict = None
        if self.training and self.use_tmr_alignment and 'x_start' in y and y['x_start'] is not None:
            if enc_text_raw is not None:
                tmr_loss_dict = self.compute_tmr_loss(
                    y['x_start'].to(device).float(),
                    enc_text_raw,
                    text_mask_raw
                )

        if self.two_head:
            output2 = self.output_process2(x, c=emb, skip=skip)
            if tmr_loss_dict is not None:
                return output, output2, tmr_loss_dict
            return output, output2
        else:
            if tmr_loss_dict is not None:
                return output, tmr_loss_dict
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


class InputProcessConcat(nn.Module):
    def __init__(self, data_rep, input_feats, latent_dim):
        super().__init__()
        self.data_rep = data_rep
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        bs, _, total_dim, nframes = x.shape
        x = x.squeeze(1)
        x = x.permute(2, 0, 1)
        x = self.poseEmbedding(x)
        return x


class FinalLayer(nn.Module):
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
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
            nn.init.zeros_(self.adaLN_modulation[1].weight)
            nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x, c):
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
            output = torch.cat([output, skip], dim=-1)

        nframes, bs, d = output.shape
        if self.data_rep in ['rot6d', 'xyz', 'hml_vec']:
            output = self.poseFinal(output, c=c)
        elif self.data_rep == 'rot_vel':
            first_pose = output[[0]]
            first_pose = self.poseFinal(first_pose, c=c)
            vel = output[1:]
            vel = self.velFinal(vel, c=c)
            output = torch.cat((first_pose, vel), axis=0)
        else:
            raise ValueError
        output = output.reshape(nframes, bs, self.njoints, self.nfeats)
        output = output.permute(1, 2, 3, 0)
        return output


class EmbedAction(nn.Module):
    def __init__(self, num_actions, latent_dim):
        super().__init__()
        self.action_embedding = nn.Parameter(
            torch.randn(num_actions, latent_dim))

    def forward(self, input):
        idx = input[:, 0].to(torch.long)
        output = self.action_embedding[idx]
        return output
