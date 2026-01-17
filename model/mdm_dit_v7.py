"""
MDM_DiT_v7: DiT with CHOIS-style conditioning + Text Cross-Attention

Key changes from v6:
1. Text conditioning: Cross-attention (like v5) instead of AdaLN
2. Keep mask-based pose conditioning via concatenation (from v6/CHOIS)
3. Keep BPS concatenation per-frame (from v6/CHOIS)

This combines:
- Text: Cross-attention (more expressive, like v5)
- Pose: Mask-based inpainting (CHOIS style)
- BPS: Concatenation per-frame (CHOIS style)
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import clip
from typing import Optional, Tuple


def modulate(x, shift, scale):
    # support shift and without shift
    return x * (1 + scale) + (shift if shift is not None else 0)


class DiTBlockPreNormCrossAttn(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning
    AND cross-attention for text conditioning.
    """
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu"):
        super().__init__()
        # Self-attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # Cross-attention for text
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

        # AdaLN modulation for self-attention + cross-attention + FFN
        # 6 params for self-attn (shift, scale, gate) + 3 for cross-attn (shift, scale, gate) + 3 for FFN
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 9 * d_model, bias=True))
        # AdaLN-Zero init
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                text_tokens=None,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                **kwargs):
        """
        Args:
            src: [t, bs, d_model] - motion sequence
            c: [1, bs, d_model] - AdaLN condition (timestep)
            text_tokens: [num_tokens, bs, d_model] - text tokens for cross-attention
        """
        assert len(c.shape) == 3

        # Get modulation parameters
        mod_params = self.adaLN_modulation(c).chunk(9, dim=-1)
        shift_sa, scale_sa, gate_sa = mod_params[0], mod_params[1], mod_params[2]
        shift_ca, scale_ca, gate_ca = mod_params[3], mod_params[4], mod_params[5]
        shift_ff, scale_ff, gate_ff = mod_params[6], mod_params[7], mod_params[8]

        # Self-attention with AdaLN
        x = modulate(self.norm1(src), shift_sa, scale_sa)
        x = gate_sa * self.self_attn(x, x, x, attn_mask=src_mask,
                                      key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)

        # Cross-attention with text (if provided)
        if text_tokens is not None:
            x = modulate(self.norm_ca(src), shift_ca, scale_ca)
            x = gate_ca * self.cross_attn(x, text_tokens, text_tokens)[0]
            src = src + self.dropout_ca(x)

        # FFN with AdaLN
        x = modulate(self.norm2(src), shift_ff, scale_ff)
        x = gate_ff * self.linear2(self.dropout(self.activation(self.linear1(x))))
        src = src + self.dropout2(x)

        return src


class DiTEncoderCrossAttn(nn.Module):
    """Encoder stack for DiT blocks with cross-attention."""
    __constants__ = ['norm']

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
                skip: Tensor = None,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        output = src

        for mod in self.layers:
            output = mod(output,
                         c=c,
                         text_tokens=text_tokens,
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


class MDM_DiT_v7(nn.Module):
    """
    DiT-style MDM with:
    - Text conditioning via Cross-Attention (like v5)
    - Mask-based pose conditioning via concatenation (like v6/CHOIS)
    - BPS object encoding via concatenation per-frame (like v6/CHOIS)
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
                 arch='dit_v7_prenorm',
                 emb_trans_dec=False,
                 clip_version=None,
                 two_head=False,
                 use_precomputed_clip=False,
                 # Text encoder options
                 text_encoder_type="clip",
                 text_feature_dim=None,
                 siglip_model_name="google/siglip2-base-patch16-512",
                 # Number of text tokens for cross-attention
                 num_text_tokens=4,
                 # Mask-based pose conditioning (replaces initial_pos)
                 use_pose_cond=True,
                 pose_cond_type='grasp',  # 'grasp' (frame 0) or 'full' (frames 0 and 49)
                 grasp_frame=49,  # which frame is the grasp pose for 'full' mode
                 # BPS object encoding (CHOIS style concatenation)
                 use_bps=False,
                 bps_dim=3072,  # 1024 * 3
                 bps_hidden_dim=256,
                 **kargs):
        super().__init__()

        self.use_precomputed_clip = use_precomputed_clip

        # Text encoder settings
        self.text_encoder_type = text_encoder_type
        self.siglip_model_name = siglip_model_name
        self.num_text_tokens = num_text_tokens
        # Auto-set text feature dimension based on encoder type
        if text_feature_dim is None:
            from model.text_encoders import get_text_feature_dim
            self.text_feature_dim = get_text_feature_dim(text_encoder_type)
        else:
            self.text_feature_dim = text_feature_dim

        # Mask-based pose conditioning
        self.use_pose_cond = use_pose_cond
        self.pose_cond_type = pose_cond_type
        self.grasp_frame = grasp_frame

        # BPS object encoding
        self.use_bps = use_bps
        self.bps_dim = bps_dim
        self.bps_hidden_dim = bps_hidden_dim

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
        # Input = x_noisy + x_pose_cond + bps_feat
        concat_input_dim = self.input_feats + self.gru_emb_dim
        if self.use_pose_cond:
            concat_input_dim += self.input_feats  # x_pose_cond has same dim as motion
        if self.use_bps:
            concat_input_dim += self.bps_hidden_dim

        self.input_process = InputProcessConcat(
            self.data_rep,
            concat_input_dim,
            self.latent_dim
        )
        print(f'[Input] Concat dim: {concat_input_dim} (motion={self.input_feats}, '
              f'pose_cond={self.input_feats if self.use_pose_cond else 0}, '
              f'bps={self.bps_hidden_dim if self.use_bps else 0})')

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim,
                                                       self.dropout)
        self.emb_trans_dec = emb_trans_dec

        # Build DiT encoder WITH cross-attention
        if self.arch.startswith('dit_prenorm') or self.arch.startswith('dit_v7'):
            print("DiT v7 prenorm (with text cross-attention)")
            seqTransEncoderLayer = DiTBlockPreNormCrossAttn(
                d_model=self.latent_dim,
                nhead=self.num_heads,
                dim_feedforward=self.ff_size,
                dropout=self.dropout,
                activation=self.activation)
            add_norm_before_pred = True
            use_skip_connection = False
        else:
            raise ValueError(f'Unsupported architecture: {self.arch}')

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

        self.seqTransEncoder = DiTEncoderCrossAttn(
            seqTransEncoderLayer,
            num_layers=self.num_layers)

        self.embed_timestep = TimestepEmbedder(self.latent_dim,
                                               self.sequence_pos_encoder)

        # ============================================================
        # AdaLN conditions: timestep only (text uses cross-attention)
        # ============================================================
        if self.cond_mode != 'no_cond':
            if 'text' in self.cond_mode:
                # Text token encoder for cross-attention (like v5)
                self.text_token_encoder = nn.Sequential(
                    nn.Linear(self.text_feature_dim, self.latent_dim),
                    nn.LayerNorm(self.latent_dim),
                    nn.GELU(),
                    nn.Linear(self.latent_dim, self.latent_dim * self.num_text_tokens),
                )
                print(f'[CrossAttn] TEXT TOKENS ({self.text_encoder_type}, '
                      f'dim={self.text_feature_dim} -> {self.num_text_tokens} x {self.latent_dim})')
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

        # ============================================================
        # Concatenation conditions: pose_cond + BPS (CHOIS style)
        # ============================================================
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
            device="cpu"
        )

        text_encoder.eval()
        for p in text_encoder.parameters():
            p.requires_grad = False

        return text_encoder

    def mask_cond(self, cond, force_mask=False):
        bs, d = cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_mask_prob > 0.:
            mask = torch.bernoulli(
                torch.ones(bs, device=cond.device) * self.cond_mask_prob).view(
                    bs, 1)
            return cond * (1. - mask)
        else:
            return cond

    def encode_text(self, raw_text):
        """Encode text using the loaded text encoder (CLIP or SigLIP)."""
        device = next(self.parameters()).device

        if self.text_model is not None:
            text_model_device = next(self.text_model.parameters()).device
            if text_model_device != device:
                self.text_model = self.text_model.to(device)
            return self.text_model.encode_text(raw_text)
        else:
            raise RuntimeError("Text model not loaded. Set use_precomputed_clip=False or provide clip_emb.")

    def create_cond_mask(self, bs, nframes, device):
        """
        Create conditioning mask for mask-based inpainting.

        Returns:
            cond_mask: [B, T] where 0=known (keep GT), 1=unknown (generate)
        """
        cond_mask = torch.ones(bs, nframes, device=device)

        if self.pose_cond_type == 'grasp':
            # Grasp model: only frame 0 is known
            cond_mask[:, 0] = 0
        else:
            # Full model: frames 0 and grasp_frame are known
            cond_mask[:, 0] = 0
            if self.grasp_frame < nframes:
                cond_mask[:, self.grasp_frame] = 0

        return cond_mask

    def forward(self, x, timesteps, y=None):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        y: dict containing:
            - 'text': list of strings (optional)
            - 'clip_emb': [B, 512] precomputed CLIP embeddings (optional)
            - 'action': [B] action indices (optional)
            - 'x_start': [B, njoints, nfeats, max_frames] clean motion for pose conditioning
            - 'cond_mask': [B, T] conditioning mask (0=known, 1=unknown) - optional
            - 'object_bps': [B, bps_dim] BPS encoding (optional)
            - 'uncond': bool, force unconditional generation (optional)
        """
        bs, njoints, nfeats, nframes = x.shape
        device = next(self.parameters()).device
        force_mask = y.get('uncond', False)

        # ============================================================
        # AdaLN conditions: timestep only
        # ============================================================
        emb = self.embed_timestep(timesteps)  # [1, bs, latent_dim]

        if 'action' in self.cond_mode:
            action_emb = self.embed_action(y['action'])
            emb = emb + self.mask_cond(action_emb, force_mask=force_mask).unsqueeze(0)

        # ============================================================
        # Cross-attention: text tokens
        # ============================================================
        text_tokens = None
        if 'text' in self.cond_mode:
            if 'clip_emb' in y and y['clip_emb'] is not None:
                enc_text = y['clip_emb'].to(device).float()
            else:
                if self.text_model is None:
                    print(f'Loading {self.text_encoder_type.upper()} on-the-fly...')
                    self.text_model = self.load_and_freeze_text_encoder()
                    self.text_model = self.text_model.to(device)
                enc_text = self.encode_text(y['text'])

            # Apply mask for classifier-free guidance
            enc_text = self.mask_cond(enc_text, force_mask=force_mask)

            # Create text tokens for cross-attention: [B, text_dim] -> [num_tokens, B, latent_dim]
            text_tokens = self.text_token_encoder(enc_text)  # [B, num_tokens * latent_dim]
            text_tokens = text_tokens.view(bs, self.num_text_tokens, self.latent_dim)
            text_tokens = text_tokens.permute(1, 0, 2)  # [num_tokens, B, latent_dim]

        # ============================================================
        # Concatenation conditions: pose_cond + BPS
        # ============================================================
        concat_features = [x]  # Start with noisy motion

        # Pose conditioning via masking (CHOIS style)
        if self.use_pose_cond:
            if 'x_start' in y and y['x_start'] is not None:
                x_start = y['x_start'].to(device).float()  # [B, njoints, nfeats, nframes]

                # Get or create conditioning mask
                if 'cond_mask' in y and y['cond_mask'] is not None:
                    cond_mask = y['cond_mask'].to(device).float()  # [B, T]
                else:
                    cond_mask = self.create_cond_mask(bs, nframes, device)  # [B, T]

                # Apply mask: x_pose_cond = x_start * (1 - cond_mask)
                cond_mask_expanded = cond_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
                x_pose_cond = x_start * (1 - cond_mask_expanded)  # [B, njoints, nfeats, nframes]
            else:
                x_pose_cond = torch.zeros_like(x)

            concat_features.append(x_pose_cond)

        # BPS encoding (CHOIS style, repeated per-frame)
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

                # Flatten to [B, bps_dim]
                if obj_bps.dim() > 2:
                    obj_bps = obj_bps.reshape(obj_bps.shape[0], -1)

                bps_feat = self.bps_encoder(obj_bps)  # [B, bps_hidden_dim]
                bps_feat = bps_feat.unsqueeze(-1).unsqueeze(-1)  # [B, bps_hidden_dim, 1, 1]
                bps_feat = bps_feat.expand(-1, -1, 1, nframes)  # [B, bps_hidden_dim, 1, nframes]
            else:
                bps_feat = torch.zeros(bs, self.bps_hidden_dim, 1, nframes, device=device)

            concat_features.append(bps_feat)

        # Concatenate all features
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

        # DiT encoder with cross-attention
        skip = x = self.sequence_pos_encoder(x)  # [seqlen, bs, d]
        x = self.seqTransEncoder(x, c=emb, text_tokens=text_tokens, skip=skip)
        output = self.output_process(x, c=emb, skip=skip)

        if self.two_head:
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
    """
    Input process for concatenated inputs.
    Handles: x_noisy + x_pose_cond + bps_feat
    """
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
    """The final layer of DiT."""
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
