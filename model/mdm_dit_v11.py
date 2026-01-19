"""
MDM_DiT_v11: DiT with T5-Large Cross-Attention (MoLingo Style)

Key changes from v10:
1. Use T5-large encoder instead of CLIP
2. T5 has better compositional understanding and text comprehension
3. Variable-length token sequences with proper attention masking

Based on MoLingo paper findings:
- T5's encoder-decoder architecture provides better text understanding
- Bidirectional attention in encoder captures context from both directions
- Better handling of complex, compositional text descriptions
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, List


def modulate(x, shift, scale):
    return x * (1 + scale) + (shift if shift is not None else 0)


class DiTBlockPreNormCrossAttn(nn.Module):
    """
    DiT block with AdaLN-Zero and cross-attention for T5 text tokens.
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

        # AdaLN modulation: 9 params
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 9 * d_model, bias=True))
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                text_tokens=None,
                text_key_padding_mask=None,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                **kwargs):
        """
        Args:
            src: [T, B, d_model] - motion sequence
            c: [1, B, d_model] - AdaLN condition (timestep)
            text_tokens: [S, B, d_model] - T5 text tokens
            text_key_padding_mask: [B, S] - mask for padding (True=ignore)
        """
        assert len(c.shape) == 3

        mod_params = self.adaLN_modulation(c).chunk(9, dim=-1)
        shift_sa, scale_sa, gate_sa = mod_params[0], mod_params[1], mod_params[2]
        shift_ca, scale_ca, gate_ca = mod_params[3], mod_params[4], mod_params[5]
        shift_ff, scale_ff, gate_ff = mod_params[6], mod_params[7], mod_params[8]

        # Self-attention
        x = modulate(self.norm1(src), shift_sa, scale_sa)
        x = gate_sa * self.self_attn(x, x, x, attn_mask=src_mask,
                                      key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)

        # Cross-attention with T5 text tokens
        if text_tokens is not None:
            x = modulate(self.norm_ca(src), shift_ca, scale_ca)
            x = gate_ca * self.cross_attn(
                x, text_tokens, text_tokens,
                key_padding_mask=text_key_padding_mask)[0]
            src = src + self.dropout_ca(x)

        # FFN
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
                text_key_padding_mask: Tensor = None,
                skip: Tensor = None,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        output = src

        for mod in self.layers:
            output = mod(output,
                         c=c,
                         text_tokens=text_tokens,
                         text_key_padding_mask=text_key_padding_mask,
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


class MDM_DiT_v11(nn.Module):
    """
    DiT-style MDM with T5-Large Cross-Attention (MoLingo Style):
    - Text: T5-large token sequence with cross-attention
    - Pose: Mask-based conditioning via concatenation (CHOIS style)
    - BPS: Concatenation per-frame (CHOIS style)

    T5 Advantages over CLIP:
    - Better compositional understanding
    - Bidirectional context in encoder
    - Better handling of complex descriptions
    - Native variable-length sequences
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
                 arch='dit_v11_prenorm',
                 emb_trans_dec=False,
                 clip_version=None,
                 two_head=False,
                 use_precomputed_clip=False,
                 # T5 encoder options
                 text_encoder_type="t5",
                 t5_model_name="google/flan-t5-large",
                 text_feature_dim=None,
                 text_max_length=77,  # Same as CLIP; max in dataset is 74 tokens
                 # Mask-based pose conditioning
                 use_pose_cond=True,
                 pose_cond_type='grasp',
                 grasp_frame=49,
                 # BPS object encoding
                 use_bps=False,
                 bps_dim=3072,
                 bps_hidden_dim=256,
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
            self.text_feature_dim = 1024  # default to large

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
        print(f'[v11 Input] Concat dim: {concat_input_dim} (motion={self.input_feats}, '
              f'pose_cond={self.input_feats if self.use_pose_cond else 0}, '
              f'bps={self.bps_hidden_dim if self.use_bps else 0})')

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)
        self.emb_trans_dec = emb_trans_dec

        # Build DiT encoder with cross-attention
        print(f"DiT v11 prenorm (T5-large cross-attention: {t5_model_name})")
        seqTransEncoderLayer = DiTBlockPreNormCrossAttn(
            d_model=self.latent_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_size,
            dropout=self.dropout,
            activation=self.activation)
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

        self.seqTransEncoder = DiTEncoderCrossAttn(
            seqTransEncoderLayer,
            num_layers=self.num_layers)

        self.embed_timestep = TimestepEmbedder(self.latent_dim, self.sequence_pos_encoder)

        # ============================================================
        # Text: Project T5 tokens to latent_dim for cross-attention
        # ============================================================
        if self.cond_mode != 'no_cond':
            if 'text' in self.cond_mode:
                # Project T5's output to latent_dim
                self.text_proj = nn.Sequential(
                    nn.Linear(self.text_feature_dim, self.latent_dim),
                    nn.LayerNorm(self.latent_dim),
                )
                print(f'[v11 CrossAttn] T5: {t5_model_name} ({self.text_feature_dim} -> {self.latent_dim})')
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

    def forward(self, x, timesteps, y=None):
        """
        x: [B, njoints, nfeats, T] - noisy motion
        timesteps: [B] - diffusion timesteps
        y: dict with 'text', 't5_emb', 'x_start', 'object_bps', 'uncond', etc.
        """
        bs, njoints, nfeats, nframes = x.shape
        device = next(self.parameters()).device
        force_mask = y.get('uncond', False)

        # ============================================================
        # Timestep embedding for AdaLN
        # ============================================================
        emb = self.embed_timestep(timesteps)  # [1, B, latent_dim]

        if 'action' in self.cond_mode:
            action_emb = self.embed_action(y['action'])
            emb = emb + self.mask_cond(action_emb, force_mask=force_mask).unsqueeze(0)

        # ============================================================
        # Text: T5 sequence cross-attention
        # ============================================================
        text_tokens = None
        text_key_padding_mask = None

        if 'text' in self.cond_mode:
            # Check for precomputed T5 embeddings
            if 't5_emb' in y and y['t5_emb'] is not None:
                enc_text = y['t5_emb'].to(device).float()
                text_mask = y.get('t5_mask', None)
                if text_mask is not None:
                    text_mask = text_mask.to(device)
                    text_key_padding_mask = (text_mask == 0).to(device)
            else:
                # Encode on-the-fly using T5 (no CLIP fallback - dimensions don't match)
                if self.text_model is None:
                    print(f'Loading T5 encoder on-the-fly: {self.t5_model_name}...')
                    self.text_model = self.load_and_freeze_text_encoder()
                    self.text_model = self.text_model.to(device)
                enc_text, text_mask = self.encode_text_with_mask(y['text'])
                # Ensure tensors are on the right device
                enc_text = enc_text.to(device)
                text_mask = text_mask.to(device)
                # text_mask: [B, S], 1=valid, 0=padding -> True=ignore
                text_key_padding_mask = (text_mask == 0).to(device)

            # Apply CFG mask
            enc_text = self.mask_cond(enc_text, force_mask=force_mask)

            # Project to latent_dim: [B, S, T5_dim] -> [B, S, latent_dim]
            text_tokens = self.text_proj(enc_text)
            # Transpose for cross-attention: [B, S, D] -> [S, B, D]
            text_tokens = text_tokens.permute(1, 0, 2)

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

        # DiT encoder with T5 cross-attention
        skip = x = self.sequence_pos_encoder(x)
        x = self.seqTransEncoder(x, c=emb, text_tokens=text_tokens,
                                  text_key_padding_mask=text_key_padding_mask, skip=skip)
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
