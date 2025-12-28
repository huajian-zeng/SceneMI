# DiT Scene Conditioning Design Document

## Overview

This document describes how to extend the current DiT implementation (`model/mdm_dit.py`) to support scene conditioning for trajectory prediction. The design is based on the scene project's implementation at `/home/huajianzeng/project/scene/src/models/components/dit_simple.py`.

## Current State Analysis

### Current DiT Conditions (mdm_dit.py)

| Condition | Input Dim | Processing | Injection |
|-----------|-----------|------------|-----------|
| Timestep | `[B]` | TimestepEmbedder (sinusoidal + MLP) | AdaLN |
| Text (CLIP) | `[B, 512]` | Linear -> latent_dim | AdaLN (add to timestep) |
| Action | `[B]` (index) | Embedding lookup | AdaLN (add to timestep) |

### Current Condition Fusion

```python
emb = self.embed_timestep(timesteps)  # [1, bs, latent_dim]
emb += self.embed_text(enc_text)      # Add text embedding
emb += self.embed_action(action_emb)  # Add action embedding
# All conditions are summed into a single embedding
```

---

## New Conditions to Add

### 1. Initial Position Condition (Frame 0)

**Purpose**: Anchor the generated trajectory to a specific starting pose.

**Specification**:
- Input: `initial_pos: [B, 117]` (frame 0 of the motion sequence)
- Output: `[B, pos_embed_dim]` where `pos_embed_dim=128` (configurable)
- Injection: AdaLN (concatenate with other conditions)

**Processing Pipeline**:
```
initial_pos [B, 117]
    |
    v
Linear(117, pos_embed_dim) -> LayerNorm -> GELU
    |
    v
[B, pos_embed_dim]
```

**Implementation**:
```python
class InitialPosEncoder(nn.Module):
    def __init__(self, input_dim=117, embed_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x):
        # x: [B, 117]
        return self.encoder(x)  # [B, embed_dim]
```

### 2. Scene Global Condition (AdaLN)

**Purpose**: Provide global scene context (e.g., object position, scene center) via AdaLN modulation.

**Specification**:
- Input: `scene_points: [B, N, 3+F]` where N=num_points, F=feature_dim
  - For simplicity, we can start with `[B, N, 3]` (XYZ only)
- Processing: Pool XYZ coordinates -> MLP
- Output: `[B, scene_global_dim]` where `scene_global_dim=128`
- Injection: AdaLN (concatenate with other conditions)

**Pooling Options**:
1. **Mean**: `[B, N, 3] -> mean(dim=1) -> [B, 3]`
2. **Mean + Std**: `[B, N, 3] -> concat(mean, std) -> [B, 6]`

**Processing Pipeline**:
```
scene_points [B, N, 3]
    |
    v
Mean pooling -> [B, 3]
    |
    v
Linear(3, scene_global_dim) -> LayerNorm -> GELU
    |
    v
[B, scene_global_dim]
```

**Implementation**:
```python
class SceneGlobalEncoder(nn.Module):
    def __init__(self, input_dim=3, embed_dim=128, pool_type="mean"):
        super().__init__()
        self.pool_type = pool_type
        pool_out_dim = input_dim * 2 if pool_type == "mean_std" else input_dim
        self.encoder = nn.Sequential(
            nn.Linear(pool_out_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, scene_points, scene_mask=None):
        # scene_points: [B, N, 3]
        # scene_mask: [B, N] (optional, True=valid)
        xyz = scene_points[..., :3]  # [B, N, 3]

        if scene_mask is not None:
            # Masked mean
            mask = scene_mask.unsqueeze(-1).float()  # [B, N, 1]
            xyz_sum = (xyz * mask).sum(dim=1)  # [B, 3]
            count = mask.sum(dim=1).clamp(min=1)  # [B, 1]
            xyz_mean = xyz_sum / count
        else:
            xyz_mean = xyz.mean(dim=1)  # [B, 3]

        if self.pool_type == "mean_std":
            xyz_std = xyz.std(dim=1)  # [B, 3]
            pooled = torch.cat([xyz_mean, xyz_std], dim=-1)  # [B, 6]
        else:
            pooled = xyz_mean  # [B, 3]

        return self.encoder(pooled)  # [B, embed_dim]
```

### 3. Scene Cross-Attention Condition (Local)

**Purpose**: Provide fine-grained, spatially-aware scene conditioning through cross-attention.

**Specification**:
- Input: `scene_points: [B, N, 3+F]` where F is feature dimension
  - Can be raw XYZ `[B, N, 3]` or XYZ + features `[B, N, 3+F]`
- Processing: `SceneTokenEncoder` projects to hidden_dim
- Output: `scene_tokens: [B, N, hidden_dim]`
- Injection: Cross-attention in selected DiTBlocks
  - Query: motion sequence tokens
  - Key/Value: scene tokens

**Processing Pipeline**:
```
scene_points [B, N, 3+F]
    |
    v
Linear(3+F, hidden_dim//2) -> LayerNorm -> GELU -> Linear(hidden_dim//2, hidden_dim)
    |
    v
scene_tokens [B, N, hidden_dim]
```

**Implementation**:
```python
class SceneTokenEncoder(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )

    def forward(self, scene_points):
        # scene_points: [B, N, 3+F]
        return self.encoder(scene_points)  # [B, N, hidden_dim]
```

---

## Modified DiTBlock with Cross-Attention

The current `DiTBlockPreNorm` / `DiTBlockPostNorm` needs to be extended to support cross-attention.

**New DiTBlock Architecture**:
```
Input x [T, B, D]
    |
    v
AdaLN (shift, scale from condition)
    |
    v
Self-Attention (Q=K=V=x)
    |
    v
Gate + Residual
    |
    v
[Optional] AdaLN
    |
    v
[Optional] Cross-Attention (Q=x, K=V=scene_tokens)
    |
    v
[Optional] Gate + Residual
    |
    v
AdaLN
    |
    v
MLP (FFN)
    |
    v
Gate + Residual
    |
    v
Output [T, B, D]
```

**AdaLN Parameters**:
- Without cross-attention: 6 parameters (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
- With cross-attention: 9 parameters (+ shift_ca, scale_ca, gate_ca)

**Implementation**:
```python
class DiTBlockWithCrossAttn(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="gelu",
                 use_cross_attn=False):
        super().__init__()
        self.use_cross_attn = use_cross_attn

        # Self-attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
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

        self.activation = F.gelu if activation == "gelu" else F.relu

        # AdaLN modulation
        adaln_dim = 9 * d_model if use_cross_attn else 6 * d_model
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, adaln_dim, bias=True)
        )
        # Zero initialization
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self,
                src,
                c,
                scene_tokens=None,
                src_mask=None,
                src_key_padding_mask=None,
                scene_mask=None,
                **kwargs):
        """
        Args:
            src: [T, B, D] - motion sequence
            c: [1, B, D] - condition embedding
            scene_tokens: [N, B, D] - scene tokens (optional)
            scene_mask: [B, N] - scene validity mask (optional)
        """
        # Get AdaLN parameters
        if self.use_cross_attn:
            (shift_msa, scale_msa, gate_msa,
             shift_ca, scale_ca, gate_ca,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(c).chunk(9, dim=-1)
        else:
            (shift_msa, scale_msa, gate_msa,
             shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(c).chunk(6, dim=-1)

        # Self-attention with AdaLN (pre-norm style)
        x = modulate(self.norm1(src), shift_msa, scale_msa)
        x = gate_msa * self.self_attn(x, x, x,
                                       attn_mask=src_mask,
                                       key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(x)

        # Cross-attention (optional)
        if self.use_cross_attn and scene_tokens is not None:
            x = modulate(self.norm_ca(src), shift_ca, scale_ca)
            x = gate_ca * self.cross_attn(x, scene_tokens, scene_tokens,
                                           key_padding_mask=scene_mask)[0]
            src = src + self.dropout_ca(x)

        # FFN with AdaLN
        x = modulate(self.norm2(src), shift_mlp, scale_mlp)
        x = gate_mlp * self.linear2(self.dropout(self.activation(self.linear1(x))))
        src = src + self.dropout2(x)

        return src
```

---

## Modified Condition Fusion

The current approach sums all conditions. The new approach concatenates them and projects:

**Current** (mdm_dit.py):
```python
emb = self.embed_timestep(timesteps)  # [1, B, D]
emb += self.embed_text(enc_text)       # sum
emb += self.embed_action(action_emb)   # sum
```

**New** (proposed):
```python
# Collect all conditions
cond_list = [self.embed_timestep(timesteps)]  # [1, B, D]

if text is not None:
    cond_list.append(self.embed_text(enc_text).unsqueeze(0))  # [1, B, text_dim]

if initial_pos is not None:
    cond_list.append(self.embed_initial_pos(initial_pos).unsqueeze(0))  # [1, B, pos_dim]

if scene_global is not None:
    cond_list.append(self.embed_scene_global(scene_global).unsqueeze(0))  # [1, B, scene_dim]

# Concatenate and project
cond = torch.cat(cond_list, dim=-1)  # [1, B, total_cond_dim]
cond = self.cond_proj(cond)  # [1, B, D]
```

**Condition Projection**:
```python
total_cond_dim = latent_dim + text_embed_dim + pos_embed_dim + scene_global_dim
self.cond_proj = nn.Sequential(
    nn.Linear(total_cond_dim, latent_dim),
    nn.SiLU(),
    nn.Linear(latent_dim, latent_dim),
)
```

---

## Training Arguments Configuration

All conditions (except text) should be activated through command-line arguments during training. This provides flexibility to enable/disable conditions without modifying code.

### New Arguments in `utils/parser_util.py`

Add to `ModelOptions` dataclass:

```python
@dataclass
class ModelOptions:
    # ... existing options ...

    # ============================================================================
    # Scene Conditioning Options (DiT only)
    # ============================================================================

    # Initial position condition (frame 0)
    use_initial_pos: bool = field(
        default=False,
        metadata={"help": "Use initial position (frame 0) as condition for DiT model."})
    initial_pos_dim: int = field(
        default=117,
        metadata={"help": "Dimension of initial position (117 for full representation)."})
    pos_embed_dim: int = field(
        default=128,
        metadata={"help": "Embedding dimension for initial position encoder."})

    # Scene global condition (AdaLN)
    use_scene_global: bool = field(
        default=False,
        metadata={"help": "Use scene global pooling as AdaLN condition."})
    scene_global_dim: int = field(
        default=128,
        metadata={"help": "Embedding dimension for scene global encoder."})
    scene_global_pool: str = field(
        default="mean",
        metadata={
            "help": "Pooling type for scene global condition.",
            "choices": ["mean", "mean_std"]
        })

    # Scene cross-attention condition
    use_scene_cross_attn: bool = field(
        default=False,
        metadata={"help": "Use scene point cloud for cross-attention conditioning."})
    scene_feature_dim: int = field(
        default=3,
        metadata={"help": "Feature dimension of scene points (3 for XYZ, or 3+F with features)."})
    cross_attn_layers: str = field(
        default="all",
        metadata={
            "help": "Which layers to apply cross-attention. Options: 'all', 'even', 'odd', or comma-separated indices like '0,2,4,6'."
        })
    max_scene_points: int = field(
        default=5000,
        metadata={"help": "Maximum number of scene points to use."})
```

### Training Command Examples

```bash
# Basic DiT training (no scene conditioning)
python -m train.train_diffh2o --arch dit_prenorm --device 0

# DiT with initial position condition
python -m train.train_diffh2o --arch dit_prenorm --use_initial_pos --device 0

# DiT with scene global condition
python -m train.train_diffh2o --arch dit_prenorm --use_scene_global --scene_global_pool mean_std --device 0

# DiT with scene cross-attention
python -m train.train_diffh2o --arch dit_prenorm --use_scene_cross_attn --cross_attn_layers even --device 0

# DiT with all scene conditions
python -m train.train_diffh2o --arch dit_prenorm \
    --use_initial_pos \
    --use_scene_global --scene_global_pool mean \
    --use_scene_cross_attn --cross_attn_layers all \
    --device 0

# DiT with SigLIP text encoder
python -m train.train_diffh2o --arch dit_prenorm \
    --text_encoder_type siglip \
    --use_initial_pos \
    --device 0
```

---

## Text Encoder Options (CLIP vs SigLIP)

### Overview

The current implementation uses CLIP for text encoding. We can add SigLIP as an alternative option, which provides:
- Better text-image alignment (trained with sigmoid loss instead of softmax)
- 768-dim features (vs CLIP's 512-dim)
- Potentially better performance for action descriptions

### New Arguments for Text Encoder

Add to `DataOptions` in `utils/parser_util.py`:

```python
@dataclass
class DataOptions:
    # ... existing options ...

    # Text encoder options
    text_encoder_type: str = field(
        default="clip",
        metadata={
            "help": "Type of text encoder to use.",
            "choices": ["clip", "siglip"]
        })
    text_feature_dim: int = field(
        default=512,
        metadata={"help": "Dimension of text features. CLIP=512, SigLIP=768. Auto-set based on text_encoder_type if not specified."})
    siglip_model_name: str = field(
        default="google/siglip2-base-patch16-512",
        metadata={"help": "HuggingFace model name for SigLIP encoder."})
```

### SigLIP Text Encoder Implementation

Add to `model/mdm_dit.py` or create new file `model/text_encoders.py`:

```python
class SigLIPTextEncoder(nn.Module):
    """SigLIP text encoder for action descriptions.

    Based on: /home/huajianzeng/project/scene/scripts/generate_text_features.py
    """
    def __init__(self, model_name="google/siglip2-base-patch16-512", device="cuda"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.feature_dim = 768  # SigLIP base model output dimension

        # Load model and tokenizer
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Freeze weights
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def encode_text(self, texts: list) -> torch.Tensor:
        """Encode a list of text strings into feature vectors.

        Args:
            texts: List of text strings

        Returns:
            Tensor of shape [B, 768] with normalized text features
        """
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=64,  # SigLIP default
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        # Get features
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            # Normalize
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.float()


class CLIPTextEncoder(nn.Module):
    """CLIP text encoder (existing implementation wrapper)."""
    def __init__(self, clip_version="ViT-B/32", device="cuda"):
        super().__init__()
        import clip

        self.clip_version = clip_version
        self.device = device
        self.feature_dim = 512

        # Load CLIP
        self.model, _ = clip.load(clip_version, device="cpu", jit=False)
        clip.model.convert_weights(self.model)

        # Freeze weights
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def encode_text(self, texts: list) -> torch.Tensor:
        """Encode texts using CLIP."""
        import clip

        tokens = clip.tokenize(texts, truncate=True).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.float()


def get_text_encoder(encoder_type: str, **kwargs):
    """Factory function to get text encoder.

    Args:
        encoder_type: "clip" or "siglip"
        **kwargs: Additional arguments for the encoder

    Returns:
        Text encoder instance
    """
    if encoder_type == "clip":
        return CLIPTextEncoder(**kwargs)
    elif encoder_type == "siglip":
        return SigLIPTextEncoder(**kwargs)
    else:
        raise ValueError(f"Unknown text encoder type: {encoder_type}")
```

### Precomputing Text Features

Create script `prepare/precompute_text_features.py`:

```python
"""Precompute text features using CLIP or SigLIP.

Usage:
    # Precompute with CLIP (default)
    python -m prepare.precompute_text_features --encoder_type clip

    # Precompute with SigLIP
    python -m prepare.precompute_text_features --encoder_type siglip
"""

import argparse
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder_type", type=str, default="clip", choices=["clip", "siglip"])
    parser.add_argument("--data_dir", type=str, default="./dataset/GRAB_HANDS")
    parser.add_argument("--text_dir", type=str, default="texts_detailed")
    parser.add_argument("--output_suffix", type=str, default="")  # e.g., "_siglip"
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Get encoder
    from model.text_encoders import get_text_encoder
    encoder = get_text_encoder(args.encoder_type, device=args.device)
    encoder = encoder.to(args.device)

    # Setup paths
    data_dir = Path(args.data_dir)
    text_dir = data_dir / args.text_dir
    output_dir = data_dir / f"text_features{args.output_suffix}"
    output_dir.mkdir(exist_ok=True)

    # Process all text files
    text_files = list(text_dir.glob("*.txt"))
    print(f"Found {len(text_files)} text files")

    for text_file in tqdm(text_files, desc="Processing"):
        # Read texts
        with open(text_file, "r") as f:
            texts = [line.strip() for line in f.readlines() if line.strip()]

        if not texts:
            continue

        # Encode
        features = encoder.encode_text(texts)  # [N, D]

        # Save
        output_file = output_dir / f"{text_file.stem}.npy"
        np.save(output_file, features.cpu().numpy())

    # Save metadata
    metadata = {
        "encoder_type": args.encoder_type,
        "feature_dim": encoder.feature_dim,
        "num_files": len(text_files),
    }
    np.save(output_dir / "metadata.npy", metadata)

    print(f"Saved features to {output_dir}")
    print(f"Feature dimension: {encoder.feature_dim}")


if __name__ == "__main__":
    main()
```

### Model Integration

Modify `MDM_DiT` / `MDM_DiT_Scene` to support different text encoders:

```python
class MDM_DiT_Scene(nn.Module):
    def __init__(self, ..., text_encoder_type="clip", text_feature_dim=None, ...):
        super().__init__()

        self.text_encoder_type = text_encoder_type

        # Auto-set feature dimension based on encoder type
        if text_feature_dim is None:
            text_feature_dim = 768 if text_encoder_type == "siglip" else 512
        self.text_feature_dim = text_feature_dim

        # Text embedding projection (adapts to different input dims)
        if 'text' in self.cond_mode:
            self.embed_text = nn.Linear(self.text_feature_dim, self.latent_dim)

            if self.use_precomputed_clip:
                print(f'Using precomputed {text_encoder_type.upper()} features (dim={text_feature_dim})')
                self.text_encoder = None
            else:
                print(f'Loading {text_encoder_type.upper()} text encoder...')
                from model.text_encoders import get_text_encoder
                self.text_encoder = get_text_encoder(text_encoder_type)
```

### Feature Dimension Comparison

| Encoder | Feature Dim | Model Size | Notes |
|---------|-------------|------------|-------|
| CLIP ViT-B/32 | 512 | ~150M | Original, well-tested |
| SigLIP2 Base | 768 | ~200M | Better alignment, newer |

### Backward Compatibility

The default configuration maintains backward compatibility:
- `text_encoder_type="clip"` (default)
- `text_feature_dim=512` (auto-set)
- Existing precomputed CLIP features work without changes

---

## Configuration Changes

### New Model Parameters

Add to `configs/model.py`:

```python
@dataclass
class _motion_dit_scene(_motion_dit):
    """DiT with scene conditioning."""
    # Initial position condition
    use_initial_pos: bool = True
    initial_pos_dim: int = 117
    pos_embed_dim: int = 128

    # Scene global condition (AdaLN)
    use_scene_global: bool = True
    scene_global_dim: int = 128
    scene_global_pool: str = "mean"  # "mean" or "mean_std"

    # Scene cross-attention condition
    use_scene_cross_attn: bool = True
    scene_feature_dim: int = 3  # XYZ only, or 3+F with features
    cross_attn_layers: str = "all"  # "all", "even", "odd", or "0,2,4,6"
```

### Cross-Attention Layer Selection

```python
def get_cross_attn_layer_indices(cross_attn_layers: str, num_layers: int):
    if cross_attn_layers == "all":
        return list(range(num_layers))
    elif cross_attn_layers == "even":
        return list(range(0, num_layers, 2))
    elif cross_attn_layers == "odd":
        return list(range(1, num_layers, 2))
    else:
        # Custom: "0,2,4,6"
        return [int(x) for x in cross_attn_layers.split(",")]
```

---

## Data Pipeline Changes

### Dataset Modifications

The dataset needs to provide:
1. `initial_pos`: First frame of motion `[117]`
2. `scene_points`: Scene point cloud `[N, 3+F]`
3. `scene_mask`: Validity mask `[N]`

**Collate Function Update**:
```python
def collate_fn(batch):
    # ... existing code ...

    # Add initial position (frame 0)
    initial_pos = torch.stack([item['motion'][0] for item in batch])  # [B, 117]

    # Add scene points (if available)
    if 'scene_points' in batch[0]:
        scene_points = pad_sequence([item['scene_points'] for item in batch])
        scene_mask = create_mask_from_lengths([len(item['scene_points']) for item in batch])
    else:
        scene_points = None
        scene_mask = None

    return {
        # ... existing fields ...
        'initial_pos': initial_pos,
        'scene_points': scene_points,
        'scene_mask': scene_mask,
    }
```

---

## Forward Pass Changes

### MDM_DiT_Scene.forward()

```python
def forward(self, x, timesteps, y=None):
    """
    x: [B, njoints, nfeats, T] - noisy motion
    timesteps: [B] - diffusion timestep
    y: dict containing:
        - 'text': list of strings
        - 'clip_emb': [B, 512] (optional, precomputed)
        - 'initial_pos': [B, 117] (optional)
        - 'scene_points': [B, N, 3+F] (optional)
        - 'scene_mask': [B, N] (optional)
    """
    bs, njoints, nfeats, nframes = x.shape

    # 1. Embed timestep
    t_emb = self.embed_timestep(timesteps)  # [1, B, D]

    # 2. Collect all AdaLN conditions
    cond_list = [t_emb]

    # Text condition
    if 'text' in self.cond_mode:
        if 'clip_emb' in y and y['clip_emb'] is not None:
            enc_text = y['clip_emb'].float()
        else:
            enc_text = self.encode_text(y['text'])
        text_emb = self.embed_text(self.mask_cond(enc_text, force_mask=y.get('uncond', False)))
        cond_list.append(text_emb.unsqueeze(0))  # [1, B, text_dim]

    # Initial position condition
    if self.use_initial_pos and 'initial_pos' in y:
        pos_emb = self.embed_initial_pos(y['initial_pos'])
        cond_list.append(pos_emb.unsqueeze(0))  # [1, B, pos_dim]

    # Scene global condition
    if self.use_scene_global and 'scene_points' in y:
        scene_global = self.embed_scene_global(y['scene_points'], y.get('scene_mask'))
        cond_list.append(scene_global.unsqueeze(0))  # [1, B, scene_dim]

    # 3. Fuse conditions
    cond = torch.cat(cond_list, dim=-1)  # [1, B, total_dim]
    cond = self.cond_proj(cond)  # [1, B, D]

    # 4. Encode scene tokens for cross-attention
    scene_tokens = None
    scene_mask = None
    if self.use_scene_cross_attn and 'scene_points' in y:
        scene_tokens = self.scene_token_encoder(y['scene_points'])  # [B, N, D]
        scene_tokens = scene_tokens.permute(1, 0, 2)  # [N, B, D]
        scene_mask = y.get('scene_mask')  # [B, N]

    # 5. Process motion
    x = self.input_process(x)  # [T, B, D]
    skip = x = self.sequence_pos_encoder(x)

    # 6. Transformer blocks
    x = self.seqTransEncoder(x, c=cond, skip=skip,
                              scene_tokens=scene_tokens,
                              scene_mask=scene_mask)

    # 7. Output
    output = self.output_process(x, c=cond, skip=skip)
    return output
```

---

## Summary: Condition Comparison

| Condition | SceneHOI (Current) | SceneHOI (Proposed) | Scene Project |
|-----------|-------------------|---------------------|---------------|
| Timestep | Sum to emb | Concat + Project | Concat + Project |
| Text | Sum to emb | Concat + Project | Concat + Project |
| Initial Pos | N/A | Concat + Project | Concat + Project |
| Scene Global | N/A | Concat + Project | Concat + Project |
| Scene Cross-Attn | N/A | Cross-attention | Cross-attention |
| Action | Sum to emb | (Keep or remove) | N/A |

---

## Implementation Steps

1. **Create new encoders** in `model/mdm_dit.py`:
   - `InitialPosEncoder`
   - `SceneGlobalEncoder`
   - `SceneTokenEncoder`

2. **Modify DiTBlock** to support cross-attention:
   - Add `DiTBlockWithCrossAttn` class
   - Support layer-wise cross-attention selection

3. **Create new model class** `MDM_DiT_Scene`:
   - Inherit from or extend `MDM_DiT`
   - Add condition fusion logic
   - Modify forward pass

4. **Update configs**:
   - Add scene conditioning parameters to `configs/model.py`
   - Create new config class `motion_dit_scene`

5. **Update data pipeline**:
   - Modify dataset to provide `initial_pos`
   - Add scene point loading (if available)
   - Update collate function

6. **Update training script**:
   - Pass new conditions through `y` dict
   - Handle optional conditions gracefully

---

## File Changes Summary

| File | Changes |
|------|---------|
| `utils/parser_util.py` | Add scene conditioning args (use_initial_pos, use_scene_global, use_scene_cross_attn, etc.) and text encoder args (text_encoder_type, text_feature_dim, siglip_model_name) |
| `model/mdm_dit.py` | Add InitialPosEncoder, SceneGlobalEncoder, SceneTokenEncoder, DiTBlockWithCrossAttn, MDM_DiT_Scene |
| `model/text_encoders.py` | New file: SigLIPTextEncoder, CLIPTextEncoder, get_text_encoder factory |
| `configs/model.py` | Add scene conditioning config parameters |
| `configs/data.py` | Add text encoder config parameters |
| `data_loaders/humanml/data/dataset.py` | Add initial_pos extraction, scene points loading |
| `data_loaders/tensors.py` | Update collate function for new conditions |
| `train/training_loop.py` | Pass new conditions through y dict |
| `prepare/precompute_text_features.py` | New file: precompute text features with CLIP/SigLIP |

---

## Argument Reference Table

### Scene Conditioning Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--use_initial_pos` | bool | False | Enable initial position (frame 0) condition |
| `--initial_pos_dim` | int | 117 | Dimension of initial position |
| `--pos_embed_dim` | int | 128 | Embedding dimension for position encoder |
| `--use_scene_global` | bool | False | Enable scene global AdaLN condition |
| `--scene_global_dim` | int | 128 | Embedding dimension for scene global |
| `--scene_global_pool` | str | "mean" | Pooling type: "mean" or "mean_std" |
| `--use_scene_cross_attn` | bool | False | Enable scene cross-attention condition |
| `--scene_feature_dim` | int | 3 | Feature dimension of scene points |
| `--cross_attn_layers` | str | "all" | Which layers: "all", "even", "odd", or "0,2,4" |
| `--max_scene_points` | int | 5000 | Maximum number of scene points |

### Text Encoder Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--text_encoder_type` | str | "clip" | Text encoder: "clip" or "siglip" |
| `--text_feature_dim` | int | 512 | Feature dimension (auto-set if not specified) |
| `--siglip_model_name` | str | "google/siglip2-base-patch16-512" | HuggingFace model name for SigLIP |

---

## Quick Start Examples

### 1. Basic DiT Training (No Scene Conditioning)

```bash
python -m train.train_diffh2o \
    --arch dit_prenorm \
    --device 0
```

### 2. DiT with Initial Position Only

```bash
python -m train.train_diffh2o \
    --arch dit_prenorm \
    --use_initial_pos \
    --device 0
```

### 3. DiT with Full Scene Conditioning

```bash
python -m train.train_diffh2o \
    --arch dit_prenorm \
    --use_initial_pos \
    --use_scene_global --scene_global_pool mean_std \
    --use_scene_cross_attn --cross_attn_layers all \
    --device 0
```

### 4. DiT with SigLIP Text Encoder

```bash
# First precompute SigLIP features
python -m prepare.precompute_text_features \
    --encoder_type siglip \
    --output_suffix _siglip

# Then train
python -m train.train_diffh2o \
    --arch dit_prenorm \
    --text_encoder_type siglip \
    --use_initial_pos \
    --device 0
```

### 5. Full Configuration (All Conditions + SigLIP)

```bash
python -m train.train_diffh2o \
    --arch dit_prenorm \
    --text_encoder_type siglip \
    --use_initial_pos --pos_embed_dim 128 \
    --use_scene_global --scene_global_dim 128 --scene_global_pool mean \
    --use_scene_cross_attn --scene_feature_dim 3 --cross_attn_layers even \
    --device 0
```

---

## Implementation Status

All features described in this document have been implemented:

### Completed

| Feature | Files Modified | Status |
|---------|---------------|--------|
| Initial Position Condition | `model/mdm_dit.py`, `utils/parser_util.py`, `utils/model_util.py`, `data_loaders/tensors.py` | Implemented and tested |
| Scene Global Condition (AdaLN) | `model/mdm_dit.py`, `utils/parser_util.py`, `utils/model_util.py` | Implemented and tested |
| Scene Cross-Attention Condition | `model/mdm_dit.py`, `utils/parser_util.py`, `utils/model_util.py` | Implemented and tested |
| Text Encoder Selection (CLIP/SigLIP) | `model/text_encoders.py`, `model/mdm_dit.py`, `utils/parser_util.py`, `utils/model_util.py` | Implemented and tested |
| Precompute Text Features Script | `prepare/preprocess_text_features.py` | Implemented |
| Dynamic Features Path | `train/train.py`, `sample/sampling_utils.py` | Implemented |

### Key Implementation Details

1. **Text Encoder Selection**:
   - CLIP: 512-dimensional features (default)
   - SigLIP: 768-dimensional features
   - Auto-detects feature dimension based on encoder type
   - Precomputed features stored as `{encoder_type}_features_{text_type}.pt`

2. **Initial Position Condition**:
   - Extracted from frame 0 in the collate function
   - Encoded via `InitialPosEncoder` with configurable dimensions
   - Added to the AdaLN condition embedding

3. **Scene Global Condition**:
   - Supports masked pooling for variable-length point clouds
   - Pool types: "mean" or "mean_std"
   - Added to the AdaLN condition embedding

4. **Scene Cross-Attention**:
   - Uses `DiTBlockPreNormWithCrossAttn` class
   - Selective layer application: "all", "even", "odd", or custom "0,2,4"
   - 9 AdaLN parameters (vs 6 without cross-attention)

### Precomputing Features

```bash
# Precompute CLIP features (default)
python -m prepare.preprocess_text_features --encoder_type clip

# Precompute SigLIP features
python -m prepare.preprocess_text_features --encoder_type siglip
```

### Verification

Run the sanity check to verify the implementation:

```bash
python -m train.train_sanity_check \
    --device 0 \
    --config diffh2o_interaction \
    --arch dit_prenorm \
    --text_encoder_type clip
```
