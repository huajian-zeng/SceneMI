# DiT + Flow Matching Architecture Diagram

## Configuration Summary (diffh2o_full_dit_smoothflow)

```
Model: motion_dit_prenorm
Architecture: dit_prenorm
Latent Dim: 512
FF Size: 1024
Layers: 8
Heads: 8
Num Frames: 224 (max)
Input Features: 117D (full hand-object representation)
Text Encoder: CLIP (512D)
Sampling Steps: 50
```

---

## Network Architecture Overview

```
+================================================================================+
|                          DiT + SmoothFlow Network                              |
+================================================================================+

                                    INPUTS
                                      |
        +-------------+---------------+---------------+-------------+
        |             |               |               |             |
        v             v               v               v             v
+---------------+ +--------+ +----------------+ +----------------+ +----------------+
|   Noisy x_t   | | Scene  | |   Timestep t   | |   Text Prompt  | | Initial Pos    |
| [B, 1, 117, T]| | Points | |     [B,]       | |   list[str]    | | [B, 117]       |
+---------------+ |[B,N,771]| +----------------+ +----------------+ +----------------+
        |         +--------+         |                   |               |
        |             |              |                   |               |
        v             v              |                   v               v
+---------------+ +---------------+  |          +------------------+ +----------------+
|  InputProcess | |ScenePerceiver |  |          |  CLIP Encoder    | |InitialPosEnc   |
|Linear(117->512|  | N pts -> K   |  |          |  (Frozen)        | |Linear(117->512)|
+---------------+ +---------------+  |          +------------------+ +----------------+
        |             |              |                   |               |
        v             v              v                   v               v
   [T, B, 512]   [K, B, 512]   [1, B, 512]          [B, 512]        [B, 512]
        |        (scene tokens)      |                   |               |
        v             |              v                   v               v
+--------------------+|     +-------------------+  +-------------------+ |
| PositionalEncoding ||     | TimestepEmbedder  |  | TextTokenEncoder  | |
| sinusoidal PE      ||     | MLP(512->512)     |  | Linear(512->512)  | |
+--------------------+|     +-------------------+  +-------------------+ |
        |             |              |                   |               |
        v             |              v                   v               v
   [T, B, 512]        |         [1, B, 512]         [1, B, 512]     [1, B, 512]
   (motion tokens)    |         (t_emb)             (text emb)      (pos emb)
        |             |              |                   |               |
        |             |              +-------------------+---------------+
        |             |                        |
        |             |                        v (addition)
        |             |                   [1, B, 512]
        |             |                   (emb for AdaLN)
        |             |                        |
        +-------------+------------------------+
                      |
                      v
+================================================================================+
|                        DiT Encoder (8 layers)                                  |
|                                                                                |
|    For each DiTBlockPreNormWithCrossAttn layer:                               |
|                                                                                |
|    Input: x [T, B, 512], emb [1, B, 512], cross_attn_tokens [N, B, 512]       |
|                                                                                |
|    +-----------------------------------------------------------------------+   |
|    |                        DiTBlockPreNormWithCrossAttn                   |   |
|    |                                                                       |   |
|    |  AdaLN Modulation: emb -> [shift_msa, scale_msa, gate_msa,           |   |
|    |                            shift_ca, scale_ca, gate_ca,               |   |
|    |                            shift_mlp, scale_mlp, gate_mlp]            |   |
|    |                            [1, B, 512] -> 9 x [1, B, 512]             |   |
|    |                                                                       |   |
|    |  1. Self-Attention (Pre-Norm + AdaLN)                                |   |
|    |     +----------------------------------------------------------+     |   |
|    |     | x' = modulate(LayerNorm(x), shift_msa, scale_msa)       |     |   |
|    |     | attn_out = MultiHeadAttn(Q=x', K=x', V=x')               |     |   |
|    |     | x = x + gate_msa * attn_out                              |     |   |
|    |     +----------------------------------------------------------+     |   |
|    |     Shape: [T, B, 512] -> [T, B, 512]                                |   |
|    |                                                                       |   |
|    |  2. Cross-Attention (Scene tokens only)                              |   |
|    |     +----------------------------------------------------------+     |   |
|    |     | x' = modulate(LayerNorm(x), shift_ca, scale_ca)         |     |   |
|    |     | ca_out = MultiHeadAttn(Q=x', K=scene_tokens, V=scene_tokens)  |   |
|    |     | x = x + gate_ca * ca_out                                 |     |   |
|    |     +----------------------------------------------------------+     |   |
|    |     Shape: Q [T, B, 512], K/V [N_scene, B, 512] -> [T, B, 512]      |   |
|    |     Note: Grasp uses AdaLN injection, not cross-attention           |   |
|    |                                                                       |   |
|    |  3. FFN (Pre-Norm + AdaLN)                                           |   |
|    |     +----------------------------------------------------------+     |   |
|    |     | x' = modulate(LayerNorm(x), shift_mlp, scale_mlp)       |     |   |
|    |     | ffn_out = Linear(GELU(Linear(x')))                       |     |   |
|    |     |           (512 -> 1024 -> 512)                           |     |   |
|    |     | x = x + gate_mlp * ffn_out                               |     |   |
|    |     +----------------------------------------------------------+     |   |
|    |     Shape: [T, B, 512] -> [T, B, 512]                                |   |
|    |                                                                       |   |
|    +-----------------------------------------------------------------------+   |
|                                                                                |
|    Output: [T, B, 512]                                                        |
+================================================================================+
                                      |
                                      v
                                 [T, B, 512]
                                      |
                                      v
+================================================================================+
|                           OutputProcess                                        |
|                                                                                |
|    FinalLayer (with AdaLN modulation):                                        |
|    +-----------------------------------------------------------------------+   |
|    |  shift, scale = AdaLN_modulation(emb)  [1, B, 512] -> 2x[1, B, 512] |   |
|    |  x = modulate(LayerNorm(x), shift, scale)                            |   |
|    |  x = Linear(x)  (512 -> 117)                                         |   |
|    +-----------------------------------------------------------------------+   |
|                                                                                |
|    Shape: [T, B, 512] -> [T, B, 117] -> [B, 1, 117, T]                        |
+================================================================================+
                                      |
                                      v
                              +---------------+
                              |   Output x1   |
                              | [B, 1, 117, T]|
                              +---------------+
                                      |
                                      v
                          (Predicted Clean Motion)
```

---

## Detailed Shape Flow

```
+------------------+------------------+------------------+------------------+
|     Stage        |      Input       |     Operation    |     Output       |
+------------------+------------------+------------------+------------------+
| Raw Data         | [B, T, 117]      | reshape          | [B, 1, 117, T]   |
+------------------+------------------+------------------+------------------+
| InputProcess     | [B, 1, 117, T]   | permute+reshape  | [T, B, 117]      |
|                  | [T, B, 117]      | Linear(117->512) | [T, B, 512]      |
+------------------+------------------+------------------+------------------+
| Pos Encoding     | [T, B, 512]      | + PE[:T]         | [T, B, 512]      |
+------------------+------------------+------------------+------------------+
| Timestep Embed   | [B,] (float t)   | sinusoidal+MLP   | [1, B, 512]      |
+------------------+------------------+------------------+------------------+
| Text Embed       | list[str]        | CLIP encode      | [B, 512]         |
|                  | [B, 512]         | Linear+LN+GELU   | [B, 512]         |
|                  | [B, 512]         | unsqueeze        | [1, B, 512]      |
+------------------+------------------+------------------+------------------+
| Initial Pos Emb  | [B, 117]         | Linear+LN+GELU   | [B, 512]         |
| (optional)       | [B, 512]         | unsqueeze        | [1, B, 512]      |
+------------------+------------------+------------------+------------------+
| Scene Perceiver  | [B, N, 771]      | scene_proj       | [N, B, 512]      |
| (if enabled)     | [K, 512] latents | cross-attn to    | [K, B, 512]      |
|                  |                  | scene x2 layers  |                  |
+------------------+------------------+------------------+------------------+
| Scene Direct     | [B, N, 771]      | Linear+LN+GELU   | [B, N, 512]      |
| (if no perceiver)| [B, N, 512]      | permute          | [N, B, 512]      |
+------------------+------------------+------------------+------------------+
| AdaLN emb        | [1,B,512] (t)    | + text + pos     | [1, B, 512]      |
|                  |                  | + grasp + scene  |                  |
+------------------+------------------+------------------+------------------+
| DiT Block x8     |                  |                  |                  |
|  Self-Attn       | [T, B, 512]      | Q=K=V self attn  | [T, B, 512]      |
|  Cross-Attn      | Q:[T,B,512]      | cross attention  | [T, B, 512]      |
|                  | KV:[K,B,512]     | (K tokens)       |                  |
|  FFN             | [T, B, 512]      | 512->1024->512   | [T, B, 512]      |
+------------------+------------------+------------------+------------------+
| OutputProcess    | [T, B, 512]      | FinalLayer+AdaLN | [T, B, 117]      |
|                  | [T, B, 117]      | reshape+permute  | [B, 1, 117, T]   |
+------------------+------------------+------------------+------------------+
```

---

## SmoothFlow Training vs Sampling

### Training Forward Pass
```
+-------------------------------------------------------------------------+
|                         TRAINING (SmoothFlow)                           |
+-------------------------------------------------------------------------+

1. Sample time: t ~ logit-normal(mu=-0.8, sigma=0.8)
   Shape: [B,]

2. Create noisy input (OT interpolation):
   x_0 = noise ~ N(0, 1)                    [B, 1, 117, T]
   x_t = t * x_1 + (1 - t) * x_0            [B, 1, 117, T]

3. Forward through network:
   x1_pred = DiT(x_t, t, text)              [B, 1, 117, T]

4. Compute velocity loss (JiT key insight):
   v_true = x_1 - x_0                       [B, 1, 117, T]
   v_pred = (x1_pred - x_t) / max(1-t, tau) [B, 1, 117, T]
   loss = MSE(v_pred, v_true)

   Note: tau = 0.05 (clipping during training only!)
```

### Sampling (Heun's Method)
```
+-------------------------------------------------------------------------+
|                         SAMPLING (SmoothFlow)                           |
+-------------------------------------------------------------------------+

1. Initialize: x_0 = noise ~ N(0, 1)        [B, 1, 117, T]

2. Time steps: t_i = i / N for i = 0, 1, ..., N-1
   (N = 50 steps)

3. Heun's 2nd-order integration:

   for i in range(N):
       t = t_i                               scalar
       t_next = t_{i+1}                      scalar
       dt = t_next - t                       scalar

       # First evaluation (Euler predictor)
       x1_pred = DiT(x_t, t, text)          [B, 1, 117, T]
       v_t = (x1_pred - x_t) / (1 - t)      [B, 1, 117, T]
       x_t_euler = x_t + dt * v_t           [B, 1, 117, T]

       # Second evaluation (Heun corrector)
       x1_pred_next = DiT(x_t_euler, t_next, text)
       v_t_next = (x1_pred_next - x_t_euler) / (1 - t_next)

       # Average velocities
       v_avg = 0.5 * (v_t + v_t_next)
       x_t = x_t + dt * v_avg               [B, 1, 117, T]

   Note: NO clipping at sampling! (Critical for jitter-free motion)

4. Output: x_1 = x_t                        [B, 1, 117, T]
```

---

## Cross-Attention Token Structure

```
+-------------------------------------------------------------------------+
|                    Cross-Attention Tokens (Scene Only)                  |
+-------------------------------------------------------------------------+

When using scene conditioning:

Option A: Direct Encoding (--use_scene_perceiver False)
  cross_attn_tokens = scene_tokens    # [N, B, 512] - N scene points (N up to 10000)
  cross_attn_mask = scene_mask        # [B, N] - True for valid points
  Complexity: O(T * N) per layer = O(224 * 10000 * 8) = 17.9M attention ops

Option B: ScenePerceiver Bottleneck (--use_scene_perceiver True, default)
  cross_attn_tokens = perceiver_tokens  # [K, B, 512] - K compressed tokens (K=64)
  cross_attn_mask = all_true            # [B, K] - always valid
  Complexity: O(K * N) once + O(T * K) per layer = 640K + 114K*8 = 1.5M ops (~12x faster)

Note: Text and grasp use AdaLN injection, not cross-attention
```

---

## ScenePerceiver Architecture

```
+=========================================================================+
|                    SCENE PERCEIVER BOTTLENECK                           |
|        (Compress N scene points to K tokens while preserving semantics) |
+=========================================================================+

Input: scene_points [B, N, 771]
       771 = 3 (xyz) + 768 (language features from LangSAM/SAM)

                              +-------------------+
                              | Learnable Latents |
                              |   [K, 512]        |
                              | (K=64 by default) |
                              +-------------------+
                                      |
                                      v
+-------------------------------------------------------------------------+
|                      Perceiver Layers (num_layers=2)                    |
+-------------------------------------------------------------------------+
|                                                                         |
|  For each layer:                                                        |
|                                                                         |
|  +-------------------------------------------------------------------+  |
|  |  1. CROSS-ATTENTION (Latents attend to Scene)                    |  |
|  |     +--------------------------------------------------------+   |  |
|  |     | scene_proj: [B, N, 771] -> [N, B, 512]                 |   |  |
|  |     | Q = latents [K, B, 512]                                 |   |  |
|  |     | K = V = scene_emb [N, B, 512]                           |   |  |
|  |     | output: [K, B, 512]                                     |   |  |
|  |     +--------------------------------------------------------+   |  |
|  |     Complexity: O(K * N) = O(64 * 10000) = 640K               |  |
|  |     This is where N scene points get compressed to K tokens   |  |
|  +-------------------------------------------------------------------+  |
|                                                                         |
|  +-------------------------------------------------------------------+  |
|  |  2. SELF-ATTENTION (Latents refine themselves)                    |  |
|  |     +--------------------------------------------------------+   |  |
|  |     | Q = K = V = latents [K, B, 512]                         |   |  |
|  |     | output: [K, B, 512]                                     |   |  |
|  |     +--------------------------------------------------------+   |  |
|  |     Complexity: O(K * K) = O(64 * 64) = 4K                    |  |
|  +-------------------------------------------------------------------+  |
|                                                                         |
|  +-------------------------------------------------------------------+  |
|  |  3. FFN (Feature refinement)                                      |  |
|  |     +--------------------------------------------------------+   |  |
|  |     | Linear(512 -> 2048) -> GELU -> Linear(2048 -> 512)     |   |  |
|  |     | output: [K, B, 512]                                     |   |  |
|  |     +--------------------------------------------------------+   |  |
|  +-------------------------------------------------------------------+  |
|                                                                         |
+-------------------------------------------------------------------------+

Output: latents [K, B, 512], latent_mask [B, K] (all True)
        K=64 compressed tokens ready for cross-attention in DiT blocks

Why semantic features are preserved:
- scene_proj operates on full 771-dim features (xyz + language)
- Cross-attention learns to aggregate both geometric AND semantic info
- Latent queries specialize to capture different scene aspects
```

### Computational Complexity Comparison

```
+------------------+--------------------+--------------------+-------------+
|    Operation     |  Direct Encoding   |   ScenePerceiver   |  Speedup    |
+------------------+--------------------+--------------------+-------------+
| Scene Encoding   | O(N * d)           | O(K * N) * 2 layers| -           |
|                  | = 10000 * 512      | = 64 * 10000 * 2   |             |
|                  | = 5.1M             | = 1.28M            | 4x          |
+------------------+--------------------+--------------------+-------------+
| Cross-Attn/Layer | O(T * N * d)       | O(T * K * d)       |             |
|                  | = 224 * 10000 * 512| = 224 * 64 * 512   |             |
|                  | = 1.15B            | = 7.3M             | 157x        |
+------------------+--------------------+--------------------+-------------+
| Total (8 layers) | 9.2B + 5.1M        | 58.4M + 1.28M      | ~154x       |
+------------------+--------------------+--------------------+-------------+
| Memory (KV cache)| [N, B, 512] * 8    | [K, B, 512] * 8    | 156x        |
|                  | = 10000 * 512 * 8  | = 64 * 512 * 8     |             |
+------------------+--------------------+--------------------+-------------+

N = 10000 (scene points), K = 64 (latent tokens), T = 224 (frames), d = 512
```

---

## AdaLN Condition Sources

```
+-------------------------------------------------------------------------+
|                    AdaLN Condition Embedding                            |
+-------------------------------------------------------------------------+

emb = timestep_emb                    # [1, B, 512] - always present

if text conditioning:
    emb += text_emb                   # [1, B, 512] - CLIP encoded

if initial_pos conditioning:
    emb += initial_pos_emb            # [1, B, 512] - frame 0 pose

if grasp_pose conditioning:
    emb += grasp_pose_emb             # [1, B, 512] - last frame of Stage 1

Final emb: [1, B, 512] -> modulates all DiT layers via AdaLN
```

---

## Configuration Variants

| Config | Architecture | Latent | Layers | Heads | Flow | Sampling |
|--------|--------------|--------|--------|-------|------|----------|
| diffh2o_grasp_dit | dit_prenorm | 256 | 8 | 4 | DDPM | 1000 |
| diffh2o_grasp_dit_flow | dit_prenorm | 256 | 8 | 4 | FM | 50 |
| diffh2o_grasp_dit_smoothflow | dit_prenorm | 256 | 8 | 4 | SF | 50 |
| diffh2o_full_dit_flow | dit_prenorm | 512 | 8 | 8 | FM | 50 |
| diffh2o_full_dit_smoothflow | dit_prenorm | 512 | 8 | 8 | SF | 50 |

**Legend:**
- DDPM: Denoising Diffusion (1000 steps)
- FM: Standard Flow Matching
- SF: SmoothFlow (JiT-style)

---

## Input Feature Dimensions

| Representation | Dims | Description |
|----------------|------|-------------|
| Full (PCA) | 117 | Left hand (45) + Right hand (45) + Object (9) + Wrist (18) |
| Grasp/Traj | 108 | Hand trajectory only |
| Drop Redundant | 81 | Optimized representation |

---

## AdaLN Modulation Details

```
AdaLN-Zero modulation in DiT block:

emb [1, B, 512] -> Linear(512, 9*512) -> split into 9 parts

[shift_msa, scale_msa, gate_msa,   # Self-attention modulation
 shift_ca,  scale_ca,  gate_ca,    # Cross-attention modulation
 shift_mlp, scale_mlp, gate_mlp]   # FFN modulation

Each: [1, B, 512]

modulate(x, shift, scale) = x * (1 + scale) + shift
gate: multiplicative factor for residual connection

Zero initialization: All outputs start at identity transform
```

---

## Two-Stage Generation Architecture

```
+=========================================================================+
|                    TWO-STAGE GENERATION PIPELINE                        |
+=========================================================================+

+-------------------------------------------------------------------------+
|                         STAGE 1: Grasp Model                            |
+-------------------------------------------------------------------------+
|                                                                         |
|  Input:                                                                 |
|    - Text prompt: "pick up the cup"                                     |
|    - Inpainting: GT keyframes (start + end grasp pose)                  |
|                                                                         |
|  Output:                                                                |
|    - Grasp trajectory [B, 108, 1, T_grasp]                             |
|    - 108 = hand trajectory (excluding object)                           |
|                                                                         |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                   STAGE 1 -> STAGE 2 CONNECTION                         |
+-------------------------------------------------------------------------+
|                                                                         |
|  Two mechanisms to connect stages:                                      |
|                                                                         |
|  1. INPAINTING (Primary):                                              |
|     +-----------------------------------------------------------+      |
|     | Stage 2 first N frames are FIXED to Stage 1 output        |      |
|     | inpainting_mask[:, :108, :, :N] = True                    |      |
|     | inpainted_motion[:, :108, :, :N] = grasp_trajectory       |      |
|     +-----------------------------------------------------------+      |
|     -> Ensures temporal continuity between stages                       |
|                                                                         |
|  2. GRASP POSE AdaLN (Auxiliary):                                      |
|     +-----------------------------------------------------------+      |
|     | grasp_pose = grasp_trajectory[:, :, 0, -1]  # Last frame  |      |
|     | grasp_emb = GraspPoseEncoder(grasp_pose)    # [B, 512]    |      |
|     | emb += grasp_emb                            # AdaLN inject|      |
|     +-----------------------------------------------------------+      |
|     -> Provides semantic info about grasp target                        |
|     -> Robust to trajectory noise (only uses final pose)                |
|                                                                         |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                       STAGE 2: Interaction Model                        |
+-------------------------------------------------------------------------+
|                                                                         |
|  Input:                                                                 |
|    - Text prompt: same as Stage 1                                       |
|    - Inpainted motion: grasp trajectory (frames 0-N)                    |
|    - Grasp pose: last frame of Stage 1 (AdaLN condition)               |
|                                                                         |
|  Output:                                                                |
|    - Full interaction [B, 117, 1, T_full]                              |
|    - 117 = hand (108) + object (9)                                      |
|                                                                         |
+-------------------------------------------------------------------------+
```

### Why Last-Frame AdaLN instead of Cross-Attention?

| Aspect | Cross-Attention (Old) | Last-Frame AdaLN (New) |
|--------|----------------------|------------------------|
| Input | Full trajectory [T, 108] | Single pose [108] |
| Params | Temporal transformer + cross-attn | Simple Linear + LN |
| Stage 1 Dependency | High (needs good trajectory) | Low (only final pose) |
| Train-Test Mismatch | Severe | Minimal |
| Redundancy | Duplicates inpainting info | Complementary to inpainting |

### Grasp Pose Encoder

```python
class GraspPoseEncoder(nn.Module):
    """Encodes grasp pose (last frame) for AdaLN injection."""
    def __init__(self, input_dim=108, embed_dim=512):
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, embed_dim),   # 108 -> 512
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, grasp_pose):  # [B, 108]
        return self.encoder(grasp_pose)  # [B, 512]
```

---

## Scene Conditioning Command-Line Arguments

All scene conditioning options are controlled via command-line arguments (not config files):

```bash
# Scene local conditioning (cross-attention on scene point cloud)
--use_scene_local True          # Enable scene cross-attention
--scene_feature_dim 771         # Input feature dim: 3 (xyz) + 768 (language)
--cross_attn_layers all         # Which layers use cross-attn: "all", "even", "odd", "0,2,4"
--max_scene_points 10000        # Max points per scene

# Scene Perceiver bottleneck (compress N points to K tokens)
--use_scene_perceiver True      # Enable perceiver (default: True for efficiency)
--use_scene_perceiver False     # Disable perceiver (direct encoding, higher cost)
--perceiver_num_latents 64      # K: number of compressed tokens
--perceiver_num_layers 2        # Depth of perceiver cross+self attention
--perceiver_num_heads 8         # Attention heads in perceiver

# Initial position conditioning (AdaLN injection)
--use_initial_pos True          # Use first frame as condition
--initial_pos_dim 117           # Input feature dimension

# Grasp pose conditioning (AdaLN injection, for Stage 2)
--use_grasp_condition True      # Use grasp pose from Stage 1
--grasp_feature_dim 108         # Grasp pose dimension

# Global scene conditioning (ViT on occupancy map, SceneMI style)
--use_scene_global True         # Enable ViT scene encoder
--scene_size 48                 # Occupancy map spatial resolution
--scene_channels 24             # Height channels in occupancy map
```

### Example Training Command

```bash
python -m train.train_diffh2o \
    --device 0 \
    --use_scene_local True \
    --use_scene_perceiver True \
    --perceiver_num_latents 64 \
    --use_initial_pos True
```