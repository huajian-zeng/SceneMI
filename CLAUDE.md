# CLAUDE.md
ultrathink before you start.
Do not use any imoji in any file.

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DiffH2O is a diffusion-based model for synthesizing hand-object interaction sequences from textual descriptions. Published at SIGGRAPH Asia 2024, it generates realistic hand motions and object trajectories conditioned on:
- Natural language descriptions (simple or detailed)
- Hand and object poses from GRAB dataset
- Scene context

The codebase uses **config-as-code** (Python dataclasses) instead of YAML, with a custom hierarchical configuration system.

## Key Technologies

- **PyTorch 1.13.1 + CUDA 11.6**: Deep learning framework
- **CLIP**: Text encoding (frozen)
- **SMPL-X/MANO**: Parametric hand/body models
- **Diffusion Models**: DDPM/DDIM sampling
- **PyTorch3D**: 3D operations and mesh processing
- **aitviewer**: Visualization of generated sequences
- **GloVe**: Word embeddings for text
- **Spacy 3.3.1**: NLP preprocessing

## Commands

### Environment Setup

```bash
# Install system dependencies
sudo apt update && sudo apt install ffmpeg

# Create conda environment
conda config --append channels conda-forge
conda env create -f environment_diffh2o.yml
conda activate diffh2o
pip install -r requirements.txt
conda remove --force ffmpeg
pip install git+https://github.com/openai/CLIP.git

# Download data and models
bash prepare/download_representations.sh
bash prepare/download_pretrained_models.sh
```

### Training

```bash
# Sanity check (debug data loading and model flow)
python -m train.train_sanity_check --device 0 --config diffh2o_interaction

# Grasp model (hand-only, pre-grasp phase)
python -m train.train_grasp

# Full model (simple text descriptions)
python -m train.train_diffh2o

# Full model (detailed text descriptions)
python -m train.train_diffh2o_detailed

# Interaction-only model (for IMoS comparison)
python -m train.train_interaction

# Baseline MDM model
python -m train.train_mdm

# Common options:
--device <id>                                      # GPU ID
--train_platform_type {ClearmlPlatform, TensorboardPlatform, WandbPlatform}  # Experiment tracking

# Sanity check options:
--config {diffh2o_grasp, diffh2o_interaction, diffh2o_full, diffh2o_full_detailed}  # Config to test
--num_batches N                                    # Number of batches to test (default: 5)
--check_gradients                                  # Check gradient flow (default: True)
--check_memory                                     # Check GPU memory usage (default: True)
--verbose                                          # Print detailed information (default: True)
```

### Inference / Generation

```bash
# Single-stage generation (simple text)
python -m sample.generate \
  --model_path ./save/diffh2o_full/model000200000.pt \
  --num_samples 16

# Single-stage generation (detailed text)
python -m sample.generate \
  --model_path ./save/diffh2o_full_detailed/model000200000.pt \
  --num_samples 16 \
  --text_detailed

# Two-stage generation with guidance (simple text)
python -m sample.generate_2stage \
  --model_path ./save/diffh2o_full/model000200000.pt \
  --num_samples 16 \
  --guidance

# Two-stage generation with guidance (detailed text)
python -m sample.generate_2stage \
  --model_path ./save/diffh2o_full_detailed/model000200000.pt \
  --num_samples 16 \
  --guidance \
  --text_detailed

# Additional options:
--device <id>             # GPU ID
--seed <seed>             # Random seed for reproducibility
--num_samples N           # Number of samples to generate
--physics_metrics         # Compute physics-based metrics
--eval_entire_set         # Evaluate entire test set
```

### Visualization

```bash
# Visualize generated sequences
python visualize/visualize_sequences.py \
  --file_path save/diffh2o_full/samples_000400000/ \
  --is_pca

# Options:
--is_pca                  # True if PCA representation is used for MANO
--pre_grasp               # Visualize only grasping phase
--kf_vis                  # Visualize grasp reference frames
--vis_gt                  # Visualize ground truth sequences
--save_video              # Save videos instead of interactive visualization
--num_reps N              # Number of repetitions per prompt
--range_min N             # First sequence index to visualize
--range_max N             # Last sequence index to visualize
--resolution {high,medium,low}  # Visualization resolution
```

### Evaluation

```bash
# Evaluate on GRAB dataset
python -m eval.eval_grab --model_path <path>

# Evaluate on IMoS comparison
python -m eval.eval_imos --model_path <path>
```

## Architecture

### Directory Structure

```
diffh2o/
├── configs/              # Configuration system (Python dataclasses)
│   ├── card.py          # Experiment configs (combining data + model)
│   ├── data.py          # Dataset configurations
│   └── model.py         # Model architecture configurations
│
├── data_loaders/         # Data loading pipeline
│   ├── get_data.py      # Dataset factory (get_dataset, get_dataset_loader)
│   ├── tensors.py       # Custom collate functions
│   └── humanml/
│       ├── data/dataset.py         # Text2MotionDatasetV2 (main dataset class)
│       └── utils/
│           ├── word_vectorizer.py  # GloVe text embeddings
│           ├── data_utils.py       # Object lists, representation indices
│           ├── split_data.py       # Train/val/test splitting
│           └── paramUtil.py        # SMPL/MANO parameter utilities
│
├── diffusion/            # Core diffusion implementation
│   ├── gaussian_diffusion.py  # DDPM/DDIM sampling, beta schedules
│   ├── respace.py             # Timestep scheduling
│   └── resample.py            # Timestep weighting strategies
│
├── model/                # Neural network architectures
│   ├── mdm.py           # Transformer-based denoiser (baseline)
│   ├── mdm_dit.py       # DiT variant (Diffusion Transformer)
│   ├── mdm_unet.py      # UNet-based denoiser
│   └── cfg_sampler.py   # Classifier-free guidance sampling
│
├── train/               # Training infrastructure
│   ├── training_loop.py          # TrainLoop class (core training logic)
│   ├── train_diffh2o.py          # Entry point for full model (simple text)
│   ├── train_diffh2o_detailed.py # Entry point for full model (detailed text)
│   ├── train_grasp.py            # Grasp phase only
│   ├── train_interaction.py      # Interaction phase only
│   └── train_platforms.py        # ClearML/TensorBoard integration
│
├── sample/              # Inference and generation
│   ├── generate.py            # Single-stage generation
│   ├── generate_2stage.py     # Two-stage with guidance
│   └── condition_hands.py     # Hand conditioning utilities
│
├── eval/                # Evaluation metrics
│   ├── eval_grab.py     # GRAB dataset evaluation
│   └── eval_imos.py     # IMoS comparison
│
├── utils/               # Utilities
│   ├── model_util.py           # Model creation/loading
│   ├── parser_util.py          # Argument parsing (BaseOptions, etc.)
│   ├── output_util.py          # Post-processing (recover_from_ric)
│   ├── rotation_conversions.py # 3D rotation utilities
│   └── fixseed.py              # Random seed control
│
├── visualize/           # Visualization
│   └── visualize_sequences.py  # aitviewer-based visualization
│
├── dataset/             # Data storage
│   └── GRAB_HANDS/
│       ├── diffh2o_representation_full/      # Motion sequences (.npy)
│       ├── diffh2o_representation_grasp/     # Grasp-only sequences
│       ├── diffh2o_representation_interaction/  # Interaction-only sequences
│       ├── texts_simple/                     # Simple text descriptions (.txt)
│       ├── texts_detailed/                   # Detailed text descriptions
│       └── texts_grasp/                      # Grasp text descriptions
│
├── assets/              # Model assets
│   ├── contact_meshes/  # Object meshes from GRAB
│   ├── male/           # SMPL male body model
│   └── female/         # SMPL female body model
│
├── save/                # Trained models
│   ├── diffh2o_full/           # Full model (simple text)
│   ├── diffh2o_full_detailed/  # Full model (detailed text)
│   └── diffh2o_grasp/          # Grasp model
│
└── glove/              # GloVe word embeddings
```

### Configuration System

DiffH2O uses **configuration-as-code** with Python dataclasses (NOT YAML):

```
Experiment Config (configs/card.py)
    ↓
  Combines: Data Config + Model Config
    ↓
  Instantiates: Dataset + Model + Diffusion
```

**Key Config Files:**
- `configs/card.py`: Complete experiment configs via dataclass inheritance
  - `diffh2o_grasp`: Hand-only trajectory (pre-grasp)
  - `diffh2o_interaction`: Hand + object coupled motion
  - `diffh2o_full`: Complete interaction (grasp + interaction)
  - `diffh2o_full_detailed`: Same as full but with detailed text
  - `mdm_full`: Baseline MDM model

- `configs/data.py`: Dataset configurations (batch size, motion representation, normalization)
- `configs/model.py`: Model architectures (latent dim, layers, heads, dropout)

**Config Composition Pattern:**
```python
@dataclass
class diffh2o_full(
    data.diffh2o_full,              # Dataset config
    model.motion_unet_adagn_xl,     # Model config
):
    save_dir: str = 'save/diffh2o_full'
```

### Data Pipeline

**Data Format:**
```
GRAB_HANDS/
├── diffh2o_representation_full/
│   └── S1_ChocolateSim_C13.npy     # Motion sequence: (T, D)
├── texts_simple/
│   └── S1_ChocolateSim_C13.txt     # Text descriptions (one per line)
```

**Loading Flow:**
1. Split files (`train.txt`, `val.txt`, `test.txt`) list sequence IDs
2. Load motion: `np.load(motion_dir/ID.npy)` → (T, features)
3. Load text: Read `.txt` file → list of descriptions
4. Preprocess:
   - Truncate to max_length (200 frames)
   - Optional PCA encoding (`use_pca=True`)
   - Random projection for object encoding
   - Trajectory extraction (`traj_only=True` for grasp)
5. Batch with custom collate (sorts by sequence length)

**Motion Representations:**
- **Full**: Complete hand + object + body state (~117 dims)
- **Trajectory**: 4D trajectory (rotation + position)
- **Hands-only**: Hand joint angles (~63 dims)
- **Contact-augmented**: Adds contact points (+42 dims)

**Normalization:**
- Mean/std per dataset
- Stored in: `Mean_diffh2o_full.npy`, `Std_diffh2o_full.npy`
- Applied during training, inverted at sampling

### Model Architecture

**Architecture Hierarchy:**
```
MDM (Motion Diffusion Model)
├── Transformer encoder-decoder
├── Text conditioning via CLIP (frozen)
├── Temporal positional embeddings
└── Joint-level masking (for classifier-free guidance)

MDM_DiT (Diffusion Transformer)
├── DiT blocks (attention + feedforward)
├── Adaptive layer normalization
└── Two-head output (epsilon + x0 prediction)

MDM_UNET
├── Encoder-decoder with skip connections
└── Better for high-resolution motion
```

**Key Components:**
- **Input**: Noisy motion sequence (T, D)
- **Conditioning**: CLIP text embeddings (512D)
- **Output**: Predicted noise or denoised motion
- **Guidance**: Classifier-free guidance via null embedding
- **Masking**: Joint-level masking for trajectory prediction

### Diffusion Process

**Beta Schedules:**
- Linear: Standard DDPM schedule
- Cosine: Smoother schedule, better perceptual quality
- Default: 1000 diffusion steps

**Sampling Methods:**
- DDPM: Full reverse process (slow, high quality)
- DDIM: Accelerated inference (typically 15 steps)
- Guidance: Classifier-free guidance for stronger text conditioning

### Training Pipeline

**Main Entry Point:** `train/training_loop.py`
- `TrainLoop` class handles full training lifecycle
- Initialization: model, optimizer (AdamW), scheduler
- Forward pass with diffusion loss
- Gradient updates with optional FP16 support
- Model checkpointing and exponential moving average
- Optional validation set evaluation

**Training Flow:**
```
1. Select config: configs/card.py (e.g., diffh2o_full)
2. Create dataset: get_dataset_loader() from data_loaders/get_data.py
3. Create model + diffusion: create_model_and_diffusion() from utils/model_util.py
4. Run training loop: TrainLoop in train/training_loop.py
5. Save checkpoints to save/<experiment_name>/
```

## Important Patterns

### Factory Pattern for Object Creation

```python
# Dataset factory
dataset = get_dataset(dataset_config)
loader = get_dataset_loader(dataset_config)

# Model factory
model, diffusion = create_model_and_diffusion(args)
```

This decouples object creation from training logic.

### Custom Collation

Sequences are sorted by length to reduce padding:
```python
def collate_fn(batch):
    # Sort by length
    batch.sort(key=lambda x: x.m_length, reverse=True)
    return batch
```

### Checkpoint Management

- Checkpoints saved periodically during training
- Exponential moving average (EMA) for stability
- Resumable training from checkpoints
- Flexible state dict loading with key matching

### Two-Stage Generation

1. **Stage 1 (Grasp)**: Generate hand-only trajectory (pre-grasp phase)
2. **Stage 2 (Interaction)**: Generate coupled hand-object motion with inpainting

This provides better control over the generation process.

### Classifier-Free Guidance

- Train with text conditioning and null embedding
- At inference, interpolate between conditional and unconditional predictions
- Enables stronger text control without separate classifier

## Data Requirements

### GRAB Dataset Setup

1. Download representations: `bash prepare/download_representations.sh`
2. Download pretrained models: `bash prepare/download_pretrained_models.sh`
3. Download GRAB models from https://grab.is.tue.mpg.de/
4. Place in `assets/contact_meshes/`, `assets/male/`, `assets/female/`

### Text Annotations

- Provided in: `dataset/grab_annotations.csv`
- Minor naming differences from GRAB ("pick_all" vs "lift")
- Two types: simple and detailed descriptions

### aitviewer Installation

Required parent folder structure:
```
parent_folder/
├── diffh2o/          # This repository
├── aitviewer/        # Visualization tool
└── data/smplx/mano/  # MANO models
    ├── MANO_LEFT.pkl
    └── MANO_RIGHT.pkl
```

Install:
```bash
git clone git@github.com:eth-ait/aitviewer.git
cd aitviewer
pip install -e .
```

Download MANO from https://mano.is.tue.mpg.de/download.php

## Testing

The codebase does not include a formal test suite. Evaluation is done through:
- Generation quality metrics (eval/eval_grab.py)
- Physics-based metrics (collision detection, feasibility)
- Comparison to ground truth and baselines (IMoS)

## Key Design Decisions

1. **Configuration as Code**: Python dataclasses instead of YAML for type safety and IDE support
2. **Two-Stage Generation**: Separate grasp and interaction models for better control
3. **Classifier-Free Guidance**: No separate classifier needed for conditional generation
4. **PCA Encoding**: Reduces motion dimensionality for efficiency
5. **Random Projection**: Encodes 3D scene/object context into fixed-dim vectors
6. **Trajectory-Only Mode**: Focus on gross motion (useful for grasping phase)
7. **Contact Representation**: Optional hand-object contact points in motion representation

## Important File Locations

- Model creation: `utils/model_util.py::create_model_and_diffusion()`
- Dataset loading: `data_loaders/get_data.py::get_dataset_loader()`
- Main dataset class: `data_loaders/humanml/data/dataset.py::Text2MotionDatasetV2`
- Training loop: `train/training_loop.py::TrainLoop`
- Diffusion core: `diffusion/gaussian_diffusion.py::GaussianDiffusion`
- Rotation utilities: `utils/rotation_conversions.py`
- Text embeddings: `data_loaders/humanml/utils/word_vectorizer.py`

## Acknowledgments

Built upon: GMD, GRAB, MDM, guided-diffusion, MotionCLIP, text-to-motion, ACTOR, joints2smpl, MoDi
