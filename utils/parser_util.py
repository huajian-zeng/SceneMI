# Copyright (c) Meta Platforms, Inc. and affiliates.

# Python
import json
import os
from dataclasses import dataclass, field, fields
from typing import Tuple

# Thirdparty
from utils.hfargparse import HfArgumentParser


@dataclass
class BaseOptions:
    cuda: bool = field(
        default=True, metadata={"help": "Use cuda device, otherwise use CPU."})
    device: int = field(default=0, metadata={"help": "Device id to use."})
    seed: int = field(default=42, metadata={"help": "For fixing random seed."})

@dataclass
class DiffusionOptions:
    noise_schedule: str = field(default='cosine',
                                metadata={"help": "Noise schedule type"})
    diffusion_steps: int = field(
        default=1000,
        metadata={
            "help": "Number of diffusion steps (denoted T in the paper)"
        })
    sigma_small: bool = field(default=True,
                              metadata={"help": "Use smaller sigma values."})
    predict_xstart: bool = field(default=True,
                                 metadata={"help": "Predict xstart."})
    use_ddim: bool = field(default=False, metadata={"help": "Use ddim."})
    clip_range: float = field(default=6.0, metadata={"help": "Clip range."})
    # Flow Matching options
    use_flow_matching: bool = field(
        default=False,
        metadata={"help": "Use Flow Matching instead of DDPM"})
    use_smoothflow: bool = field(
        default=False,
        metadata={"help": "Use SmoothFlow (JiT-style x-pred + v-loss, no clipping at sampling)"})
    clip_tau: float = field(
        default=0.05,
        metadata={"help": "Clipping threshold for (1-t) during training (SmoothFlow only)"})
    time_mu: float = field(
        default=-0.8,
        metadata={"help": "Mean for logit-normal time sampling (SmoothFlow only)"})
    time_sigma: float = field(
        default=0.8,
        metadata={"help": "Std for logit-normal time sampling (SmoothFlow only)"})
    num_sampling_steps: int = field(
        default=50,
        metadata={"help": "Number of sampling steps for Flow Matching (default: 50)"})
    sigma_min: float = field(
        default=1e-4,
        metadata={"help": "Minimum noise level for Flow Matching stability"})
    # SmoothFlow ablation flags
    use_uniform_time: bool = field(
        default=False,
        metadata={"help": "Use uniform time sampling instead of logit-normal (SmoothFlow ablation)"})
    same_clip_for_sample: bool = field(
        default=False,
        metadata={"help": "Use same clipping at sampling as training (SmoothFlow ablation)"})


@dataclass
class ModelOptions:
    arch: str = field(
        default='trans_enc',
        metadata={"help": "Architecture types as reported in the paper."})
    dit_version: str = field(
        default='v0',
        metadata={
            "help": "DiT version to use: 'v0', 'v1', 'v2', 'v3', 'v7', 'v10', 'v11', 'v12'",
            "choices": ['v0', 'v1', 'v2', 'v3', 'v7', 'v10', 'v11', 'v12']
        })
    emb_trans_dec: bool = field(
        default=False,
        metadata={
            "help":
            "For trans_dec architecture only, if true, will inject condition as a class token (in addition to cross-attention)."
        })
    layers: int = field(default=8, metadata={"help": "Number of layers."})
    latent_dim: int = field(default=512,
                            metadata={"help": "Transformer/GRU width."})
    ff_size: int = field(default=1024,
                         metadata={"help": "Transformer feedforward size."})
    dim_mults: Tuple[float] = field(
        default=(2, 2, 2, 2), metadata={"help": "Unet channel multipliers."})
    unet_adagn: bool = field(
        default=True, metadata={"help": "Unet adaptive group normalization."})
    unet_zero: bool = field(
        default=True, metadata={"help": "Unet zero weight initialization."})
    out_mult: bool = field(
        default=1,
        metadata={"help": "UNET/TF large variation's feature multiplier."})
    cond_mask_prob: float = field(
        default=.1,
        metadata={
            "help":
            "The probability of masking the condition during training. For classifier-free guidance learning."
        })
    lambda_rcxyz: float = field(default=0.0,
                                metadata={"help": "Joint positions loss."})
    lambda_vel: float = field(default=0.0,
                              metadata={"help": "Joint velocity loss."})
    lambda_fc: float = field(default=0.0,
                             metadata={"help": "Foot contact loss."})
    unconstrained: bool = field(
        default=False,
        metadata={
            "help":
            "Model is trained unconditionally. That is, it is constrained by neither text nor action. Currently tested on HumanAct12 only."
        })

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
        default=512,
        metadata={"help": "Embedding dimension for initial position encoder."})

    # Scene local cross-attention condition
    use_scene_local: bool = field(
        default=False,
        metadata={"help": "Use scene point cloud for local cross-attention conditioning (fine-grained spatial)."})
    scene_feature_dim: int = field(
        default=771,
        metadata={"help": "Feature dimension of scene points (771 = 3 xyz + 768 langfeat for HOT3D)."})
    scene_semantic_dim: int = field(
        default=768,
        metadata={"help": "Semantic feature dimension from SceneSplat (768 for language features)."})
    use_scene_xyz: bool = field(
        default=False,
        metadata={"help": "V15: Whether to use xyz coordinates in scene cross-attention (False = semantic only)."})
    cross_attn_layers: str = field(
        default="all",
        metadata={"help": "Which layers to apply cross-attention: 'all', 'even', 'odd', or comma-separated indices."})
    max_scene_points: int = field(
        default=10000,
        metadata={"help": "Maximum number of scene points to use."})

    # Scene Perceiver bottleneck (compress N points to K tokens)
    use_scene_perceiver: bool = field(
        default=True,
        metadata={"help": "Use Perceiver to compress N scene points to K tokens (preserves semantics, 12x faster)."})
    perceiver_num_latents: int = field(
        default=64,
        metadata={"help": "Number of latent tokens K for scene compression (default: 64)."})
    perceiver_num_layers: int = field(
        default=2,
        metadata={"help": "Number of Perceiver layers (cross-attn + self-attn + FFN)."})
    perceiver_num_heads: int = field(
        default=8,
        metadata={"help": "Number of attention heads in Perceiver."})

    scene_downsample: int = field(
        default=10000,
        metadata={"help": "Use pre-downsampled scene data with this many points. 0 = use original files."})
    use_precomputed_local_scenes: bool = field(
        default=False,
        metadata={"help": "Use pre-computed local scenes (run prepare/precompute_local_scenes.py first)."})
    local_scenes_path: str = field(
        default=None,
        metadata={"help": "Path to pre-computed local scenes (default: data_root/local_scenes_<downsample>)."})

    # Grasp conditioning (AdaLN with last frame) - for 2-stage generation
    use_grasp_condition: bool = field(
        default=False,
        metadata={"help": "Use grasp pose (last frame) as AdaLN condition for Stage 2 (interaction model)."})
    grasp_feature_dim: int = field(
        default=108,
        metadata={"help": "Feature dimension of grasp pose (108 = hand trajectory excluding object)."})

    # Global scene conditioning (ViT on occupancy map, SceneMI style)
    use_scene_global: bool = field(
        default=False,
        metadata={"help": "Use ViT-based global scene encoding on occupancy map (SceneMI style, AdaLN injection)."})
    scene_size: int = field(
        default=48,
        metadata={"help": "Occupancy map spatial resolution (default: 48x48)."})
    scene_channels: int = field(
        default=24,
        metadata={"help": "Occupancy map height channels (default: 24 Z layers)."})
    vit_dim: int = field(
        default=1024,
        metadata={"help": "ViT internal embedding dimension."})
    vit_depth: int = field(
        default=6,
        metadata={"help": "ViT number of transformer layers."})
    vit_heads: int = field(
        default=16,
        metadata={"help": "ViT number of attention heads."})
    vit_mlp_dim: int = field(
        default=2048,
        metadata={"help": "ViT MLP hidden dimension."})
    occ_maps_path: str = field(
        default=None,
        metadata={"help": "Path to pre-computed occupancy maps (default: data_root/occ_maps_<res>)."})

    # BPS (Basis Point Set) conditioning for object encoding
    use_bps: bool = field(
        default=False,
        metadata={"help": "Use BPS (Basis Point Set) encoding for object representation."})
    bps_dim: int = field(
        default=3072,
        metadata={"help": "BPS feature dimension (default: 3072 = 1024 points x 3 coords)."})
    bps_hidden_dim: int = field(
        default=256,
        metadata={"help": "Hidden dimension for BPS encoder."})

    # Pose conditioning options
    pose_cond_type: str = field(
        default="full",
        metadata={"help": "Type of pose condition: 'full' (all dims), 'hands_only', 'traj_only'."})
    use_pose_cond: bool = field(
        default=False,
        metadata={"help": "Use pose conditioning (initial frame pose) for the model."})

    # Frame-specific options
    grasp_frame: int = field(
        default=49,
        metadata={"help": "Frame index considered as grasp frame (default: 49)."})

    # Model architecture details
    dropout: float = field(
        default=0.1,
        metadata={"help": "Dropout rate for transformer layers."})
    heads: int = field(
        default=8,
        metadata={"help": "Number of attention heads in transformer."})

    # Text token options (v9+)
    num_text_tokens: int = field(
        default=4,
        metadata={"help": "Number of text tokens for cross-attention (v9+)."})


@dataclass
class DataOptions:
    dataset: str = field(default='humanml',
                         metadata={
                             "help": "Dataset name (choose from list).",
                             "choices":
                             ['humanml', 'kit', 'humanact12', 'uestc']
                         })
    data_dir: str = field(
        default="",
        metadata={
            "help":
            "If empty, will use defaults according to the specified dataset."
        })
    data_repr: str = field(
        default="diffh2o_representation_full",
        metadata={
            "help":
            "If empty, will use defaults according to the specified dataset."
        })
    mean_name: str = field(
        default="Mean_diffh2o_full.npy",
        metadata={
            "help":
            "If empty, will use defaults according to the specified dataset."
        })
    std_name: str = field(
        default="Std_diffh2o_full.npy",
        metadata={
            "help":
            "If empty, will use defaults according to the specified dataset."
        })
    proj_matrix_name: str = field(
        default="",
        metadata={
            "help":
            "If empty, will use defaults according to the specified dataset."
        })
    mano_model_path: str = field(
        default='../aitviewer/data/smplx',
        metadata={
            "help":
            "Path to MANO model"
        })
    sbj_model_path: str = field(
        default='./assets',
        metadata={
            "help":
            "Path to MANO model"
        })
    obj_model_path: str = field(
        default='./assets/contact_meshes',
        metadata={
            "help":
            "Path to MANO model"
        })
    split_set: str = field(default='objects_unseen',
                            metadata={
                                "help":
                                "Which split to use",
                                "choices": ['objects_unseen', 'subjects_unseen']
                            })
    abs_3d: bool = field(default=False, metadata={"help": "Use absolute 3D."})
    hands_only: bool = field(default=False, metadata={"help": "Use hands_only to omit object"})
    obj_only: bool = field(default=False, metadata={"help": "Use obj_only to omit hands"})
    pre_grasp: bool = field(default=False, metadata={"help": "Use pre_grasp to only learn approach and grasp"})
    wrist_only: bool = field(default=False, metadata={"help": "Use wrist_only for 27D representation (wrist pos/rot + object pose)"})
    use_contacts: bool = field(default=False, metadata={"help": "Use binary contact prediction."})
    obj_enc: bool = field(default=False, metadata={"help": "Use bps based object encoding"})
    traj_only: bool = field(default=False,metadata={"help": "Use trajectory model."})
    use_pca: bool = field(default=True, metadata={"help": "Use PCA for hand representation."})

    use_random_proj: bool = field(default=False,
                                  metadata={"help": "Use random projection."})
    random_proj_scale: float = field(
        default=10.0, metadata={"help": "Random projection scale."})
    std_scale_shift: Tuple[float] = field(
        default=(1.0, 0.0),
        metadata={"help": "Adjusting the std by scale and shift."})
    drop_redundant: bool = field(
        default=False,
        metadata={"help": "Drop redundant joints information for HumanML3D only. "
                  "Keep only 4 (root) + 21*3 joints position"})
    text_detailed: bool = field(
        default=True,
        metadata={"help": "If True, use detailed text annotations instead of simple ones."})
    use_precomputed_clip: bool = field(
        default=True,
        metadata={"help": "Use precomputed text features instead of loading text encoder model. "
                  "Run 'python -m prepare.precompute_text_features' first to generate features. "
                  "Set to False to load text encoder on-the-fly."})

    # Text encoder options
    text_encoder_type: str = field(
        default="clip",
        metadata={
            "help": "Type of text encoder: 'clip' (pooled), 'clip_full' (77 tokens), 't5' (T5-large), 'siglip'.",
            "choices": ["clip", "clip_full", "t5", "siglip"]
        })
    text_feature_dim: int = field(
        default=None,
        metadata={"help": "Dimension of text features. CLIP=512, SigLIP=768, T5-large=1024. "
                  "Auto-set based on text_encoder_type if not specified."})
    clip_version: str = field(
        default="ViT-B/32",
        metadata={"help": "CLIP model version for 'clip' or 'clip_full' encoder types."})
    t5_model_name: str = field(
        default="google/flan-t5-large",
        metadata={"help": "T5 model name for 't5' encoder type."})
    text_max_length: int = field(
        default=77,
        metadata={"help": "Maximum text sequence length for T5/CLIP encoders."})

    # TMR Alignment options (for v12)
    use_tmr_alignment: bool = field(
        default=False,
        metadata={"help": "Enable TMR contrastive alignment loss (v12)."})
    tmr_align_dim: int = field(
        default=512,
        metadata={"help": "Dimension of TMR alignment embeddings."})
    tmr_temperature: float = field(
        default=0.07,
        metadata={"help": "Temperature for TMR contrastive loss."})
    tmr_loss_weight: float = field(
        default=0.1,
        metadata={"help": "Weight for TMR alignment loss."})

    # Scene point cloud data options (for HOT3D dataset)
    # Note: Scene points are automatically loaded when use_scene_local is True
    scene_data_root: str = field(
        default="/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed",
        metadata={"help": "Root directory containing preprocessed scene data."})
    scene_data_max_points: int = field(
        default=10000,
        metadata={"help": "Maximum number of scene points to load per sequence."})
    siglip_model_name: str = field(
        default="google/siglip2-base-patch16-512",
        metadata={"help": "HuggingFace model name for SigLIP encoder."})

@dataclass
class TrainingOptions:
    save_dir: str = field(
        default=None,
        metadata={"help": "Path to save checkpoints and results."})
    overwrite: bool = field(
        default=False,
        metadata={
            "help": "If True, will enable to use an already existing save_dir."
        })
    batch_size: int = field(default=64,
                            metadata={"help": "Batch size during training."})
    train_platform_type: str = field(
        default='WandbPlatform',
        metadata={
            "help":
            "Choose platform to log results. NoPlatform means no logging.",
            "choices":
            ['NoPlatform', 'ClearmlPlatform', 'TensorboardPlatform', 'WandbPlatform']
        })
    lr: float = field(default=1e-4, metadata={"help": "Learning rate."})
    weight_decay: float = field(default=0.,
                                metadata={"help": "Optimizer weight decay."})
    grad_clip: float = field(default=0, metadata={"help": "Gradient clip."})
    use_fp16: bool = field(default=False, metadata={"help": "Use fp16."})
    avg_model_beta: float = field(
        default=0, metadata={"help": "Average model beta; 0 = disabled."})
    adam_beta2: float = field(default=0.999, metadata={"help": "Adam beta2."})
    lr_anneal_steps: int = field(
        default=0, metadata={"help": "Number of learning rate anneal steps."})
    eval_batch_size: int = field(
        default=32,
        metadata={
            "help":
            "Batch size during evaluation loop. Do not change this unless you know what you are doing. T2m precision calculation is based on fixed batch size 32."
        })
    eval_split: str = field(default='train',
                            metadata={
                                "help":
                                "Which split to evaluate on during training.",
                                "choices": ['train', 'test']
                            })
    eval_during_training: bool = field(
        default=True,
        metadata={"help": "If True, will run evaluation during training."})
    eval_full_metrics: bool = field(
        default=False,
        metadata={
            "help": "If True, compute full metrics (diversity, MSE, etc.) during training evaluation. "
                    "If False (default), only compute validation loss for speed."
        })
    eval_rep_times: int = field(
        default=3,
        metadata={
            "help":
            "Number of repetitions for evaluation loop during training."
        })
    eval_num_samples: int = field(
        default=-1,
        metadata={
            "help": "If -1, will use all samples in the specified split."
        })
    early_stop_patience: int = field(
        default=5,
        metadata={
            "help": "Number of evaluations without improvement before stopping. Set to 0 to disable early stopping."
        })
    early_stop_metric: str = field(
        default='val_loss',
        metadata={
            "help": "Metric to monitor for early stopping. Options: val_loss, mse, diversity_gen, smoothness, gt_correlation, mse_corr_combined"
        })
    early_stop_min_delta: float = field(
        default=0.0,
        metadata={
            "help": "Minimum change in monitored metric to qualify as an improvement."
        })
    early_stop_mode: str = field(
        default='min',
        metadata={
            "help": "Whether to minimize ('min') or maximize ('max') the early_stop_metric."
        })
    log_interval: int = field(default=1_000,
                              metadata={"help": "Log losses each N steps"})
    save_interval: int = field(
        default=10_000,
        metadata={"help": "Save checkpoints and run evaluation each N steps"})
    permanent_save_interval: int = field(
        default=50_000,
        metadata={"help": "Permanently save checkpoints (not deleted) at this interval"})
    add_timestamp: bool = field(
        default=True,
        metadata={"help": "Add timestamp to save_dir to distinguish different runs."})
    num_steps: int = field(
        default=1_200_000,
        metadata={
            "help": "Training will stop after the specified number of steps."
        })
    num_frames: int = field(
        default=60,
        metadata={
            "help":
            "Limit for the maximal number of frames. In HumanML3D and KIT this field is ignored."
        })
    resume_checkpoint: str = field(
        default="",
        metadata={
            "help":
            "If not empty, will start from the specified checkpoint (path to model###.pt file)."
        })
    apply_zero_mask: bool = field(default=False,
                                  metadata={"help": "Apply zero mask."})
    traj_extra_weight: float = field(
        default=1.0, metadata={"help": "Trajectory extra weight."})
    time_weighted_loss: bool = field(default=False,
                                     metadata={"help": "Time weighted loss."})
    train_x0_as_eps: bool = field(default=False,
                                  metadata={"help": "Train x0 as eps."})

@dataclass
class SamplingOptions:
    model_path: str = field(
        default='',
        metadata={"help": "Path to model####.pt file to be sampled."})
    output_dir: str = field(
        default='',
        metadata={
            "help":
            "Path to results dir (auto created by the script). If empty, will create dir in parallel to checkpoint."
        })
    grasp_model_path: str = field(
        default='./save/diffh2o_grasp/model000600000.pt',
        metadata={"help": "Path to model####.pt file to be sampled."})
    output_dir: str = field(
        default='',
        metadata={
            "help":
            "Path to results dir (auto created by the script). If empty, will create dir in parallel to checkpoint."
        })
    num_samples: int = field(
        default=10,
        metadata={
            "help":
            "Maximal number of prompts to sample, if loading dataset from file, this field will be ignored."
        })
    num_repetitions: int = field(
        default=1,
        metadata={
            "help": "Number of repetitions, per sample (text prompt/action)"
        })
    guidance_param: float = field(
        default=2.5,
        metadata={
            "help":
            "For classifier-free sampling - specifies the s parameter, as defined in the paper."
        })

@dataclass
class GenerateOptions:
    motion_length: float = field(
        default=6.0,
        metadata={
            "help":
            "The length of the sampled motion [in seconds]. Maximum is 9.8 for HumanML3D (text-to-motion), and 2.0 for HumanAct12 (action-to-motion)."
        })
    motion_length_cut: float = field(
        default=6.0,
        metadata={
            "help":
            "The actual length of the sampled motion [in seconds]. This is necessary for UNET because it always generate with maximum length."
        })
    input_text: str = field(
        default='',
        metadata={
            "help":
            "Path to a text file lists text prompts to be synthesized. If empty, will take text prompts from dataset."
        })
    max_frames_grasp: float = field(
        default=50,
        metadata={
            "help":
            "The length of the sampled motion for the grasp phase [in frames]. Maximum is 50"
        })
    max_frames_interaction: float = field(
        default=200,
        metadata={
            "help":
            "The length of the sampled motion [in frames]. Maximum is 200"
        })
    num_downsampled_frames: float = field(
        default=15,
        metadata={
            "help":
            "The length of the downsampled frames."
        })
    action_file: str = field(
        default='',
        metadata={
            "help":
            "Path to a text file that lists names of actions to be synthesized. Names must be a subset of dataset/uestc/info/action_classes.txt if sampling from uestc, or a subset of [warm_up,walk,run,jump,drink,lift_dumbbell,sit,eat,turn steering wheel,phone,boxing,throw] if sampling from humanact12. If no file is specified, will take action names from dataset."
        })
    text_prompt: str = field(
        default='',
        metadata={
            "help":
            "A text prompt to be generated. If empty, will take text prompts from dataset."
        })
    action_name: str = field(
        default='',
        metadata={
            "help":
            "An action name to be generated. If empty, will take text prompts from dataset."
        })
    sbj_template_path: str = field(
        default='./assets/',
        metadata={
            "help":
            "Path to MANO model"
        })
    classifier_scale: float = field(
        default=10.0,
        metadata={
            "help":
            "A scaling factor for the gradient from the classifier. Use the same scale for both model in two-staged case"
        })
    do_inpaint: bool = field(
        default=False, metadata={"help": "If True, will perform inpainting."})
    gen_two_stages: bool = field(
        default=False, metadata={"help": "If True, generate only the grasping stage."})
    gen_only_grasp: bool = field(
        default=False, metadata={"help": "If True, generate only the grasping stage."})
    gen_only_interaction: bool = field(
        default=False, metadata={"help": "If True, generate only the interaction stage."})
    gen_mse_loss: bool = field(
        default=True, metadata={"help": "If True, use MSE loss for classifier. Otherwise, use L1 loss"})
    gen_split: str = field(default='test',
                            metadata={
                                "help":
                                "Which split to evaluate on during training.",
                                "choices": ['train', 'test']
                            })
    eval_grasp_reference: bool = field(
        default=False, metadata={"help": "If True, generate only the grasping stage."})
    no_subsequence_inpainting: bool = field(
        default=False, metadata={"help": "If True, no inpainting."})
    eval_entire_set: bool = field(
        default=False, metadata={"help": "If True, generate only the grasping stage."})
    p2p_impute: bool = field(
        default=True, metadata={"help": "If True, use point-to-point guidance for trajectory."})
    obj_enc: bool = field(
        default=False, metadata={"help": "If True, use bps object encoding."})
    random_order: bool = field(default=False, metadata={"help": "whether or not to use shuffling of data."})
    guidance: bool = field(default=False,metadata={"help": "whether or not to use guidance."})
    inpainting: bool = field(default=False, metadata={"help": "whether or not to use inpainting during sampling. If False, inpainted_motion is only passed as condition."})
    physics_metrics: bool = field(default=False,metadata={"help": "whether or not to evaluate physics metrics."})
    eval_gt: bool = field(default=False, metadata={"help": "If True, evaluate ground truth motion instead of generated samples."})
    text_detailed: bool = field(
        default=False, metadata={"help": "If True, use the new annotations of GRAB."})
    motion_enc: bool = field(
        default=False, metadata={"help": "If True, use bps object encoding."})
    motion_enc_frames: int = field(
        default=0, metadata={"help": "If True, use bps object encoding."})
    interactive: bool = field(
        default=False,
        metadata={
            "help": "If True, use interactive mode for selecting key locations. Override other options when selecting conditioning pattern."
        })
    comment: str = field(
        default='',
        metadata={
            "help": "Optional comment prefix for the output folder name (e.g., 'full_set' will create 'full_set_samples_1stage_...')"
        })


@dataclass
class EditOptions:
    edit_mode: str = field(
        default='in_between',
        metadata={
            "help":
            "Defines which parts of the input motion will be edited.\n(1) in_between - suffix and prefix motion taken from input motion, middle motion is generated.\n(2) upper_body - lower body joints taken from input motion, upper body is generated."
        })
    text_condition: str = field(
        default='',
        metadata={
            "help":
            "Editing will be conditioned on this text prompt. If empty, will perform unconditioned editing."
        })
    prefix_end: float = field(
        default=0.25,
        metadata={
            "help":
            "For in_between editing - Defines the end of input prefix (ratio from all frames)."
        })
    suffix_start: float = field(
        default=0.75,
        metadata={
            "help":
            "For in_between editing - Defines the start of input suffix (ratio from all frames)."
        })

@dataclass
class EvaluationOptions:
    model_path: str = field(
        default='',
        metadata={"help": "Path to model####.pt file to be sampled."})
    eval_mode: str = field(
        default='wo_mm',
        metadata={
            "help":
            "wo_mm (t2m only) - 20 repetitions without multi-modality metric; mm_short (t2m only) - 5 repetitions with multi-modality metric; debug - short run, less accurate results.full (a2m only) - 20 repetitions."
        })
    guidance_param: float = field(
        default=2.5,
        metadata={
            "help":
            "For classifier-free sampling - specifies the s parameter, as defined in the paper."
        })
    impute_until: int = field(default=None, metadata={"help": "impute until"})
    skip_first: int = field(default=None,
                            metadata={"help": "skip first stage"})
    eval_use_avg: bool = field(
        default=True,
        metadata={
            "help":
            "Use average model for sampling. Otherwise, use the last model."
        })
    full_traj_inpaint: bool = field(
        default=False,
        metadata={
            "help":
            "Condition on ground truth trajectory for inpainting."
        })


@dataclass
class FullModelArgs(BaseOptions, DataOptions, ModelOptions, DiffusionOptions,
                   TrainingOptions, SamplingOptions, GenerateOptions):
    pass


@dataclass
class TrainArgs(BaseOptions, DataOptions, ModelOptions, DiffusionOptions,
                TrainingOptions):
    pass


def train_args(base_cls=TrainArgs):
    """
    Args:
        base_cls: The class to use as the base class for the parser.
            You can provide a different set of default values by subclassing TrainArgs.
    """
    from datetime import datetime

    parser = HfArgumentParser(base_cls)
    args: TrainArgs = parser.parse_args_into_dataclasses()[0]

    # Add timestamp to save_dir if enabled
    if getattr(args, 'add_timestamp', True) and args.save_dir:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.save_dir = f"{args.save_dir}_{timestamp}"

    return args


@dataclass
class GenerateArgs(BaseOptions, DataOptions, ModelOptions, DiffusionOptions,
                   TrainingOptions, SamplingOptions, GenerateOptions):
    pass


def generate_args(model_path=None) -> GenerateArgs:
    parser = HfArgumentParser(GenerateArgs)
    args = parse_and_load_from_model(parser, model_path)
    return args

@dataclass
class EvalArgs(BaseOptions, DataOptions, ModelOptions, DiffusionOptions,
                   TrainingOptions, SamplingOptions, GenerateOptions, EvaluationOptions):
    pass


def eval_args(model_path=None) -> EvalArgs:
    parser = HfArgumentParser(EvalArgs)
    args = parse_and_load_from_model(parser, model_path)
    return args


def evaluation_parser(trajectory_model=False, traj_model_path=None):
    parser = HfArgumentParser([BaseOptions, EvaluationOptions])
    return parse_and_load_from_model(parser, traj_model_path)


def parse_and_load_from_model(parser: HfArgumentParser,
                              model_path=None):
    ''' If model_path is given as parameters, it will override the cmd input.
    '''
    args: FullModelArgs = parser.parse_args()

    args_to_overwrite = []
    for cls in [DataOptions, ModelOptions, DiffusionOptions, TrainingOptions]: # EvaluationOptions
        for field in fields(cls):
            args_to_overwrite.append(field.name)

    # Additional fields from GenerateOptions that affect model architecture
    additional_fields = ['motion_enc_frames']
    args_to_overwrite.extend(additional_fields)

    # Note: use_precomputed_clip is now auto-detected in sampling_utils.py based on file existence
    # So we don't need to preserve it here anymore

    # load args from model
    if model_path is not None:
        print(" - model_path is given in the function call. Cmd path, if any, will be ignored.")
        args.model_path = model_path
    else:
        model_path = args.model_path

    args_path = os.path.join(os.path.dirname(model_path), 'args.json')
    assert os.path.exists(args_path), f'Arguments json file was not found! {args_path}'
    with open(args_path, 'r') as fr:
        model_args = json.load(fr)

    for a in args_to_overwrite:
        if a in model_args.keys():
            # print(f'setting {a} to {model_args[a]}')
            setattr(args, a, model_args[a])
        elif 'cond_mode' in model_args:  # backward compitability
            unconstrained = (model_args['cond_mode'] == 'no_cond')
            setattr(args, 'unconstrained', unconstrained)
        else:
            print(
                'Warning: was not able to load [{}], using default value [{}] instead.'
                .format(a, args.__dict__[a]))

    if args.cond_mask_prob == 0:
        args.guidance_param = 1
    return args
