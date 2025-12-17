"""
Sanity Check Training Script for DiffH2O

This script performs a quick sanity check on:
1. Data loading pipeline
2. Model forward pass
3. Diffusion training losses
4. Gradient flow
5. Memory usage

Usage:
    python -m train.train_sanity_check --device 0
    python -m train.train_sanity_check --device 0 --config diffh2o_full
"""

import os
import sys
import json
import torch
import numpy as np
from pprint import pprint
from dataclasses import dataclass, field

from utils.fixseed import fixseed
from utils.parser_util import BaseOptions, DataOptions, ModelOptions, DiffusionOptions, TrainingOptions
from utils import dist_util
from data_loaders.get_data import DatasetConfig, get_dataset_loader
from utils.model_util import create_model_and_diffusion
from configs import card

@dataclass
class SanityCheckOptions(BaseOptions, DataOptions, ModelOptions, DiffusionOptions, TrainingOptions):
    config: str = field(
        default='diffh2o_interaction',
        metadata={
            "help": "Config to test",
            "choices": ['diffh2o_grasp', 'diffh2o_interaction', 'diffh2o_full', 'diffh2o_full_detailed',
                       'diffh2o_grasp_flow', 'diffh2o_interaction_flow', 'diffh2o_full_flow', 'diffh2o_full_detailed_flow',
                       'hot3d_grasp', 'hot3d_interaction', 'hot3d_full',
                       'hot3d_grasp_flow', 'hot3d_interaction_flow', 'hot3d_full_flow']
        })
    num_batches: int = field(
        default=5,
        metadata={"help": "Number of batches to test"})
    check_gradients: bool = field(
        default=True,
        metadata={"help": "Check gradient flow"})
    check_memory: bool = field(
        default=True,
        metadata={"help": "Check GPU memory usage"})
    verbose: bool = field(
        default=True,
        metadata={"help": "Print detailed information"})


def print_separator(title=""):
    print("\n" + "=" * 80)
    if title:
        print(f"  {title}")
        print("=" * 80)


def sample_timesteps(batch_size, device, args):
    """Sample timesteps for training based on diffusion method.

    For DDPM: samples discrete timesteps from [0, diffusion_steps)
    For Flow Matching: samples continuous time from [0, 1]

    Args:
        batch_size: Number of timesteps to sample
        device: Device to create tensor on
        args: Arguments containing use_flow_matching and diffusion_steps

    Returns:
        Tensor of timesteps with shape (batch_size,)
    """
    use_flow_matching = getattr(args, 'use_flow_matching', False)

    if use_flow_matching:
        # Flow matching uses continuous time in [0, 1]
        t = torch.rand(batch_size, device=device)
    else:
        # DDPM uses discrete timesteps
        t = torch.randint(0, args.diffusion_steps, (batch_size,), device=device)

    return t


def check_data_loader(data_loader, args):
    print_separator("1. DATA LOADER CHECK")

    try:
        iterator = iter(data_loader)
        motion, cond = next(iterator)

        print(f"Batch size: {motion.shape[0]}")
        print(f"Motion shape: {motion.shape}")
        print(f"Motion dtype: {motion.dtype}")
        print(f"Motion range: [{motion.min():.3f}, {motion.max():.3f}]")
        print(f"Motion mean: {motion.mean():.3f}, std: {motion.std():.3f}")

        print("\nCondition keys:", list(cond['y'].keys()))
        for key, val in cond['y'].items():
            if torch.is_tensor(val):
                print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
            elif isinstance(val, list):
                print(f"  {key}: list of length {len(val)}")
                if len(val) > 0:
                    print(f"    First item: {val[0]}")
            else:
                print(f"  {key}: type={type(val)}")

        print("\nDataset info:")
        print(f"  Dataset size: {len(data_loader.dataset)}")
        print(f"  Num batches: {len(data_loader)}")

        if hasattr(data_loader.dataset, 't2m_dataset'):
            t2m_dataset = data_loader.dataset.t2m_dataset
            print(f"  Data representation: {args.data_repr}")
            print(f"  Trajectory only: {args.traj_only}")
            print(f"  Hands only: {args.hands_only}")
            print(f"  Pre-grasp: {args.pre_grasp}")
            print(f"  Use PCA: {args.use_pca}")
            print(f"  Use random projection: {args.use_random_proj}")

        return True, motion, cond

    except Exception as e:
        print(f"ERROR in data loading: {e}")
        import traceback
        traceback.print_exc()
        return False, None, None


def check_model_forward(model, motion, cond, args, device):
    print_separator("2. MODEL FORWARD PASS CHECK")

    try:
        model.eval()
        motion = motion.to(device)
        cond['y'] = {
            key: val.to(device) if torch.is_tensor(val) else val
            for key, val in cond['y'].items()
        }

        print(f"Model architecture: {args.arch}")
        print(f"Model device: {next(model.parameters()).device}")

        total_params = sum(p.numel() for p in model.parameters_wo_clip())
        trainable_params = sum(p.numel() for p in model.parameters_wo_clip() if p.requires_grad)
        print(f"Total params: {total_params / 1e6:.2f}M")
        print(f"Trainable params: {trainable_params / 1e6:.2f}M")

        t = sample_timesteps(motion.shape[0], device, args)

        print(f"\nInput motion shape: {motion.shape}")
        diffusion_method = "Flow Matching" if getattr(args, 'use_flow_matching', False) else "DDPM"
        print(f"Diffusion method: {diffusion_method}")
        print(f"Timesteps: {t}")

        with torch.no_grad():
            model_output = model(motion, t, y=cond['y'])

        print(f"Output shape: {model_output.shape}")
        print(f"Output dtype: {model_output.dtype}")
        print(f"Output range: [{model_output.min():.3f}, {model_output.max():.3f}]")
        print(f"Output mean: {model_output.mean():.3f}, std: {model_output.std():.3f}")

        has_nan = torch.isnan(model_output).any().item()
        has_inf = torch.isinf(model_output).any().item()

        if has_nan:
            print("WARNING: Output contains NaN values")
        if has_inf:
            print("WARNING: Output contains Inf values")

        model.train()
        return not (has_nan or has_inf)

    except Exception as e:
        print(f"ERROR in model forward pass: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_diffusion_loss(model, diffusion, motion, cond, args, device):
    print_separator("3. DIFFUSION LOSS CHECK")

    try:
        motion = motion.to(device)
        cond['y'] = {
            key: val.to(device) if torch.is_tensor(val) else val
            for key, val in cond['y'].items()
        }

        t = sample_timesteps(motion.shape[0], device, args)

        losses = diffusion.training_losses(
            model,
            motion,
            t,
            model_kwargs=cond
        )

        print(f"Loss keys: {list(losses.keys())}")
        for key, val in losses.items():
            if torch.is_tensor(val):
                print(f"  {key}: {val.mean().item():.6f}")

        loss = losses["loss"].mean()
        print(f"\nTotal loss: {loss.item():.6f}")

        has_nan = torch.isnan(loss).item()
        has_inf = torch.isinf(loss).item()

        if has_nan:
            print("WARNING: Loss is NaN")
        if has_inf:
            print("WARNING: Loss is Inf")

        return not (has_nan or has_inf), loss

    except Exception as e:
        print(f"ERROR in diffusion loss computation: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def check_backward_pass(model, loss, args):
    print_separator("4. BACKWARD PASS & GRADIENT CHECK")

    try:
        model.zero_grad()
        loss.backward()

        grad_norms = []
        param_norms = []
        zero_grad_params = []
        nan_grad_params = []

        for name, param in model.named_parameters():
            if param.requires_grad:
                param_norm = param.data.norm().item()
                param_norms.append(param_norm)

                if param.grad is not None:
                    grad_norm = param.grad.data.norm().item()
                    grad_norms.append(grad_norm)

                    if grad_norm == 0:
                        zero_grad_params.append(name)
                    if torch.isnan(param.grad).any():
                        nan_grad_params.append(name)
                else:
                    zero_grad_params.append(name)

        print(f"Total trainable params: {len(param_norms)}")
        print(f"Params with gradients: {len(grad_norms)}")
        print(f"Params with zero gradients: {len(zero_grad_params)}")
        print(f"Params with NaN gradients: {len(nan_grad_params)}")

        if grad_norms:
            grad_norms = np.array(grad_norms)
            print(f"\nGradient norm stats:")
            print(f"  Min: {grad_norms.min():.6f}")
            print(f"  Max: {grad_norms.max():.6f}")
            print(f"  Mean: {grad_norms.mean():.6f}")
            print(f"  Std: {grad_norms.std():.6f}")

        if param_norms:
            param_norms = np.array(param_norms)
            print(f"\nParameter norm stats:")
            print(f"  Min: {param_norms.min():.6f}")
            print(f"  Max: {param_norms.max():.6f}")
            print(f"  Mean: {param_norms.mean():.6f}")
            print(f"  Std: {param_norms.std():.6f}")

        if args.verbose and zero_grad_params:
            print(f"\nParams with zero gradients (first 5):")
            for name in zero_grad_params[:5]:
                print(f"  {name}")

        if nan_grad_params:
            print(f"\nWARNING: Params with NaN gradients:")
            for name in nan_grad_params:
                print(f"  {name}")

        return len(nan_grad_params) == 0

    except Exception as e:
        print(f"ERROR in backward pass: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_memory_usage(device):
    print_separator("5. MEMORY USAGE CHECK")

    if not torch.cuda.is_available():
        print("CUDA not available, skipping memory check")
        return

    try:
        allocated = torch.cuda.memory_allocated(device) / 1e9
        reserved = torch.cuda.memory_reserved(device) / 1e9
        max_allocated = torch.cuda.max_memory_allocated(device) / 1e9

        print(f"GPU Memory Usage:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved: {reserved:.2f} GB")
        print(f"  Max allocated: {max_allocated:.2f} GB")

        if torch.cuda.device_count() > 0:
            props = torch.cuda.get_device_properties(device)
            total_memory = props.total_memory / 1e9
            print(f"  Total GPU memory: {total_memory:.2f} GB")
            print(f"  Memory utilization: {(allocated / total_memory) * 100:.1f}%")

    except Exception as e:
        print(f"ERROR in memory check: {e}")


def run_multiple_iterations(model, diffusion, data_loader, args, device, num_batches=5):
    print_separator(f"6. MULTIPLE ITERATIONS TEST ({num_batches} batches)")

    try:
        iterator = iter(data_loader)
        losses = []

        for i in range(num_batches):
            try:
                motion, cond = next(iterator)
            except StopIteration:
                print(f"Reached end of dataset after {i} batches")
                break

            motion = motion.to(device)
            cond['y'] = {
                key: val.to(device) if torch.is_tensor(val) else val
                for key, val in cond['y'].items()
            }

            t = sample_timesteps(motion.shape[0], device, args)

            loss_dict = diffusion.training_losses(model, motion, t, model_kwargs=cond)
            loss = loss_dict["loss"].mean()
            losses.append(loss.item())

            model.zero_grad()
            loss.backward()

            print(f"Batch {i+1}/{num_batches}: loss={loss.item():.6f}")

            if args.check_memory and i == 0:
                check_memory_usage(device)

        losses = np.array(losses)
        print(f"\nLoss statistics over {len(losses)} batches:")
        print(f"  Min: {losses.min():.6f}")
        print(f"  Max: {losses.max():.6f}")
        print(f"  Mean: {losses.mean():.6f}")
        print(f"  Std: {losses.std():.6f}")

        return True

    except Exception as e:
        print(f"ERROR in multiple iterations: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    from dataclasses import MISSING
    from utils.hfargparse import HfArgumentParser
    parser = HfArgumentParser(SanityCheckOptions)
    args = parser.parse_args()

    config_cls = getattr(card, args.config)
    for field_name, field_value in config_cls.__dataclass_fields__.items():
        if field_value.default is not MISSING:
            setattr(args, field_name, field_value.default)
        elif field_value.default_factory is not MISSING:
            setattr(args, field_name, field_value.default_factory())

    print_separator("SANITY CHECK START")
    print(f"Config: {args.config}")
    print(f"Device: {args.device}")
    print(f"Seed: {args.seed}")

    fixseed(args.seed)
    dist_util.setup_dist(args.device)
    device = torch.device(dist_util.dev())

    args.save_dir = f'save/sanity_check_{args.config}'
    args.batch_size = 8

    print("\nCreating data loader...")
    data_conf = DatasetConfig(
        name=args.dataset,
        batch_size=args.batch_size,
        num_frames=args.num_frames,
        use_abs3d=args.abs_3d,
        traject_only=args.traj_only,
        use_random_projection=args.use_random_proj,
        random_projection_scale=args.random_proj_scale,
        std_scale_shift=args.std_scale_shift,
        drop_redundant=args.drop_redundant,
        use_pca=args.use_pca,
        hands_only=args.hands_only,
        pre_grasp=args.pre_grasp,
        obj_only=args.obj_only,
        use_contacts=args.use_contacts,
        data_repr=args.data_repr,
        mean_name=args.mean_name,
        std_name=args.std_name,
        proj_matrix_name=args.proj_matrix_name,
        motion_enc_frames=args.motion_enc_frames,
        text_detailed=getattr(args, 'text_detailed', False),
        wrist_only=getattr(args, 'wrist_only', False),
    )

    data = get_dataset_loader(data_conf)

    success_data, motion, cond = check_data_loader(data, args)
    if not success_data:
        print("\nFAILED: Data loader check failed")
        return

    print("\nCreating model and diffusion...")
    model, diffusion = create_model_and_diffusion(args, data)
    model.to(device)
    diffusion.data_inv_transform_fn = data.dataset.t2m_dataset.inv_transform_th

    success_forward = check_model_forward(model, motion, cond, args, device)
    if not success_forward:
        print("\nFAILED: Model forward pass check failed")
        return

    success_loss, loss = check_diffusion_loss(model, diffusion, motion, cond, args, device)
    if not success_loss:
        print("\nFAILED: Diffusion loss check failed")
        return

    if args.check_gradients:
        success_backward = check_backward_pass(model, loss, args)
        if not success_backward:
            print("\nFAILED: Backward pass check failed")
            return

    if args.check_memory:
        check_memory_usage(device)

    success_iterations = run_multiple_iterations(
        model, diffusion, data, args, device, num_batches=args.num_batches
    )
    if not success_iterations:
        print("\nFAILED: Multiple iterations check failed")
        return

    print_separator("SANITY CHECK PASSED")
    print("All checks passed successfully")


if __name__ == "__main__":
    main()
