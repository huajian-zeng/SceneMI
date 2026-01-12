# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch


def to_numpy(tensor):
    if torch.is_tensor(tensor):
        return tensor.cpu().numpy()
    elif type(tensor).__module__ != 'numpy':
        raise ValueError("Cannot convert {} to numpy array".format(
            type(tensor)))
    return tensor


def to_torch(ndarray):
    if type(ndarray).__module__ == 'numpy':
        return torch.from_numpy(ndarray)
    elif not torch.is_tensor(ndarray):
        raise ValueError("Cannot convert {} to torch tensor".format(
            type(ndarray)))
    return ndarray


def cleanexit():
    import sys
    import os
    try:
        sys.exit(0)
    except SystemExit:
        os._exit(0)

def load_model_wo_clip(model, state_dict, allow_new_modules: bool = True):
    """Load model state dict without text encoder weights.

    Args:
        model: Target model to load weights into
        state_dict: Source state dict from checkpoint
        allow_new_modules: If True, allow missing keys for new conditioning modules
    """
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    assert len(unexpected_keys) == 0

    # Allowed missing key prefixes
    allowed_missing_prefixes = ['clip_model.', 'text_model.']
    if allow_new_modules:
        allowed_missing_prefixes.extend([
            'scene_token_encoder.',
            'grasp_encoder.',
            'embed_initial_pos.',
        ])

    unexpected_missing = [
        k for k in missing_keys
        if not any(k.startswith(p) for p in allowed_missing_prefixes)
    ]
    assert len(unexpected_missing) == 0, f'unexpected missing keys: {unexpected_missing}'

def freeze_joints(x, joints_to_freeze):
    # Freezes selected joint *rotations* as they appear in the first frame
    # x [bs, [root+n_joints], joint_dim(6), seqlen]
    frozen = x.detach().clone()
    frozen[:, joints_to_freeze, :, :] = frozen[:, joints_to_freeze, :, :1]
    return frozen
