# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch

def lengths_to_mask(lengths, max_len):
    # max_len = max(lengths)
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    return mask


def collate_tensors(batch):
    dims = batch[0].dim()
    max_size = [max([b.size(i) for b in batch]) for i in range(dims)]

    size = (len(batch),) + tuple(max_size)
    canvas = batch[0].new_zeros(size=size)
    for i, b in enumerate(batch):
        sub_tensor = canvas[i]
        for d in range(dims):
            sub_tensor = sub_tensor.narrow(d, 0, b.size(d))
        sub_tensor.add_(b)
    return canvas


def collate(batch):
    notnone_batches = [b for b in batch if b is not None]
    databatch = [b['inp'] for b in notnone_batches]
    if 'lengths' in notnone_batches[0]:
        lenbatch = [b['lengths'] for b in notnone_batches]
    else:
        lenbatch = [len(b['inp'][0][0]) for b in notnone_batches]


    databatchTensor = collate_tensors(databatch)

    lenbatchTensor = torch.as_tensor(lenbatch)
    maskbatchTensor = lengths_to_mask(lenbatchTensor, databatchTensor.shape[-1]).unsqueeze(1).unsqueeze(1) # unqueeze for broadcasting

    motion = databatchTensor
    cond = {'y': {'mask': maskbatchTensor, 'lengths': lenbatchTensor}}

    if 'text' in notnone_batches[0]:
        textbatch = [b['text'] for b in notnone_batches]
        cond['y'].update({'text': textbatch})

    if 'object_bps' in notnone_batches[0]:
        object_bps_batch = [b['object_bps'] for b in notnone_batches]
        cond['y'].update({'object_bps': object_bps_batch})

    if 'motion_enc_frames' in notnone_batches[0] and notnone_batches[0]['motion_enc_frames']>0:
        databatch_full = [b['motion_full'] for b in notnone_batches]
        motion_full = collate_tensors(databatch_full)
        motion_enc = motion_full[...,:notnone_batches[0]['motion_enc_frames']]

        cond['y'].update({'motion_enc_gt': motion_enc})

    if 'tokens' in notnone_batches[0]:
        textbatch = [b['tokens'] for b in notnone_batches]
        cond['y'].update({'tokens': textbatch})

    if 'action' in notnone_batches[0]:
        actionbatch = [b['action'] for b in notnone_batches]
        cond['y'].update({'action': torch.as_tensor(actionbatch).unsqueeze(1)})

    # collate action textual names
    if 'action_text' in notnone_batches[0]:
        action_text = [b['action_text']for b in notnone_batches]
        cond['y'].update({'action_text': action_text})

    if 'data_id' in notnone_batches[0]:
        data_ids = [b['data_id'] for b in notnone_batches]
        cond['y'].update({'data_id': data_ids})

    # Collate precomputed CLIP embeddings if available
    if 'clip_emb' in notnone_batches[0] and notnone_batches[0]['clip_emb'] is not None:
        clip_embs = [b['clip_emb'] for b in notnone_batches]
        # Check if all clip_embs are valid tensors
        if all(emb is not None for emb in clip_embs):
            clip_embs_tensor = torch.stack(clip_embs, dim=0)
            cond['y'].update({'clip_emb': clip_embs_tensor})

    # Collate precomputed T5 embeddings if available (for v11/v12 models)
    if 't5_emb' in notnone_batches[0] and notnone_batches[0]['t5_emb'] is not None:
        t5_embs = [b['t5_emb'] for b in notnone_batches]
        # Check if all t5_embs are valid tensors
        if all(emb is not None for emb in t5_embs):
            t5_embs_tensor = torch.stack(t5_embs, dim=0)
            cond['y'].update({'t5_emb': t5_embs_tensor})
            # Also collate masks if available
            if 't5_mask' in notnone_batches[0] and notnone_batches[0]['t5_mask'] is not None:
                t5_masks = [b['t5_mask'] for b in notnone_batches]
                if all(m is not None for m in t5_masks):
                    t5_masks_tensor = torch.stack(t5_masks, dim=0)
                    cond['y'].update({'t5_mask': t5_masks_tensor})

    # Extract initial position (frame 0) from motion_full
    # motion_full shape: [B, njoints, nfeats, T] -> initial_pos: [B, njoints * nfeats]
    if 'motion_full' in notnone_batches[0]:
        motion_full_batch = [b['motion_full'] for b in notnone_batches]
        motion_full_tensor = collate_tensors(motion_full_batch)
        # Extract first frame and flatten: [B, njoints, nfeats, T] -> [B, njoints * nfeats]
        # motion_full shape is [B, njoints, nfeats, T], so [:, :, :, 0] gives [B, njoints, nfeats]
        initial_pos = motion_full_tensor[:, :, :, 0]  # [B, njoints, nfeats]
        initial_pos = initial_pos.reshape(initial_pos.shape[0], -1)  # [B, njoints * nfeats]
        cond['y'].update({'initial_pos': initial_pos})

        # Extract grasp pose (last frame of grasp phase) for grasp conditioning
        # grasp_pose: [B, 108] - hand trajectory at grasp moment (end of grasp phase)
        # Used in Stage 2 training with GT, and in inference from Stage 1 output
        if 'motion_enc_frames' in notnone_batches[0] and notnone_batches[0]['motion_enc_frames'] > 0:
            grasp_frame_idx = notnone_batches[0]['motion_enc_frames'] - 1  # Last frame of grasp phase
            # motion_full_tensor shape: [B, njoints, nfeats, T]
            # Extract grasp frame and take only hand trajectory (first 108 dims)
            grasp_pose = motion_full_tensor[:, :108, :, grasp_frame_idx]  # [B, 108, nfeats]
            grasp_pose = grasp_pose.reshape(grasp_pose.shape[0], -1)  # [B, 108 * nfeats]
            cond['y'].update({'grasp_pose': grasp_pose})

    # Collate scene points if available
    if 'scene_points' in notnone_batches[0] and notnone_batches[0]['scene_points'] is not None:
        scene_points_list = [b['scene_points'] for b in notnone_batches]
        # Check if all scene_points are valid tensors
        if all(sp is not None for sp in scene_points_list):
            scene_points = torch.stack(scene_points_list, dim=0)  # [B, N, D]
            # Create scene_mask: True for valid points (non-zero xyz)
            scene_mask = (scene_points[..., :3].abs().sum(dim=-1) > 1e-6)  # [B, N]
            cond['y'].update({
                'scene_points': scene_points,
                'scene_mask': scene_mask,
            })

    # Collate occupancy maps if available (SceneMI-style global scene)
    if 'occ_map' in notnone_batches[0] and notnone_batches[0]['occ_map'] is not None:
        occ_map_list = [b['occ_map'] for b in notnone_batches]
        if all(om is not None for om in occ_map_list):
            occ_map = torch.stack(occ_map_list, dim=0)  # [B, Z, Y, X] = [B, 24, 48, 48]
            cond['y'].update({'occ_map': occ_map})

    return motion, cond

# an adapter to our collate func
def t2m_collate(batch):

    def to_tensor(x):
        """Convert to tensor, handling both numpy arrays and existing tensors."""
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x.clone().detach().float()
        return torch.tensor(x).float()

    adapted_batch = [{
        'inp': torch.tensor(b[4].T).float().unsqueeze(1),
        'text': b[2],
        'tokens': b[6],
        'lengths': b[5],
        'object_bps': to_tensor(b[7]),
        'motion_enc_frames': b[8],
        'motion_full': torch.tensor(b[9].T).float().unsqueeze(1),
        'data_id': b[10],
        'clip_emb': b[11] if len(b) > 11 else None,
        'scene_points': b[12] if len(b) > 12 else None,
        'occ_map': b[13] if len(b) > 13 else None,
        't5_emb': b[14] if len(b) > 14 else None,
        't5_mask': b[15] if len(b) > 15 else None,
    } for b in batch]

    return collate(adapted_batch)
