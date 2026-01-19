# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch
from torch.utils import data
import numpy as np
import os
from os.path import join as pjoin
import random
import codecs as cs
from tqdm import tqdm
from pathlib import Path

from torch.utils.data._utils.collate import default_collate
from data_loaders.humanml.utils.word_vectorizer import WordVectorizer
from data_loaders.humanml.utils.get_opt import get_opt
from data_loaders.humanml.utils.paramUtil import *
from data_loaders.humanml.utils.data_utils import (
    OBJECT_LIST, OBJECT_LIST_NEW, OBJECT_NEW2ORIGINAL_DICT,
    HOT3D_OBJECT_LIST
)

# Optional: plyfile for loading point clouds
try:
    from plyfile import PlyData
    HAS_PLYFILE = True
except ImportError:
    HAS_PLYFILE = False

# Coordinate transformation matrix (same as in process_hot3d_dataset.py)
# Rotates world coordinates 90 degrees clockwise around Z axis
COORD_TRANSFORM = np.array([
    [ 0,  -1,  0],
    [1,  0,  0],
    [ 0,  0,  1]
], dtype=np.float32)

def collate_fn(batch):
    batch.sort(key=lambda x: x[3], reverse=True)

    return default_collate(batch)


class Text2MotionDatasetV2(data.Dataset):
    """
    Args:
        std_multiplier: multiply the std by this value; maybe useful for diffusion models by keeping the range of data managable
    """
    def __init__(self,
                 opt,
                 mean,
                 std,
                 split_file,
                 w_vectorizer,
                 use_rand_proj=False,
                 proj_matrix_dir=None,
                 traject_only=False,
                 mode='train',
                 random_proj_scale=10.0,
                 augment_type='none',
                 std_scale_shift=(1., 0.),  # Test random projection
                 drop_redundant=False,
                 proj_matrix_name='',
                 hands_only=False,
                 motion_enc_frames=0,
                 wrist_only=False,
                 file_names_path='dataset/file_names.txt',
                 object_list_new=None,
                 object_new2original_dict=None,
                 dataset_name='grab',
                 use_precomputed_clip=False,
                 clip_features_path=None,
                 t5_features_path=None,
                 # Scene point cloud options
                 use_scene_points=False,
                 scene_data_root='/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed',
                 max_scene_points=10000,
                 scene_feature_dim=771,
                 scene_downsample=10000,
                 use_precomputed_local_scenes=False,
                 local_scenes_path=None,
                 # Occupancy map options (SceneMI-style global scene)
                 use_occ_maps=False,
                 occ_maps_path=None):
        self.opt = opt
        self.dataset_name = dataset_name
        self.w_vectorizer = w_vectorizer
        self.t5_features_path = t5_features_path

        # Scene point cloud options
        self.use_scene_points = use_scene_points and dataset_name == 'hot3d'
        self.scene_data_root = scene_data_root
        self.max_scene_points = max_scene_points
        self.scene_feature_dim = scene_feature_dim
        self.scene_downsample = scene_downsample  # 0 = use original files, >0 = use pre-downsampled files
        self._scene_cache = {}  # Cache raw scene points per seq_name (before anchor centering)
        self._anchor_cache = {}  # Cache anchors per data_id

        # Pre-computed local scenes (fastest option)
        self.use_precomputed_local_scenes = use_precomputed_local_scenes and use_scene_points
        if local_scenes_path is None:
            local_scenes_path = os.path.join(opt.data_root, f'local_scenes_{scene_downsample}')
        self.local_scenes_path = Path(local_scenes_path) if local_scenes_path else None
        self._preloaded_local_scenes = {}  # Pre-loaded scenes cache (loaded at init, shared across workers)

        if self.use_scene_points:
            if self.use_precomputed_local_scenes and self.local_scenes_path and self.local_scenes_path.exists():
                print(f"Using pre-computed local scenes from: {self.local_scenes_path}")
                # Pre-load all local scenes into memory for fast access
                self._preload_local_scenes()
            elif not HAS_PLYFILE:
                print("Warning: plyfile not installed. Install with 'pip install plyfile' to enable scene point loading.")
                self.use_scene_points = False
            else:
                downsample_info = f", downsample={scene_downsample}" if scene_downsample > 0 else ""
                print(f"Scene points enabled: root={scene_data_root}, max_points={max_scene_points}{downsample_info}")

        # Occupancy map options (SceneMI-style global scene)
        self.use_occ_maps = use_occ_maps
        self.occ_maps_path = Path(occ_maps_path) if occ_maps_path else None
        self._preloaded_occ_maps = {}  # Pre-loaded occupancy maps cache
        if self.use_occ_maps and self.occ_maps_path and self.occ_maps_path.exists():
            print(f"Occupancy maps enabled: {self.occ_maps_path}")
            # Pre-load all occupancy maps into memory
            self._preload_occ_maps()
        elif self.use_occ_maps:
            print(f"Warning: Occupancy maps path not found: {occ_maps_path}")
            self.use_occ_maps = False

        # Precomputed CLIP features (auto-detect from data_root and text type)
        self.clip_features = None
        self.use_precomputed_clip = False
        # Auto-construct path if not provided
        if clip_features_path is None:
            # Determine text type from opt.text_dir
            text_dir_name = os.path.basename(opt.text_dir)
            if 'grasp' in text_dir_name:
                clip_suffix = 'grasp'
            elif 'detailed' in text_dir_name:
                clip_suffix = 'detailed'
            else:
                clip_suffix = 'simple'
            clip_features_path = os.path.join(opt.data_root, f'clip_features_{clip_suffix}.pt')
        # Load if file exists
        if clip_features_path is not None and os.path.exists(clip_features_path):
            print(f'Loading precomputed CLIP features from {clip_features_path}')
            self.clip_features = torch.load(clip_features_path)
            print(f'Loaded {len(self.clip_features)} CLIP embeddings')
            self.use_precomputed_clip = True

        # Precomputed T5 features (for v11/v12 models)
        self.t5_features = None
        self.t5_masks = None
        self.use_precomputed_t5 = False
        # Auto-construct path if not provided
        if t5_features_path is None:
            text_dir_name = os.path.basename(opt.text_dir)
            if 'grasp' in text_dir_name:
                t5_suffix = 'grasp'
            elif 'detailed' in text_dir_name:
                t5_suffix = 'detailed'
            else:
                t5_suffix = 'simple'
            t5_features_path = os.path.join(opt.data_root, f't5_features_{t5_suffix}.pt')
        # Load if file exists
        if t5_features_path is not None and os.path.exists(t5_features_path):
            print(f'Loading precomputed T5 features from {t5_features_path}')
            t5_data = torch.load(t5_features_path)
            if isinstance(t5_data, dict) and 'embeddings' in t5_data:
                self.t5_features = t5_data['embeddings']
                self.t5_masks = t5_data.get('masks', None)
                print(f'Loaded {len(self.t5_features)} T5 embeddings with masks')
            else:
                # Legacy format: just embeddings
                self.t5_features = t5_data
                print(f'Loaded {len(self.t5_features)} T5 embeddings (no masks)')
            self.use_precomputed_t5 = True

        self.pointer = 0
        self.max_motion_length = opt.max_motion_length
        min_motion_len = 20 if not hands_only else 8

        self.use_rand_proj = use_rand_proj
        self.traject_only = traject_only
        self.hands_only = hands_only
        self.wrist_only = wrist_only

        # Object list configuration (default to GRAB if not specified)
        self.object_list_new = object_list_new if object_list_new is not None else OBJECT_LIST_NEW
        self.object_new2original_dict = object_new2original_dict if object_new2original_dict is not None else OBJECT_NEW2ORIGINAL_DICT
        self.file_names_path = file_names_path

        # Wrist-only 27D indices from 117D representation
        # pos_left(0-3), pos_right(3-6), orient_l(30-36), orient_r(60-66), obj(108-117)
        if wrist_only:
            self.wrist_only_idcs = np.concatenate([
                np.arange(0, 6),       # pos_left + pos_right
                np.arange(30, 36),     # global_orient_l
                np.arange(60, 66),     # global_orient_r
                np.arange(108, 117),   # object_pose
            ])

        self.mode = mode
        self.bps = np.load(pjoin(opt.data_root, 'bps_enc.npy'),allow_pickle=True)
        self.bps_mirrored = np.load(pjoin(opt.data_root, 'bps_enc_mirrored.npy'),allow_pickle=True)

        self.augment_type = augment_type
        self.motion_enc_frames = motion_enc_frames

        self.std_scale_shift = std_scale_shift
        self.drop_redundant = drop_redundant

        data_dict = {}
        id_list = []

        with cs.open(split_file, 'r') as f:
            for line in f.readlines():
                id_list.append(line.strip())

        id_dict = {}
        with open(self.file_names_path, 'r') as file:
                # Read each line in the file
                for line in file:
                    # Strip any leading/trailing whitespace
                    line = line.strip()

                    # Split the line at the comma
                    key, value = line.split(',', 1)

                    # Add the key-value pair to the dictionary
                    id_dict[key] = value


        new_name_list = []
        length_list = []
        for name in tqdm(id_list):
            try:
                motion = np.load(pjoin(opt.motion_dir, name + '.npy'))
                if (len(motion)) < min_motion_len:
                   continue
                if (len(motion) >= 200):
                    motion = motion[:200]
                text_data = []
                flag = False
                mirrored = 'M' in name
                with cs.open(pjoin(opt.text_dir, name + '.txt')) as f:
                    for line in f.readlines():
                        text_dict = {}
                        line_split = line.strip().split('#')
                        caption = line_split[0]
                        tokens = line_split[1].split(' ')
                        f_tag = float(line_split[2])
                        to_tag = float(line_split[3])
                        f_tag = 0.0 if np.isnan(f_tag) else f_tag
                        to_tag = 0.0 if np.isnan(to_tag) else to_tag

                        text_dict['caption'] = caption
                        text_dict['tokens'] = tokens
                        if f_tag == 0.0 and to_tag == 0.0:
                            flag = True
                            text_data.append(text_dict)
                        else:
                            try:
                                n_motion = motion[int(f_tag * 20):int(to_tag *
                                                                      20)]
                                if (len(motion)) < min_motion_len:
                                    continue
                                new_name = random.choice(
                                    'ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                while new_name in data_dict:
                                    new_name = random.choice(
                                        'ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                data_dict[new_name] = {
                                    'motion': n_motion,
                                    'length': len(n_motion),
                                    'text': [text_dict]
                                }
                                new_name_list.append(new_name)
                                length_list.append(len(n_motion))
                            except:
                                print(line_split)
                                print(line_split[2], line_split[3], f_tag,
                                      to_tag, name)

                if flag:
                    data_dict[name] = {
                        'motion': motion,
                        'length': len(motion),
                        'text': text_data,
                        'mirrored': mirrored,
                        'id': id_dict[name],
                    }
                    new_name_list.append(name)
                    length_list.append(len(motion))
            except:
                pass


        name_list = new_name_list
        self.max_motion_length = max(length_list) 
        self.mean = mean
        self.std = std

        self.length_arr = np.array(length_list)
        self.data_dict = data_dict
        self.name_list = name_list

        self.max_length = 20 if not hands_only else min(length_list)
        self.reset_max_len(self.max_length)


        if self.traject_only:
            if self.hands_only:
                self.traj_only_idcs = np.concatenate([np.arange(0,108)])
            else:
                self.traj_only_idcs = np.concatenate([np.arange(0,117)])

        self.non_redundant_idcs = np.concatenate([np.arange(0, 3), np.arange(63, 66), np.arange(126, 186), np.arange(motion.shape[1]-15, motion.shape[1])])

        if use_rand_proj:
            self.init_random_projection(proj_matrix_dir,
                                        scale=random_proj_scale,
                                        proj_matrix_name=proj_matrix_name)

    def reset_max_len(self, length):
        assert length <= self.max_motion_length
        self.pointer = np.searchsorted(self.length_arr, length)
        print("Pointer Pointing at %d" % self.pointer)

        self.max_length = length

    def get_std_mean(self, traject_only=None, drop_redundant=None, wrist_only=None):

        if traject_only is None:
            traject_only = self.traject_only
        if drop_redundant is None:
            drop_redundant = self.drop_redundant
        if wrist_only is None:
            wrist_only = self.wrist_only

        if wrist_only:
            std = self.std[self.wrist_only_idcs]
            mean = self.mean[self.wrist_only_idcs]
        elif traject_only:
            std = self.std[self.traj_only_idcs]
            mean = self.mean[self.traj_only_idcs]
        elif drop_redundant:
            std = self.std[self.non_redundant_idcs]
            mean = self.mean[self.non_redundant_idcs]
        else:
            std = self.std
            mean = self.mean

        std = std * self.std_scale_shift[0] + self.std_scale_shift[1]
        return std, mean

    def inv_transform(self, data, traject_only=None):
        if self.use_rand_proj:
            data = self.inv_random_projection(data)
        std, mean = self.get_std_mean(traject_only)
        return data * std + mean

    def _get_sequence_name_from_data_id(self, data_id):
        """Extract sequence name from data_id for scene loading.

        HOT3D format: P{id}_{hash}_{object_name}_{seq_num}
        Returns: P{id}_{hash} (the sequence directory name)
        """
        parts = data_id.split('_')
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
        return None

    def _load_anchor(self, data_id):
        """Load anchor position for a specific interaction.

        Returns:
            anchor: np.ndarray [3] - anchor position in transformed coordinates
            Returns None if loading fails.
        """
        anchor_path = Path(self.opt.data_root) / 'anchors' / f'{data_id}.npy'
        if anchor_path.exists():
            return np.load(str(anchor_path)).astype(np.float32)
        return None

    def _load_raw_scene(self, seq_name):
        """Load raw scene points (with COORD_TRANSFORM but no anchor centering).

        Cached at seq_name level to avoid loading the same scene multiple times.
        Returns:
            Tuple of (xyz, features) both as np.ndarray, or (None, None) if loading fails.
        """
        if seq_name in self._scene_cache:
            return self._scene_cache[seq_name]

        seq_path = Path(self.scene_data_root) / seq_name

        # Determine file paths based on whether to use pre-downsampled files
        if self.scene_downsample > 0:
            ply_path = seq_path / 'gaussian_generation' / 'point_cloud' / 'iteration_30000' / f'point_cloud_{self.scene_downsample}.ply'
            feat_path = seq_path / 'scene_features' / 'point_cloud' / f'pred_langfeat_{self.scene_downsample}.npy'
        else:
            ply_path = seq_path / 'gaussian_generation' / 'point_cloud' / 'iteration_30000' / 'point_cloud.ply'
            feat_path = seq_path / 'scene_features' / 'point_cloud' / 'pred_langfeat.npy'

        if not ply_path.exists() or not feat_path.exists():
            self._scene_cache[seq_name] = (None, None)
            return None, None

        try:
            # Load point cloud
            plydata = PlyData.read(str(ply_path))
            xyz = np.stack([
                np.asarray(plydata['vertex']['x']),
                np.asarray(plydata['vertex']['y']),
                np.asarray(plydata['vertex']['z'])
            ], axis=-1).astype(np.float32)  # [N, 3]

            # Load features
            features = np.load(str(feat_path)).astype(np.float32)  # [N, 768]

            # Verify shapes match
            if xyz.shape[0] != features.shape[0]:
                print(f"Warning: Point cloud ({xyz.shape[0]}) and features ({features.shape[0]}) size mismatch for {seq_name}")
                min_n = min(xyz.shape[0], features.shape[0])
                xyz = xyz[:min_n]
                features = features[:min_n]

            # Subsample if needed
            n_points = xyz.shape[0]
            if self.scene_downsample == 0 and n_points > self.max_scene_points:
                indices = np.random.choice(n_points, self.max_scene_points, replace=False)
                xyz = xyz[indices]
                features = features[indices]

            # Apply COORD_TRANSFORM (but NOT anchor centering - that's per interaction)
            xyz = xyz @ COORD_TRANSFORM.T  # [N, 3]

            # Pad to max_scene_points if needed
            if xyz.shape[0] < self.max_scene_points:
                pad_n = self.max_scene_points - xyz.shape[0]
                xyz = np.concatenate([xyz, np.zeros((pad_n, 3), dtype=np.float32)], axis=0)
                features = np.concatenate([features, np.zeros((pad_n, features.shape[1]), dtype=np.float32)], axis=0)

            self._scene_cache[seq_name] = (xyz, features)
            if len(self._scene_cache) <= 5:
                print(f"[Scene Cache] Loaded {seq_name}: {xyz.shape[0]} points, cache size: {len(self._scene_cache)}")
            return xyz, features

        except Exception as e:
            print(f"Error loading scene for {seq_name}: {e}")
            self._scene_cache[seq_name] = (None, None)
            return None, None

    def _preload_local_scenes(self):
        """Pre-load all local scenes into memory at initialization.

        This avoids disk I/O during training and ensures data is shared
        across DataLoader workers (via fork copy-on-write).
        """
        if self.local_scenes_path is None or not self.local_scenes_path.exists():
            return

        npz_files = list(self.local_scenes_path.glob('*.npz'))
        print(f"Pre-loading {len(npz_files)} local scenes into memory...")

        loaded = 0
        for npz_path in tqdm(npz_files, desc="Loading scenes"):
            data_id = npz_path.stem  # filename without .npz
            try:
                data = np.load(str(npz_path))
                xyz = data['xyz'].astype(np.float32)
                features = data['features'].astype(np.float32)
                # Store as concatenated numpy array (convert to tensor in __getitem__)
                self._preloaded_local_scenes[data_id] = np.concatenate([xyz, features], axis=-1)
                loaded += 1
            except Exception as e:
                print(f"Error loading {npz_path}: {e}")

        # Calculate memory usage
        if self._preloaded_local_scenes:
            sample_size = next(iter(self._preloaded_local_scenes.values())).nbytes
            total_mb = (sample_size * len(self._preloaded_local_scenes)) / (1024 * 1024)
            print(f"Pre-loaded {loaded} scenes, ~{total_mb:.1f} MB in memory")

    def _load_precomputed_local_scene(self, data_id):
        """Load pre-computed local scene (fastest path).

        Returns from pre-loaded cache if available, otherwise loads from disk.
        """
        # Check pre-loaded cache first (no disk I/O)
        if data_id in self._preloaded_local_scenes:
            return torch.from_numpy(self._preloaded_local_scenes[data_id].copy())

        # Fallback to disk loading (should rarely happen after pre-loading)
        if self.local_scenes_path is None:
            return None
        npz_path = self.local_scenes_path / f'{data_id}.npz'
        if not npz_path.exists():
            return None
        try:
            data = np.load(str(npz_path))
            xyz = data['xyz'].astype(np.float32)
            features = data['features'].astype(np.float32)
            scene_points = np.concatenate([xyz, features], axis=-1)
            return torch.from_numpy(scene_points)
        except Exception as e:
            print(f"Error loading precomputed scene for {data_id}: {e}")
            return None

    def _load_scene_points(self, data_id):
        """Load scene points and features for a sequence, aligned with motion data.

        Loading priority:
        1. Pre-computed local scenes (fastest - single npz file per interaction)
        2. Two-level caching (raw scene cached at seq_name level, anchor applied on-the-fly)

        Returns:
            scene_points: torch.Tensor [N, D] where D = 3 + feature_dim (771 for HOT3D)
            Returns None if loading fails.
        """
        # Try pre-computed local scenes first (fastest)
        if self.use_precomputed_local_scenes:
            scene_points = self._load_precomputed_local_scene(data_id)
            if scene_points is not None:
                return scene_points

        # Fall back to two-level caching
        seq_name = self._get_sequence_name_from_data_id(data_id)
        if seq_name is None:
            return None

        # Load raw scene from cache (or disk if not cached)
        xyz, features = self._load_raw_scene(seq_name)
        if xyz is None:
            return None

        # Load anchor (cached separately)
        if data_id not in self._anchor_cache:
            anchor = self._load_anchor(data_id)
            if anchor is None:
                print(f"Warning: Anchor not found for {data_id}, using zero")
                anchor = np.zeros(3, dtype=np.float32)
            self._anchor_cache[data_id] = anchor
        anchor = self._anchor_cache[data_id]

        # Apply anchor centering (cheap operation, done on-the-fly)
        xyz_centered = xyz.copy()
        xyz_centered[:, :3] = xyz_centered[:, :3] - anchor

        # Combine xyz and features
        scene_points = np.concatenate([xyz_centered, features], axis=-1)  # [N, 771]
        return torch.from_numpy(scene_points)

    def _preload_occ_maps(self):
        """Pre-load all occupancy maps into memory at initialization."""
        if self.occ_maps_path is None or not self.occ_maps_path.exists():
            return

        npy_files = list(self.occ_maps_path.glob('*.npy'))
        print(f"Pre-loading {len(npy_files)} occupancy maps into memory...")

        loaded = 0
        for npy_path in tqdm(npy_files, desc="Loading occ maps"):
            data_id = npy_path.stem  # filename without .npy
            try:
                occ_map = np.load(str(npy_path)).astype(np.float32)
                self._preloaded_occ_maps[data_id] = occ_map
                loaded += 1
            except Exception as e:
                print(f"Error loading {npy_path}: {e}")

        # Calculate memory usage
        if self._preloaded_occ_maps:
            sample_size = next(iter(self._preloaded_occ_maps.values())).nbytes
            total_mb = (sample_size * len(self._preloaded_occ_maps)) / (1024 * 1024)
            print(f"Pre-loaded {loaded} occ maps, ~{total_mb:.1f} MB in memory")

    def _load_occ_map(self, data_id):
        """Load occupancy map for a sequence (SceneMI-style global scene).

        Returns from pre-loaded cache if available, otherwise loads from disk.

        Returns:
            occ_map: torch.Tensor [Z, Y, X] = [24, 48, 48]
            Returns None if loading fails.
        """
        if not self.use_occ_maps:
            return None

        # Check pre-loaded cache first (no disk I/O)
        if data_id in self._preloaded_occ_maps:
            return torch.from_numpy(self._preloaded_occ_maps[data_id].copy())

        # Fallback to disk loading
        if self.occ_maps_path is None:
            return None

        occ_path = self.occ_maps_path / f'{data_id}.npy'
        if not occ_path.exists():
            return None

        try:
            occ_map = np.load(str(occ_path)).astype(np.float32)  # [Z, Y, X]
            return torch.from_numpy(occ_map)
        except Exception as e:
            print(f"Error loading occ_map for {data_id}: {e}")
            return None

    def inv_transform_th(self, data, traject_only=None, use_rand_proj=None):
        use_rand_proj = self.use_rand_proj if use_rand_proj is None else use_rand_proj
        if use_rand_proj:
            data = self.inv_random_projection(data, mode="th")
        std, mean = self.get_std_mean(traject_only)
        return data * torch.from_numpy(std).to(
            data.device).to(data.dtype) + torch.from_numpy(mean).to(data.device).to(data.dtype)

    def transform_th(self, data, traject_only=None, use_rand_proj=None):
        std, mean = self.get_std_mean(traject_only)

        data = (data - torch.from_numpy(mean).to(
            data.device).to(data.dtype)) / torch.from_numpy(std).to(data.device).to(data.dtype)
        use_rand_proj = self.use_rand_proj if use_rand_proj is None else use_rand_proj
        if use_rand_proj:
            data = self.random_projection(data, mode="th")
        return data

    def __len__(self):
        return len(self.data_dict) - self.pointer

    def __getitem__(self, item):

        idx = self.pointer + item
        data = self.data_dict[self.name_list[idx]]
        motion, m_length, text_list, mirrored, data_id = data['motion'], data['length'], data[
            'text'], data['mirrored'], data['id']
        # Randomly select a caption

        if len(text_list) > 1:
            text_data = text_list[1]
        else:
            text_data = text_list[0]
        #text_data = random.choice(text_list)
        caption, tokens = text_data['caption'], text_data['tokens']

        if len(tokens) == 1:
            sent_len = len(tokens)
            pass
        elif len(tokens) < self.opt.max_text_len:
            # pad with "unk"
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            sent_len = len(tokens)
            tokens = tokens + ['unk/OTHER'
                               ] * (self.opt.max_text_len + 2 - sent_len)
        else:
            # crop
            tokens = tokens[:self.opt.max_text_len]
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            sent_len = len(tokens)
        pos_one_hots = []
        word_embeddings = []

        if not len(tokens) == 1:
            for token in tokens:
                word_emb, pos_oh = self.w_vectorizer[token]
                pos_one_hots.append(pos_oh[None, :])
                word_embeddings.append(word_emb[None, :])
            pos_one_hots = np.concatenate(pos_one_hots, axis=0)
            word_embeddings = np.concatenate(word_embeddings, axis=0)

        # NOTE: if used for training trajectory model, discard all but the first 4 values
        motion_full = motion.copy()
        if self.wrist_only:
            motion = motion[:, self.wrist_only_idcs]
        elif self.traject_only:
            motion = motion[:, self.traj_only_idcs]

        if self.drop_redundant:
            motion = motion[:, self.non_redundant_idcs]

        "Z Normalization"
        std, mean = self.get_std_mean()
        motion = (motion - mean) / std

        # Projection
        # NOTE: Do not do random projection if mode is eval or gt
        if (not self.mode in ["eval", "gt"]) and self.use_rand_proj:
            # t x 263
            motion = self.random_projection(motion)
        if m_length < self.max_motion_length:
            motion = np.concatenate([
                motion,
                np.tile(motion[m_length-1],(self.max_motion_length - m_length,1))
            ],axis=0)

        # Extract object name from data_id (more reliable than caption matching)
        # HOT3D format: P{id}_{hash}_{object_name}_{seq_num}
        # GRAB format: s{id}_{object_name}_{action}_{seq_num}
        # EgoDex format: numeric ID (e.g., "0", "10001")
        if self.dataset_name == 'hot3d':
            # HOT3D: P0001_10a27bf7_cellphone_000 -> cellphone
            # HOT3D: P0001_10a27bf7_dumbbell_5lb_000 -> dumbbell_5lb
            parts = data_id.split('_')
            # Object name is between index 2 and last index (seq_num)
            obj_name_from_id = '_'.join(parts[2:-1])
            obj_name = [obj_name_from_id]
        elif self.dataset_name == 'egodex':
            # EgoDex: Extract object from caption using regex
            # Caption format: "Pick up X from Y." or "the human grasps the X."
            import re
            caption_lower = caption.lower()
            # Try "pick up the/a [adj] OBJECT from"
            match = re.search(r'pick up (?:the |a |an )?(.+?)(?:\s+from|\s+with|\s*\.)', caption_lower)
            if match:
                obj_name = [match.group(1).strip()]
            else:
                # Try "grasps/grabs/takes the OBJECT"
                match = re.search(r'(?:grasps|grabs|takes|grips|picks up) the (.+?)(?:\s*\.)', caption_lower)
                if match:
                    obj_name = [match.group(1).strip()]
                else:
                    obj_name = ['egodex_placeholder']
        else:
            # GRAB: use caption matching
            obj_name = [s for s in self.object_list_new if s in caption]

        # Get BPS encoding with fallback to placeholder
        bps_dict = self.bps_mirrored.item() if mirrored else self.bps.item()
        bps_key = self.object_new2original_dict.get(obj_name[0], obj_name[0]) if self.object_new2original_dict else obj_name[0]
        if bps_key not in bps_dict:
            # Fallback to placeholder for unknown objects
            if 'egodex_placeholder' in bps_dict:
                bps_key = 'egodex_placeholder'
            else:
                # Use first available key as last resort
                bps_key = list(bps_dict.keys())[0]
        obj_bps = bps_dict[bps_key]

        # Get precomputed CLIP embedding if available
        clip_emb = None
        if self.use_precomputed_clip and self.clip_features is not None:
            if caption in self.clip_features:
                clip_emb = self.clip_features[caption]
            else:
                # Caption not found in precomputed features - will fall back to on-the-fly encoding
                pass

        # Get precomputed T5 embedding if available (for v11/v12 models)
        t5_emb = None
        t5_mask = None
        if self.use_precomputed_t5 and self.t5_features is not None:
            if caption in self.t5_features:
                t5_emb = self.t5_features[caption]
                if self.t5_masks is not None and caption in self.t5_masks:
                    t5_mask = self.t5_masks[caption]

        # Load scene points if enabled (aligned with motion coordinates)
        scene_points = None
        if self.use_scene_points:
            scene_points = self._load_scene_points(data_id)

        # Load occupancy map if enabled (SceneMI-style global scene)
        occ_map = None
        if self.use_occ_maps:
            occ_map = self._load_occ_map(data_id)

        return word_embeddings, pos_one_hots, caption, sent_len, motion, m_length, '_'.join(
            tokens), obj_bps, self.motion_enc_frames, motion_full, data_id, clip_emb, scene_points, occ_map, t5_emb, t5_mask

    def init_random_projection(self, save_at, scale: float, proj_matrix_name=''):

        assert proj_matrix_name != '', "Please provide a name for the projection matrix"

        rand_proj_file = proj_matrix_name
        inv_rand_proj_file = "inv_" + proj_matrix_name

        if os.path.isfile(os.path.join(save_at, rand_proj_file)):
            print(f"Loading random projection matrix from {save_at}")
            self.proj_matrix = np.load(os.path.join(save_at, rand_proj_file))
            self.inv_proj_matrix = np.load(
                os.path.join(save_at, inv_rand_proj_file))

            self.proj_matrix_th = torch.from_numpy(self.proj_matrix)
            self.inv_proj_matrix_th = torch.from_numpy(self.inv_proj_matrix)

            if self.traject_only:
                self.proj_matrix = self.proj_matrix[self.traj_only_idcs][:,self.traj_only_idcs]
                self.inv_proj_matrix = self.inv_proj_matrix[self.traj_only_idcs][:,self.traj_only_idcs]
                self.proj_matrix_th = self.proj_matrix_th[self.traj_only_idcs][:,self.traj_only_idcs]
                self.inv_proj_matrix_th = self.inv_proj_matrix_th[self.traj_only_idcs][:,self.traj_only_idcs]
        else:
            print(f"Creating random projection matrix {scale}")

            self.proj_matrix = torch.normal(
            mean=0, std=1.0, size=(117, 117),
            dtype=torch.float)
            ### Change here, scale wrists global translation and rotation and object poses
            ### The following features are emphasized:
            ### Global wrist poses 0-5
            ### Global wrist 6D orientations 30-35 and 60-65
            ### Object 3D position and 6D orientation 108-116
            self.proj_matrix[[0, 1, 2, 3, 4, 5, 30, 31, 32, 33, 34, 35, 60, 61, 62, 63, 64, 65, 108, 109, 110, 111, 112, 113, 114, 115, 116], :] *= scale
            self.proj_matrix = self.proj_matrix / np.sqrt(117 - 27 + 27 * scale**2)

            self.inv_proj_matrix = torch.inverse(self.proj_matrix)

            self.proj_matrix = self.proj_matrix.detach().cpu().numpy()
            self.inv_proj_matrix = self.inv_proj_matrix.detach().cpu().numpy()

            self.proj_matrix_th = torch.from_numpy(self.proj_matrix)
            self.inv_proj_matrix_th = torch.from_numpy(self.inv_proj_matrix)

            np.save(os.path.join(save_at, rand_proj_file), self.proj_matrix)
            np.save(os.path.join(save_at, inv_rand_proj_file),self.inv_proj_matrix)

            # Subset for trajectory only mode (same as when loading)
            if self.traject_only:
                self.proj_matrix = self.proj_matrix[self.traj_only_idcs][:,self.traj_only_idcs]
                self.inv_proj_matrix = self.inv_proj_matrix[self.traj_only_idcs][:,self.traj_only_idcs]
                self.proj_matrix_th = self.proj_matrix_th[self.traj_only_idcs][:,self.traj_only_idcs]
                self.inv_proj_matrix_th = self.inv_proj_matrix_th[self.traj_only_idcs][:,self.traj_only_idcs]

    def random_projection(self, motion, mode="np"):

        if mode == "th":
            proj_matrix = self.proj_matrix_th.to(device=motion.device, dtype=motion.dtype)
            return torch.matmul(motion, proj_matrix)

        return np.matmul(motion, self.proj_matrix)

    def inv_random_projection(self, data, mode="np"):
        if mode == "th":
            inv_proj_matrix = self.inv_proj_matrix_th.to(device=data.device, dtype=data.dtype)
            return torch.matmul(data, inv_proj_matrix)
        return np.matmul(data, self.inv_proj_matrix)


class HumanML3D(data.Dataset):
    def __init__(self,
                 mode,
                 datapath='./dataset/humanml_opt.txt',
                 split ="train",
                 split_set = "objects_unseen",
                 use_abs3d=False,
                 traject_only=False,
                 use_random_projection=False,
                 random_projection_scale=None,
                 augment_type='none',
                 std_scale_shift=(1., 0.),
                 drop_redundant=False,
                 num_frames=None,
                 data_repr='',
                 mean_name='',
                 std_name='',
                 proj_matrix_name='',
                 hands_only=False,
                 text_detailed=False,
                 motion_enc_frames=0,
                 wrist_only=False,
                 file_names_path='dataset/file_names.txt',
                 object_list_new=None,
                 object_new2original_dict=None,
                 use_precomputed_clip=False,
                 clip_features_path=None,
                 # Scene point cloud options
                 use_scene_points=False,
                 scene_data_root='/mnt/ssd/DataSpace/HuajianZeng/hot3d_preprocessed',
                 max_scene_points=10000,
                 scene_feature_dim=771,
                 scene_downsample=10000,
                 use_precomputed_local_scenes=False,
                 local_scenes_path=None,
                 # Occupancy map options (SceneMI-style global scene)
                 use_occ_maps=False,
                 occ_maps_path=None,
                 **kwargs):
        self.mode = mode
        # dataset_name will be set from opt after get_opt() call
        self.dataname = 't2m'
        # clip_features_path: if None, auto-constructed from data_root and text type
        self.use_precomputed_clip = use_precomputed_clip  # Deprecated, ignored
        self.clip_features_path = clip_features_path
        self.use_occ_maps = use_occ_maps
        self.occ_maps_path = occ_maps_path

        abs_base_path = '.'
        dataset_opt_path = pjoin(abs_base_path, datapath)
        device = None

        opt = get_opt(dataset_opt_path, device, mode, data_repr, use_abs3d=use_abs3d, max_motion_length=num_frames,
                        hands_only=hands_only, text_detailed=text_detailed)
        opt.meta_dir = pjoin(abs_base_path, opt.meta_dir)
        opt.motion_dir = pjoin(abs_base_path, opt.motion_dir)

        opt.text_dir = pjoin(abs_base_path, opt.text_dir)
        opt.model_dir = pjoin(abs_base_path, opt.model_dir)
        opt.checkpoints_dir = pjoin(abs_base_path, opt.checkpoints_dir)
        opt.data_root = pjoin(abs_base_path, opt.data_root)
        opt.save_root = pjoin(abs_base_path, opt.save_root)
        opt.meta_dir = './dataset'
        self.opt = opt
        self.dataset_name = opt.dataset_name
        print('Loading dataset %s ...' % opt.dataset_name)

        self.absolute_3d = use_abs3d
        self.traject_only = traject_only
        self.use_rand_proj = use_random_projection
        self.random_proj_scale = random_projection_scale
        self.augment_type = augment_type
        self.std_scale_shift = std_scale_shift
        self.drop_redundant = drop_redundant
        self.wrist_only = wrist_only

        if self.use_rand_proj:
            if self.random_proj_scale == 10:
                # NOTE: legacy code
                proj_matrix_dir = "./dataset"
            else:
                proj_matrix_dir = os.path.join(
                    f'save/random_proj_{self.random_proj_scale:.0f}')
                os.makedirs(proj_matrix_dir, exist_ok=True)
            print(f'proj_matrix_dir = {proj_matrix_dir}')
        else:
            proj_matrix_dir = None


        self.mean = np.load(pjoin(opt.data_root, mean_name))
        self.std = np.load(pjoin(opt.data_root, std_name))

        self.split_file = pjoin(opt.data_root, f'{split}_{split_set}.txt')

      
        self.w_vectorizer = WordVectorizer(pjoin(abs_base_path, 'glove'),
                                            'our_vab')

        print(
            f't2m dataset aug: {self.augment_type} std_scale_shift: {self.std_scale_shift}'
        )
        print(f't2m dataset drop redundant information: {self.drop_redundant}')
        self.t2m_dataset = Text2MotionDatasetV2(
            self.opt,
            self.mean,
            self.std,
            self.split_file,
            self.w_vectorizer,
            use_rand_proj=self.use_rand_proj,
            proj_matrix_dir=proj_matrix_dir,
            traject_only=self.traject_only,
            mode=mode,
            random_proj_scale=self.random_proj_scale,
            augment_type=self.augment_type,
            std_scale_shift=self.std_scale_shift,
            drop_redundant=self.drop_redundant,
            proj_matrix_name=proj_matrix_name,
            hands_only=hands_only,
            motion_enc_frames=motion_enc_frames,
            wrist_only=self.wrist_only,
            file_names_path=file_names_path,
            object_list_new=object_list_new,
            object_new2original_dict=object_new2original_dict,
            dataset_name=self.dataset_name,
            use_precomputed_clip=self.use_precomputed_clip,
            clip_features_path=self.clip_features_path,
            # Scene point cloud options
            use_scene_points=use_scene_points,
            scene_data_root=scene_data_root,
            max_scene_points=max_scene_points,
            scene_feature_dim=scene_feature_dim,
            scene_downsample=scene_downsample,
            use_precomputed_local_scenes=use_precomputed_local_scenes,
            local_scenes_path=local_scenes_path,
            # Occupancy map options
            use_occ_maps=self.use_occ_maps,
            occ_maps_path=self.occ_maps_path)
        # End test
        self.num_actions = 1  # dummy placeholder

        assert len(self.t2m_dataset) > 1, 'You loaded an empty dataset, ' \
                                          'it is probably because your data dir has only texts and no motions.\n' \
                                          'To train and evaluate MDM you should get the FULL data as described ' \
                                          'in the README file.'


    def __getitem__(self, item):
        return self.t2m_dataset.__getitem__(item)

    def __len__(self):
        return self.t2m_dataset.__len__()

# A wrapper class for t2m original dataset for MDM purposes
class GRAB(HumanML3D):
    def __init__(self,
                mode,
                datapath='./dataset/grab_opt_objects.txt',
                split="train",
                **kwargs):
        super(GRAB, self).__init__(mode, datapath, split, **kwargs)


# HOT3D dataset wrapper
class HOT3D(HumanML3D):
    def __init__(self,
                mode,
                datapath='./dataset/hot3d_opt.txt',
                split="train",
                **kwargs):
        # HOT3D extracts object names directly from data_id (filename),
        # so object_list_new and object_new2original_dict are not needed
        super(HOT3D, self).__init__(
            mode,
            datapath,
            split,
            file_names_path='dataset/file_names_hot3d.txt',
            object_list_new=None,
            object_new2original_dict=None,
            **kwargs)


# EgoDex dataset wrapper
class EGODEX(HumanML3D):
    def __init__(self,
                mode,
                datapath='./dataset/egodex_opt.txt',
                split="train",
                **kwargs):
        # EgoDex only has training data (no test split)
        # Force split to "train" regardless of requested split
        if split != "train":
            print(f"Warning: EgoDex only has training data. Ignoring requested split '{split}', using 'train'.")
            split = "train"
        # EgoDex uses object names from JSON metadata
        super(EGODEX, self).__init__(
            mode,
            datapath,
            split,
            file_names_path='dataset/EGODEX_HANDS/file_names.txt',
            object_list_new=None,
            object_new2original_dict=None,
            **kwargs)
