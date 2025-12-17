# Adding HOT3D Dataset for Training

This document describes how to integrate the HOT3D dataset into the DiffH2O training pipeline.

## Progress Checklist

### Data Files (`dataset/HOT3D_HANDS/`)

| Status | Task | File(s) | Notes |
|--------|------|---------|-------|
| [x] | Motion sequences | `diffh2o_representation_full/` | 1802 sequences (removed 46 outliers >500 frames) |
| [x] | Grasp sequences | `diffh2o_representation_grasp/` | 50 frames each |
| [x] | Interaction sequences | `diffh2o_representation_interaction/` | Variable length |
| [x] | Text descriptions (detailed) | `texts_detailed/` | POS-tagged format |
| [x] | Text descriptions (grasp) | `texts_grasp/` | Extracted from texts_detailed |
| [x] | BPS encoding | `bps_enc.npy` | 33 objects, shape (1,1024,3) |
| [x] | BPS mirrored | `bps_enc_mirrored.npy` | Same as bps_enc (no mirror data) |
| [x] | BPS basis | `bps.pt` | radius=1.0 basis points |
| [x] | Train split | `train_objects_unseen.txt` | 1453 sequences (removed 38 outliers) |
| [x] | Test split | `test_objects_unseen.txt` | 349 sequences (removed 8 outliers) |
| [x] | Mean (full) | `Mean_hot3d_full.npy` | Shape (117,), 251K frames |
| [x] | Std (full) | `Std_hot3d_full.npy` | Shape (117,), 251K frames |
| [x] | Mean (grasp) | `Mean_hot3d_grasp.npy` | Shape (117,), 73K frames |
| [x] | Std (grasp) | `Std_hot3d_grasp.npy` | Shape (117,), 73K frames |
| [x] | Mean (interaction) | `Mean_hot3d_interaction.npy` | Shape (117,), 178K frames |
| [x] | Std (interaction) | `Std_hot3d_interaction.npy` | Shape (117,), 178K frames |

### Data Files (`dataset/`)

| Status | Task | File(s) | Notes |
|--------|------|---------|-------|
| [x] | Dataset options | `hot3d_opt.txt` | Copy from grab_opt_objects.txt |
| [x] | File names mapping | `file_names_hot3d.txt` | 1848 entries, ID to name mapping |

### Code Modifications

| Status | Task | File(s) | Notes |
|--------|------|---------|-------|
| [x] | Data config | `configs/data.py` | Added hot3d_motion_rel_pca, hot3d_grasp, hot3d_interaction, hot3d_full |
| [x] | Training config | `configs/card.py` | Added hot3d_grasp, hot3d_interaction, hot3d_full (+ flow variants) |
| [x] | Dataset options | `data_loaders/humanml/utils/get_opt.py` | Added hot3d case (data_root, motion_dir, text_dir, dim_pose=117, max_motion_length=200) |
| [x] | Dataset factory | `data_loaders/get_data.py` | Added HOT3D to get_dataset_class, get_collate_fn, get_dataset |
| [x] | Dataset class | `data_loaders/humanml/data/dataset.py` | Added HOT3D class, updated Text2MotionDatasetV2 and HumanML3D for configurable object lists |
| [x] | Object lists | `data_loaders/humanml/utils/data_utils.py` | Added HOT3D_OBJECT_LIST, HOT3D_OBJECT_LIST_NEW, HOT3D_OBJECT_NEW2ORIGINAL_DICT |

### Validation

| Status | Task | Notes |
|--------|------|-------|
| [x] | Sanity check (full) | Run `python -m train.train_sanity_check --config hot3d_full --device 0` |
| [x] | Sanity check (grasp) | Run `python -m train.train_sanity_check --config hot3d_grasp --device 0` |
| [x] | Training test | Run `python -m train.train_hot3d --device 0` |

### Additional Files

| Status | Task | File(s) | Notes |
|--------|------|---------|-------|
| [x] | Sanity check | `train/train_sanity_check.py` | Added HOT3D configs to choices |
| [x] | Model util | `utils/model_util.py` | Added hot3d to cond_mode='text' and njoints=117 |
| [x] | Training script (full) | `train/train_hot3d.py` | Training entry point for hot3d_full config |
| [x] | Training script (grasp) | `train/train_hot3d_grasp.py` | Training entry point for hot3d_grasp config |

---

## Detailed Instructions

### 1. Split Files

Create train/test split files. Each file contains sequence IDs (one per line):

```
P0001_10a27bf7_cellphone_000
P0001_10a27bf7_cellphone_001
...
```

**Script:**
```python
import random
from pathlib import Path

data_dir = Path('dataset/HOT3D_HANDS/diffh2o_representation_full')
all_ids = [f.stem for f in data_dir.glob('*.npy')]

random.seed(42)
random.shuffle(all_ids)
split_idx = int(len(all_ids) * 0.8)

train_ids = all_ids[:split_idx]
test_ids = all_ids[split_idx:]

with open('dataset/HOT3D_HANDS/train_objects_unseen.txt', 'w') as f:
    f.write('\n'.join(train_ids))

with open('dataset/HOT3D_HANDS/test_objects_unseen.txt', 'w') as f:
    f.write('\n'.join(test_ids))

print(f'Train: {len(train_ids)}, Test: {len(test_ids)}')
```

### 2. Normalization Statistics

Compute mean and std over training data:

```python
import numpy as np
from pathlib import Path
from tqdm import tqdm

data_dir = Path('dataset/HOT3D_HANDS')
motion_dir = data_dir / 'diffh2o_representation_full'

with open(data_dir / 'train_objects_unseen.txt') as f:
    train_ids = [line.strip() for line in f.readlines()]

all_motions = []
for seq_id in tqdm(train_ids, desc='Loading motions'):
    motion_path = motion_dir / f'{seq_id}.npy'
    if motion_path.exists():
        motion = np.load(motion_path)
        all_motions.append(motion)

all_data = np.concatenate(all_motions, axis=0)
mean = np.mean(all_data, axis=0)
std = np.std(all_data, axis=0)
std = np.clip(std, 1e-6, None)  # Prevent division by zero

np.save(data_dir / 'Mean_hot3d_full.npy', mean.astype(np.float32))
np.save(data_dir / 'Std_hot3d_full.npy', std.astype(np.float32))

print(f'Mean shape: {mean.shape}, Std shape: {std.shape}')
print(f'Computed from {len(all_motions)} sequences, {len(all_data)} frames')
```

Repeat for grasp and interaction directories if needed.

### 3. File Names Mapping

Add HOT3D entries to file_names.txt:

```python
from pathlib import Path

data_dir = Path('dataset/HOT3D_HANDS/diffh2o_representation_full')
all_ids = [f.stem for f in data_dir.glob('*.npy')]

with open('dataset/file_names_hot3d.txt', 'w') as f:
    for seq_id in all_ids:
        f.write(f'{seq_id},{seq_id}\n')
```

### 4. Dataset Options File

Create `dataset/hot3d_opt.txt`:

```
------------ Options -------------
batch_size: 32
checkpoints_dir: ./checkpoints
dataset_name: hot3d
... (copy rest from grab_opt_objects.txt)
-------------- End ----------------
```

### 5. Code Modifications

#### `configs/data.py`

```python
@dataclass
class hot3d_full(grab_motion_rel_pca):
    dataset: str = 'hot3d'
    traj_only: bool = False
    hands_only: bool = False
    use_random_proj: bool = True
    random_proj_scale: float = 10
    obj_enc: bool = True
    motion_enc_frames: int = 0
    text_detailed: bool = True
    data_repr: str = 'diffh2o_representation_full'
    mean_name: str = 'Mean_hot3d_full.npy'
    std_name: str = 'Std_hot3d_full.npy'
    proj_matrix_name: str = 'rand_proj_hot3d.npy'
```

#### `configs/card.py`

```python
@dataclass
class hot3d_full(
        data.hot3d_full,
        model.motion_unet_adagn_xl,
):
    save_dir: str = 'save/hot3d_full'
```

#### `data_loaders/humanml/utils/get_opt.py`

```python
elif opt.dataset_name == 'hot3d':
    opt.data_root = './dataset/HOT3D_HANDS'
    opt.motion_dir = pjoin(opt.data_root, data_repr)
    opt.joints_num = 42
    opt.dim_pose = 117
    opt.text_dir = pjoin(opt.data_root, 'texts_detailed')
    opt.max_motion_length = 196
```

#### `data_loaders/get_data.py`

```python
def get_dataset_class(name):
    from data_loaders.humanml.data.dataset import GRAB, HOT3D
    if name == 'hot3d':
        return HOT3D
    return GRAB
```

#### `data_loaders/humanml/data/dataset.py`

```python
class HOT3D(HumanML3D):
    def __init__(self, mode, datapath='./dataset/hot3d_opt.txt', split="train", **kwargs):
        super(HOT3D, self).__init__(mode, datapath, split, **kwargs)
```

#### `data_loaders/humanml/utils/data_utils.py`

Add HOT3D object names:

```python
HOT3D_OBJECT_LIST = [
    'cellphone', 'dumbbell_5lb', 'mug_white', 'mug_patterned', 'mouse',
    'keyboard', 'bowl', 'coffee_pot', 'vase', 'plate_bamboo', ...
]

HOT3D_OBJECT_NEW2ORIGINAL_DICT = {
    'cellphone': 'cellphone',
    'dumbbell 5lb': 'dumbbell_5lb',
    ...
}
```

---

## BPS Details

### Current Status

- 33 unique objects encoded
- Shape: (1, 1024, 3) per object
- Basis radius: 1.0 (from CHOIS bps.pt)
- Center: ~0 (centered)
- Range: [-0.95, 0.98]

### Objects List

```
aria_small, birdhouse_toy, bottle_bbq, bottle_mustard, bottle_ranch,
bowl, can_parmesan, can_soup, can_tomato_sauce, carton_milk, carton_oj,
cellphone, coffee_pot, dino_toy, dumbbell_5lb, dvd_remote, flask,
food_vegetables, food_waffles, holder_black, holder_gray, keyboard,
mouse, mug_patterned, mug_white, plate_bamboo, potato_masher, puzzle_toy,
spatula_red, spoon_wooden, vase, whiteboard_eraser, whiteboard_marker
```

---

## Motion Representation (117D)

| Index | Name | Dimensions |
|-------|------|------------|
| 0-3 | pos_left | Left wrist position (3D) |
| 3-6 | pos_right | Right wrist position (3D) |
| 6-30 | pca_left | Left hand PCA (24D, 15D used) |
| 30-36 | global_orient_l | Left wrist rotation (6D) |
| 36-60 | pca_right | Right hand PCA (24D, 15D used) |
| 60-66 | global_orient_r | Right wrist rotation (6D) |
| 66-87 | sdf_left | Left hand SDF (21D) |
| 87-108 | sdf_right | Right hand SDF (21D) |
| 108-111 | obj_pos | Object position (3D) |
| 111-117 | obj_rot | Object rotation (6D) |

---

## Training Commands

```bash
# Sanity check
python -m train.train_sanity_check --config hot3d_full --device 0
python -m train.train_sanity_check --config hot3d_grasp --device 0

# Full model training
python -m train.train_hot3d --device 0

# Grasp model training
python -m train.train_hot3d_grasp --device 0
```

---

## Troubleshooting

| Error | Solution |
|-------|----------|
| Object not found in OBJECT_LIST | Add to `data_utils.py` |
| KeyError in bps_enc | Check object name matches text description |
| Empty dataset | Verify split file references existing sequences |
| Shape mismatch in mean/std | Ensure shape is (117,) |
| file_names.txt KeyError | Add sequence IDs to mapping |
