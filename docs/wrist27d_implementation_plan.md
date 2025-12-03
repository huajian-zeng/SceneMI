# Wrist 27D Implementation Plan

## Goal

Validate whether the model can work with a reduced 27-dimensional representation instead of the full 117D GRAB data. This simplified representation contains only wrist positions, wrist orientations, and object pose.

## 27D Representation

Extract from original 117D representation:

| Feature | Original Index | New Index | Dimensions |
|---------|---------------|-----------|------------|
| pos_left (left wrist xyz) | 0-3 | 0-3 | 3 |
| pos_right (right wrist xyz) | 3-6 | 3-6 | 3 |
| global_orient_l (left wrist 6D rot) | 30-36 | 6-12 | 6 |
| global_orient_r (right wrist 6D rot) | 60-66 | 12-18 | 6 |
| object_pose (obj xyz + 6D rot) | 108-117 | 18-27 | 9 |

Total: 27 dimensions

## Implementation Strategy

Keep using existing 117D dataset files. Extract 27D subset at data loading time.

### Step 1: Modify Dataset Class

File: `data_loaders/humanml/data/dataset.py`

Add `wrist_only` parameter to `Text2MotionDatasetV2`:

```python
def __init__(self, ..., wrist_only=False):
    self.wrist_only = wrist_only
    if wrist_only:
        # Indices to extract from 117D
        self.wrist_only_idcs = np.concatenate([
            np.arange(0, 6),      # pos_left + pos_right
            np.arange(30, 36),    # global_orient_l
            np.arange(60, 66),    # global_orient_r
            np.arange(108, 117),  # object_pose
        ])
```

In `__getitem__`, after loading motion:

```python
if self.wrist_only:
    motion = motion[:, self.wrist_only_idcs]
```

### Step 2: Update Mean/Std Handling

Two options:

**Option A (Recommended)**: Precompute mean/std for 27D and save as new files
- `Mean_wrist27d.npy` (27,)
- `Std_wrist27d.npy` (27,)

**Option B**: Extract mean/std from existing 117D files at runtime
```python
if self.wrist_only:
    mean = mean[self.wrist_only_idcs]
    std = std[self.wrist_only_idcs]
```

### Step 3: Add Config Entries

File: `configs/data.py`

```python
@dataclass
class diffh2o_wrist27d(grab_motion_rel_pca):
    traj_only: bool = False
    hands_only: bool = False
    wrist_only: bool = True  # New flag
    use_random_proj: bool = False  # No random projection for simplicity
    use_pca: bool = False  # No PCA needed
    obj_enc: bool = True
    motion_enc_frames: int = 0
    data_repr: str = 'diffh2o_representation_grasp'  # Use existing data
    mean_name: str = 'Mean_wrist27d.npy'
    std_name: str = 'Std_wrist27d.npy'
```

File: `configs/card.py`

```python
@dataclass
class diffh2o_wrist27d(
    data.diffh2o_wrist27d,
    model.traj_unet_adagn_swx,  # Use smaller model for 27D
):
    save_dir: str = 'save/diffh2o_wrist27d'
```

### Step 4: Model Input Dimension

The model will automatically get input dimension from data. Ensure `nfeats` is set correctly:

In `utils/model_util.py`, the `create_model_and_diffusion` function gets:
```python
nfeats = data.dataset.t2m_dataset.opt.dim_pose
```

Need to ensure this returns 27 when `wrist_only=True`.

### Step 5: Create Training Script

File: `train/train_wrist27d.py`

```python
from configs import card

def main():
    args = train_args(base_cls=card.diffh2o_wrist27d)
    # ... rest same as train_diffh2o.py
```

## Files to Modify

1. `data_loaders/humanml/data/dataset.py` - Add wrist_only extraction logic
2. `data_loaders/get_data.py` - Pass wrist_only parameter
3. `configs/data.py` - Add diffh2o_wrist27d config
4. `configs/card.py` - Add diffh2o_wrist27d experiment config
5. `utils/parser_util.py` - Add wrist_only option (if needed)

## Files to Create

1. `train/train_wrist27d.py` - Training entry point
2. `dataset/GRAB_HANDS/Mean_wrist27d.npy` - Precomputed mean (27,)
3. `dataset/GRAB_HANDS/Std_wrist27d.npy` - Precomputed std (27,)

## Verification

After implementation, run:

```bash
python -m train.train_wrist27d --device 0
```

Check:
- Data loads correctly with shape (batch, seq_len, 27)
- Model input dimension is 27
- Training loss decreases normally
