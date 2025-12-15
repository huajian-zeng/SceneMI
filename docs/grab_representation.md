# GRAB representation and preprocessing

This file summarizes how DiffH2O encodes GRAB sequences, how the raw data are split/trimmed/interpolated, and where to find a quick visualization example.

## Per-frame layout (117-D)
- `0:3` – left wrist position (meters) in the normalized/world frame  
- `3:6` – right wrist position (meters)  
- `6:30` – left-hand MANO PCA components (24 dims, flat-hand mean)  
- `30:36` – left-hand global orientation (6D, Zhou et al. 2019)  
- `36:60` – right-hand MANO PCA components (24 dims)  
- `60:66` – right-hand global orientation (6D)  
- `66:87` – left-hand per-joint SDF to the object mesh (21 joints)  
- `87:108` – right-hand per-joint SDF to the object mesh (21 joints)  
- `108:111` – object translation (meters), expressed so the final object position sits at the origin  
- `111:117` – object orientation (6D)

Notes:
- Positions and translations are expressed relative to the object’s final position being at `(0, 0, 0)`. The absolute world translation of the object is intentionally removed.
- `use_abs3d` is a leftover flag and is not used for GRAB.

## Normalization / reference frames
The processing that led to the stored representation (mirrors the recovered script in `data_loaders/humanml/utils/interpolate_grasping_sequences.py`):
1. Start from object-relative GRAB poses (hands and object expressed per-frame in the object frame).
2. Transform hands back to a global frame using the per-frame object rotation and translation.  
   - `positions_left = obj_rot @ local_left + obj_pos` (analogous for the right hand).
3. Anchor the scene to the final object position: subtract the last object translation from all hand/object positions. This makes the final object frame the origin.
4. Keep per-frame object rotations as-is (6D), and convert all rotations to 6D form for storage.
5. Stack the features in the index order above.

Because of step 3, the dataset is object-centric: recovering the absolute world position of the scene is not possible without adding back an external offset, but all relative geometry between hands and object is preserved.

## Sequence splitting and resampling
- **Splitting grasp vs. interaction** (`data_loaders/humanml/utils/split_data.py`)  
  - Uses a heuristic on wrist displacement from the origin plus the number of hand–object contact points (from `joint_vecs_grab_contacts`) to find the transition index.  
  - Trims the interaction tail after the last contact. Transition/end indices are saved to `separating_idcs.npy`.  
  - Mirror files use the same contact arrays (handled via the `M` prefix).
- **Grasp interpolation to 50 frames** (`data_loaders/humanml/utils/interpolate_grasping_sequences.py`)  
  - Applies the normalization described above.  
  - If the grasp clip is longer than 50 frames, it trims the silent start until both hands have moved ~10 cm, then linearly interpolates all features to 50 frames (rotations are interpolated in axis–angle space first, then converted back to 6D).  
  - Outputs go to the `*_interp` directory and are the basis of `diffh2o_representation_grasp`.
- **Interaction stage**  
  - Uses the same normalized representation. Apart from trimming after the last contact frame, the interaction part is kept in its original temporal resolution (no interpolation per-frame).

Directory hints: preprocessed data live under `dataset/GRAB_HANDS`, with `diffh2o_representation_grasp`, `diffh2o_representation_interaction`, and `diffh2o_representation_full` holding the different splits.

## Reading a frame back
```python
import numpy as np
from pytorch3d.transforms import rotation_6d_to_matrix

frame = np.load("dataset/GRAB_HANDS/diffh2o_representation_full/000000.npy")[0]

left_pos, right_pos = frame[:3], frame[3:6]
left_pca, right_pca = frame[6:30], frame[36:60]
left_global = rotation_6d_to_matrix(frame[30:36].reshape(1, 3, 2)).numpy()[0]
obj_pos = frame[108:111]
obj_rot = rotation_6d_to_matrix(frame[111:117].reshape(1, 3, 2)).numpy()[0]
```

## Visualization helper
Use `visualize/visualize_grab_representation.py` to render a sample with the hand meshes, the object mesh, and both world/object coordinate frames overlaid. See the script header or the main README for MANO model placement; the default expects `../aitviewer/data/smplx/mano/MANO_LEFT.pkl` and `MANO_RIGHT.pkl`.
