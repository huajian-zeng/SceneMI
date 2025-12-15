# EgoDex 物体网格预处理方案（SAM3 + SAM-3D）

## 背景与现状
- `prepare/preprocess_egodex.py`：从原始 HDF5/MP4 生成 DiffH2O 风格的 `.npy` 序列，依据手腕速度自动定位 transition，并将左/右腕位置与全局旋转写入 117 维表示（物体位姿目前填 0/单位阵）。
- `prepare/visualize_egodex.py`：可视化 grasp/interaction 轨迹，支持从 `separating_idcs/*.json` 反查原始 HDF5 路径并抽取 transition 帧的 2D 叠加。
- `ml-egodex/simple_dataset.py`：最小化的 EgoDex 数据加载器，能返回任意帧的 SE(3)、相机内外参和图像；`utils/data_utils.convert_to_camera_frame` 可将世界系转换到相机系。
- EgoDex 原始数据在 HDF5 attrs 中常含 `llm_objects`/`object`/`description` 等物体文本信息，可作为分割提示。

目标：在保持上述流程的基础上，串联 SAM3（掩码）和 SAM-3D Objects（单视图重建），得到物体 mesh，并用 EgoDex 手部 3D 数据将 mesh 放回 ARKit 世界系，再写回 DiffH2O 表示的物体平移/旋转段（索引 108:111 与 111:117）。

## 依赖与环境建议
- 数据：成对的 `*.hdf5` 与 `*.mp4`（如 `/mnt/ssd/egodex/test/basic_pick_place/0.hdf5`）。
- 分割：`prepare/sam3`（PyTorch 2.7, Python 3.12）。需要 HuggingFace 权限与权重，网络受限时需手动下载到本地缓存。
- 重建：`prepare/sam-3d-objects`（默认使用 `checkpoints/hf/pipeline.yaml` 等权重）。建议单独环境，避免与主项目/加速库冲突。
- 可视化：沿用 `matplotlib`、`trimesh` 或 `pyrender`；2D 叠加可沿用 `prepare/visualize_egodex.py` 的取帧逻辑。

## 流程概览
1) **定位 transition 与分段**：运行 `prepare/preprocess_egodex.py` 获取 `.npy` 与 `separating_idcs/{seq_id}.json`，自动切分 grasping（transition 之前）与 interaction（transition 之后），并给出 transition index。当前 `.npy` 仍以左右腕均值为锚点，只做先验。
2) **抽取用于分割的 8 帧与相机参数**：限制在初始到 transition 帧区间，均匀取 8 帧（含第 0 帧和 transition 对应原始帧）。复用 `SimpleDataset`/`render_transition_frame` 取出每帧 RGB、`cam_ext`（世界系）、`cam_int`（内参）与手部 SE(3)，作为 SAM3 与深度估计的输入。
3) **SAM3 获取物体掩码（8 帧）**  
   - 文本提示：优先 `llm_objects`/`object`，回退 `description/llm_description`。  
   - 视觉提示：用手部 3D→2D 投影生成 box/point 以提升命中率。  
   - 产物：每帧二值掩码 + 对应原图，命名如 `{seq_id}_frameXX.png` / `{seq_id}_frameXX_mask.png`（`run_sam3_seg.py` 支持循环 8 帧并同时落盘原图）。
4) **Depth-Anything-3 metric depth + 点云**  
   - 对这 8 帧调用 `prepare/Depth-Anything-3`（脚本示例：`prepare/run_depthanything_pointcloud.py`，默认 `model_name=depth-anything/DA3NESTED-GIANT-LARGE`），传入相机内参，得到 metric depth map。  
   - 将掩码区域乘深度，转成点云；可按距离/掩码质量筛选，聚合为 transition 临近的物体点云（脚本会输出：原相机系 merged `.npy`/`.ply`，以首帧相机对齐的 merged `_cam0` `.npy`/`.ply`，以及世界系 merged `.npy`/`.ply`；若加 `--export_glb` 还会导出带相机线框的 glb），为 ICP 对齐做基准。
5) **SAM-3D Objects 单帧重建（gs）**  
   - 用初始帧（或遮挡最小的帧）的 RGB+掩码跑 `prepare/run_sam3d_reconstruct.py`，得到相机系的高斯表示 gs（对 normalize mesh 应用估计的 transformation，`make_scene` 已封装）。  
   - 在 `prepare/overlay_gs_and_joints.py` 中已将相机系对齐到 ARKit，相机姿态可直接用于后续外参变换。
6) **ICP 对齐 + 世界系落地**  
   - 在相机系下对 gs 与 Depth-Anything 点云做 ICP，修正物体姿态/尺度。  
   - 右乘 `cam_ext` 变换到 ARKit 世界系，选取 transition 帧物体中心为锚点 `anchor_obj`，将腕与物体位置都减 `anchor_obj`。  
   - 写回 `.npy`：108:111 为物体平移（transition 帧应为 0），111:117 为 rot6d（`matrix_to_rotation_6d(cam_ext[:3,:3] @ R_obj_cam)`），0:6 的左右腕位置也更新为物体中心坐标系。  
   - 资产落盘：保存 8 帧掩码/原图、Depth-Anything 深度图与点云、gs（相机系与世界系 ply），以及姿态元信息。

## 批处理建议步骤（伪代码级）
```python
# 1) 预处理并得到 transition meta
python prepare/preprocess_egodex.py --data_root /mnt/ssd/egodex/test --out_root dataset/EGODEX_HANDS

# 2) 每个 seq
meta = json.load(open(f".../separating_idcs/{seq_id}.json"))
transition_ds_idx = meta["transition_idx"]           # 下采样帧
step = round(source_fps/target_fps)                  # preprocess_log.json 中可取
transition_frame_idx = transition_ds_idx * step
seg_frames = np.linspace(0, transition_frame_idx, 8, dtype=int)
ds = SimpleDataset(data_root)
frames, cam_exts, cam_ints = [], [], []
for fi in seg_frames:
    _, cam_ext, cam_int, img, _, _ = ds[global_idx(fi)]
    frames.append(img); cam_exts.append(cam_ext); cam_ints.append(cam_int)

# 3) SAM3 分割 8 帧（建议 out_dir=dataset/EGODEX_HANDS/initial_frame）
# run_sam3_seg.py 已支持在初始->transition 区间循环 8 帧并保存原图+掩码
# 或直接在代码里：
masks = [run_sam3(img, text_prompt=prompt, box_prompt=box_from_hand(fi)) for fi, img in zip(seg_frames, frames)]

# 4) Depth-Anything-3 metric depth + 点云
depths = depth_anything(frames, cam_ints)                  # prepare/Depth-Anything-3
pcams = [mask_to_pc(depths[i], masks[i], cam_ints[i]) for i in range(8)]
obj_pcam = merge_near_transition(pcams, seg_frames, transition_frame_idx)  # 供 ICP

# 5) SAM-3D 重建 + gs（初始帧）
gs_cam = run_sam3d_reconstruct(frames[0], masks[0], config="prepare/sam-3d-objects/checkpoints/hf/pipeline.yaml")

# 6) ICP + 写回
gs_cam_aligned = icp(gs_cam, obj_pcam)
gs_world = cam_exts[0] @ gs_cam_aligned
anchor_obj = center_near_transition(obj_pcam, seg_frames, transition_frame_idx)
rot6d = matrix_to_rotation_6d(torch.from_numpy(cam_exts[0][:3,:3] @ R_obj_cam)).numpy().reshape(-1)
seq[:, :3]     = wrist_left_world  - anchor_obj
seq[:, 3:6]    = wrist_right_world - anchor_obj
seq[:,108:111] = obj_center_world  - anchor_obj   # transition 帧应为 0
seq[:,111:117] = rot6d
```

## 风险与缓解
- **遮挡严重**：默认首帧遮挡更少；若仍遮挡，可改用 transition 前的“接近”帧做分割（`--frame_idx`/`--use_transition_frame`），并用 SAM3 的 box/point 提示锁定物体；多帧一致性可过滤噪声掩码。
- **尺度/深度歧义**：引入手部先验（手掌宽 ≈ 8–9cm，指尖到掌心 ≈ 10cm）或桌面平面约束；必要时用相邻帧 bundle 调整。
- **Depth-Anything 噪声/失真**：确保使用正确的相机内参，去除掩码外点和异常深度（过近/过远），ICP 前可用 RANSAC 粗滤。
- **算力/依赖冲突**：SAM3 和 SAM-3D 对 PyTorch/显存要求高，推荐独立环境、分批处理并缓存掩码与 mesh，避免频繁加载权重。

本方案在不改动现有抓取/可视化脚本的前提下，把物体掩码、单视图重建与手部 3D 信息串联起来，能够补全 DiffH2O 表示中的物体位姿字段，并产出可复用的 mesh 资产。

## Mesh ↔ 部分点云对齐（世界系）
目标：将相机系重建并已放入世界系的物体 mesh（如 `dataset/EGODEX_HANDS/meshes_pointmap/basic_pick_place_0_mesh_world.ply`）与 Depth-Anything 导出的世界系部分点云（如 `dataset/EGODEX_HANDS/depthanything/basic_pick_place_0_pc_world_all.ply`）做精对齐，得到修正后的世界系姿态。

建议流程（仅概念，不含代码）：
- 载入两份 PLY，确保单位一致（DA3 已提供 metric depth），二者均在 ARKit 世界系。
- 预处理：对 mesh/点云做体素降采样；对点云可基于法向估计和半径/最近邻统计移除离群点。
- 初始位姿：采用 `basic_pick_place_0_transform.json` 中的旋转/平移/尺度（摄像机系姿态）并已右乘到世界系的 mesh 作为初值；如果没有初值，先用世界系重心对齐 + 尺度归一作为粗对齐。
- ICP：使用点到点或点到面 ICP，在世界系运行。设置最大对应距离为物体尺寸的 5%–10%，迭代直到收敛（RMSE 和配准内点数稳定）。必要时先进行多尺度 ICP（大半径→小半径）。
- 检查：将对齐后的 mesh 与点云可视化（例如 Open3D/Trimesh 场景叠加，或投影回对应相机帧查看轮廓重合度）。
- 输出：保存对齐后的 mesh_world_aligned.ply（世界系），记录最终的刚体变换矩阵/四元数与尺度，必要时回填到 DiffH2O 序列的物体平移/旋转字段，保持 transition 帧物体中心为锚点的坐标系约定。

实用脚本：`prepare/align_mesh_pointcloud.py`（刚性 ICP），默认参数适合当前 DepthAnything metric 深度与 SAM-3D 资产：
```bash
python prepare/align_mesh_pointcloud.py \
  --mesh dataset/EGODEX_HANDS/meshes_pointmap/basic_pick_place_0_mesh_world.ply \
  --pcd dataset/EGODEX_HANDS/depthanything/basic_pick_place_0_pc_world_all.ply \
  --out_mesh dataset/EGODEX_HANDS/meshes_pointmap/basic_pick_place_0_mesh_world_aligned.ply \
  --out_json dataset/EGODEX_HANDS/meshes_pointmap/basic_pick_place_0_icp_transform.json \
  --use_ransac --ransac_feature shot --ransac_voxel 0.01 --ransac_max_corr 0.05 --ransac_max_iter 80000 --ransac_confidence 0.999 \
  --use_centroid_init \
  --voxel_size 0.005 --max_corr 0.02 --max_iter 100
```
