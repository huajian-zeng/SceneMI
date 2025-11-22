# DiffH2O 配置参数完整说明

本文档详细说明DiffH2O项目中所有配置参数的含义、默认值和用途。

## 目录

- [配置系统概述](#配置系统概述)
- [基础配置选项](#基础配置选项)
- [数据配置选项](#数据配置选项)
- [模型配置选项](#模型配置选项)
- [扩散过程配置](#扩散过程配置)
- [训练配置选项](#训练配置选项)
- [采样配置选项](#采样配置选项)
- [生成配置选项](#生成配置选项)
- [预定义配置组合](#预定义配置组合)

---

## 配置系统概述

DiffH2O使用基于Python dataclass的分层配置系统，通过多重继承实现配置组合。

### 配置层次结构

```
configs/card.py (实验配置)
    ↓ 组合
configs/data.py (数据配置) + configs/model.py (模型配置)
    ↓ 继承
utils/parser_util.py (基础配置类)
    ↓ 包含
BaseOptions, DataOptions, ModelOptions, DiffusionOptions, TrainingOptions
```

### 优先级

**命令行参数 > card配置 > model配置 > data配置 > 基础配置**

---

## 基础配置选项

**定义位置**: `utils/parser_util.py::BaseOptions`

这些是所有配置的基础参数。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `cuda` | bool | True | 是否使用CUDA设备。False时使用CPU |
| `device` | int | 0 | GPU设备ID。仅当cuda=True时有效 |
| `seed` | int | 10 | 随机种子，用于结果复现 |

### 使用示例

```bash
# 使用GPU 1，设置种子为42
python -m train.train_interaction --device 1 --seed 42
```

---

## 数据配置选项

**定义位置**: `utils/parser_util.py::DataOptions`

控制数据集加载、预处理和表示方式。

### 数据集基础参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `dataset` | str | 'humanml' | 数据集名称。选项: 'humanml', 'kit', 'humanact12', 'uestc', **'grab'** |
| `data_dir` | str | "" | 数据目录路径。为空时使用默认路径 |
| `data_repr` | str | 'diffh2o_representation_full' | 数据表示形式。见下文详细说明 |
| `split_set` | str | 'objects_unseen' | 数据集划分方式。选项: 'objects_unseen', 'subjects_unseen' |

### 数据表示参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `data_repr` | str | 'diffh2o_representation_full' | 运动数据的表示形式 |
| `mean_name` | str | 'Mean_diffh2o_full.npy' | 归一化均值文件名 |
| `std_name` | str | 'Std_diffh2o_full.npy' | 归一化标准差文件名 |
| `proj_matrix_name` | str | "" | 随机投影矩阵文件名 |

**数据表示类型说明**:
- `diffh2o_representation_grasp`: 仅抓取阶段数据（pre-grasp）
- `diffh2o_representation_interaction`: 仅交互阶段数据（手+物体耦合）
- `diffh2o_representation_full`: 完整序列（grasp + interaction）

### 运动表示控制

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `abs_3d` | bool | False | 是否使用绝对3D坐标。False时使用相对坐标 |
| `use_pca` | bool | False | 是否对MANO手部参数使用PCA降维 |
| `hands_only` | bool | False | 仅包含手部数据，忽略物体 |
| `obj_only` | bool | False | 仅包含物体数据，忽略手部 |
| `traj_only` | bool | False | 仅使用轨迹（4D: 旋转+位置），忽略手指关节角度 |
| `pre_grasp` | bool | False | 仅使用抓取前阶段（接近+抓取） |
| `use_contacts` | bool | False | 是否包含手-物体接触点预测 |

### 特殊编码参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `obj_enc` | bool | False | **是否使用BPS（Basis Point Set）编码物体形状和位置** |
| `motion_enc_frames` | int | 0 | 运动编码帧数。0表示不使用运动编码 |
| `use_random_proj` | bool | False | 是否对场景/物体信息使用随机投影降维 |
| `random_proj_scale` | float | 10.0 | 随机投影的缩放因子 |

**obj_enc 详细说明**:
- **作用**: 将物体的3D形状和位置编码为固定维度的向量
- **方法**: 使用BPS（Basis Point Set）方法，在物体周围采样固定数量的基点，计算物体表面到这些基点的距离
- **优势**:
  - 固定维度输出，便于神经网络处理
  - 对物体平移和旋转具有一定不变性
  - 能够编码物体的几何形状信息
- **应用**: 在Interaction和Full模式下通常设为True，帮助模型理解物体形状并生成合理的交互

### 模型路径参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `mano_model_path` | str | '../aitviewer/data/smplx' | MANO手部模型路径 |
| `sbj_model_path` | str | './assets' | SMPL身体模型路径 |
| `obj_model_path` | str | './assets/contact_meshes' | GRAB物体网格路径 |

### 数据增强参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `std_scale_shift` | Tuple[float, float] | (1.0, 0.0) | 标准差调整（缩放，偏移） |
| `drop_redundant` | bool | False | 丢弃冗余关节信息（仅HumanML3D） |

---

## 模型配置选项

**定义位置**: `utils/parser_util.py::ModelOptions`

控制神经网络架构和损失函数。

### 架构参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `arch` | str | 'trans_enc' | 模型架构类型。选项: 'trans_enc', 'trans_dec', **'unet'** |
| `latent_dim` | int | 512 | Transformer/UNet的隐藏层维度 |
| `ff_size` | int | 1024 | Transformer前馈层维度 |
| `layers` | int | 8 | Transformer层数 |
| `dim_mults` | Tuple[float] | (2, 2, 2, 2) | UNet各层通道倍增因子 |
| `out_mult` | int | 1 | UNet输出层特征倍增因子 |

**架构说明**:
- `trans_enc`: Transformer编码器架构（MDM baseline）
- `trans_dec`: Transformer解码器架构
- `unet`: UNet架构（DiffH2O使用，效果更好）

### UNet专用参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `unet_adagn` | bool | True | 是否使用自适应群组归一化（AdaGN） |
| `unet_zero` | bool | True | 是否对UNet输出层使用零初始化 |

### 条件控制参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `cond_mask_prob` | float | 0.1 | 训练时条件掩码概率（用于classifier-free guidance） |
| `unconstrained` | bool | False | 无条件训练（不使用文本或动作条件） |
| `emb_trans_dec` | bool | False | 是否将条件作为类别token注入（仅trans_dec） |

### 损失函数参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `lambda_rcxyz` | float | 0.0 | 关节位置损失权重 |
| `lambda_vel` | float | 0.0 | 关节速度损失权重 |
| `lambda_fc` | float | 0.0 | 脚接触损失权重 |

---

## 扩散过程配置

**定义位置**: `utils/parser_util.py::DiffusionOptions`

控制扩散模型的训练和采样过程。

### DDPM参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `noise_schedule` | str | 'cosine' | 噪声调度类型。选项: 'linear', 'cosine' |
| `diffusion_steps` | int | 1000 | 扩散步数（训练时的总时间步T） |
| `sigma_small` | bool | True | 是否使用较小的sigma值 |
| `predict_xstart` | bool | True | 预测x0（干净数据）还是噪声epsilon |
| `use_ddim` | bool | False | 采样时是否使用DDIM加速 |
| `clip_range` | float | 6.0 | 输出裁剪范围 |

### Flow Matching参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `use_flow_matching` | bool | False | **是否使用Flow Matching代替DDPM** |
| `num_sampling_steps` | int | 50 | Flow Matching采样步数（比DDPM快20倍） |
| `sigma_min` | float | 1e-4 | 最小噪声水平（数值稳定性） |

**Flow Matching vs DDPM**:

| 特性 | DDPM | Flow Matching |
|------|------|---------------|
| 训练目标 | 预测噪声ε或x0 | 预测速度场v |
| 采样步数 | 1000步 | 50步 |
| 采样速度 | 慢 | 快（20x） |
| 数学基础 | 随机微分方程（SDE） | 常微分方程（ODE） |
| 轨迹 | 布朗运动 | 直线插值 |

---

## 训练配置选项

**定义位置**: `utils/parser_util.py::TrainingOptions`

控制训练过程、优化器和日志记录。

### 基础训练参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `save_dir` | str | None | 检查点保存目录路径 |
| `batch_size` | int | 64 | 训练批次大小 |
| `num_steps` | int | 1,200,000 | 总训练步数 |
| `num_frames` | int | 60 | 最大帧数限制 |
| `overwrite` | bool | False | 是否允许覆盖已存在的save_dir |

### 优化器参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `lr` | float | 1e-4 | 学习率（Adam优化器） |
| `weight_decay` | float | 0.0 | L2正则化权重衰减 |
| `adam_beta2` | float | 0.999 | Adam优化器的beta2参数 |
| `lr_anneal_steps` | int | 0 | 学习率退火步数（0表示不使用） |

### 梯度控制

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `grad_clip` | float | 0 | 梯度裁剪阈值（0表示不裁剪） |
| `use_fp16` | bool | False | 是否使用混合精度训练（FP16） |

### 模型平均

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `avg_model_beta` | float | 0 | EMA（指数移动平均）系数。0表示禁用 |

**EMA说明**:
- 值范围: 0-1，推荐0.9999
- 作用: 维护参数的移动平均，提高生成稳定性
- 使用: 训练时更新EMA模型，推理时使用EMA模型

### 日志和保存

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `log_interval` | int | 1,000 | 每N步记录一次损失 |
| `save_interval` | int | 100,000 | 每N步保存一次检查点 |
| `train_platform_type` | str | 'TensorboardPlatform' | 日志平台。选项: 'NoPlatform', 'TensorboardPlatform', 'WandbPlatform', 'ClearmlPlatform' |

### 验证评估参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `eval_during_training` | bool | False | 训练期间是否运行评估 |
| `eval_split` | str | 'train' | 评估使用的数据集划分 |
| `eval_batch_size` | int | 32 | 评估批次大小（不要改动） |
| `eval_num_samples` | int | 1,000 | 评估样本数量（-1表示全部） |
| `eval_rep_times` | int | 3 | 每个样本重复评估次数 |

### 恢复训练

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `resume_checkpoint` | str | "" | 检查点路径（如 'save/xxx/model000100000.pt'） |

### 损失加权

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `traj_extra_weight` | float | 1.0 | 轨迹损失额外权重 |
| `time_weighted_loss` | bool | False | 是否使用时间加权损失 |
| `apply_zero_mask` | bool | False | 是否应用零掩码 |
| `train_x0_as_eps` | bool | False | 将x0训练为epsilon |

---

## 采样配置选项

**定义位置**: `utils/parser_util.py::SamplingOptions`

控制模型采样和生成过程。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_path` | str | '' | 模型检查点路径 |
| `grasp_model_path` | str | './save/diffh2o_grasp/model000600000.pt' | 抓取模型路径（两阶段生成） |
| `output_dir` | str | '' | 输出结果目录 |
| `num_samples` | int | 10 | 生成样本数量 |
| `num_repetitions` | int | 1 | 每个提示重复生成次数 |
| `guidance_param` | float | 2.5 | Classifier-free guidance强度参数 |

**guidance_param说明**:
- 值范围: 1.0 - 10.0
- 1.0: 无引导（等同于无条件生成）
- 2.5: 默认值，平衡质量和多样性
- 7.5-10.0: 强引导，更符合文本但多样性降低

---

## 生成配置选项

**定义位置**: `utils/parser_util.py::GenerateOptions`

控制运动生成的具体参数。

### 序列长度参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `motion_length` | float | 6.0 | 生成运动长度（秒） |
| `motion_length_cut` | float | 6.0 | 实际使用的运动长度（UNet需要） |
| `max_frames_grasp` | float | 50 | 抓取阶段最大帧数 |
| `max_frames_interaction` | float | 200 | 交互阶段最大帧数 |
| `num_downsampled_frames` | float | 15 | 下采样帧数 |

### 输入条件参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `text_prompt` | str | '' | 单个文本提示 |
| `input_text` | str | '' | 文本提示文件路径 |
| `action_name` | str | '' | 动作名称 |
| `action_file` | str | '' | 动作文件路径 |
| `text_detailed` | bool | False | 是否使用详细文本描述 |

### 生成模式控制

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `gen_two_stages` | bool | False | 是否使用两阶段生成 |
| `gen_only_grasp` | bool | False | 仅生成抓取阶段 |
| `gen_only_interaction` | bool | False | 仅生成交互阶段 |
| `do_inpaint` | bool | False | 是否执行inpainting |
| `no_subsequence_inpainting` | bool | False | 禁用子序列inpainting |

### 引导和约束

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `guidance` | bool | False | 是否使用引导 |
| `classifier_scale` | float | 10.0 | 分类器梯度缩放因子 |
| `p2p_impute` | bool | True | 是否使用点对点引导 |
| `eval_grasp_reference` | bool | False | 是否评估抓取参考 |

### 其他生成参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `obj_enc` | bool | False | 是否使用物体编码 |
| `motion_enc` | bool | False | 是否使用运动编码 |
| `motion_enc_frames` | int | 0 | 运动编码帧数 |
| `physics_metrics` | bool | False | 是否评估物理指标 |
| `eval_entire_set` | bool | False | 是否评估整个数据集 |
| `random_order` | bool | False | 是否随机打乱数据 |
| `interactive` | bool | False | 是否使用交互模式 |
| `comment` | str | '' | 输出文件夹名称前缀 |
| `gen_split` | str | 'test' | 生成使用的数据集划分 |
| `gen_mse_loss` | bool | True | 是否使用MSE损失（否则L1） |

### 模型路径

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `sbj_template_path` | str | './assets/' | MANO模型路径 |

---

## 预定义配置组合

以下是`configs/`目录下预定义的配置组合。

### 数据配置 (configs/data.py)

#### 1. diffh2o_grasp

**用途**: 仅抓取阶段（hand-only, trajectory-only）

```python
dataset: 'grab'
traj_only: True          # 仅轨迹（4D）
pre_grasp: True          # 仅抓取前阶段
hands_only: True         # 不包含物体
use_pca: True           # PCA降维
obj_enc: True           # 物体编码
use_random_proj: True   # 随机投影
motion_enc_frames: 1    # 1帧运动编码
data_repr: 'diffh2o_representation_grasp'
```

#### 2. diffh2o_interaction

**用途**: 手+物体耦合运动（不含抓取阶段）

```python
dataset: 'grab'
traj_only: False        # 完整手部姿态
hands_only: False       # 包含物体
use_pca: True          # PCA降维
obj_enc: True          # 物体编码
use_random_proj: True  # 随机投影
motion_enc_frames: 0   # 不使用运动编码
data_repr: 'diffh2o_representation_interaction'
```

#### 3. diffh2o_full

**用途**: 完整交互序列（grasp + interaction），简单文本

```python
dataset: 'grab'
traj_only: False
hands_only: False
use_pca: True
obj_enc: True
use_random_proj: True
text_detailed: False    # 简单文本描述
data_repr: 'diffh2o_representation_full'
```

#### 4. diffh2o_full_detailed

**用途**: 完整交互序列，详细文本

```python
# 与 diffh2o_full 相同，但：
text_detailed: True     # 详细文本描述
```

#### 5. mdm_full

**用途**: MDM baseline模型

```python
# 与 diffh2o_full 相同，但：
use_random_proj: False  # 不使用随机投影
proj_matrix_name: ''
```

### 模型配置 (configs/model.py)

#### 1. motion_unet_adagn_xl

**用途**: 大型UNet模型（DiffH2O默认）

```python
arch: 'unet'
num_frames: 224
latent_dim: 512
ff_size: 1024
dim_mults: (2, 2, 2, 2)     # 4层UNet
unet_adagn: True            # AdaGN
unet_zero: True             # 零初始化
use_fp16: True              # 混合精度
weight_decay: 0.01
avg_model_beta: 0.9999      # EMA
predict_xstart: True        # 预测x0
num_steps: 400,000
save_interval: 100,000
```

#### 2. traj_unet_adagn_swx

**用途**: 轨迹模型（仅用于grasp）

```python
arch: 'unet'
latent_dim: 256            # 较小
ff_size: 512
dim_mults: (2, 2, 2, 2)
predict_xstart: False      # 预测噪声
batch_size: 64
```

#### 3. motion_mdm

**用途**: Transformer baseline

```python
arch: 'trans_enc'
latent_dim: 512
ff_size: 1024
weight_decay: 0
eval_use_avg: False        # MDM不使用EMA
```

### 实验配置 (configs/card.py)

#### DDPM版本

```python
# 1. Grasp
@dataclass
class diffh2o_grasp(
    data.diffh2o_grasp,
    model.traj_unet_adagn_swx,
):
    save_dir: 'save/diffh2o_grasp'

# 2. Interaction
@dataclass
class diffh2o_interaction(
    data.diffh2o_interaction,
    model.motion_unet_adagn_xl,
):
    save_dir: 'save/diffh2o_interaction'

# 3. Full (simple text)
@dataclass
class diffh2o_full(
    data.diffh2o_full,
    model.motion_unet_adagn_xl,
):
    save_dir: 'save/diffh2o_full'

# 4. Full (detailed text)
@dataclass
class diffh2o_full_detailed(
    data.diffh2o_full_detailed,
    model.motion_unet_adagn_xl,
):
    save_dir: 'save/diffh2o_full_detailed'
```

#### Flow Matching版本

```python
# 1. Interaction Flow
@dataclass
class diffh2o_interaction_flow(
    data.diffh2o_interaction,
    model.motion_unet_adagn_xl,
):
    save_dir: 'save/diffh2o_interaction_flow'
    use_flow_matching: True        # 启用Flow Matching
    num_sampling_steps: 50         # 50步采样

# 2. Full Flow (simple text)
@dataclass
class diffh2o_full_flow(
    data.diffh2o_full,
    model.motion_unet_adagn_xl,
):
    save_dir: 'save/diffh2o_full_flow'
    use_flow_matching: True
    num_sampling_steps: 50

# 3. Full Flow (detailed text)
@dataclass
class diffh2o_full_detailed_flow(
    data.diffh2o_full_detailed,
    model.motion_unet_adagn_xl,
):
    save_dir: 'save/diffh2o_full_detailed_flow'
    use_flow_matching: True
    num_sampling_steps: 50
```

---

## 使用示例

### 1. 训练Interaction模型（Flow Matching）

```bash
python -m train.train_interaction \
    --device 0 \
    --config diffh2o_interaction_flow \
    --train_platform_type WandbPlatform \
    --batch_size 64 \
    --lr 1e-4 \
    --num_steps 400000 \
    --save_interval 50000
```

### 2. 从检查点恢复训练

```bash
python -m train.train_interaction \
    --config diffh2o_interaction_flow \
    --resume_checkpoint save/diffh2o_interaction_flow/model000100000.pt
```

### 3. 单阶段生成

```bash
python -m sample.generate \
    --model_path ./save/diffh2o_full/model000200000.pt \
    --num_samples 16 \
    --guidance_param 2.5
```

### 4. 两阶段生成（带引导）

```bash
python -m sample.generate_2stage \
    --model_path ./save/diffh2o_full/model000200000.pt \
    --grasp_model_path ./save/diffh2o_grasp/model000600000.pt \
    --num_samples 16 \
    --guidance
```

### 5. 可视化

```bash
python visualize/visualize_sequences.py \
    --file_path save/diffh2o_full/samples_000400000/ \
    --is_pca \
    --save_video
```

---

## 配置文件位置总结

| 类型 | 文件路径 | 说明 |
|------|---------|------|
| 基础配置类 | `utils/parser_util.py` | BaseOptions, DataOptions, ModelOptions等 |
| 数据配置 | `configs/data.py` | diffh2o_grasp, diffh2o_interaction等 |
| 模型配置 | `configs/model.py` | motion_unet_adagn_xl, traj_unet等 |
| 实验配置 | `configs/card.py` | 组合data+model配置 |
| 训练脚本 | `train/train_*.py` | train_interaction, train_diffh2o等 |
| 采样脚本 | `sample/generate*.py` | generate, generate_2stage |

---

## 常见配置模式

### 快速训练（测试用）

```python
batch_size: 32              # 减小批次
num_steps: 10000            # 减少步数
save_interval: 2000         # 频繁保存
log_interval: 100
eval_during_training: True  # 启用评估
```

### 完整训练（发布用）

```python
batch_size: 64
num_steps: 400000
save_interval: 50000
avg_model_beta: 0.9999      # 启用EMA
use_fp16: True              # 混合精度
weight_decay: 0.01
```

### 高质量生成

```python
guidance_param: 7.5         # 强引导
num_repetitions: 3          # 多次重复
eval_use_avg: True          # 使用EMA模型
```

---

## 参数调优建议

### 学习率

- **标准值**: 1e-4
- **大模型**: 5e-5 到 1e-4
- **小模型**: 1e-4 到 2e-4
- **Flow Matching**: 可以尝试稍高（1e-4 到 2e-4）

### 批次大小

- **GPU 24GB**: batch_size=64
- **GPU 12GB**: batch_size=32
- **多GPU**: 保持per-GPU batch size不变

### EMA系数

- **推荐值**: 0.9999
- **更新频率高**: 0.999
- **稳定性优先**: 0.99999

### Guidance强度

- **平衡**: 2.5
- **高保真**: 5.0-7.5
- **多样性**: 1.0-2.0

---

## 调试技巧

### 查看当前配置

```bash
# 查看保存的配置
cat save/diffh2o_interaction_flow/args.json | jq .

# 查看特定字段
cat save/diffh2o_interaction_flow/args.json | grep -E "use_flow_matching|batch_size|lr"
```

### Sanity Check

```bash
# 测试配置是否正确
python -m train.train_sanity_check \
    --device 0 \
    --config diffh2o_interaction_flow \
    --num_batches 5 \
    --verbose
```

### 监控训练

```bash
# TensorBoard
tensorboard --logdir save/diffh2o_interaction_flow

# WandB
wandb login
# 然后访问 https://wandb.ai
```

---

## 版本信息

- **DiffH2O**: SIGGRAPH Asia 2024
- **配置系统**: Python 3.8+ dataclass
- **支持的扩散方法**: DDPM, DDIM, Flow Matching

---

## 参考资料

- [CLAUDE.md](CLAUDE.md) - 项目概述和命令
- [README.md](README.md) - 安装和快速开始
- [configs/card.py](configs/card.py) - 所有预定义配置
- [utils/parser_util.py](utils/parser_util.py) - 配置类定义
