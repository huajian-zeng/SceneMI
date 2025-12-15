# Sanity Check Training Script

This script performs comprehensive debugging and validation of the DiffH2O training pipeline without running a full training session.

## Purpose

The sanity check script validates:
1. Data loading pipeline correctness
2. Model forward pass functionality
3. Diffusion loss computation
4. Gradient flow through the model
5. GPU memory usage
6. Multiple iteration stability

## Usage

### Basic Usage

```bash
# Test interaction model (default)
python -m train.train_sanity_check --device 0

# Test specific config
python -m train.train_sanity_check --device 0 --config diffh2o_full

# Test with more batches
python -m train.train_sanity_check --device 0 --num_batches 10
```

### Available Configs

- `diffh2o_grasp` - Grasp phase only (hand trajectory)
- `diffh2o_interaction` - Interaction phase only (hand + object)
- `diffh2o_full` - Complete model with simple text
- `diffh2o_full_detailed` - Complete model with detailed text

### Options

```bash
--config <name>           # Config to test (default: diffh2o_interaction)
--device <id>             # GPU device ID (default: 0)
--num_batches <N>         # Number of batches to test (default: 5)
--check_gradients         # Enable gradient flow check (default: True)
--check_memory            # Enable memory usage check (default: True)
--verbose                 # Print detailed information (default: True)
--seed <seed>             # Random seed (default: 10)
```

## What It Checks

### 1. Data Loader Check
- Batch size and shape validation
- Data type verification
- Value range inspection
- Condition dictionary structure
- Dataset configuration display

### 2. Model Forward Pass Check
- Model architecture verification
- Parameter count (total and trainable)
- Forward pass execution
- Output shape and value range
- NaN/Inf detection

### 3. Diffusion Loss Check
- Loss computation correctness
- Loss value reasonableness
- Loss component breakdown
- NaN/Inf in loss detection

### 4. Backward Pass & Gradient Check
- Gradient computation
- Gradient flow statistics
- Zero gradient detection
- NaN gradient detection
- Parameter norm statistics

### 5. Memory Usage Check
- GPU memory allocation
- Reserved memory
- Peak memory usage
- Memory utilization percentage

### 6. Multiple Iterations Test
- Stability across multiple batches
- Loss consistency
- Memory leak detection
- Error-free execution

## Output Example

```
================================================================================
  SANITY CHECK START
================================================================================
Config: diffh2o_interaction
Device: 0
Seed: 10

Creating data loader...

================================================================================
  1. DATA LOADER CHECK
================================================================================
Batch size: 8
Motion shape: torch.Size([8, 186, 224])
Motion dtype: torch.float32
Motion range: [-3.456, 4.123]
Motion mean: 0.001, std: 1.002

Condition keys: ['text', 'lengths', 'data_id', ...]
  text: list of length 8
    First item: the person offhands the apple.
  lengths: shape=torch.Size([8]), dtype=torch.int64
  ...

Dataset info:
  Dataset size: 2048
  Num batches: 256
  ...

================================================================================
  2. MODEL FORWARD PASS CHECK
================================================================================
Model architecture: unet
Model device: cuda:0
Total params: 45.67M
Trainable params: 45.67M

Input motion shape: torch.Size([8, 186, 224])
Timesteps: tensor([234, 567, ...])
Output shape: torch.Size([8, 186, 224])
Output range: [-2.345, 3.456]
Output mean: 0.012, std: 1.234

================================================================================
  3. DIFFUSION LOSS CHECK
================================================================================
Loss keys: ['loss', 'mse', 'vb']
  loss: 0.345678
  mse: 0.345000
  vb: 0.000678

Total loss: 0.345678

================================================================================
  4. BACKWARD PASS & GRADIENT CHECK
================================================================================
Total trainable params: 1234
Params with gradients: 1234
Params with zero gradients: 0
Params with NaN gradients: 0

Gradient norm stats:
  Min: 0.000001
  Max: 2.345678
  Mean: 0.123456
  Std: 0.234567

Parameter norm stats:
  Min: 0.001234
  Max: 12.345678
  Mean: 1.234567
  Std: 2.345678

================================================================================
  5. MEMORY USAGE CHECK
================================================================================
GPU Memory Usage:
  Allocated: 3.45 GB
  Reserved: 4.56 GB
  Max allocated: 3.67 GB
  Total GPU memory: 24.00 GB
  Memory utilization: 14.4%

================================================================================
  6. MULTIPLE ITERATIONS TEST (5 batches)
================================================================================
Batch 1/5: loss=0.345678
Batch 2/5: loss=0.334567
Batch 3/5: loss=0.323456
Batch 4/5: loss=0.312345
Batch 5/5: loss=0.301234

Loss statistics over 5 batches:
  Min: 0.301234
  Max: 0.345678
  Mean: 0.323456
  Std: 0.015678

================================================================================
  SANITY CHECK PASSED
================================================================================
All checks passed successfully
```

## When to Use

### Before Training
- Verify data preprocessing is correct
- Check model architecture changes
- Validate new data augmentation
- Test configuration changes

### Debugging Issues
- Model not training (loss is NaN)
- Out of memory errors
- Gradient explosion/vanishing
- Data loading errors

### After Code Changes
- Modified model architecture
- Changed data preprocessing
- Updated loss computation
- Refactored training pipeline

## Troubleshooting

### Common Issues

**1. NaN in forward pass**
- Check input data normalization
- Verify model initialization
- Check for division by zero

**2. Zero gradients**
- Check model connections
- Verify loss computation
- Ensure requires_grad=True

**3. Out of memory**
- Reduce batch size
- Check for memory leaks
- Verify tensor cleanup

**4. Data loading errors**
- Check file paths
- Verify data format
- Check preprocessing steps

## Integration with Development Workflow

```bash
# 1. Make code changes
vim model/mdm_unet.py

# 2. Run sanity check
python -m train.train_sanity_check --device 0

# 3. If passed, start training
python -m train.train_diffh2o --device 0

# 4. If failed, debug and iterate
```

## Notes

- This script does NOT save any checkpoints
- Uses small batch size (8) for quick testing
- Does not update any experiment tracking platforms
- Safe to run multiple times without cleanup
