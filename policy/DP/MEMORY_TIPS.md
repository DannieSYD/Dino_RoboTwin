# Memory Optimization Tips for DINOv3 Training

## Batch Size Recommendations

DINOv3 is memory-intensive. Recommended batch sizes:

- **GPU with 24GB VRAM (e.g., RTX 3090, A5000)**: `batch_size: 32-64`
- **GPU with 16GB VRAM (e.g., RTX 4080, V100)**: `batch_size: 16-32`
- **GPU with 12GB VRAM (e.g., RTX 3060, T4)**: `batch_size: 8-16`
- **GPU with 8GB VRAM**: `batch_size: 4-8`

## Gradient Accumulation

To maintain the same effective batch size while using smaller actual batch size:

**Example**: If you want effective batch size of 128 but can only fit 32:
- Set `batch_size: 32`
- Set `gradient_accumulate_every: 4` (32 × 4 = 128)

This accumulates gradients over 4 steps before updating weights.

## Quick Fixes

### 1. Reduce Batch Size (Easiest)
```bash
# Override in command line
python train.py --config-name=robot_dp_14_dinov3.yaml \
                dataloader.batch_size=32 \
                val_dataloader.batch_size=32 \
                ...
```

### 2. Use Gradient Accumulation
```bash
python train.py --config-name=robot_dp_14_dinov3.yaml \
                dataloader.batch_size=32 \
                training.gradient_accumulate_every=4 \
                ...
```

### 3. Disable Pin Memory (if still OOM)
```bash
python train.py --config-name=robot_dp_14_dinov3.yaml \
                dataloader.batch_size=32 \
                dataloader.pin_memory=False \
                ...
```

### 4. Mixed Precision Training (if supported)
Some models support automatic mixed precision. Check if your training script supports it.

## Other Memory-Saving Tips

1. **Reduce image resolution** (if possible in your config)
2. **Use smaller DINOv3 model**: `dinov2_vits14` instead of `dinov2_vitb14`
3. **Reduce projection_dim**: e.g., from 256 to 128
4. **Close other GPU processes** before training

## Monitoring Memory

```bash
# Watch GPU memory usage
watch -n 1 nvidia-smi
```

