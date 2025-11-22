# DINOv3 Encoder Integration for DP Policy

This document describes how to use DINOv3 (DINOv2) as the vision encoder in the Diffusion Policy (DP) implementation.

## Architecture

The integration follows this pipeline:

```
Image → DINOv3 (frozen) → Feature Grid (B, D, H_patch, W_patch)
                                    ↓
                    Conv Projection (1x1 conv)
                                    ↓
                    Feature Vector (flattened)
                                    ↓
                    UNet in DP (diffusion model)
                                    ↓
                    Diffusion over Actions
```

## Key Components

### 1. DINOv3Encoder
- Loads a frozen DINOv2 model (via torch.hub)
- Extracts patch-level feature grids from images
- Outputs features of shape `(B, D, H_patch, W_patch)` where:
  - `B` = batch size
  - `D` = feature dimension (768 for base, 1024 for large, etc.)
  - `H_patch, W_patch` = patch grid dimensions (input_size // 14)

### 2. DINOv3ConvProjection
- 1x1 convolutional layer to reduce feature dimensions
- Projects from DINOv3 feature dim (e.g., 768) to a smaller target dim (e.g., 256)
- Optional batch normalization and activation

### 3. DINOv3EncoderWithProjection
- Combined module that wraps DINOv3 encoder + projection
- Main module used in the policy

## Usage

### Configuration

Use the new config files:
- `robot_dp_14_dinov3.yaml` for 14-dim actions
- `robot_dp_16_dinov3.yaml` for 16-dim actions

Or modify existing configs to use DINOv3:

```yaml
obs_encoder:
  _target_: diffusion_policy.model.vision.multi_image_obs_encoder.MultiImageObsEncoder
  shape_meta: ${shape_meta}
  rgb_model:
    _target_: diffusion_policy.model.vision.model_getter.get_dinov3
    model_name: dinov2_vitb14  # Options: dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14
    freeze: True  # Freeze DINOv3 encoder
    projection_dim: 256  # Output dimension after conv projection
    projection_kernel_size: 1
    projection_use_bn: False
    projection_activation: null  # Options: null, 'relu', 'gelu', 'tanh'
```

### Training

Update your training script to use the new config:

```bash
python train.py --config-name=robot_dp_14_dinov3.yaml \
                task.name=${task_name} \
                task.dataset.zarr_path="data/${task_name}-${task_config}-${expert_data_num}.zarr" \
                ...
```

### Model Options

Available DINOv2 models:
- `dinov2_vits14`: Small (384 dim, fastest)
- `dinov2_vitb14`: Base (768 dim, recommended)
- `dinov2_vitl14`: Large (1024 dim, slower)
- `dinov2_vitg14`: Giant (1536 dim, slowest)

### Projection Configuration

- `projection_dim`: Target dimension after projection (default: 256)
- `projection_kernel_size`: Conv kernel size (default: 1, i.e., 1x1 conv)
- `projection_use_bn`: Whether to use batch normalization (default: False)
- `projection_activation`: Activation function (default: None)

## Installation

DINOv2 models are loaded via `torch.hub`, so no additional installation is required. The model will be downloaded automatically on first use.

Alternatively, you can install the dinov2 package:
```bash
pip install dinov2
```

## Implementation Details

1. **Feature Grid Extraction**: DINOv3 outputs patch-level features. The encoder extracts these as a 2D feature grid.

2. **Flattening**: The `MultiImageObsEncoder` automatically flattens the feature grid to a vector for compatibility with the existing UNet architecture.

3. **Freezing**: The DINOv3 encoder is frozen by default (`freeze: True`), so only the projection layer and UNet are trained.

4. **Normalization**: Images should be in [0, 1] range. The DINOv2 model handles ImageNet normalization internally.

## Notes

- The feature grid is automatically flattened in `MultiImageObsEncoder.forward()` to maintain compatibility with the existing diffusion policy architecture.
- The projection layer is trainable, allowing the model to learn task-specific feature representations.
- DINOv3 uses patch size 14, so input images are divided into patches of 14x14 pixels.

