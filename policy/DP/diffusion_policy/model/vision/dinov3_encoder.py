import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DINOv3Encoder(nn.Module):
    """
    DINOv3 encoder that extracts feature grids (patch features).
    Outputs feature grid that can be projected to smaller dimensions.
    """
    
    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        freeze: bool = True,
        patch_size: int = 14,
    ):
        super().__init__()
        
        # Load DINOv2 model using torch.hub
        # Available models: dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14
        try:
            self.model = torch.hub.load('facebookresearch/dinov2', model_name, pretrained=True)
        except Exception as e:
            raise ImportError(
                f"Failed to load DINOv2 model. Make sure you have internet connection or install dinov2 package.\n"
                f"Error: {e}\n"
                f"Alternatively, install: pip install dinov2"
            )
        
        # Freeze the encoder
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()
        
        # Store patch size for preprocessing
        self.patch_size = patch_size
        
        # Get feature dimension from the model
        # DINOv2-base outputs 768-dim features per patch
        # DINOv2-large outputs 1024-dim features per patch
        # DINOv2-small outputs 384-dim features per patch
        # DINOv2-giant outputs 1536-dim features per patch
        if "vitb" in model_name.lower():
            self.feature_dim = 768
        elif "vitl" in model_name.lower():
            self.feature_dim = 1024
        elif "vits" in model_name.lower():
            self.feature_dim = 384
        elif "vitg" in model_name.lower():
            self.feature_dim = 1536
        else:
            # Default to base
            self.feature_dim = 768
    
    def _pad_to_multiple_of_patch_size(self, x):
        """
        Pad input image to be a multiple of patch_size.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            Padded tensor and original shape info
        """
        B, C, H, W = x.shape
        
        # Calculate required dimensions (round up to nearest multiple of patch_size)
        H_padded = ((H + self.patch_size - 1) // self.patch_size) * self.patch_size
        W_padded = ((W + self.patch_size - 1) // self.patch_size) * self.patch_size
        
        # Only pad if needed
        if H_padded != H or W_padded != W:
            # Calculate padding amounts
            pad_h = H_padded - H
            pad_w = W_padded - W
            
            # Pad: (pad_left, pad_right, pad_top, pad_bottom)
            # For images: (W_left, W_right, H_top, H_bottom)
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        
        return x, (H, W, H_padded, W_padded)
        
    def forward(self, x):
        """
        Forward pass through DINOv2.
        
        Args:
            x: Input images of shape (B, C, H, W), expected to be in [0, 1] range
            
        Returns:
            features: Feature grid of shape (B, D, H_patch, W_patch)
                     where D is feature_dim and H_patch, W_patch are patch dimensions
        """
        # Store original input shape
        original_shape = x.shape
        
        # Pad image to be multiple of patch_size (required by DINOv2)
        x_padded, (H_orig, W_orig, H_padded, W_padded) = self._pad_to_multiple_of_patch_size(x)
        
        # DINOv2 expects images in [0, 1] range
        # Normalize to ImageNet stats if needed (model handles this internally)
        
        # Get patch features (feature grid)
        # DINOv2 forward_features returns a dict with 'x_norm_clstoken' and 'x_norm_patchtokens'
        # We want the patch tokens which are the feature grid
        grad_enabled = any(p.requires_grad for p in self.model.parameters())
        with torch.set_grad_enabled(grad_enabled):
            # DINOv2 forward_features expects images in [0, 1] range
            # and returns a dict with patch tokens
            if hasattr(self.model, 'forward_features'):
                outputs = self.model.forward_features(x_padded)
            else:
                # Fallback: use forward and extract features manually
                outputs = self.model.get_intermediate_layers(x_padded, n=1, return_class_token=False)
                if isinstance(outputs, list):
                    outputs = outputs[0]
            
            # Extract patch tokens (feature grid)
            # Shape: (B, N_patches, D) where N_patches = H_patch * W_patch
            if isinstance(outputs, dict):
                # DINOv2 returns dict with 'x_norm_patchtokens' or 'x_prenorm'
                if 'x_norm_patchtokens' in outputs:
                    patch_tokens = outputs['x_norm_patchtokens']
                elif 'x_prenorm' in outputs:
                    # x_prenorm includes CLS token, remove it
                    patch_tokens = outputs['x_prenorm'][:, 1:, :]
                else:
                    # Try to find patch tokens in dict
                    for key in ['patch_tokens', 'tokens']:
                        if key in outputs:
                            patch_tokens = outputs[key]
                            break
                    else:
                        raise ValueError(f"Could not find patch tokens in DINOv2 output. Keys: {outputs.keys()}")
            elif isinstance(outputs, torch.Tensor):
                # If it's a tensor, it might be all tokens (including CLS)
                # Assume first token is CLS, rest are patches
                if outputs.shape[1] > 1:
                    patch_tokens = outputs[:, 1:, :]  # Remove CLS token
                else:
                    patch_tokens = outputs
            else:
                raise ValueError(f"Unexpected output type from DINOv2: {type(outputs)}")
            
            # Reshape to (B, D, H_patch, W_patch)
            B, N, D = patch_tokens.shape
            
            # Calculate patch grid dimensions from padded image
            H_patch = H_padded // self.patch_size
            W_patch = W_padded // self.patch_size
            
            # Verify the patch count matches
            if H_patch * W_patch != N:
                # Fallback: try square assumption
                H_patch = W_patch = int(N ** 0.5)
                if H_patch * W_patch != N:
                    raise ValueError(
                        f"Patch count mismatch: expected {H_patch * W_patch} patches, "
                        f"got {N} patches. Padded size: {H_padded}x{W_padded}"
                    )
            
            features = patch_tokens.reshape(B, H_patch, W_patch, D)
            features = features.permute(0, 3, 1, 2)  # (B, D, H_patch, W_patch)
            
            # Optionally crop back to original patch dimensions if needed
            # For now, we keep the full padded features
            
            return features
    
    def get_feature_dim(self):
        """Return the feature dimension per patch."""
        return self.feature_dim


class DINOv3ConvProjection(nn.Module):
    """
    Convolutional projection layer to reduce DINOv3 feature grid dimensions.
    Projects from DINOv3 feature dim to a smaller target dimension.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int = 1,
        use_bn: bool = False,
        activation: Optional[str] = None,
    ):
        super().__init__()
        
        layers = []
        
        # 1x1 conv to reduce feature dimension
        layers.append(nn.Conv2d(input_dim, output_dim, kernel_size=kernel_size, 
                                padding=kernel_size//2, bias=not use_bn))
        
        if use_bn:
            layers.append(nn.BatchNorm2d(output_dim))
        
        if activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'gelu':
            layers.append(nn.GELU())
        elif activation == 'tanh':
            layers.append(nn.Tanh())
        
        self.projection = nn.Sequential(*layers)
        self.output_dim = output_dim
    
    def forward(self, x):
        """
        Args:
            x: Feature grid of shape (B, input_dim, H, W)
        Returns:
            Projected features of shape (B, output_dim, H, W)
        """
        return self.projection(x)


class DINOv3EncoderWithProjection(nn.Module):
    """
    Combined DINOv3 encoder + convolutional projection.
    This is the main module to use in the policy.
    """
    
    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        freeze_encoder: bool = True,
        projection_dim: int = 256,
        projection_kernel_size: int = 1,
        projection_use_bn: bool = False,
        projection_activation: Optional[str] = None,
    ):
        super().__init__()
        
        self.encoder = DINOv3Encoder(model_name=model_name, freeze=freeze_encoder)
        encoder_dim = self.encoder.get_feature_dim()
        
        self.projection = DINOv3ConvProjection(
            input_dim=encoder_dim,
            output_dim=projection_dim,
            kernel_size=projection_kernel_size,
            use_bn=projection_use_bn,
            activation=projection_activation,
        )
        
        self.output_dim = projection_dim
    
    def forward(self, x):
        """
        Args:
            x: Input images of shape (B, C, H, W)
        Returns:
            Projected feature grid of shape (B, projection_dim, H_patch, W_patch)
        """
        # Store input shape for potential use
        self.encoder._last_input_shape = x.shape
        
        # Get DINOv2 features
        features = self.encoder(x)  # (B, encoder_dim, H_patch, W_patch)
        
        # Project to smaller dimension
        projected = self.projection(features)  # (B, projection_dim, H_patch, W_patch)
        
        return projected
    
    def get_output_dim(self):
        """Return the output feature dimension after projection."""
        return self.output_dim

