import torch
import torchvision


def get_resnet(name, weights=None, **kwargs):
    """
    name: resnet18, resnet34, resnet50
    weights: "IMAGENET1K_V1", "r3m"
    """
    # load r3m weights
    if (weights == "r3m") or (weights == "R3M"):
        return get_r3m(name=name, **kwargs)

    func = getattr(torchvision.models, name)
    resnet = func(weights=weights, **kwargs)
    resnet.fc = torch.nn.Identity()
    # resnet_new = torch.nn.Sequential(
    #     resnet,
    #     torch.nn.Linear(512, 128)
    # )
    # return resnet_new
    return resnet


def get_r3m(name, **kwargs):
    """
    name: resnet18, resnet34, resnet50
    """
    import r3m

    r3m.device = "cpu"
    model = r3m.load_r3m(name)
    r3m_model = model.module
    resnet_model = r3m_model.convnet
    resnet_model = resnet_model.to("cpu")
    return resnet_model


def get_dinov3(model_name="dinov2_vitb14", freeze=True, projection_dim=256, **kwargs):
    """
    Get DINOv3 encoder with convolutional projection.
    
    Args:
        model_name: DINOv3 model name (e.g., "dinov2_vitb14", "dinov2_vits14", "dinov2_vitl14")
        freeze: Whether to freeze the DINOv3 encoder
        projection_dim: Output dimension after conv projection
        **kwargs: Additional arguments for projection (kernel_size, use_bn, activation)
    
    Returns:
        DINOv3EncoderWithProjection module
    """
    from diffusion_policy.model.vision.dinov3_encoder import DINOv3EncoderWithProjection
    
    projection_kwargs = {
        'projection_kernel_size': kwargs.get('projection_kernel_size', 1),
        'projection_use_bn': kwargs.get('projection_use_bn', False),
        'projection_activation': kwargs.get('projection_activation', None),
    }
    
    encoder = DINOv3EncoderWithProjection(
        model_name=model_name,
        freeze_encoder=freeze,
        projection_dim=projection_dim,
        **projection_kwargs,
    )
    
    return encoder
