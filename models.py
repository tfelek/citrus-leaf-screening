from typing import Tuple

import torch.nn as nn
import torchvision.models as tvm

WEIGHTS = {
    "resnet50": tvm.ResNet50_Weights.IMAGENET1K_V2,
    "efficientnet_v2_s": tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
    "convnext_base": tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1,
    "vit_b_16": tvm.ViT_B_16_Weights.IMAGENET1K_V1,
    "swin_b": tvm.Swin_B_Weights.IMAGENET1K_V1,
}


def create_model(name: str, num_classes: int = 9, pretrained: bool = True) -> Tuple[nn.Module, str]:
    name = name.lower().strip()
    if name not in WEIGHTS:
        raise ValueError(f"Unsupported model '{name}'. Choose from {list(WEIGHTS)}")
    weights = WEIGHTS[name] if pretrained else None
    model = getattr(tvm, name)(weights=weights)

    if name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_v2_s":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif name == "convnext_base":
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    elif name == "vit_b_16":
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    elif name == "swin_b":
        model.head = nn.Linear(model.head.in_features, num_classes)

    for p in model.parameters():
        p.requires_grad = True
    return model, str(WEIGHTS[name])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
