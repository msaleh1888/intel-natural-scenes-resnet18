from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models

def build_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    Builds a ResNet18 model with a custom final layer for `num_classes`.
    """
    if pretrained:
        model = models.resnet18(pretrained=True)
    else:
        model = models.resnet18(pretrained=False)
    
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """
    Freezes all layers except the final classification head.
    """
    for param in model.parameters():
        param.requires_grad = False

    for param in model.fc.parameters():
        param.requires_grad = True

def unfreeze_layer4_and_head(model: nn.Module) -> None:
    """
    Unfreezes the last ResNet block (layer4) and the final FC layer.
    Fine-tuning strategy.
    """
    # Ensure everything is frozen first
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze layer4
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Unfreeze final layer
    for param in model.fc.parameters():
        param.requires_grad = True

def get_param_groups_for_finetuning(
    model: nn.Module,
    lr_backbone: float = 1e-4,
    lr_head: float = 5e-4,
) -> Tuple[dict, dict]:
    """
    Returns parameter groups with different learning rates for:
    - layer4 (backbone)
    - fc (classification head)
    """
    backbone_params = {
        "params": model.layer4.parameters(),
        "lr": lr_backbone,
    }
    head_params = {
        "params": model.fc.parameters(),
        "lr": lr_head,
    }
    return backbone_params, head_params