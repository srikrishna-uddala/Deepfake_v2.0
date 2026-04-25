from typing import Optional

import torch
import torch.nn as nn
from torchvision import models


class ResNet50BinaryClassifier(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = 2,
        dropout_rate: float = 0.5,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_resnet50_binary_classifier(
    pretrained: bool = True,
    num_classes: int = 2,
    dropout_rate: float = 0.5,
    freeze_backbone: bool = False,
) -> ResNet50BinaryClassifier:
    return ResNet50BinaryClassifier(
        pretrained=pretrained,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        freeze_backbone=freeze_backbone,
    )


if __name__ == "__main__":
    model = build_resnet50_binary_classifier(pretrained=False)
    sample_input = torch.randn(2, 3, 224, 224)
    output = model(sample_input)
    print(f"Output shape: {output.shape}")
