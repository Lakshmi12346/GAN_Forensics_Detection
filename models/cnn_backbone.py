import torch
import torch.nn as nn
from torchvision import models


class CNNBackbone(nn.Module):
    """ResNet50 backbone that exposes shallow and deep feature maps.

    - Shallow features: early spatial features (layer1 output)
    - Deep features: final convolutional features before global pooling
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()

        # Load ImageNet-pretrained ResNet50
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Keep everything up to layer4 (exclude avgpool and fc)
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.layer1 = resnet.layer1  # shallow
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4  # deep

        self.out_channels = 2048  # layer4 channels
        self.shallow_channels = 256  # layer1 output channels

    def forward(self, x: torch.Tensor):
        # x: [B, 3, 224, 224]
        x = self.stem(x)
        shallow = self.layer1(x)  # [B, 256, H/4, W/4]
        x = self.layer2(shallow)
        x = self.layer3(x)
        deep = self.layer4(x)     # [B, 2048, H/32, W/32]
        return shallow, deep
