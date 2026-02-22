from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn_backbone import CNNBackbone
from .transformer_encoder import TransformerEncoder
from .fusion_block import AttentionFusionBlock


class HybridCNNTransformer(nn.Module):
    """Hybrid CNN + Transformer model with multi-scale fusion and dual heads.

    - CNN backbone: ResNet50 pretrained on ImageNet
    - Transformer: encoder over flattened deep CNN feature maps
    - Fusion: attention-based fusion between shallow CNN features and
      transformer token sequence
    - Heads:
        * main_head: 6-way class (Real/Fake × Face/Invoice/Medical)
        * domain_head: 3-way domain (Face, Invoice, Medical)
    """

    def __init__(
        self,
        num_classes: int = 6,
        num_domains: int = 3,
        trans_dim: int = 768,
        num_layers: int = 6,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = CNNBackbone(pretrained=True)

        # Project deep CNN feature maps to transformer embedding dim
        self.token_proj = nn.Linear(self.backbone.out_channels, trans_dim)
        self.transformer = TransformerEncoder(
            d_model=trans_dim,
            nhead=8,
            num_layers=num_layers,
            dim_feedforward=trans_dim * 4,
            dropout=dropout,
        )

        # Fusion between shallow CNN global features and transformer tokens
        self.pool_shallow = nn.AdaptiveAvgPool2d(1)
        self.fusion = AttentionFusionBlock(
            shallow_dim=self.backbone.shallow_channels,
            trans_dim=trans_dim,
            fused_dim=512,
        )

        self.main_head = nn.Linear(512, num_classes)
        self.domain_head = nn.Linear(512, num_domains)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 3, 224, 224]
        shallow, deep = self.backbone(x)

        # Prepare tokens from deep feature maps
        B, C, H, W = deep.shape
        deep_flat = deep.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [B, L, C]
        tokens = self.token_proj(deep_flat)  # [B, L, D]

        trans_out = self.transformer(tokens)  # [B, L, D]

        # Global shallow feature vector
        shallow_vec = self.pool_shallow(shallow).flatten(1)  # [B, C_s]

        fused = self.fusion(shallow_vec, trans_out)  # [B, 512]

        logits_main = self.main_head(fused)
        logits_domain = self.domain_head(fused)
        return logits_main, logits_domain

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience method returning softmax probabilities for the 6 classes."""
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(x)
            return F.softmax(logits, dim=-1)
