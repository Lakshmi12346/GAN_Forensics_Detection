from typing import Tuple

import torch
import torch.nn as nn


class AttentionFusionBlock(nn.Module):
    """Fuse shallow CNN features with Transformer features using attention.

    - shallow_vec: global pooled shallow CNN features [B, C_s]
    - trans_tokens: Transformer sequence output [B, L, D]

    We compute attention between a projected shallow query and transformer
    tokens, then combine attended representation with the shallow vector.
    """

    def __init__(self, shallow_dim: int, trans_dim: int, fused_dim: int = 512) -> None:
        super().__init__()
        self.query_proj = nn.Linear(shallow_dim, trans_dim)
        self.attn = nn.MultiheadAttention(embed_dim=trans_dim, num_heads=8, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.Linear(shallow_dim + trans_dim, fused_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

    def forward(self, shallow_vec: torch.Tensor, trans_tokens: torch.Tensor) -> torch.Tensor:
        # shallow_vec: [B, C_s]
        # trans_tokens: [B, L, D]
        query = self.query_proj(shallow_vec).unsqueeze(1)  # [B, 1, D]
        attn_out, _ = self.attn(query, trans_tokens, trans_tokens)  # [B, 1, D]
        attn_out = attn_out.squeeze(1)  # [B, D]

        fused = torch.cat([shallow_vec, attn_out], dim=-1)
        return self.out_proj(fused)  # [B, fused_dim]
