import math
from typing import Optional, List

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for token sequences."""

    def __init__(self, d_model: int, max_len: int = 1000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        length = x.size(1)
        return x + self.pe[:, :length]


class TransformerEncoder(nn.Module):
    """Stack of Transformer encoder layers with optional attention logging.

    The module uses batch-first inputs [B, L, D]. Attention weights from the
    last layer can be optionally returned for visualization.
    """

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_encoding = PositionalEncoding(d_model)

        # Buffers for attention visualization (populated via hooks if desired)
        self.attention_maps: List[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        x = self.pos_encoding(x)
        out = self.encoder(x)  # [B, L, D]
        return out

    def reset_attention_maps(self) -> None:
        self.attention_maps = []


def register_attention_hooks(module: nn.Module, container: List[torch.Tensor]) -> None:
    """Utility to attach hooks to MultiheadAttention modules to capture weights.

    Call before a forward pass; then read container afterwards.
    """

    def _hook(_mod, _inp, output):
        # output: (attn_output, attn_output_weights)
        if isinstance(output, tuple) and len(output) == 2:
            _, attn_weights = output
            container.append(attn_weights.detach().cpu())

    for sub in module.modules():
        if isinstance(sub, nn.MultiheadAttention):
            sub.register_forward_hook(_hook)
