import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for 1D sequences."""

    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # [max_len, 1, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding.

        x: [seq_len, batch, d_model]
        """

        seq_len = x.size(0)
        return x + self.pe[:seq_len]


class CNNTransformerModel(nn.Module):
    """Simple 1D CNN + Transformer hybrid for feature sequences.

    Input is a feature vector of shape [batch, input_dim]. We treat it as a
    1D sequence, apply Conv1d, then a TransformerEncoder, and finally classify.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        conv_channels: int = 32,
        n_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        # 1D CNN over the feature sequence
        self.conv = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        d_model = conv_channels
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=input_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, input_dim]
        x = x.unsqueeze(1)  # [batch, 1, input_dim]
        x = self.conv(x)    # [batch, channels, seq_len]
        x = x.permute(2, 0, 1)  # [seq_len, batch, channels]
        x = self.pos_encoder(x)
        x = self.transformer(x)  # [seq_len, batch, channels]
        x = x.mean(dim=0)        # [batch, channels]
        x = self.dropout(x)
        return self.classifier(x)
