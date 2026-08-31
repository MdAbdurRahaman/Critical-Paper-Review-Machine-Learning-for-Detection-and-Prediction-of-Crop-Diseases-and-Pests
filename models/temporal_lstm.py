"""
Temporal LSTM Encoder with Multi-Head Self-Attention for Weather Dynamics
Extracts antecedent meteorological triggers across the 14-day incubation lag window.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class TemporalAttention(nn.Module):
    """
    Temporal Self-Attention mechanism.
    Computes an attention distribution alpha_t over the 14-day sequence,
    highlighting the specific days where weather conditions catalyzed disease incubation.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.context_vector = nn.Parameter(torch.randn(hidden_dim, 1))
        self.scale = 1.0 / (hidden_dim ** 0.5)

    def forward(self, lstm_outputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_outputs: (B, T, hidden_dim)
        Returns:
            context: (B, hidden_dim)
            attention_weights: (B, T)
        """
        # (B, T, hidden_dim)
        proj = torch.tanh(self.query_proj(lstm_outputs))
        # (B, T, 1)
        scores = torch.matmul(proj, self.context_vector) * self.scale
        # Softmax over temporal dimension T
        attention_weights = F.softmax(scores.squeeze(-1), dim=-1) # (B, T)
        
        # Weighted sum: (B, hidden_dim)
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_outputs).squeeze(1)
        return context, attention_weights


class TemporalLSTMAttention(nn.Module):
    """
    Bidirectional LSTM with Temporal Attention.
    Input: (B, T=14, F=6)
    Output: (B, output_dim), (B, T) attention weights
    """
    def __init__(
        self,
        in_features: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 64,
        bidirectional: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Project raw meteorological variables
        self.input_proj = nn.Linear(in_features, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        lstm_out_dim = hidden_dim * self.num_directions
        self.attention = TemporalAttention(lstm_out_dim)

        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Tensor of shape (B, 14, 6)
        Returns:
            out: Tensor of shape (B, output_dim)
            attention_weights: Tensor of shape (B, 14)
        """
        proj = F.gelu(self.input_proj(x))
        lstm_out, _ = self.lstm(proj) # (B, T, hidden_dim * num_directions)
        
        attended, weights = self.attention(lstm_out) # (B, lstm_out_dim), (B, T)
        out = self.fc(attended)
        return out, weights


if __name__ == "__main__":
    model = TemporalLSTMAttention(in_features=6, hidden_dim=64, output_dim=64)
    dummy_input = torch.randn(4, 14, 6)
    output, att_weights = model(dummy_input)
    print("TemporalLSTM output shape:", output.shape)
    print("Attention weights shape:", att_weights.shape)
    print("Attention weights sum:", att_weights.sum(dim=-1))
