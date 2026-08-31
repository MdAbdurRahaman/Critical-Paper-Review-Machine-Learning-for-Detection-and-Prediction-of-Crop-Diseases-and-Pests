"""
Baseline Architectures for Ablation Study (Answering RQ2)
1. Standalone Spatial CNN (no temporal atmospheric inputs)
2. Standalone Temporal LSTM (no spatial remote sensing inputs)
3. No-Attention Hybrid CNN-LSTM (simple feature concatenation without temporal attention)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

from models.spatial_cnn import SpatialCNNEncoder


class BaselineSpatialCNN(nn.Module):
    """
    Single-Modality Baseline: Standalone Spatial CNN.
    Processes only the 5-channel remote sensing patch (SAR VV/VH, NDVI, NDWI, LST).
    Evaluates whether satellite imagery alone is sufficient for post-calamity disease forecasting.
    """
    def __init__(self, in_channels: int = 5, hidden_dim: int = 64, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.encoder = SpatialCNNEncoder(in_channels=in_channels, output_dim=hidden_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, spatial: torch.Tensor, temporal: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        z = self.encoder(spatial)
        logits = self.classifier(z)
        severity = self.regressor(z).squeeze(-1)
        return {
            "logits": logits,
            "outbreak_prob": F.softmax(logits, dim=-1)[:, 1],
            "severity": severity
        }


class BaselineTemporalLSTM(nn.Module):
    """
    Single-Modality Baseline: Standalone Temporal LSTM.
    Processes only the 14-day antecedent meteorological series (Rainfall, Anomaly, Temp, RH, VPD).
    Evaluates whether weather data alone can forecast disease spikes without localized satellite imagery.
    """
    def __init__(self, in_features: int = 6, hidden_dim: int = 64, num_layers: int = 2, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.input_proj = nn.Linear(in_features, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        lstm_dim = hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes)
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, spatial: torch.Tensor = None, temporal: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        # temporal shape: (B, T, F)
        proj = F.gelu(self.input_proj(temporal))
        lstm_out, _ = self.lstm(proj)
        # Standard average pooling over time (no attention)
        pooled = torch.mean(lstm_out, dim=1)
        logits = self.classifier(pooled)
        severity = self.regressor(pooled).squeeze(-1)
        return {
            "logits": logits,
            "outbreak_prob": F.softmax(logits, dim=-1)[:, 1],
            "severity": severity
        }


class BaselineHybridNoAttention(nn.Module):
    """
    Ablation Baseline: Multi-modal Hybrid CNN-LSTM WITHOUT Temporal Attention or Gating.
    Simply flattens/averages the LSTM sequence and concatenates it with the CNN vector.
    Evaluates the specific benefit of Temporal Attention and Learned Cross-Modal Gating.
    """
    def __init__(
        self,
        spatial_channels: int = 5,
        temporal_features: int = 6,
        cnn_hidden_dim: int = 64,
        lstm_hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.3
    ):
        super().__init__()
        self.spatial_encoder = SpatialCNNEncoder(in_channels=spatial_channels, output_dim=cnn_hidden_dim, dropout=dropout)
        self.temp_proj = nn.Linear(temporal_features, lstm_hidden_dim)
        self.lstm = nn.LSTM(
            input_size=lstm_hidden_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        concat_dim = cnn_hidden_dim + (lstm_hidden_dim * 2)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(concat_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(concat_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, spatial: torch.Tensor, temporal: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_spatial = self.spatial_encoder(spatial)
        
        proj = F.gelu(self.temp_proj(temporal))
        lstm_out, _ = self.lstm(proj)
        z_temporal = torch.mean(lstm_out, dim=1) # Mean pool over time

        # Naive concatenation
        fused = torch.cat([z_spatial, z_temporal], dim=-1)
        logits = self.classifier(fused)
        severity = self.regressor(fused).squeeze(-1)

        return {
            "logits": logits,
            "outbreak_prob": F.softmax(logits, dim=-1)[:, 1],
            "severity": severity
        }
