"""
Proposed Hybrid CNN-LSTM with Temporal Attention & Cross-Modal Gating
Fuses multi-channel remote sensing patches (Sentinel-1 SAR, Sentinel-2, LST)
with antecedent atmospheric time-series (ERA5-Land daily rainfall, RH, Temp, VPD).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Any

from models.spatial_cnn import SpatialCNNEncoder
from models.temporal_lstm import TemporalLSTMAttention


class CrossModalGating(nn.Module):
    """
    Learned Gating Mechanism to dynamically balance spatial remote sensing signals
    (flood extent, canopy chlorosis) with temporal atmospheric incubation triggers (RH, rain anomaly).
    """
    def __init__(self, spatial_dim: int, temporal_dim: int, fused_dim: int):
        super().__init__()
        self.gate_fc = nn.Sequential(
            nn.Linear(spatial_dim + temporal_dim, fused_dim),
            nn.Sigmoid()
        )
        self.spatial_proj = nn.Linear(spatial_dim, fused_dim)
        self.temporal_proj = nn.Linear(temporal_dim, fused_dim)
        self.layer_norm = nn.LayerNorm(fused_dim)

    def forward(self, z_spatial: torch.Tensor, z_temporal: torch.Tensor) -> torch.Tensor:
        # Compute gate vector in [0, 1]
        concat = torch.cat([z_spatial, z_temporal], dim=-1)
        gate = self.gate_fc(concat)

        h_spatial = self.spatial_proj(z_spatial)
        h_temporal = self.temporal_proj(z_temporal)

        # Fused combination governed by gating
        fused = gate * h_spatial + (1.0 - gate) * h_temporal
        return self.layer_norm(fused)


class HybridCNNLSTMAttention(nn.Module):
    """
    Full Proposed Spatio-Temporal Hybrid Architecture.
    Inputs:
        spatial: (B, 5, 32, 32)
        temporal: (B, 14, 6)
    Outputs:
        logits: (B, 2)
        severity: (B, 1)
        attention_weights: (B, 14)
    """
    def __init__(
        self,
        spatial_channels: int = 5,
        temporal_features: int = 6,
        cnn_hidden_dim: int = 64,
        lstm_hidden_dim: int = 64,
        fused_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.30
    ):
        super().__init__()
        self.spatial_encoder = SpatialCNNEncoder(
            in_channels=spatial_channels,
            output_dim=cnn_hidden_dim,
            dropout=dropout
        )
        self.temporal_encoder = TemporalLSTMAttention(
            in_features=temporal_features,
            hidden_dim=lstm_hidden_dim,
            output_dim=lstm_hidden_dim,
            dropout=dropout
        )
        self.fusion = CrossModalGating(
            spatial_dim=cnn_hidden_dim,
            temporal_dim=lstm_hidden_dim,
            fused_dim=fused_dim
        )

        # Multi-task Heads
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim // 2),
            nn.GELU(),
            nn.Linear(fused_dim // 2, num_classes)
        )
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim // 2),
            nn.GELU(),
            nn.Linear(fused_dim // 2, 1),
            nn.Sigmoid()  # Disease severity mapped to [0.0, 1.0]
        )

    def forward(
        self,
        spatial: torch.Tensor,
        temporal: torch.Tensor,
        return_intermediates: bool = False
    ) -> Dict[str, torch.Tensor]:
        # Spatial encoding
        if return_intermediates:
            z_spatial, spatial_fmap = self.spatial_encoder(spatial, return_feature_map=True)
        else:
            z_spatial = self.spatial_encoder(spatial)

        # Temporal encoding with attention
        z_temporal, att_weights = self.temporal_encoder(temporal)

        # Cross-modal fusion
        fused = self.fusion(z_spatial, z_temporal)

        # Multi-task predictions
        logits = self.classifier(fused)
        severity = self.regressor(fused).squeeze(-1)

        result = {
            "logits": logits,
            "outbreak_prob": F.softmax(logits, dim=-1)[:, 1],
            "severity": severity,
            "attention_weights": att_weights,
            "fused_representation": fused
        }
        if return_intermediates:
            result["spatial_feature_map"] = spatial_fmap

        return result


if __name__ == "__main__":
    model = HybridCNNLSTMAttention()
    dummy_spatial = torch.randn(4, 5, 32, 32)
    dummy_temporal = torch.randn(4, 14, 6)
    out = model(dummy_spatial, dummy_temporal, return_intermediates=True)
    print("Logits shape:", out["logits"].shape)
    print("Outbreak prob shape:", out["outbreak_prob"].shape)
    print("Severity shape:", out["severity"].shape)
    print("Attention weights shape:", out["attention_weights"].shape)
    print("Proposed Hybrid Model verified successfully!")
