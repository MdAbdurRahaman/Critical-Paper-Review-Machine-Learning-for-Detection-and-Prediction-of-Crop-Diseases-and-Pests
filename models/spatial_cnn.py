"""
Spatial CNN Encoder for Multi-Channel Remote Sensing Patches
Processes Sentinel-1 SAR (VV/VH), Sentinel-2 (NDVI/NDWI), and Landsat/MODIS LST.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual convolution block with batch normalization and GELU activation."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class SpatialCNNEncoder(nn.Module):
    """
    Multi-channel Convolutional Neural Network for remote sensing indices.
    Input shape: (B, 5, 32, 32)
    Output shape: (B, output_dim)
    """
    def __init__(self, in_channels: int = 5, output_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.in_channels = in_channels
        self.output_dim = output_dim

        # Initial stem: expands 5 remote sensing spectral channels to 32 feature maps
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU()
        )

        # Stage 1 (32x32 -> 16x16)
        self.stage1_down = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        self.stage1_res = ResidualBlock(64)

        # Stage 2 (16x16 -> 8x8)
        self.stage2_down = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        self.stage2_res = ResidualBlock(128)

        # Global spatial aggregation
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor, return_feature_map: bool = False):
        """
        Forward pass.
        Args:
            x: Tensor of shape (B, 5, H, W)
            return_feature_map: If True, returns intermediate spatial activation map for Grad-CAM
        """
        feat = self.stem(x)
        feat = self.stage1_res(self.stage1_down(feat))
        feat_map = self.stage2_res(self.stage2_down(feat))

        pooled = self.global_pool(feat_map).flatten(1)
        out = self.norm(self.fc(self.dropout(pooled)))

        if return_feature_map:
            return out, feat_map
        return out


if __name__ == "__main__":
    model = SpatialCNNEncoder(in_channels=5, output_dim=64)
    dummy_input = torch.randn(4, 5, 32, 32)
    output, fmap = model(dummy_input, return_feature_map=True)
    print("SpatialCNN output shape:", output.shape)
    print("Spatial feature map shape:", fmap.shape)
