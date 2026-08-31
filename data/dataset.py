"""
PyTorch Dataset and DataLoaders for Spatio-Temporal Post-Calamity Disease Forecasting
Handles spatial tensor loading, temporal weather normalization, and data augmentation.
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Dict, Optional, Any


class BangladeshCropDiseaseDataset(Dataset):
    """
    Multi-modal PyTorch Dataset for Bangladesh post-calamity crop disease risk forecasting.
    Loads synchronized spatial remote sensing patches and temporal meteorological series.
    """
    def __init__(
        self,
        npz_file: str,
        stats_file: Optional[str] = None,
        augment: bool = False,
        normalize: bool = True
    ):
        super().__init__()
        data = np.load(npz_file)
        self.spatial = data["spatial"]        # Shape: (N, 5, 32, 32)
        self.temporal = data["temporal"]      # Shape: (N, 14, 6)
        self.labels = data["labels"]          # Shape: (N,)
        self.severities = data["severities"]  # Shape: (N,)
        self.augment = augment
        self.normalize = normalize

        # Load mean and std for feature scaling
        if stats_file and os.path.exists(stats_file) and normalize:
            with open(stats_file, "r") as f:
                stats = json.load(f)
            self.spatial_mean = np.array(stats["spatial_mean"], dtype=np.float32)[:, None, None]
            self.spatial_std = np.array(stats["spatial_std"], dtype=np.float32)[:, None, None] + 1e-6
            self.temporal_mean = np.array(stats["temporal_mean"], dtype=np.float32)[None, :]
            self.temporal_std = np.array(stats["temporal_std"], dtype=np.float32)[None, :] + 1e-6
        else:
            self.spatial_mean = 0.0
            self.spatial_std = 1.0
            self.temporal_mean = 0.0
            self.temporal_std = 1.0

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        spatial = self.spatial[idx].copy()
        temporal = self.temporal[idx].copy()
        label = self.labels[idx]
        severity = self.severities[idx]

        # Normalization
        if self.normalize:
            spatial = (spatial - self.spatial_mean) / self.spatial_std
            temporal = (temporal - self.temporal_mean) / self.temporal_std

        # Spatial data augmentation (rotations & flips) for agricultural patches
        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                spatial = np.flip(spatial, axis=2).copy()
            # Random vertical flip
            if np.random.rand() > 0.5:
                spatial = np.flip(spatial, axis=1).copy()
            # Random 90-degree rotations
            k = np.random.randint(0, 4)
            if k > 0:
                spatial = np.rot90(spatial, k=k, axes=(1, 2)).copy()

        return {
            "spatial": torch.from_numpy(spatial).float(),
            "temporal": torch.from_numpy(temporal).float(),
            "label": torch.tensor(label, dtype=torch.long),
            "severity": torch.tensor(severity, dtype=torch.float32)
        }


def get_dataloaders(
    data_dir: str = "data/processed",
    batch_size: int = 16,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Constructs train, validation, and test DataLoader objects with metadata.
    """
    train_npz = os.path.join(data_dir, "train_dataset.npz")
    val_npz = os.path.join(data_dir, "val_dataset.npz")
    test_npz = os.path.join(data_dir, "test_dataset.npz")
    stats_json = os.path.join(data_dir, "dataset_stats.json")

    # If processed data does not exist yet, trigger generator
    if not (os.path.exists(train_npz) and os.path.exists(val_npz) and os.path.exists(test_npz)):
        from data.synthetic_generator import BangladeshBenchmarkDatasetGenerator
        generator = BangladeshBenchmarkDatasetGenerator()
        generator.generate_full_dataset(output_dir=data_dir)

    train_ds = BangladeshCropDiseaseDataset(train_npz, stats_json, augment=True, normalize=True)
    val_ds = BangladeshCropDiseaseDataset(val_npz, stats_json, augment=False, normalize=True)
    test_ds = BangladeshCropDiseaseDataset(test_npz, stats_json, augment=False, normalize=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    with open(stats_json, "r") as f:
        stats = json.load(f)

    return train_loader, val_loader, test_loader, stats


if __name__ == "__main__":
    train_loader, val_loader, test_loader, stats = get_dataloaders(batch_size=8)
    batch = next(iter(train_loader))
    print("Batch spatial shape:", batch["spatial"].shape)
    print("Batch temporal shape:", batch["temporal"].shape)
    print("Batch label shape:", batch["label"].shape)
    print("Batch severity shape:", batch["severity"].shape)
    print("DataLoader test passed successfully!")
