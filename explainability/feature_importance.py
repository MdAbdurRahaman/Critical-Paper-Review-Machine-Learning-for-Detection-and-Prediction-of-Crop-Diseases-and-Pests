"""
Explainability and Feature Attribution Engine (Answering RQ3)
Quantifies the predictive signal of each fused indicator:
- Spatial Remote Sensing: Sentinel-1 SAR (VV/VH), Sentinel-2 (NDVI/NDWI), Landsat/MODIS LST
- Atmospheric Series: Daily Rainfall, Rainfall Anomaly, Temperature, RH, VPD, Wet Persistence
Methods:
1. Integrated Gradient / Input x Gradient Attribution
2. Permutation Feature Importance (PFI with Delta-AUC and Delta-F1)
3. Temporal Attention Weight Profile across the 14-day lag window
"""

import os
import json
import logging
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple
from sklearn.metrics import roc_auc_score, f1_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FeatureImportance")


def compute_gradient_attribution(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device = None
) -> Dict[str, Any]:
    """
    Computes Input x Gradient attribution for each spatial channel and temporal variable.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    spatial_channel_names = [
        "SAR_VV_backscatter",
        "SAR_VH_backscatter",
        "Sentinel2_NDVI",
        "Sentinel2_NDWI",
        "Thermal_LST"
    ]
    temporal_feature_names = [
        "daily_precipitation",
        "rainfall_anomaly",
        "temperature_mean",
        "relative_humidity",
        "vapor_pressure_deficit",
        "wet_persistence"
    ]

    spatial_attrib_accum = np.zeros(len(spatial_channel_names), dtype=np.float64)
    temporal_attrib_accum = np.zeros(len(temporal_feature_names), dtype=np.float64)
    total_samples = 0

    for batch in data_loader:
        spatial = batch["spatial"].to(device).requires_grad_(True)
        temporal = batch["temporal"].to(device).requires_grad_(True)
        labels = batch["label"].to(device)

        outputs = model(spatial, temporal)
        logits = outputs["logits"]
        
        # Target probability of outbreak class
        target_score = logits[:, 1].sum()
        model.zero_grad()
        target_score.backward()

        with torch.no_grad():
            # Spatial attribution: mean absolute value of (grad * input) averaged over H, W
            grad_spatial = spatial.grad * spatial
            sp_score = torch.mean(torch.abs(grad_spatial), dim=(2, 3)).sum(dim=0).cpu().numpy()
            spatial_attrib_accum += sp_score

            # Temporal attribution: mean absolute value of (grad * input) averaged over T
            grad_temporal = temporal.grad * temporal
            temp_score = torch.mean(torch.abs(grad_temporal), dim=1).sum(dim=0).cpu().numpy()
            temporal_attrib_accum += temp_score

            total_samples += spatial.size(0)

    # Normalize attributions to percentage [0, 100%]
    total_score = np.sum(spatial_attrib_accum) + np.sum(temporal_attrib_accum) + 1e-9
    spatial_pct = (spatial_attrib_accum / total_score) * 100.0
    temporal_pct = (temporal_attrib_accum / total_score) * 100.0

    return {
        "spatial_attribution": {name: float(spatial_pct[i]) for i, name in enumerate(spatial_channel_names)},
        "temporal_attribution": {name: float(temporal_pct[i]) for i, name in enumerate(temporal_feature_names)},
        "spatial_total_share_pct": float(np.sum(spatial_pct)),
        "temporal_total_share_pct": float(np.sum(temporal_pct))
    }


def compute_permutation_importance(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device = None,
    num_repeats: int = 3
) -> Dict[str, Any]:
    """
    Computes permutation feature importance by measuring the drop in ROC-AUC when each feature is shuffled.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    
    # Collect all test samples into memory
    all_spatial = []
    all_temporal = []
    all_labels = []
    with torch.no_grad():
        for batch in data_loader:
            all_spatial.append(batch["spatial"])
            all_temporal.append(batch["temporal"])
            all_labels.append(batch["label"])

    X_spatial = torch.cat(all_spatial, dim=0).to(device)
    X_temporal = torch.cat(all_temporal, dim=0).to(device)
    y_true = torch.cat(all_labels, dim=0).cpu().numpy()

    # Baseline performance
    with torch.no_grad():
        base_out = model(X_spatial, X_temporal)
        base_prob = base_out["outbreak_prob"].cpu().numpy()
    
    base_auc = roc_auc_score(y_true, base_prob)

    spatial_names = ["SAR_VV", "SAR_VH", "NDVI", "NDWI", "LST"]
    temporal_names = ["Precipitation", "Rain_Anomaly", "Temperature", "Relative_Humidity", "VPD", "Wet_Persistence"]

    importance = {}

    # Permute spatial channels
    for c_idx, name in enumerate(spatial_names):
        drops = []
        for _ in range(num_repeats):
            X_sp_perm = X_spatial.clone()
            perm_idx = torch.randperm(X_sp_perm.size(0))
            X_sp_perm[:, c_idx, :, :] = X_sp_perm[perm_idx, c_idx, :, :]

            with torch.no_grad():
                perm_prob = model(X_sp_perm, X_temporal)["outbreak_prob"].cpu().numpy()
            drops.append(max(0.0, base_auc - roc_auc_score(y_true, perm_prob)))
        importance[f"Spatial_{name}"] = float(np.mean(drops))

    # Permute temporal features
    for f_idx, name in enumerate(temporal_names):
        drops = []
        for _ in range(num_repeats):
            X_temp_perm = X_temporal.clone()
            perm_idx = torch.randperm(X_temp_perm.size(0))
            X_temp_perm[:, :, f_idx] = X_temp_perm[perm_idx, :, f_idx]

            with torch.no_grad():
                perm_prob = model(X_spatial, X_temp_perm)["outbreak_prob"].cpu().numpy()
            drops.append(max(0.0, base_auc - roc_auc_score(y_true, perm_prob)))
        importance[f"Temporal_{name}"] = float(np.mean(drops))

    # Sort descending
    sorted_importance = dict(sorted(importance.items(), key=lambda item: item[1], reverse=True))
    return {
        "baseline_auc": float(base_auc),
        "perm_importance_delta_auc": sorted_importance
    }


def extract_temporal_attention_profile(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device = None
) -> Dict[str, Any]:
    """
    Extracts mean temporal attention weights over the 14-day antecedent window for outbreak vs non-outbreak cases.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    outbreak_attentions = []
    normal_attentions = []

    with torch.no_grad():
        for batch in data_loader:
            spatial = batch["spatial"].to(device)
            temporal = batch["temporal"].to(device)
            labels = batch["label"].cpu().numpy()

            outputs = model(spatial, temporal)
            if "attention_weights" in outputs:
                att_weights = outputs["attention_weights"].cpu().numpy()
                for i in range(len(labels)):
                    if labels[i] == 1:
                        outbreak_attentions.append(att_weights[i])
                    else:
                        normal_attentions.append(att_weights[i])

    outbreak_profile = np.mean(outbreak_attentions, axis=0).tolist() if outbreak_attentions else []
    normal_profile = np.mean(normal_attentions, axis=0).tolist() if normal_attentions else []
    days = [f"t-{14-i}d" for i in range(14)]

    return {
        "days_leadup": days,
        "outbreak_mean_attention": outbreak_profile,
        "normal_mean_attention": normal_profile,
        "peak_attention_day": days[int(np.argmax(outbreak_profile))] if outbreak_profile else "t-0d"
    }


def run_full_feature_importance_analysis(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    output_path: str = "results/feature_importance.json",
    device: torch.device = None
) -> Dict[str, Any]:
    """
    Execute all explainability analyses and dump consolidated report to JSON.
    """
    logger.info("Executing comprehensive feature importance analysis (RQ3)...")
    grad_attrib = compute_gradient_attribution(model, test_loader, device)
    perm_imp = compute_permutation_importance(model, test_loader, device)
    att_profile = extract_temporal_attention_profile(model, test_loader, device)

    analysis_results = {
        "gradient_attribution": grad_attrib,
        "permutation_importance": perm_imp,
        "temporal_attention_profile": att_profile,
        "top_predictive_indicators": list(perm_imp["perm_importance_delta_auc"].keys())[:5]
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(analysis_results, f, indent=2)

    logger.info(f"Feature importance analysis successfully saved to {output_path}")
    logger.info(f"Top 5 predictive indicators: {analysis_results['top_predictive_indicators']}")
    return analysis_results


if __name__ == "__main__":
    from data.dataset import get_dataloaders
    from models.hybrid_model import HybridCNNLSTMAttention

    _, _, test_loader, _ = get_dataloaders(batch_size=16)
    model = HybridCNNLSTMAttention()
    res = run_full_feature_importance_analysis(model, test_loader)
    print("Top indicators:", res["top_predictive_indicators"])
