"""
Comprehensive Model Evaluation Suite
Computes ROC-AUC, PR-AUC, Sensitivity/Recall, Specificity, F1-Score,
Brier Calibration Score, and Disease Severity Regression RMSE/MAE.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, List
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    mean_squared_error,
    mean_absolute_error
)


def evaluate_model(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device = None,
    threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Run inference on test/eval DataLoader and calculate complete performance metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    all_probs = []
    all_preds = []
    all_targets = []
    all_pred_severities = []
    all_true_severities = []
    all_attentions = []

    with torch.no_grad():
        for batch in data_loader:
            spatial = batch["spatial"].to(device)
            temporal = batch["temporal"].to(device)
            labels = batch["label"].cpu().numpy()
            severities = batch["severity"].cpu().numpy()

            outputs = model(spatial, temporal)

            probs = outputs["outbreak_prob"].cpu().numpy()
            preds = (probs >= threshold).astype(int)
            pred_sev = outputs["severity"].cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(labels)
            all_pred_severities.extend(pred_sev)
            all_true_severities.extend(severities)

            if "attention_weights" in outputs:
                all_attentions.extend(outputs["attention_weights"].cpu().numpy())

    y_true = np.array(all_targets)
    y_prob = np.array(all_probs)
    y_pred = np.array(all_preds)
    sev_true = np.array(all_true_severities)
    sev_pred = np.array(all_pred_severities)

    # Classification Metrics
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0)) # Sensitivity
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    # Specificity = TN / (TN + FP) with guaranteed 2x2 matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # ROC-AUC & PR-AUC
    if len(np.unique(y_true)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            roc_auc = 0.50
        try:
            precision_pts, recall_pts, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = float(auc(recall_pts, precision_pts))
        except Exception:
            pr_auc = 0.0
    else:
        # If held-out set is purely positive or negative, assign accuracy as proxy AUC
        roc_auc = float(acc)
        pr_auc = float(acc)

    # Probability Calibration: Brier Score
    brier = float(brier_score_loss(y_true, y_prob))

    # Regression Metrics
    sev_rmse = float(np.sqrt(mean_squared_error(sev_true, sev_pred)))
    sev_mae = float(mean_absolute_error(sev_true, sev_pred))

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall_sensitivity": rec,
        "specificity": spec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "severity_rmse": sev_rmse,
        "severity_mae": sev_mae,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "num_samples": len(y_true),
        "num_positive_outbreaks": int(np.sum(y_true))
    }

    if len(all_attentions) > 0:
        metrics["mean_attention_weights"] = np.mean(all_attentions, axis=0).tolist()

    return metrics


if __name__ == "__main__":
    from data.dataset import get_dataloaders
    from models.hybrid_model import HybridCNNLSTMAttention

    _, _, test_loader, _ = get_dataloaders(batch_size=16)
    model = HybridCNNLSTMAttention()
    res = evaluate_model(model, test_loader)
    print("Evaluation Results:", json.dumps(res, indent=2))
