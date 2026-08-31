"""
End-to-End Multi-Task PyTorch Training Engine
Optimizes the Spatio-Temporal Hybrid CNN-LSTM model with Focal Loss,
AdamW optimizer, Cosine Annealing, and validation checkpointing.
"""

import os
import time
import json
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Any, Optional, Tuple
import numpy as np

from data.dataset import get_dataloaders
from models.hybrid_model import HybridCNNLSTMAttention

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Trainer")


class FocalLoss(nn.Module):
    """
    Focal Loss to counter severe class imbalance in disaster-triggered disease outbreaks.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: float = 0.65, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-bce_loss)
        alpha_factor = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        focal_loss = alpha_factor * ((1.0 - pt) ** self.gamma) * bce_loss
        return focal_loss.mean()


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    cls_criterion: nn.Module,
    reg_criterion: nn.Module,
    device: torch.device,
    cls_weight: float = 0.70,
    reg_weight: float = 0.30
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_reg_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        spatial = batch["spatial"].to(device)
        temporal = batch["temporal"].to(device)
        labels = batch["label"].to(device)
        severities = batch["severity"].to(device)

        optimizer.zero_grad()
        outputs = model(spatial, temporal)
        
        loss_cls = cls_criterion(outputs["logits"], labels)
        loss_reg = reg_criterion(outputs["severity"], severities)
        loss = (cls_weight * loss_cls) + (reg_weight * loss_reg)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
        optimizer.step()

        preds = torch.argmax(outputs["logits"], dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        total_loss += loss.item() * labels.size(0)
        total_cls_loss += loss_cls.item() * labels.size(0)
        total_reg_loss += loss_reg.item() * labels.size(0)

    return {
        "loss": total_loss / total,
        "cls_loss": total_cls_loss / total,
        "reg_loss": total_reg_loss / total,
        "accuracy": correct / total
    }


def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    cls_criterion: nn.Module,
    reg_criterion: nn.Module,
    device: torch.device,
    cls_weight: float = 0.70,
    reg_weight: float = 0.30
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            spatial = batch["spatial"].to(device)
            temporal = batch["temporal"].to(device)
            labels = batch["label"].to(device)
            severities = batch["severity"].to(device)

            outputs = model(spatial, temporal)
            loss_cls = cls_criterion(outputs["logits"], labels)
            loss_reg = reg_criterion(outputs["severity"], severities)
            loss = (cls_weight * loss_cls) + (reg_weight * loss_reg)

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs["logits"], dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_probs.extend(outputs["outbreak_prob"].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Calculate validation ROC-AUC
    from sklearn.metrics import roc_auc_score
    try:
        val_auc = float(roc_auc_score(all_labels, all_probs))
    except Exception:
        val_auc = 0.50

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "auc": val_auc
    }


def train_model(
    model: Optional[nn.Module] = None,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    save_path: str = "results/checkpoints/best_model.pt"
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Main training execution function.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    train_loader, val_loader, test_loader, stats = get_dataloaders(batch_size=batch_size)

    if model is None:
        model = HybridCNNLSTMAttention()
    model = model.to(device)

    cls_criterion = FocalLoss(alpha=0.65, gamma=2.0)
    reg_criterion = nn.MSELoss()

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": []}

    logger.info(f"Beginning training for {epochs} epochs...")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, cls_criterion, reg_criterion, device
        )
        val_metrics = validate(
            model, val_loader, cls_criterion, reg_criterion, device
        )
        scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_auc"].append(val_metrics["auc"])

        logger.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.3f} | "
            f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.3f}, AUC: {val_metrics['auc']:.4f}"
        )

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_auc": best_val_auc,
                "history": history
            }, save_path)
            logger.info(f"--> Saved new best checkpoint with Val AUC: {best_val_auc:.4f}")

    elapsed = time.time() - start_time
    logger.info(f"Training completed in {elapsed:.1f}s. Best Val AUC: {best_val_auc:.4f}")

    # Load best checkpoint weights
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, history


if __name__ == "__main__":
    train_model(epochs=5, batch_size=16)
