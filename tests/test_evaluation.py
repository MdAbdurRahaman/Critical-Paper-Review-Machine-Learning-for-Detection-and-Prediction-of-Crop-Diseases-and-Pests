"""
Unit Tests for Evaluation & Metric Calculations
"""

import unittest
import torch
import numpy as np

from training.evaluate import evaluate_model
from models.hybrid_model import HybridCNNLSTMAttention


class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, n=20):
        self.spatial = torch.randn(n, 5, 32, 32)
        self.temporal = torch.randn(n, 14, 6)
        self.labels = torch.randint(0, 2, (n,))
        self.severities = torch.rand(n)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "spatial": self.spatial[idx],
            "temporal": self.temporal[idx],
            "label": self.labels[idx],
            "severity": self.severities[idx]
        }


class TestEvaluation(unittest.TestCase):
    def test_evaluate_metrics(self):
        loader = torch.utils.data.DataLoader(DummyDataset(n=16), batch_size=8)
        model = HybridCNNLSTMAttention()
        metrics = evaluate_model(model, loader)

        self.assertIn("accuracy", metrics)
        self.assertIn("roc_auc", metrics)
        self.assertIn("pr_auc", metrics)
        self.assertIn("f1_score", metrics)
        self.assertIn("recall_sensitivity", metrics)
        self.assertIn("specificity", metrics)
        self.assertIn("brier_score", metrics)
        self.assertIn("confusion_matrix", metrics)

        self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)
        self.assertTrue(0.0 <= metrics["f1_score"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
