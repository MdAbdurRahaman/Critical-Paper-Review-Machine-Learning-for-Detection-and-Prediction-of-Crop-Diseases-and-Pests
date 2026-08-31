"""
Unit Tests for Deep Learning Architectures
Verifies spatial CNN, temporal LSTM, and fused hybrid models.
"""

import unittest
import torch

from models.spatial_cnn import SpatialCNNEncoder
from models.temporal_lstm import TemporalLSTMAttention
from models.hybrid_model import HybridCNNLSTMAttention
from models.baselines import BaselineSpatialCNN, BaselineTemporalLSTM, BaselineHybridNoAttention


class TestModelArchitectures(unittest.TestCase):
    def setUp(self):
        self.batch_size = 4
        self.spatial = torch.randn(self.batch_size, 5, 32, 32)
        self.temporal = torch.randn(self.batch_size, 14, 6)

    def test_spatial_cnn(self):
        model = SpatialCNNEncoder(in_channels=5, output_dim=64)
        out, fmap = model(self.spatial, return_feature_map=True)
        self.assertEqual(out.shape, (self.batch_size, 64))
        self.assertEqual(len(fmap.shape), 4)

    def test_temporal_lstm(self):
        model = TemporalLSTMAttention(in_features=6, hidden_dim=64, output_dim=64)
        out, att = model(self.temporal)
        self.assertEqual(out.shape, (self.batch_size, 64))
        self.assertEqual(att.shape, (self.batch_size, 14))
        # Attention weights should sum to 1.0 along sequence length
        sum_att = att.sum(dim=-1)
        self.assertTrue(torch.allclose(sum_att, torch.ones_like(sum_att), atol=1e-5))

    def test_proposed_hybrid_model(self):
        model = HybridCNNLSTMAttention()
        out = model(self.spatial, self.temporal, return_intermediates=True)
        
        self.assertIn("logits", out)
        self.assertIn("outbreak_prob", out)
        self.assertIn("severity", out)
        self.assertIn("attention_weights", out)

        self.assertEqual(out["logits"].shape, (self.batch_size, 2))
        self.assertEqual(out["severity"].shape, (self.batch_size,))
        self.assertEqual(out["attention_weights"].shape, (self.batch_size, 14))

        # Check backward pass
        loss = out["logits"].sum() + out["severity"].sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Grad is None for {name}")

    def test_baseline_models(self):
        cnn_baseline = BaselineSpatialCNN()
        out_cnn = cnn_baseline(self.spatial)
        self.assertEqual(out_cnn["logits"].shape, (self.batch_size, 2))

        lstm_baseline = BaselineTemporalLSTM()
        out_lstm = lstm_baseline(temporal=self.temporal)
        self.assertEqual(out_lstm["logits"].shape, (self.batch_size, 2))

        no_attn_baseline = BaselineHybridNoAttention()
        out_no_attn = no_attn_baseline(self.spatial, self.temporal)
        self.assertEqual(out_no_attn["logits"].shape, (self.batch_size, 2))


if __name__ == "__main__":
    unittest.main()
