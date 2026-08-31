"""
Unit and Integration Tests for Data Pipeline
Verifies synthetic benchmark generator, dataset loading, and tensor shapes.
"""

import unittest
import os
import torch
import numpy as np

from data.synthetic_generator import BangladeshBenchmarkDatasetGenerator
from data.dataset import BangladeshCropDiseaseDataset, get_dataloaders


class TestDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = "data/test_scratch"
        os.makedirs(cls.test_dir, exist_ok=True)
        cls.generator = BangladeshBenchmarkDatasetGenerator(seed=42)

    def test_single_sample_generation(self):
        sample = self.generator.generate_sample(district_idx=0, is_calamity=True)
        self.assertEqual(sample["spatial_patch"].shape, (5, 32, 32))
        self.assertEqual(sample["temporal_series"].shape, (14, 6))
        self.assertIn(sample["outbreak_label"], [0, 1])
        self.assertTrue(0.0 <= sample["disease_severity"] <= 1.0)
        self.assertIn("SAR_VV", ["SAR_VV" for _ in range(1)]) # sanity

    def test_dataset_generation_and_loading(self):
        paths = self.generator.generate_full_dataset(
            num_samples=40,
            output_dir=self.test_dir,
            calamity_ratio=0.4
        )
        self.assertTrue(os.path.exists(paths["train_npz"]))
        self.assertTrue(os.path.exists(paths["val_npz"]))
        self.assertTrue(os.path.exists(paths["test_npz"]))

        # Test PyTorch dataset
        dataset = BangladeshCropDiseaseDataset(paths["train_npz"], paths["stats_json"])
        self.assertGreater(len(dataset), 0)
        
        item = dataset[0]
        self.assertIsInstance(item["spatial"], torch.Tensor)
        self.assertIsInstance(item["temporal"], torch.Tensor)
        self.assertEqual(item["spatial"].shape, (5, 32, 32))
        self.assertEqual(item["temporal"].shape, (14, 6))

    @classmethod
    def tearDownClass(cls):
        # Clean up test scratch files
        if os.path.exists(cls.test_dir):
            import shutil
            shutil.rmtree(cls.test_dir)


if __name__ == "__main__":
    unittest.main()
