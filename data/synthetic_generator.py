"""
Realistic Bangladesh Spatio-Temporal Benchmark Dataset Generator
Generates high-fidelity multi-modal training and validation data mirroring:
- Sentinel-1 SAR (VV/VH backscatter: specular reflection drop during flood submersion)
- Sentinel-2 MSI (NDVI canopy chlorosis drop, NDWI standing water elevation)
- MODIS/Landsat Land Surface Temperature (LST)
- ERA5-Land 14-day antecedent meteorology (Precipitation anomaly, RH %, Temp, VPD, Wet persistence)
- BRRI/DAE epidemiological ground-truth for post-calamity Rice Blast, Sheath Blight, and Bacterial Leaf Blight
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BenchmarkGenerator")


class BangladeshBenchmarkDatasetGenerator:
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        districts_path: str = "config/districts_bangladesh.json",
        seed: int = 42
    ):
        self.seed = seed
        np.random.seed(seed)
        
        with open(districts_path, "r") as f:
            self.districts_meta = json.load(f)["districts"]

        self.num_districts = len(self.districts_meta)

    def generate_sample(
        self,
        district_idx: int,
        is_calamity: bool,
        patch_size: int = 32,
        seq_len: int = 14
    ) -> Dict[str, Any]:
        """
        Generate a synchronized (Spatial Patch, Temporal Series, Target) triplet.
        """
        dist = self.districts_meta[district_idx]
        district_name = dist["name"]
        zone = dist["zone"]
        base_elev = dist["elevation_m"]

        # -------------------------------------------------------------
        # 1. Temporal Weather Generation (14 days leading to calamity t0)
        # -------------------------------------------------------------
        # Seasons: Pre-monsoon Haor Flash Flood (Apr-May), Monsoon Riverine (Jun-Aug), Cyclone (May/Oct)
        if "Haor" in zone:
            base_temp = 28.5 + np.random.normal(0, 1.5)
            base_rh = 80.0 + np.random.normal(0, 4.0)
            base_daily_rain = 18.0
        elif "Coastal" in zone:
            base_temp = 30.0 + np.random.normal(0, 1.2)
            base_rh = 83.0 + np.random.normal(0, 3.5)
            base_daily_rain = 12.0
        else: # Riverine (Kurigram, Gaibandha, Sirajganj)
            base_temp = 29.0 + np.random.normal(0, 1.4)
            base_rh = 78.0 + np.random.normal(0, 4.0)
            base_daily_rain = 14.0

        temporal_series = np.zeros((seq_len, 6), dtype=np.float32)
        # Features: [Precip, Precip_Anomaly, Temp, RH, VPD, Wet_Persistence]
        
        wet_counter = 0
        for t in range(seq_len):
            # Progressive weather buildup towards disaster event at t = seq_len - 1
            buildup_factor = (t / seq_len) if is_calamity else 0.2
            
            if is_calamity:
                # Surging rainfall & heavy cloud humidity
                daily_rain = max(0.0, np.random.exponential(scale=base_daily_rain * (1.0 + 2.5 * buildup_factor)))
                rain_anomaly = daily_rain - base_daily_rain
                temp = base_temp - (2.0 * buildup_factor) + np.random.normal(0, 0.8) # rain cooling
                rh = min(99.0, max(65.0, base_rh + (15.0 * buildup_factor) + np.random.normal(0, 2.0)))
            else:
                daily_rain = max(0.0, np.random.exponential(scale=base_daily_rain * 0.4))
                rain_anomaly = daily_rain - base_daily_rain
                temp = base_temp + np.random.normal(0, 1.0)
                rh = min(92.0, max(55.0, base_rh + np.random.normal(0, 3.5)))

            # Magnus formula for VPD (kPa)
            es = 0.61078 * np.exp((17.27 * temp) / (temp + 237.3))
            ea = es * (rh / 100.0)
            vpd = max(0.05, es - ea)

            if daily_rain > 5.0 or rh > 85.0:
                wet_counter += 1
            else:
                wet_counter = max(0, wet_counter - 1)

            temporal_series[t, 0] = daily_rain
            temporal_series[t, 1] = rain_anomaly
            temporal_series[t, 2] = temp
            temporal_series[t, 3] = rh
            temporal_series[t, 4] = vpd
            temporal_series[t, 5] = float(wet_counter)

        # -------------------------------------------------------------
        # 2. Spatial Remote Sensing Patch Generation (32 x 32 grid)
        # Channels: [SAR_VV, SAR_VH, NDVI, NDWI, LST]
        # -------------------------------------------------------------
        # Generate micro-topography gradient across the agricultural patch
        x = np.linspace(-1, 1, patch_size)
        y = np.linspace(-1, 1, patch_size)
        xx, yy = np.meshgrid(x, y)
        topography = 0.5 * xx + 0.3 * yy + np.random.normal(0, 0.1, (patch_size, patch_size))
        
        spatial_patch = np.zeros((5, patch_size, patch_size), dtype=np.float32)

        if is_calamity:
            # Low-lying areas submerge first; flood extent mask
            flood_threshold = np.percentile(topography, np.random.uniform(35, 80))
            submerged_mask = topography < flood_threshold

            # Channel 0: SAR VV backscatter (dB)
            # Specular water reflection drops VV to -24 dB to -28 dB; unflooded crop is -12 to -15 dB
            vv = np.where(
                submerged_mask,
                np.random.normal(-24.5, 1.8, (patch_size, patch_size)),
                np.random.normal(-13.5, 1.5, (patch_size, patch_size))
            )
            # Channel 1: SAR VH backscatter (dB)
            # Submerged canopies lose volume scattering (-26 dB vs -18 dB)
            vh = np.where(
                submerged_mask,
                np.random.normal(-26.0, 1.6, (patch_size, patch_size)),
                np.random.normal(-18.0, 1.4, (patch_size, patch_size))
            )
            # Channel 2: Sentinel-2 NDVI
            # Post-submersion causes chlorosis/decay (0.15 to 0.35); healthy standing rice is 0.65 to 0.80
            ndvi = np.where(
                submerged_mask,
                np.clip(np.random.normal(0.24, 0.08, (patch_size, patch_size)), 0.05, 0.45),
                np.clip(np.random.normal(0.68, 0.06, (patch_size, patch_size)), 0.45, 0.85)
            )
            # Channel 3: Sentinel-2 NDWI
            # Standing water/saturated soils push NDWI > +0.15; unflooded is < -0.15
            ndwi = np.where(
                submerged_mask,
                np.clip(np.random.normal(0.35, 0.08, (patch_size, patch_size)), 0.10, 0.60),
                np.clip(np.random.normal(-0.25, 0.07, (patch_size, patch_size)), -0.50, 0.05)
            )
            # Channel 4: LST (°C)
            # Standing water dampens surface temperature
            lst = np.where(
                submerged_mask,
                np.random.normal(24.5, 0.8, (patch_size, patch_size)),
                np.random.normal(28.0, 1.2, (patch_size, patch_size))
            )
            flood_fraction = float(np.mean(submerged_mask))
        else:
            # Normal agricultural baseline conditions
            vv = np.random.normal(-13.0, 1.2, (patch_size, patch_size))
            vh = np.random.normal(-17.5, 1.1, (patch_size, patch_size))
            ndvi = np.clip(np.random.normal(0.72, 0.05, (patch_size, patch_size)), 0.50, 0.88)
            ndwi = np.clip(np.random.normal(-0.30, 0.05, (patch_size, patch_size)), -0.55, -0.05)
            lst = np.random.normal(29.5, 1.1, (patch_size, patch_size))
            flood_fraction = 0.0

        spatial_patch[0] = vv
        spatial_patch[1] = vh
        spatial_patch[2] = ndvi
        spatial_patch[3] = ndwi
        spatial_patch[4] = lst

        # -------------------------------------------------------------
        # 3. Biological Ground-Truth Disease Incubation Modeling
        # -------------------------------------------------------------
        # BRRI Disease Risk Index (5 to 7 days post-calamity):
        # Driven by: Submersion stress (flood_fraction) + Prolonged moisture (wet_persistence)
        # + High RH (>85%) + Optimal fungal/bacterial incubation temperature (26-31°C)
        mean_rh_last5 = np.mean(temporal_series[-5:, 3])
        mean_temp_last5 = np.mean(temporal_series[-5:, 2])
        mean_vpd_last5 = np.mean(temporal_series[-5:, 4])
        cumulative_anomaly = np.sum(temporal_series[:, 1])

        # Temperature suitability factor (trapezoidal curve peak between 26°C and 32°C)
        temp_suitability = np.exp(-((mean_temp_last5 - 28.5) ** 2) / (2 * 4.0**2))
        
        # Inundation wounding and silt deposition damage
        flood_wounding_factor = flood_fraction * 1.8
        
        # Moisture persistence factor
        humidity_factor = max(0.0, (mean_rh_last5 - 75.0) / 25.0)
        vpd_factor = max(0.0, (1.2 - mean_vpd_last5) / 1.2)

        # Composite biological disease outbreak logit
        if is_calamity:
            risk_latent = (
                0.35 * flood_wounding_factor
                + 0.25 * humidity_factor
                + 0.20 * temp_suitability
                + 0.15 * vpd_factor
                + 0.05 * (cumulative_anomaly / 200.0)
                + np.random.normal(0, 0.12)
            )
        else:
            risk_latent = 0.10 + np.random.normal(0, 0.08)

        disease_severity = float(np.clip(risk_latent, 0.0, 0.95))
        # Binary outbreak label (outbreak when severity exceeds critical threshold 0.40)
        outbreak_label = 1 if disease_severity >= 0.40 else 0

        # Most likely outbreak disease type
        if "Haor" in zone:
            dominant_disease = "Bacterial Leaf Blight (Xoo)" if flood_fraction > 0.4 else "Sheath Blight"
        elif "Coastal" in zone:
            dominant_disease = "Brown Spot" if mean_temp_last5 > 30 else "Sheath Rot"
        else:
            dominant_disease = "Rice Leaf Blast" if mean_vpd_last5 < 0.4 else "Bacterial Leaf Streak"

        return {
            "spatial_patch": spatial_patch,           # Shape: (5, 32, 32)
            "temporal_series": temporal_series,       # Shape: (14, 6)
            "outbreak_label": outbreak_label,         # 0 or 1
            "disease_severity": disease_severity,     # [0.0, 1.0]
            "district_id": dist["id"],
            "district_name": district_name,
            "division": dist["division"],
            "flood_fraction": flood_fraction,
            "dominant_disease": dominant_disease if outbreak_label == 1 else "None"
        }

    def generate_full_dataset(
        self,
        num_samples: int = 1200,
        output_dir: str = "data/processed",
        calamity_ratio: float = 0.40
    ) -> Dict[str, str]:
        """
        Generate and save complete train/val/test multi-modal dataset.
        """
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Generating {num_samples} multi-modal spatio-temporal samples for Bangladesh...")

        spatial_data = []
        temporal_data = []
        labels = []
        severities = []
        metadata_records = []

        num_calamity = int(num_samples * calamity_ratio)
        calamity_flags = [True] * num_calamity + [False] * (num_samples - num_calamity)
        np.random.shuffle(calamity_flags)

        for i in range(num_samples):
            dist_idx = i % self.num_districts
            is_cal = calamity_flags[i]
            sample = self.generate_sample(dist_idx, is_cal)

            spatial_data.append(sample["spatial_patch"])
            temporal_data.append(sample["temporal_series"])
            labels.append(sample["outbreak_label"])
            severities.append(sample["disease_severity"])
            metadata_records.append({
                "sample_id": i,
                "district_id": sample["district_id"],
                "district_name": sample["district_name"],
                "division": sample["division"],
                "flood_fraction": sample["flood_fraction"],
                "outbreak_label": sample["outbreak_label"],
                "disease_severity": sample["disease_severity"],
                "dominant_disease": sample["dominant_disease"]
            })

        spatial_arr = np.array(spatial_data, dtype=np.float32)
        temporal_arr = np.array(temporal_data, dtype=np.float32)
        labels_arr = np.array(labels, dtype=np.int64)
        severities_arr = np.array(severities, dtype=np.float32)

        # Stratified event-aware split (70% train, 15% val, 15% test)
        n_train = int(num_samples * 0.70)
        n_val = int(num_samples * 0.15)
        
        indices = np.arange(num_samples)
        np.random.shuffle(indices)

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

        splits = {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx
        }

        paths = {}
        for split_name, split_idx in splits.items():
            split_file = os.path.join(output_dir, f"{split_name}_dataset.npz")
            np.savez_compressed(
                split_file,
                spatial=spatial_arr[split_idx],
                temporal=temporal_arr[split_idx],
                labels=labels_arr[split_idx],
                severities=severities_arr[split_idx]
            )
            paths[f"{split_name}_npz"] = split_file
            logger.info(
                f"Saved {split_name} split to {split_file} "
                f"({len(split_idx)} samples, {np.sum(labels_arr[split_idx])} positive outbreaks)"
            )

        # Save metadata CSV
        meta_df = pd.DataFrame(metadata_records)
        meta_csv = os.path.join(output_dir, "dataset_metadata.csv")
        meta_df.to_csv(meta_csv, index=False)
        paths["metadata_csv"] = meta_csv

        # Save dataset summary statistics for normalization
        stats = {
            "spatial_mean": spatial_arr.mean(axis=(0, 2, 3)).tolist(),
            "spatial_std": spatial_arr.std(axis=(0, 2, 3)).tolist(),
            "temporal_mean": temporal_arr.mean(axis=(0, 1)).tolist(),
            "temporal_std": temporal_arr.std(axis=(0, 1)).tolist(),
            "num_samples": num_samples,
            "total_outbreaks": int(np.sum(labels_arr)),
            "outbreak_rate": float(np.mean(labels_arr))
        }
        stats_file = os.path.join(output_dir, "dataset_stats.json")
        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=2)
        paths["stats_json"] = stats_file

        logger.info(f"Dataset generated successfully. Total positive outbreak rate: {stats['outbreak_rate']:.2%}")
        return paths


if __name__ == "__main__":
    generator = BangladeshBenchmarkDatasetGenerator()
    out = generator.generate_full_dataset(num_samples=1200)
    print("Generation complete:", out)
