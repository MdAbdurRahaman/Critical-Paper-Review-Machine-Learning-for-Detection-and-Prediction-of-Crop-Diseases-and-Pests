"""
FastAPI Backend Server for Spatio-Temporal Disease Forecasting Dashboard
Exposes REST APIs for:
- Live multi-modal model inference (/api/predict)
- Bangladesh district agro-ecological metadata (/api/districts)
- RQ2 Ablation benchmark results (/api/ablation)
- RQ3 Feature attribution and temporal attention profiles (/api/feature_importance)
"""

import os
import json
import logging
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import Dict, Any, List, Optional

from models.hybrid_model import HybridCNNLSTMAttention

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FastAPIServer")

app = FastAPI(
    title="Bangladesh Spatio-Temporal Post-Calamity Crop Disease Forecasting",
    description="Multi-modal remote sensing and weather time-series platform",
    version="1.0.0"
)

# Mount static directory
current_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(current_dir, "static")
templates_dir = os.path.join(current_dir, "templates")
os.makedirs(static_dir, exist_ok=True)
os.makedirs(templates_dir, exist_ok=True)

app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Global model cache
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL: Optional[HybridCNNLSTMAttention] = None
DATASET_STATS: Optional[Dict[str, Any]] = None


def load_inference_artifacts():
    global MODEL, DATASET_STATS
    ckpt_path = "results/checkpoints/best_model.pt"
    if not os.path.exists(ckpt_path):
        ckpt_path = "results/checkpoints/hybrid_attn.pt"

    MODEL = HybridCNNLSTMAttention().to(DEVICE)
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            state_dict = ckpt.get("model_state_dict", ckpt)
            MODEL.load_state_dict(state_dict)
            logger.info(f"Loaded trained model weights from {ckpt_path}")
        except Exception as e:
            logger.warning(f"Could not load checkpoint ({e}). Using initialized model.")
    else:
        logger.info("No checkpoint found yet; using initialized model.")
    MODEL.eval()

    stats_path = "data/processed/dataset_stats.json"
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            DATASET_STATS = json.load(f)


@app.on_event("startup")
def startup_event():
    load_inference_artifacts()


class PredictionRequest(BaseModel):
    district_id: str
    flood_submersion_pct: float = 65.0       # 0% - 100%
    sar_vv_backscatter_db: float = -24.0      # -30 to -8 dB
    sentinel2_ndvi: float = 0.25             # 0.0 to 0.9
    sentinel2_ndwi: float = 0.35             # -0.5 to 0.6
    thermal_lst_c: float = 26.5              # 20 to 40 °C
    rainfall_anomaly_mm: float = 85.0        # -50 to +250 mm
    relative_humidity_pct: float = 92.0      # 40% - 100%
    temperature_mean_c: float = 28.5         # 18 to 38 °C
    vpd_kpa: float = 0.28                    # 0.05 to 2.5 kPa
    wet_persistence_days: float = 6.0        # 0 to 14 days


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = os.path.join(templates_dir, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h2>GeoCrop-Delta Dashboard is initializing...</h2>")


@app.get("/api/districts")
def get_districts():
    path = "config/districts_bangladesh.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"districts": []}


@app.get("/api/ablation")
def get_ablation():
    path = "results/ablation_results.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "pending", "message": "Ablation study running or pending"}


@app.get("/api/feature_importance")
def get_feature_importance():
    path = "results/feature_importance.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "pending", "message": "Feature importance analysis running or pending"}


@app.post("/api/predict")
def predict_disease_risk(req: PredictionRequest):
    global MODEL
    if MODEL is None:
        load_inference_artifacts()

    # Synthesize spatial patch (5, 32, 32) matching request parameters
    patch_size = 32
    spatial = np.zeros((1, 5, patch_size, patch_size), dtype=np.float32)
    spatial[:, 0, :, :] = req.sar_vv_backscatter_db + np.random.normal(0, 0.5, (patch_size, patch_size))
    spatial[:, 1, :, :] = req.sar_vv_backscatter_db - 3.5 + np.random.normal(0, 0.5, (patch_size, patch_size))
    spatial[:, 2, :, :] = req.sentinel2_ndvi + np.random.normal(0, 0.02, (patch_size, patch_size))
    spatial[:, 3, :, :] = req.sentinel2_ndwi + np.random.normal(0, 0.02, (patch_size, patch_size))
    spatial[:, 4, :, :] = req.thermal_lst_c + np.random.normal(0, 0.3, (patch_size, patch_size))

    # Synthesize 14-day antecedent temporal weather series (1, 14, 6)
    temporal = np.zeros((1, 14, 6), dtype=np.float32)
    for t in range(14):
        factor = (t + 1) / 14.0
        temporal[0, t, 0] = max(0.0, (req.rainfall_anomaly_mm + 25.0) * factor + np.random.normal(0, 2))
        temporal[0, t, 1] = req.rainfall_anomaly_mm * factor
        temporal[0, t, 2] = req.temperature_mean_c + np.random.normal(0, 0.5)
        temporal[0, t, 3] = min(99.0, req.relative_humidity_pct - 5.0 * (1.0 - factor))
        temporal[0, t, 4] = req.vpd_kpa * (1.2 - 0.4 * factor)
        temporal[0, t, 5] = min(14.0, req.wet_persistence_days * factor)

    # Normalize if dataset statistics are available
    if DATASET_STATS:
        sp_mean = np.array(DATASET_STATS["spatial_mean"], dtype=np.float32)[None, :, None, None]
        sp_std = np.array(DATASET_STATS["spatial_std"], dtype=np.float32)[None, :, None, None] + 1e-6
        tp_mean = np.array(DATASET_STATS["temporal_mean"], dtype=np.float32)[None, None, :]
        tp_std = np.array(DATASET_STATS["temporal_std"], dtype=np.float32)[None, None, :] + 1e-6

        spatial_norm = (spatial - sp_mean) / sp_std
        temporal_norm = (temporal - tp_mean) / tp_std
    else:
        spatial_norm = spatial
        temporal_norm = temporal

    t_spatial = torch.from_numpy(spatial_norm).float().to(DEVICE)
    t_temporal = torch.from_numpy(temporal_norm).float().to(DEVICE)

    with torch.no_grad():
        outputs = MODEL(t_spatial, t_temporal)
        prob = float(outputs["outbreak_prob"].cpu().numpy()[0])
        severity = float(outputs["severity"].cpu().numpy()[0])
        att_weights = outputs["attention_weights"].cpu().numpy()[0].tolist()

    # Categorize Risk
    if prob >= 0.70:
        risk_level = "CRITICAL OUTBREAK ALERT"
        alert_color = "#ef4444"
    elif prob >= 0.45:
        risk_level = "HIGH RISK"
        alert_color = "#f97316"
    elif prob >= 0.25:
        risk_level = "MODERATE VULNERABILITY"
        alert_color = "#eab308"
    else:
        risk_level = "LOW RISK / SAFE"
        alert_color = "#22c55e"

    # Identify primary suspected pathogen based on agro-ecological triggers
    if req.flood_submersion_pct > 50 and req.relative_humidity_pct > 85:
        suspected_pathogen = "Bacterial Leaf Blight (Xanthomonas oryzae pv. oryzae)"
        recommended_action = (
            "Immediate foliar spray of copper hydroxide or bismerthiazol; "
            "drain stagnant waters rapidly to reduce leaf sheath contact."
        )
    elif req.vpd_kpa < 0.40 and req.temperature_mean_c >= 25.0 and req.temperature_mean_c <= 30.0:
        suspected_pathogen = "Rice Leaf & Neck Blast (Magnaporthe oryzae)"
        recommended_action = (
            "Preventive spray of Tricyclazole (Trooper/Beam) at 5-day post-calamity mark; "
            "withhold nitrogen top-dressing."
        )
    else:
        suspected_pathogen = "Sheath Blight (Rhizoctonia solani)"
        recommended_action = (
            "Apply Hexaconazole or Validamycin along field edges; "
            "clear floating flood debris harboring sclerotia."
        )

    return {
        "outbreak_probability": round(prob, 4),
        "risk_percentage": round(prob * 100.0, 1),
        "risk_level": risk_level,
        "alert_color": alert_color,
        "disease_severity_index": round(severity, 3),
        "estimated_yield_loss_pct": round(severity * 45.0, 1),
        "critical_forecast_window": "5 to 7 Days Post-Calamity",
        "suspected_pathogen": suspected_pathogen,
        "recommended_action": recommended_action,
        "attention_weights_14d": [round(w, 4) for w in att_weights]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
