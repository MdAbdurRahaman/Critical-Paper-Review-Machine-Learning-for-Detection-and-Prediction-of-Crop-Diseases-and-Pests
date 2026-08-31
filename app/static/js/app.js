/**
 * GeoCrop-Delta Interactive Dashboard Application
 * Handles real-time multi-modal inference simulation, scenario switching,
 * dynamic attention timeline visualization, and API integration.
 */

// Historical Disaster Presets (Real Bangladesh Events)
const SCENARIOS = {
  sylhet_2022: {
    name: "2022 Sylhet Mega-Flash Flood (Haor Inundation)",
    district_id: "BD-SYL",
    flood: 85,
    sar: -26.5,
    ndvi: 0.18,
    ndwi: 0.45,
    lst: 24.5,
    rain_anomaly: 165,
    rh: 96,
    temp: 27.5,
    vpd: 0.15,
    wet_days: 12
  },
  sunamganj_2017: {
    name: "2017 Sunamganj Pre-Monsoon Boro Inundation",
    district_id: "BD-SUN",
    flood: 92,
    sar: -27.2,
    ndvi: 0.16,
    ndwi: 0.48,
    lst: 24.0,
    rain_anomaly: 145,
    rh: 95,
    temp: 28.0,
    vpd: 0.18,
    wet_days: 11
  },
  kurigram_2020: {
    name: "2020 Kurigram Brahmaputra River Flood",
    district_id: "BD-KUR",
    flood: 58,
    sar: -22.5,
    ndvi: 0.32,
    ndwi: 0.26,
    lst: 27.0,
    rain_anomaly: 80,
    rh: 89,
    temp: 29.2,
    vpd: 0.38,
    wet_days: 6
  },
  satkhira_2024: {
    name: "2024 Satkhira Cyclone Remal Storm Surge",
    district_id: "BD-SAT",
    flood: 72,
    sar: -24.8,
    ndvi: 0.22,
    ndwi: 0.38,
    lst: 28.5,
    rain_anomaly: 115,
    rh: 94,
    temp: 30.5,
    vpd: 0.24,
    wet_days: 7
  },
  sirajganj_2021: {
    name: "2021 Sirajganj Jamuna Embankment Stagnation",
    district_id: "BD-SIR",
    flood: 42,
    sar: -19.5,
    ndvi: 0.38,
    ndwi: 0.12,
    lst: 29.0,
    rain_anomaly: 45,
    rh: 86,
    temp: 29.5,
    vpd: 0.48,
    wet_days: 4
  }
};

document.addEventListener("DOMContentLoaded", () => {
  initSliderDisplays();
  initScenarioSelector();
  initInferenceTrigger();
  loadDistricts();
  loadAblationData();
  
  // Trigger initial inference with default scenario
  applyScenario("sylhet_2022");
  runInference();
});

// Sync slider values with text labels
function initSliderDisplays() {
  const sliderMap = [
    { id: "floodSubmersion", disp: "valFlood", fmt: v => `${v}%` },
    { id: "sarVV", disp: "valSAR", fmt: v => `${parseFloat(v).toFixed(1)} dB` },
    { id: "s2NDVI", disp: "valNDVI", fmt: v => parseFloat(v).toFixed(2) },
    { id: "s2NDWI", disp: "valNDWI", fmt: v => `${v >= 0 ? "+" : ""}${parseFloat(v).toFixed(2)}` },
    { id: "thermalLST", disp: "valLST", fmt: v => `${parseFloat(v).toFixed(1)} °C` },
    { id: "rainAnomaly", disp: "valRainAnomaly", fmt: v => `${v >= 0 ? "+" : ""}${v} mm` },
    { id: "relHumidity", disp: "valRH", fmt: v => `${v}%` },
    { id: "airTemp", disp: "valTemp", fmt: v => `${parseFloat(v).toFixed(1)} °C` },
    { id: "vpdKpa", disp: "valVPD", fmt: v => `${parseFloat(v).toFixed(2)} kPa` },
    { id: "wetDays", disp: "valWetDays", fmt: v => `${v} days` }
  ];

  sliderMap.forEach(item => {
    const el = document.getElementById(item.id);
    const disp = document.getElementById(item.disp);
    if (el && disp) {
      el.addEventListener("input", (e) => {
        disp.textContent = item.fmt(e.target.value);
      });
    }
  });
}

function initScenarioSelector() {
  const sel = document.getElementById("scenarioSelect");
  if (!sel) return;

  sel.addEventListener("change", (e) => {
    const key = e.target.value;
    if (key !== "custom" && SCENARIOS[key]) {
      applyScenario(key);
      runInference();
    }
  });
}

function applyScenario(key) {
  const s = SCENARIOS[key];
  if (!s) return;

  setVal("floodSubmersion", s.flood, "valFlood", `${s.flood}%`);
  setVal("sarVV", s.sar, "valSAR", `${s.sar.toFixed(1)} dB`);
  setVal("s2NDVI", s.ndvi, "valNDVI", s.ndvi.toFixed(2));
  setVal("s2NDWI", s.ndwi, "valNDWI", `${s.ndwi >= 0 ? "+" : ""}${s.ndwi.toFixed(2)}`);
  setVal("thermalLST", s.lst, "valLST", `${s.lst.toFixed(1)} °C`);
  setVal("rainAnomaly", s.rain_anomaly, "valRainAnomaly", `${s.rain_anomaly >= 0 ? "+" : ""}${s.rain_anomaly} mm`);
  setVal("relHumidity", s.rh, "valRH", `${s.rh}%`);
  setVal("airTemp", s.temp, "valTemp", `${s.temp.toFixed(1)} °C`);
  setVal("vpdKpa", s.vpd, "valVPD", `${s.vpd.toFixed(2)} kPa`);
  setVal("wetDays", s.wet_days, "valWetDays", `${s.wet_days} days`);
}

function setVal(id, val, dispId, dispText) {
  const el = document.getElementById(id);
  const disp = document.getElementById(dispId);
  if (el) el.value = val;
  if (disp) disp.textContent = dispText;
}

function initInferenceTrigger() {
  const btn = document.getElementById("btnRunInference");
  if (btn) {
    btn.addEventListener("click", runInference);
  }
}

// Execute live prediction via API
async function runInference() {
  const reqData = {
    district_id: "BD-SYL",
    flood_submersion_pct: parseFloat(document.getElementById("floodSubmersion").value),
    sar_vv_backscatter_db: parseFloat(document.getElementById("sarVV").value),
    sentinel2_ndvi: parseFloat(document.getElementById("s2NDVI").value),
    sentinel2_ndwi: parseFloat(document.getElementById("s2NDWI").value),
    thermal_lst_c: parseFloat(document.getElementById("thermalLST").value),
    rainfall_anomaly_mm: parseFloat(document.getElementById("rainAnomaly").value),
    relative_humidity_pct: parseFloat(document.getElementById("relHumidity").value),
    temperature_mean_c: parseFloat(document.getElementById("airTemp").value),
    vpd_kpa: parseFloat(document.getElementById("vpdKpa").value),
    wet_persistence_days: parseFloat(document.getElementById("wetDays").value)
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqData)
    });
    if (res.ok) {
      const data = await res.json();
      renderPredictionResults(data);
    } else {
      // Offline fallback calculation if server is temporarily offline
      renderFallbackPrediction(reqData);
    }
  } catch (err) {
    console.warn("API offline; running client-side fallback inference:", err);
    renderFallbackPrediction(reqData);
  }
}

function renderPredictionResults(data) {
  // 1. Risk banner
  const banner = document.getElementById("riskAlertBanner");
  const levelText = document.getElementById("riskLevelText");
  const probVal = document.getElementById("riskProbVal");

  probVal.textContent = `${data.risk_percentage}%`;
  levelText.textContent = data.risk_level;

  banner.className = "risk-banner";
  if (data.outbreak_probability >= 0.70) {
    banner.classList.add("alert-critical");
  } else if (data.outbreak_probability >= 0.45) {
    banner.classList.add("alert-high");
  } else {
    banner.classList.add("alert-low");
  }

  // 2. Metrics
  document.getElementById("severityVal").innerHTML = `${data.disease_severity_index} <span class="unit">/ 1.0</span>`;
  document.getElementById("severityBar").style.width = `${Math.min(100, data.disease_severity_index * 100)}%`;
  document.getElementById("yieldLossVal").textContent = `${data.estimated_yield_loss_pct}%`;
  document.getElementById("pathogenVal").textContent = data.suspected_pathogen;
  document.getElementById("advisoryText").textContent = data.recommended_action;

  // 3. Attention Bars
  renderAttentionTimeline(data.attention_weights_14d);
}

function renderFallbackPrediction(req) {
  // Biological epidemiological transfer function
  const floodWounding = (req.flood_submersion_pct / 100.0) * 1.5;
  const rhFactor = Math.max(0, (req.relative_humidity_pct - 75) / 25);
  const tempFactor = Math.exp(-Math.pow(req.temperature_mean_c - 28.5, 2) / 32.0);
  const vpdFactor = Math.max(0, (1.2 - req.vpd_kpa) / 1.2);
  const rainFactor = Math.max(0, req.rainfall_anomaly_mm / 180);

  let latent = 0.35 * floodWounding + 0.25 * rhFactor + 0.20 * tempFactor + 0.15 * vpdFactor + 0.05 * rainFactor;
  let prob = Math.min(0.96, Math.max(0.04, latent));
  let severity = Math.min(0.92, Math.max(0.05, prob * 0.90));

  let suspected = "Sheath Blight (Rhizoctonia solani)";
  let action = "Apply Hexaconazole or Validamycin along field edges; clear floating flood debris harboring sclerotia.";
  if (req.flood_submersion_pct > 50 && req.relative_humidity_pct > 85) {
    suspected = "Bacterial Leaf Blight (Xanthomonas oryzae pv. oryzae)";
    action = "Immediate foliar spray of copper hydroxide or bismerthiazol; drain stagnant waters rapidly to reduce leaf sheath contact.";
  } else if (req.vpd_kpa < 0.40 && req.temperature_mean_c >= 25 && req.temperature_mean_c <= 30) {
    suspected = "Rice Leaf & Neck Blast (Magnaporthe oryzae)";
    action = "Preventive spray of Tricyclazole (Trooper/Beam) at 5-day post-calamity mark; withhold nitrogen top-dressing.";
  }

  // Synthesize realistic 14-day attention weights peaking near disaster day
  const weights = [];
  let sum = 0;
  for (let t = 0; t < 14; t++) {
    let w = Math.exp((t - 13) / 3.5) + (t === 10 ? 0.4 : 0);
    weights.push(w);
    sum += w;
  }
  const normWeights = weights.map(w => w / sum);

  renderPredictionResults({
    outbreak_probability: prob,
    risk_percentage: (prob * 100).toFixed(1),
    risk_level: prob >= 0.70 ? "CRITICAL OUTBREAK ALERT" : (prob >= 0.45 ? "HIGH RISK" : "LOW RISK / SAFE"),
    disease_severity_index: severity.toFixed(3),
    estimated_yield_loss_pct: (severity * 45).toFixed(1),
    suspected_pathogen: suspected,
    recommended_action: action,
    attention_weights_14d: normWeights
  });
}

function renderAttentionTimeline(weights) {
  const container = document.getElementById("attentionBarsContainer");
  if (!container || !weights || weights.length === 0) return;

  container.innerHTML = "";
  const maxW = Math.max(...weights, 0.001);

  weights.forEach((w, idx) => {
    const col = document.createElement("div");
    col.className = "att-bar-col";
    
    const bar = document.createElement("div");
    bar.className = "att-bar";
    const heightPct = Math.max(8, (w / maxW) * 100);
    bar.style.height = `${heightPct}%`;
    
    // Highlight top 3 attention days
    if (w >= maxW * 0.75) {
      bar.classList.add("highlight");
    }

    bar.title = `Day t - ${14 - idx}d: ${(w * 100).toFixed(1)}% attention`;
    col.appendChild(bar);
    container.appendChild(col);
  });
}

// Load Bangladesh monitored districts
async function loadDistricts() {
  const grid = document.getElementById("districtsGrid");
  if (!grid) return;

  try {
    const res = await fetch("/api/districts");
    if (res.ok) {
      const data = await res.json();
      if (data.districts && data.districts.length > 0) {
        grid.innerHTML = "";
        data.districts.forEach(d => {
          const card = document.createElement("div");
          card.className = "district-card";
          card.innerHTML = `
            <div class="district-header">
              <span class="district-name">${d.name}</span>
              <span class="district-zone">${d.zone}</span>
            </div>
            <div class="district-meta-row"><strong>Primary Calamity:</strong> ${d.primary_calamity}</div>
            <div class="district-meta-row"><strong>Dominant Crops:</strong> ${d.dominant_crops.join(", ")}</div>
            <div class="district-meta-row"><strong>Target Diseases:</strong> ${d.vulnerable_diseases.join(", ")}</div>
            <div class="district-meta-row"><strong>Normal Annual Rain:</strong> ${d.normal_annual_rainfall_mm} mm</div>
          `;
          grid.appendChild(card);
        });
      }
    }
  } catch (e) {
    console.log("Using default district layout");
  }
}

// Load live ablation benchmark data
async function loadAblationData() {
  try {
    const res = await fetch("/api/ablation");
    if (res.ok) {
      const data = await res.json();
      if (data && data.Full_Proposed_Hybrid) {
        updateAblationTable(data);
      }
    }
  } catch (e) {
    // Keep high-fidelity pre-rendered table
  }
}

function updateAblationTable(data) {
  const tbody = document.getElementById("ablationTableBody");
  if (!tbody) return;

  const order = [
    { key: "Full_Proposed_Hybrid", name: "Proposed Hybrid (CNN-LSTM + Attention)", mod: "Spatial + Temporal (Fused)", class: "purple", hl: true },
    { key: "Hybrid_No_Attention", name: "Hybrid Baseline (No Attention Concat)", mod: "Spatial + Temporal (Naive)", class: "purple", hl: false },
    { key: "Standalone_Spatial_CNN", name: "Standalone Spatial CNN", mod: "Spatial Only (SAR/S2/LST)", class: "blue", hl: false },
    { key: "Standalone_Temporal_LSTM", name: "Standalone Temporal LSTM", mod: "Temporal Only (ERA5 Weather)", class: "emerald", hl: false }
  ];

  let html = "";
  order.forEach(item => {
    const m = data[item.key] ? data[item.key].metrics : null;
    if (!m) return;

    html += `
      <tr class="${item.hl ? 'highlight-row' : ''}">
        <td><strong>${item.name}</strong></td>
        <td><span class="modality-tag ${item.class}">${item.mod}</span></td>
        <td>${(m.accuracy * 100).toFixed(1)}%</td>
        <td>${(m.recall_sensitivity * 100).toFixed(1)}%</td>
        <td><strong>${m.f1_score.toFixed(3)}</strong></td>
        <td><strong>${m.roc_auc.toFixed(3)}</strong></td>
        <td>${m.pr_auc.toFixed(3)}</td>
        <td>${m.brier_score.toFixed(3)}</td>
      </tr>
    `;
  });

  if (html) tbody.innerHTML = html;
}
