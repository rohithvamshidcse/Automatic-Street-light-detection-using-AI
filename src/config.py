"""Shared configuration constants for the AI street light simulation."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
ASSETS_DIR = ROOT_DIR / "assets"
DOCS_DIR = ROOT_DIR / "docs"

# Road corridor geometry
NUM_POLES = 6
ROAD_LENGTH_M = 120.0
POLE_SPACING_M = ROAD_LENGTH_M / NUM_POLES  # 20 m spacing
POLE_POSITIONS_M = [(i + 0.5) * POLE_SPACING_M for i in range(NUM_POLES)]

# Street light electrical specs (typical smart LED luminaire)
RATED_POWER_W = 120.0
DIM_LEVELS = (0.0, 0.35, 0.70, 1.0)
CLASS_NAMES = ("OFF", "DIM", "MEDIUM", "BRIGHT")
CLASS_COLORS = {
    "OFF": "#64748b",
    "DIM": "#38bdf8",
    "MEDIUM": "#fbbf24",
    "BRIGHT": "#f97316",
}

# Tariff & sustainability conversion factors (India baseline + USD equivalent)
ELECTRICITY_RATE_INR_PER_KWH = 8.50
ELECTRICITY_RATE_USD_PER_KWH = 0.10
CO2_KG_PER_KWH = 0.71  # Approximate grid emission factor (kg CO2 / kWh)

# Feature names expected by the MLP neural network
FEATURE_NAMES = (
    "ambient_lux_norm",     # Normalized ambient light [0, 1] (0 = pitch dark, 1 = bright noon)
    "time_sin",             # Cyclic hour encoding sin(2*pi*hour/24)
    "time_cos",             # Cyclic hour encoding cos(2*pi*hour/24)
    "weather_severity",     # 0.0 clear, 0.35 cloudy, 0.65 rain, 0.90 fog
    "vehicle_count_local",  # Normalized vehicle count near this pole [0, 1]
    "pedestrian_nearby",    # 1.0 if pedestrian detected near pole, else 0.0
    "approaching_traffic",  # Traffic lookahead from adjacent poles [0, 1]
    "neighbor_light_level", # Average active dim ratio of adjacent healthy poles [0, 1]
    "neighbor_fault_flag",  # 1.0 if an adjacent pole is detected FAULTY (boost safety!)
)

WEATHER_PROFILES = {
    "clear": {"severity": 0.0, "lux_factor": 1.0, "haze": 0.05},
    "cloudy": {"severity": 0.35, "lux_factor": 0.62, "haze": 0.18},
    "rain": {"severity": 0.65, "lux_factor": 0.38, "haze": 0.35},
    "fog": {"severity": 0.90, "lux_factor": 0.25, "haze": 0.62},
}

# Baseline rule thresholds
LDR_LUX_THRESHOLD = 25.0  # Typical dusk LDR relay trigger
TIMER_ON_HOUR = 18.0
TIMER_OFF_HOUR = 6.0

# Camera frame dimensions for synthetic CV pipeline
FRAME_WIDTH = 720
FRAME_HEIGHT = 280
