# Project Report Summary: AI-Based Automatic Street Light Detection and Smart Adaptive Control (Software Simulation)

**Repository:** `rohithvamshidcse/Automatic-Street-light-detection-using-AI`  
**Live Interactive Simulator:** https://rohithvamshidcse.github.io/Automatic-Street-light-detection-using-AI/  
**Simulation Scope:** 100% Software Simulation (Zero Physical Hardware Required)  
**Author:** `rohithvamshidcse`  
**License:** MIT  

---

## 1. Project Title

**AI-Based Automatic Street Light Detection, Fault Monitoring, and Smart Adaptive Control System (Full Software Simulation)**

---

## 2. Abstract

Conventional municipal street lighting operates either continuously or on rigid timer/Light Dependent Resistor (LDR) relays that switch lamps to 100% power regardless of traffic flow, pedestrian presence, or weather visibility. This wastes substantial electrical energy during empty late-night hours while failing to react to bad-weather darkness or undetected luminaire failures.

This project presents a **100% software-simulated Artificial Intelligence (AI) and Computer Vision (CV) street lighting control system** for a 120-meter urban arterial corridor equipped with 6 smart LED poles (120 W rated power each). Every component—physics-based ambient light modeling, multi-weather traffic simulation, synthetic 720×280 RGB camera rendering, pixel-level CV detection, a **from-scratch 3-layer Multi-Layer Perceptron (MLP)** neural network (`9 → 24 → 16 → 4`, 708 parameters) trained with the Adam optimizer, 24-hour closed-loop benchmarking, publication-grade charting, and an interactive HTML5 Canvas web dashboard—is implemented purely in software with Python (using only Pillow for image generation) and client-side JavaScript.

On 1,204 held-out test samples, the trained neural controller achieves **97.76% accuracy** and **97.07% macro F1-score** (versus a 42.03% majority-class baseline). The pixel-level CV pipeline achieves **100.0% lamp ON/OFF detection accuracy** and a **1.0000 F1-score** for automated fault diagnosis (`BULB_OUT`, `LOW_OUTPUT`, `STUCK_ON`). Across a shared 24-hour mixed-weather benchmark with an injected lamp failure, the AI controller reduces daily energy consumption from **16.800 kWh** (Always-ON) and **8.160 kWh** (Fixed Timer) down to **3.173 kWh/day**—delivering **81.11% energy savings vs. Always-ON**, **61.12% vs. Fixed Timer**, and **62.23% vs. LDR Relay**, while maintaining **95.35% road-user safety coverage**.

---

## 3. Problem Statement

Municipal street lighting accounts for a major share of urban electricity expenditure and grid carbon emissions. Existing control methods suffer from four critical limitations:

1. **Lack of Demand-Aware Dimming:** Fixed timers (e.g., 18:00–06:00) and simple LDR dusk-to-dawn relays operate only in binary ON (100%) / OFF (0%) states, keeping entire empty streets at full brightness after midnight when zero vehicles or pedestrians are present.
2. **Weather & Twilight Blindness:** Fixed schedules cannot turn lights on during daytime fog or heavy overcast storms, while threshold-only LDR sensors react slowly and ignore traffic and pedestrian risk.
3. **No Automated Fault Verification:** Burned-out lamps (`BULB_OUT`), degraded drivers (`LOW_OUTPUT`), or welded relays (`STUCK_ON`) often remain unnoticed until manual inspection or citizen complaints, creating dark hazard zones.
4. **Hardware Cost Barriers for Prototyping:** Building and testing intelligent lighting controllers traditionally requires physical microcontrollers, PWM dimmers, lux sensors, cameras, and power meters, slowing algorithmic iteration and classroom/portfolio demonstration.

---

## 4. Objectives

1. **Develop an end-to-end software simulator** that models realistic 24-hour solar illuminance, weather profiles (`clear`, `cloudy`, `rain`, `fog`), bidirectional multi-class traffic (`car`, `truck`, `bike`), sidewalk pedestrians, and hardware luminaire faults without physical sensors.
2. **Build and train an AI neural network from scratch** in pure Python (without TensorFlow, PyTorch, or scikit-learn) to classify optimal per-pole dimming levels (`OFF` 0%, `DIM` 35%, `MEDIUM` 70%, `BRIGHT` 100%) from 9 environmental, temporal, traffic, and neighbor-state features.
3. **Implement a pixel-level Computer Vision detection module** that analyzes rendered roadside camera frames to verify actual emitted lamp brightness, detect vehicles and pedestrians, estimate atmospheric haze, and automatically diagnose lamp faults.
4. **Enforce an energy-first, pedestrian-safe control policy** where empty streets stay `OFF` (clear night) or `DIM` (rain/fog/approaching traffic/fault standby), pedestrians trigger `MEDIUM` (dusk) or `BRIGHT` (night) lighting, and healthy neighboring poles boost brightness when an adjacent bulb fails.
5. **Quantitatively benchmark the AI controller** against three traditional baselines (`Always-ON`, `Fixed Timer`, `Rule-Based LDR`) on identical 24-hour traces for energy (kWh), cost (₹/USD), CO₂ emissions (kg), and safety coverage (%).
6. **Deliver an interactive web-based live simulator and automated CI pipeline** by exporting the exact trained MLP weights into a zero-backend HTML5 Canvas dashboard deployed via GitHub Pages and verified with unit tests.

---

## 5. System Architecture

The system operates as a **closed-loop cyber-physical software simulation**. At each time step, the environment engine updates road users, weather, and faults; the synthetic camera renders an RGB frame; the CV engine extracts road-user detections and optical lamp health; and the MLP neural controller computes per-pole dimming commands that immediately feed back into the next frame.

```mermaid
flowchart LR
    ENV["1. Environment & Traffic Engine<br/>(Solar Lux, Weather, Vehicles, Pedestrians, Faults)"] --> REN["2. Synthetic RGB Camera Renderer<br/>(720×280 Pillow Frame)"]
    REN --> CV["3. Computer Vision Detector<br/>(Sky Lux/Haze, Lamp ROI Contrast,<br/>Background Subtraction)"]
    CV --> FAULT["4. Fault Classifier<br/>(Commanded PWM vs Optical Output:<br/>HEALTHY / BULB_OUT / LOW_OUTPUT / STUCK_ON)"]
    CV --> FEAT["5. 9-Feature Sensor Vector<br/>(Lux, sin/cos Time, Weather, Veh, Ped,<br/>Approach, Neighbor Light, Neighbor Fault)"]
    FAULT --> FEAT
    FEAT --> MLP["6. From-Scratch MLP Neural Network<br/>(Z-Score Scaler -> 9 -> 24 -> 16 -> 4 Softmax)"]
    MLP --> CMD["7. Adaptive Dimming Actuation<br/>(OFF 0% | DIM 35% | MEDIUM 70% | BRIGHT 100%)"]
    CMD --> ENV
```

### Key Architectural Design Decisions
* **Zero External ML Dependencies:** Implementing matrix forward passes, backpropagation, He initialization, L2 regularization, and Adam optimization directly in Python guarantees portability, deterministic execution, and transparent JSON weight export to browser JavaScript.
* **Shared-Trace Fair Benchmarking:** All four controllers run on the exact same pre-generated 1,440-minute traffic, pedestrian, weather, and fault sequence (`seed=123`), eliminating random variance from comparative energy/safety metrics.
* **Exact Python–Browser Parity:** [`src/web_export.py`](src/web_export.py) injects `models/model_weights.json` and `results/benchmark_summary.json` directly into `docs/index.html`, ensuring the live browser simulator executes the identical neural network weights and z-score scaler evaluated in Python.

---

## 6. Tech Stack

| Layer | Technologies & Tools Used | Purpose |
| --- | --- | --- |
| **Core Language** | Python 3.12 (Standard Library: `math`, `random`, `json`, `csv`, `argparse`, `dataclasses`, `pathlib`, `re`) | Dataset physics, MLP neural network, 24h closed-loop simulation, CLI orchestration |
| **Image Processing & Rendering** | Pillow (`PIL >= 10.0.0`) | Synthetic 720×280 RGB camera rendering, pixel-level CV luminance analysis, 2× supersampled charts, annotated frames, animated GIF |
| **Machine Learning** | Custom Pure-Python MLP (`StreetLightMLP` + `StandardScaler`) | 4-class dimming inference, He init, ReLU, Softmax cross-entropy, L2 decay, Adam optimizer, early stopping |
| **Frontend / Live UI** | HTML5 Canvas, Vanilla JavaScript (ES6+), CSS3 (`docs/index.html`); Tailwind CSS (in-app artifact) | 60 FPS interactive corridor simulation, live client-side MLP inference, Neural Network Inspector, fault injection |
| **Data & Serialization** | JSON (`model_weights.json`, `metrics.json`, `benchmark_summary.json`), CSV (`simulation_log.csv`) | Model persistence, evaluation metrics logging, time-series telemetry export |
| **Testing & CI/CD** | Python `unittest`, GitHub Actions (`.github/workflows/ci.yml`), GitHub Pages (`/docs`) | Automated 10-case test suite on push/PR and static site hosting |

---

## 7. Folder Structure

```text
Automatic-Street-light-detection-using-AI/
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions CI workflow (Python 3.12 + unittest)
├── assets/
│   ├── chart_24h_timeline.png        # 24-hour corridor power, ambient lux & traffic load plot
│   ├── chart_confusion_matrix.png    # Test set confusion matrix + per-class F1 breakdown
│   ├── chart_energy_benchmark.png    # Daily kWh bar comparison + annual cost/CO2 savings KPIs
│   ├── chart_training_curves.png     # Loss and accuracy curves across training epochs
│   ├── demo_simulation.gif           # 44-frame animated dusk->night->rain->fog/fault->dawn GIF
│   ├── scene_day_clear.png           # Annotated CV snapshot: clear noon (all poles OFF)
│   ├── scene_dusk_rain.png           # Annotated CV snapshot: dusk + rain adaptive lighting
│   ├── scene_fault_detection.png     # Annotated CV snapshot: fog + Pole 3 BULB_OUT + boost
│   └── scene_night_ai_active.png     # Annotated CV snapshot: night traffic local brightening
├── docs/
│   └── index.html                    # Standalone interactive HTML5 Canvas live simulator (GitHub Pages)
├── models/
│   └── model_weights.json            # Exported MLP weights, biases, architecture & z-score scaler
├── results/
│   ├── benchmark_summary.json        # Controller energy/cost/CO2/safety & CV fault metrics
│   ├── metrics.json                  # Dataset distribution, training history & test evaluation
│   └── simulation_log.csv            # 24-hour simulation log sampled every 5 minutes (288 rows)
├── src/
│   ├── __init__.py                   # Package initializer
│   ├── config.py                     # Corridor geometry, electrical specs, tariffs & constants
│   ├── dataset.py                    # Ambient lux physics, policy oracle & noisy synthetic dataset
│   ├── ai_controller.py              # From-scratch MLP, StandardScaler, Adam trainer & evaluator
│   ├── vision_detector.py            # Synthetic RGB renderer, pixel CV analyzer & HUD annotator
│   ├── simulator.py                  # 24-hour closed-loop traffic trace & controller benchmarking
│   ├── visualization.py              # 2x supersampled PNG charts, snapshots & animated GIF builder
│   └── web_export.py                 # Syncs trained weights & benchmark JSON into docs/index.html
├── tests/
│   └── test_project.py               # 10 unit tests covering dataset, MLP, CV faults & simulator
├── LICENSE                           # MIT License
├── main.py                           # CLI entry point (--all, --train, --simulate, --visuals)
├── PROJECT_SUMMARY.md                # Formal project report documentation (this file)
├── README.md                         # Project overview, metrics & quickstart guide
└── requirements.txt                  # Minimal dependency specification (Pillow>=10.0.0)
```

---

## 8. Module-by-Module Explanation of Key Files and Algorithms

### 8.1 `src/config.py` — Physical & Economic Configuration
Defines all corridor and luminaire constants:
* **Road Corridor:** 6 poles spaced evenly at 20 m across a 120 m arterial road (`POLE_POSITIONS_M = [10, 30, 50, 70, 90, 110]`).
* **LED Luminaire Specs:** 120 W rated power per pole (`720 W` corridor max) with 4 discrete dimming levels: `OFF (0.0)`, `DIM (0.35 / 42 W)`, `MEDIUM (0.70 / 84 W)`, and `BRIGHT (1.0 / 120 W)`.
* **Tariff & Sustainability Constants:** ₹8.50/kWh (`$0.10/kWh`) electricity rate and `0.71 kg CO2/kWh` grid emission factor.
* **Weather Profiles:** `clear` (severity `0.00`, lux factor `1.00`), `cloudy` (`0.35`, `0.62`), `rain` (`0.65`, `0.38`), and `fog` (`0.90`, `0.25`).
* **Baseline Thresholds:** Timer ON `18:00–06:00`; LDR relay threshold `25.0 lx`.

### 8.2 `src/dataset.py` — Ambient Lux Physics & Synthetic Dataset Generation
* **Solar Illuminance Model (`compute_ambient_lux`):** Models natural daylight using solar elevation angle $\theta = \pi(\text{hour} - 6.0)/12.5$, yielding ~992 lx at clear solar noon, smooth exponential twilight decay at dusk/dawn, and ~0.6 lx clear night ambient light, scaled by weather transmittance.
* **Logarithmic Light Compression (`normalize_lux`):** Maps `[0.4, 1000.0]` lx into `[0, 1]` via base-10 log compression to match human/camera luminance sensitivity:
  $$\text{lux}_{\text{norm}} = \frac{\log_{10}(\text{clamp}(\text{lux}, 0.4, 1000)) - \log_{10}(0.4)}{\log_{10}(1000) - \log_{10}(0.4)}$$
* **Cyclic Temporal Encoding & Feature Vector (`build_feature_vector`):** Encodes time continuously as $(\sin(2\pi h/24), \cos(2\pi h/24))$ to eliminate midnight wrap-around discontinuities, forming the 9-element feature vector.
* **Control Policy (`oracle_lighting_class`):** Labels training samples with an energy-first, pedestrian-safe hierarchy:
  * **Daylight:** `OFF` (unless dense daytime fog with road users present → `MEDIUM`).
  * **Empty Street (Night/Dusk, 0 vehicles & 0 pedestrians):** `OFF` when clear and calm; `DIM` standby if severe weather (`≥ 0.55`), approaching traffic (`> 0.20`), or adjacent pole fault is active (never `MEDIUM` or `BRIGHT`).
  * **Pedestrian Present:** `MEDIUM` during twilight (`lux ≥ 16` clear), `BRIGHT` at night (`lux < 16`) or in poor weather / fault conditions.
  * **Vehicles Present:** `MEDIUM` in light clear traffic; `BRIGHT` in dense traffic (`vehicle_local ≥ 0.50`), heavy weather, or adjacent fault compensation.
* **Dataset Noise & Splitting:** `generate_synthetic_dataset(6000)` injects realistic Gaussian measurement jitter (`±6%` lux, `±0.03–0.04` severity/approaching/neighbor) while preserving clean ground-truth labels, then applies a stratified 60/20/20 split (`stratified_split`).

### 8.3 `src/ai_controller.py` — From-Scratch MLP Neural Network
* **Network Topology (`StreetLightMLP`):** 3-layer dense network with architecture `9 → 24 → 16 → 4`:
  * Layer 1 (`9 → 24`): $9 \times 24 + 24 = 240$ parameters (ReLU)
  * Layer 2 (`24 → 16`): $24 \times 16 + 16 = 400$ parameters (ReLU)
  * Output Layer (`16 → 4`): $16 \times 4 + 4 = 68$ parameters (Softmax)
  * **Total Trainable Parameters:** **708** (lightweight enough to run in microseconds on microcontrollers or browser JS).
* **Initialization & Normalization:** Uses He normal initialization ($\mathcal{N}(0, 2/\text{fan\_in})$) for ReLU stability and z-score standardization ($\hat{x}_j = (x_j - \mu_j)/\sigma_j$) fitted solely on the training fold.
* **Optimization Algorithm:** Mini-batch **Adam** (`batch_size=48`, initial `lr=0.008` with cosine decay floor `0.2×`, L2 weight decay `1e-4`), cross-entropy loss $L = -\frac{1}{N}\sum \log p_{y_i} + \frac{\lambda}{2N}\|W\|_2^2$, and early stopping (`patience=12` epochs) monitoring validation loss.

### 8.4 `src/vision_detector.py` — Synthetic Camera & Computer Vision Pipeline
* **Frame Synthesis (`render_road_frame`):** Renders a 720×280 RGB scene with dynamic solar sky gradients, twilight color shifts, stars/moon/sun, urban building silhouettes with lit night windows, additive warm LED light cones and ground ellipses proportional to each lamp's physical output (after fault degradation), animated pedestrians, multi-class vehicles (`car`, `truck`, `bike`) with headlight beams and red taillights, plus rain streaks and alpha-blended fog layers.
* **CV Analysis (`analyze_frame`):**
  1. **Sky Luminance & Haze Estimation:** Samples upper-sky pixels (`y ∈ [12, 0.28H]`) to compute mean ambient luminance and luminance standard deviation ($\text{haze} = \text{clamp}(1 - \sigma_{\text{sky}}/28, 0, 1)$).
  2. **Vehicle & Pedestrian Detection:** Uses static-camera RGB foreground background subtraction (`|ΔR| + |ΔG| + |ΔB|` with saturation gating to reject translucent headlight beam glare) plus a single-frame taillight crimson (`R > 155, R - G > 80, R - B > 80`) and body-saturation fallback, grouping horizontal column runs into bounding boxes mapped to nearest pole zones.
  3. **Lamp ROI Ring-Contrast & Fog Inversion:** For each pole $i$, measures inner LED emitter luminance $\bar{L}_{\text{center}}$ (`18×6 px` ROI) and flanking sky reference luminance $\bar{L}_{\text{ring}}$ (left & right patches). Under fog (`alpha = 78/255`), applies transmission inversion $1/(1 - \alpha_{\text{fog}})$ to recover true optical output $\hat{y}_{\text{out}} \in [0, 1]$ and classifies `OFF` (`<0.14`), `DIM` (`<0.52`), `MEDIUM` (`<0.82`), or `BRIGHT` (`≥0.82`).
  4. **Fault Diagnosis (`detect_fault`):**
     * `BULB_OUT`: Commanded `≥ 0.30` while CV-detected output `< 0.13`
     * `LOW_OUTPUT`: Commanded `≥ 0.65` while CV-detected output `< 0.44`
     * `STUCK_ON`: Commanded `≤ 0.05` while CV-detected output `> 0.50`
     * `HEALTHY`: Otherwise nominal.
* **HUD Annotation (`annotate_frame`):** Draws telemetry header, vehicle/pedestrian boxes, color-coded pole ROI reticles, and commanded (white tick) vs. detected (filled bar) power meters.

### 8.5 `src/simulator.py` — 24-Hour Closed-Loop Simulation & Benchmarking
* **Shared Trace Generator (`generate_traffic_trace`):** Simulates 1,440 1-minute steps over a full day using bimodal morning (`08:30`) and evening (`18:30`) Gaussian rush-hour arrival probabilities, pedestrian activity curves, and four weather regimes (`fog` 04:30–07:00, `cloudy` 15:00–17:00, `rain` 19:30–21:30, `clear` otherwise).
* **Controller Comparison (`simulate_controller`):** Runs `always_on`, `timer`, `ldr_rule`, and `ai_mlp` across identical traffic/weather/fault conditions (including a Pole 3 `BULB_OUT` fault from `20:00` to `24:00`). Computes daily/annual kWh, ₹/USD cost, CO₂ emissions, average watts, and **safety coverage** (percentage of active road-user dark intervals meeting minimum required luminance, accounting for 45% neighbor spill compensation during a `BULB_OUT` fault).
* **CV Benchmark (`evaluate_cv_fault_detection`):** Evaluates 10 diverse synthetic frames (60 pole observations across day, dusk, night, rain, fog, and all 3 fault modes) for lamp state accuracy and fault detection Precision, Recall, and F1.

### 8.6 `src/visualization.py`, `src/web_export.py`, and `main.py`
* **`src/visualization.py`:** Renders 2× Lanczos-supersampled dark-theme charts (`chart_training_curves.png`, `chart_confusion_matrix.png`, `chart_energy_benchmark.png`, `chart_24h_timeline.png`), 4 scene snapshots, and a 44-frame adaptive-palette `demo_simulation.gif`.
* **`src/web_export.py`:** Embeds updated `models/model_weights.json` and `results/benchmark_summary.json` into `docs/index.html` using marker substitution (`/*__MODEL_START__*/.../*__MODEL_END__*/`).
* **`main.py`:** Unified CLI entry point running training, simulation, visual generation, and web weight synchronization sequentially.

### 8.7 `docs/index.html` — Interactive Frontend Web Dashboard
A self-contained single-file web application running live in browsers (and hosted on GitHub Pages) featuring:
* **Client-Side Neural Inference (`mlpPredictProba`):** Executes exact z-score scaling and 3-layer MLP forward passes in JavaScript at 60 FPS inside a `requestAnimationFrame` loop.
* **Interactive HTML5 Canvas Corridor (`drawScene`):** Real-time sky/solar transitions, rain/fog shaders, animated cars/trucks/bikes and pedestrians, adaptive illumination cones, CV bounding boxes, and click-on-pole fault cycling.
* **Control Suite & Quick Scenarios:** Mode switcher (`AI Adaptive`, `Rule-Based LDR`, `Fixed Timer`, `Always ON`), Time of Day slider + 5 presets + `Auto Clock`, `Traffic Flow` slider (immediately trims excess vehicles), `Weather` selectors, `Pedestrians` toggle, one-click **`Empty Street (OFF/DIM)`** and **`Person Walking (BRIGHT)`** presets, `CV Overlay` toggle, speed selector (`0.5×`, `1×`, `2.5×`), and per-pole fault injection buttons (`P1`–`P6`, `Reset All`).
* **Live Neural Network Inspector & Telemetry:** 5 live KPI cards, Softmax probability bars for any selected pole, CV-detected vs. commanded percentage readout, all 9 real-time normalized input feature chips, and the embedded 24-hour Python benchmark table.

---

## 9. Inputs and Outputs

| Component | Inputs | Outputs |
| --- | --- | --- |
| **CLI Pipeline (`main.py`)** | Flags: `--all`, `--train`, `--simulate`, `--visuals`, `--samples` (6000), `--epochs` (55), `--seed` (42) | Trained weights (`models/model_weights.json`), metrics (`results/metrics.json`, `results/benchmark_summary.json`, `results/simulation_log.csv`), 9 visual assets (`assets/`), updated `docs/index.html` |
| **MLP Neural Controller** | 9-float normalized vector: `[ambient_lux_norm, time_sin, time_cos, weather_severity, vehicle_count_local, pedestrian_nearby, approaching_traffic, neighbor_light_level, neighbor_fault_flag]` | 4-class Softmax probability vector `[P(OFF), P(DIM), P(MEDIUM), P(BRIGHT)]` and selected dimming ratio `{0.0, 0.35, 0.70, 1.0}` |
| **CV Vision Detector** | Synthetic 720×280 RGB `Image`, commanded dim levels `[float × 6]`, optional background `Image` | `FrameDetectionReport`: estimated sky ambient luminance & haze, vehicle/pedestrian bounding boxes, per-pole estimated output `[0..1]`, visual class, confidence, and fault status (`HEALTHY`, `BULB_OUT`, `LOW_OUTPUT`, `STUCK_ON`) |
| **24h Benchmark Simulator** | 1,440-minute traffic/weather trace, controller type, rated power (`120 W`), fault schedule (`Pole 3 BULB_OUT`, 20:00–24:00) | Per-controller `daily_kwh`, `annual_kwh`, `annual_cost_inr`, `annual_cost_usd`, `annual_co2_kg`, `safety_coverage_pct`, relative savings `%`, and 5-minute CSV telemetry log |
| **Web Frontend (`docs/index.html`)** | User interactions (sliders, weather buttons, scenario presets, canvas pole clicks) + embedded JSON model/benchmark | Real-time 60 FPS animated road scene, KPI cards, live Softmax probability bars, 9 feature chips, fault alerts, and benchmark comparison table |

---

## 10. Testing and Verified Results

### 10.1 Automated Unit Testing & Continuous Integration
All **10 unit tests** in `tests/test_project.py` pass (`python3 -m unittest discover -s tests -v`, execution time `0.338s`) locally and on every push via GitHub Actions (`.github/workflows/ci.yml` on Ubuntu + Python 3.12):

| Test Suite | Test Method | Verified Behavior | Result |
| --- | --- | --- | :---: |
| `TestDatasetAndMLP` | `test_ambient_lux_day_vs_night` | Noon lux > 500 lx, night < 2 lx, rain < clear | **PASS** |
| `TestDatasetAndMLP` | `test_mlp_probabilities_sum_to_one` | Softmax outputs valid probabilities summing to 1.0 | **PASS** |
| `TestDatasetAndMLP` | `test_save_and_load_identical_predictions` | JSON round-trip preserves exact argmax predictions | **PASS** |
| `TestDatasetAndMLP` | `test_trained_model_accuracy_artifact` | Test acc > 90%, macro F1 > 88%, day→`OFF`, storm night+traffic→`BRIGHT` | **PASS** |
| `TestDatasetAndMLP` | `test_empty_street_and_pedestrian_policy` | Empty clear→`OFF`, empty fog→`DIM`, dusk ped→`MEDIUM`/`BRIGHT`, night ped→`BRIGHT` | **PASS** |
| `TestDatasetAndMLP` | `test_evaluate_predictions_metrics` | Confusion matrix and accuracy calculation verified | **PASS** |
| `TestComputerVisionDetector` | `test_detect_healthy_and_faulty_poles` | Detects `HEALTHY`, `BULB_OUT`, `STUCK_ON` + vehicles from pixels | **PASS** |
| `TestComputerVisionDetector` | `test_daytime_unlit_poles_not_false_alarm` | Bright daylight unlit poles trigger zero false-positive faults | **PASS** |
| `TestComputerVisionDetector` | `test_cv_fault_benchmark_high_accuracy` | Multi-weather CV benchmark ON/OFF ≥ 90%, Fault F1 ≥ 0.85 | **PASS** |
| `TestSimulatorBenchmark` | `test_ai_saves_energy_vs_baselines` | AI uses less energy than Always-ON & Timer while maintaining ≥ 90% safety | **PASS** |

### 10.2 Neural Network Training & Test Evaluation Results
* **Dataset Split:** 6,000 total samples → Train: 3,598 | Validation: 1,198 | Test: 1,204
* **Class Distribution:** `OFF`: 1,778 | `DIM`: 1,008 | `MEDIUM`: 687 | `BRIGHT`: 2,527
* **Convergence:** Early stopping triggered at epoch **39** (best validation checkpoint at epoch **27**: `val_loss = 0.04535`, `val_acc = 98.08%`).
* **Held-Out Test Metrics (1,204 samples):**
  * **Test Accuracy:** **97.76%** (vs. **42.03%** majority-class baseline)
  * **Macro Precision / Recall / F1:** **97.09% / 97.09% / 97.07%**

| Class | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| `OFF` (0%) | 97.23% | 98.32% | 97.77% | 357 |
| `DIM` (35%) | 100.00% | 95.57% | 97.73% | 203 |
| `MEDIUM` (70%) | 92.31% | 95.65% | 93.95% | 138 |
| `BRIGHT` (100%) | 98.81% | 98.81% | 98.81% | 506 |

**Test Confusion Matrix (Actual rows × Predicted columns `[OFF, DIM, MEDIUM, BRIGHT]`):**
`[[351, 0, 5, 1], [7, 194, 0, 2], [3, 0, 132, 3], [0, 0, 6, 500]]`

### 10.3 24-Hour Corridor Energy, Cost, CO₂ & Safety Benchmark
Corridor: 6 LED poles × 120 W (120 m), mixed weather + Pole 3 `BULB_OUT` fault (20:00–24:00):

| Controller | Daily Energy | Annual Energy | Annual Cost (₹ / USD) | Annual CO₂ | Avg Power | Safety Coverage | AI Energy Savings |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Always-ON (24/7 Naive)** | 16.800 kWh | 6,132.0 kWh | ₹52,122 ($613.20) | 4,353.7 kg | 700.0 W | 95.44% | **81.11% less** |
| **Fixed Timer (18:00–06:00)** | 8.160 kWh | 2,978.4 kWh | ₹25,316 ($297.84) | 2,114.7 kg | 340.0 W | 84.17% | **61.12% less** |
| **Rule-Based LDR (`< 25 lx`)** | 8.400 kWh | 3,066.0 kWh | ₹26,061 ($306.60) | 2,176.9 kg | 350.0 W | 85.28% | **62.23% less** |
| **AI Adaptive (MLP + CV)** | **3.173 kWh** | **1,158.2 kWh** | **₹9,845 ($115.82)** | **822.3 kg** | **132.2 W** | **95.35%** | **Best Overall** |

* **Annual Savings vs. Municipal Fixed Timer (6-pole corridor):** **₹15,471/year** saved and **1,292.4 kg CO₂/year** avoided, alongside a **+11.18 percentage point** increase in safety coverage (enabled by daytime fog awareness and automatic neighbor-fault compensation).

### 10.4 Computer Vision Detection Benchmark (10 Frames / 60 Pole Observations)
* **Lamp ON/OFF Detection Accuracy:** **100.0%** (60 / 60 poles)
* **Exact Fault-Type Classification Accuracy:** **98.33%** (59 / 60 poles across `HEALTHY`, `BULB_OUT`, `LOW_OUTPUT`, `STUCK_ON`)
* **Fault Detection Confusion Counts:** `TP = 7`, `FP = 0`, `FN = 0`, `TN = 53` → **Precision = 1.0000**, **Recall = 1.0000**, **F1-Score = 1.0000**.

### 10.5 Live Browser Verification (GitHub Pages)
Verified end-to-end on the deployed live web simulator (`https://rohithvamshidcse.github.io/Automatic-Street-light-detection-using-AI/`) with zero console errors:
* **`Empty Street (OFF/DIM)` in Clear Night (`22:08`, `0.6 lx`):** `0 V / 0 P` → all 6 poles switch to **`OFF`** (`0 W`, **100%** instant savings).
* **`Empty Street` in Fog (`22:08`, `0.4 lx`):** `0 V / 0 P` → all 6 poles maintain **`DIM`** standby (`252 W`, **65%** savings; never `MEDIUM` or `BRIGHT`).
* **`Person Walking (BRIGHT)` in Clear Night (`22:08`, `0.6 lx`):** `0 V / 1 P` → Pole 3 under the pedestrian boosts to **`BRIGHT`** (`120 W`, **83%** savings) while all 5 unoccupied poles remain **`OFF`**.

---

## 11. Conclusion & Future Hardware Porting

This project demonstrates that combining a compact **708-parameter neural network** with **pixel-level computer vision fault monitoring** achieves dramatic energy reductions (**61%–81% savings**) over standard street lighting timers and LDR relays without compromising pedestrian or driver safety. Because the neural network weights (`models/model_weights.json`) have negligible memory and compute overhead, the trained controller can be ported directly onto real hardware using:
1. **Sensors:** BH1750/TSL2591 digital lux sensor + ESP32 microcontroller.
2. **Edge Vision:** Raspberry Pi / Jetson Nano running lightweight object detection (e.g., YOLOv8-nano) for real-time vehicle/pedestrian counting and lamp ROI verification.
3. **Actuation & Telemetry:** 0–10 V PWM/DALI LED drivers with MQTT cloud alerts for automatic `BULB_OUT` and `LOW_OUTPUT` maintenance dispatch.
