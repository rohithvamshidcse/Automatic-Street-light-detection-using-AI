# AI Automatic Street Light Detection & Smart Control (Software Simulation)

![Python 3.12](https://img.shields.io/badge/Python-3.12-38bdf8?style=flat-square&logo=python&logoColor=white)
![Zero Hardware](https://img.shields.io/badge/Simulation-100%25%20Software-4ade80?style=flat-square)
![Dependencies](https://img.shields.io/badge/Dependencies-Pillow%20only-fbbf24?style=flat-square)
![Tests](https://img.shields.io/badge/Unit%20Tests-10%20Passing-4ade80?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-a78bfa?style=flat-square)
![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-38bdf8?style=flat-square)

A complete, self-contained **100% software-simulated AI micro-project** for automatic street light detection, adaptive dimming control, and fault monitoring. No Arduino, ESP32, LDR module, or physical camera is required — every sensor, road scene, computer vision detector, neural network controller, benchmark, visualization, and interactive live dashboard runs purely in code.

- **Empty street (no traffic & no people):** Lights stay **`OFF` (0%)** on clear nights, or **`DIM` (35%)** standby during rain, fog, approaching traffic, or neighboring pole faults.
- **Pedestrians walking/running:** Lights boost to **`MEDIUM` (70%)** at dusk and **`BRIGHT` (100%)** at night (or in poor weather).
- **Active vehicles:** Lights adjust to **`MEDIUM` (70%)** for light clear traffic and **`BRIGHT` (100%)** for dense/bad-weather traffic, with adjacent poles gently pre-warming to **`DIM` (35%)**.

<p align="center">
  <img src="assets/demo_simulation.gif" alt="AI Automatic Street Light Detection Live Simulation" width="760" />
  <br />
  <em>Closed-loop software simulation sweeping from dusk through night, rain, fog, a live <code>BULB_OUT</code> fault on Pole 3 (with automatic neighbor boost), and dawn.</em>
</p>

> **Live Browser Simulator:** Test it immediately at **[rohithvamshidcse.github.io/Automatic-Street-light-detection-using-AI](https://rohithvamshidcse.github.io/Automatic-Street-light-detection-using-AI/)** (served from [`docs/index.html`](docs/index.html)) — runs the **exact exported Python MLP weights** in HTML5 Canvas with one-click **`Empty Street (OFF/DIM)`** and **`Person Walking (BRIGHT)`** presets, weather toggles, time scrubber, and click-to-break fault injection!

---

## Key Highlights

- **From-Scratch Neural Network (`src/ai_controller.py`)**: A pure-Python 3-layer Multi-Layer Perceptron (`9 → 24 → 16 → 4`, 708 trainable parameters) using He initialization, ReLU hidden layers, Softmax cross-entropy, L2 regularization, mini-batch Adam optimizer, cosine learning-rate decay, z-score normalization, and early stopping — zero TensorFlow/PyTorch/scikit-learn required.
- **Pixel-Level Computer Vision Detector (`src/vision_detector.py`)**: Renders synthetic 720×280 RGB roadside camera frames via Pillow and analyzes real pixels to estimate ambient sky luminance, fog haze, individual lamp brightness (`OFF` / `DIM` / `MEDIUM` / `BRIGHT`) via ring-contrast ROI detection, vehicle/pedestrian bounding boxes via static-camera background subtraction, and automated fault classification (`HEALTHY`, `BULB_OUT`, `LOW_OUTPUT`, `STUCK_ON`).
- **24-Hour Closed-Loop Simulator & Fair Benchmark (`src/simulator.py`)**: Evaluates **Always-ON**, **Fixed Timer (18:00–06:00)**, **Rule-Based LDR Sensor**, and **AI Adaptive (MLP + CV)** on the *exact same* 1,440-minute mixed-weather urban traffic trace with a scheduled fault event (Pole 3 `BULB_OUT`, 20:00–24:00).
- **Publication-Grade Visuals (`src/visualization.py`)**: Automatically generates 2× supersampled dark-theme charts, annotated CV detection camera frames, and the animated `demo_simulation.gif`.
- **Standalone Interactive Web App (`docs/index.html`)**: Single-file HTML5 Canvas simulator with zero build step and the real Python-trained MLP weights embedded directly inside via `src/web_export.py`.

---

## System Architecture

```mermaid
flowchart LR
    A["Synthetic Road Scene<br/>(Day/Night, Weather, Traffic, Faults)"] --> B["RGB Camera Renderer<br/>(720×280 Pillow Frame)"]
    B --> C["CV Detection Engine<br/>(Sky Lux, Lamp ROI Contrast,<br/>Background Subtraction)"]
    C --> D["Fault Classifier<br/>(Commanded vs Visual Output)"]
    C --> E["9-Feature Vector<br/>(Lux, Time sin/cos, Weather,<br/>Vehicles, Peds, Neighbors, Fault)"]
    D --> E
    E --> F["From-Scratch MLP<br/>(9 → 24 → 16 → 4 Softmax)"]
    F --> G["Adaptive Dimming Command<br/>OFF 0% | DIM 35% | MED 70% | BRIGHT 100%"]
    G --> A
```

---

## Verified Results

### 1. AI Controller (MLP Neural Network) Performance
Trained on **6,000** noisy synthetic multi-sensor samples (stratified **60% train / 20% val / 20% test**):

| Metric | Value |
| --- | --- |
| Architecture | `9 → 24 → 16 → 4` (ReLU + Softmax, Adam) |
| Total Parameters | **708** |
| Majority-Class Baseline | 42.03% |
| **Held-Out Test Accuracy** | **97.76%** (1,204 test samples) |
| **Macro Precision / Recall / F1** | **97.09% / 97.09% / 97.07%** |

| Class | Dim Power | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: | :---: |
| `OFF` | 0% (0 W) | 97.23% | 98.32% | 97.77% | 357 |
| `DIM` | 35% (42 W) | 100.00% | 95.57% | 97.73% | 203 |
| `MEDIUM` | 70% (84 W) | 92.31% | 95.65% | 93.95% | 138 |
| `BRIGHT` | 100% (120 W) | 98.81% | 98.81% | 98.81% | 506 |

<p align="center">
  <img src="assets/chart_training_curves.png" alt="Training and Validation Loss/Accuracy Curves" width="49%" />
  <img src="assets/chart_confusion_matrix.png" alt="Test Set Confusion Matrix" width="49%" />
</p>

### 2. 24-Hour Energy, Cost, CO₂ & Safety Benchmark
Corridor: **6 smart LED poles × 120 W** (120 m road), mixed weather (`fog` 04:30–07:00, `cloudy` 15:00–17:00, `rain` 19:30–21:30), Pole 3 `BULB_OUT` fault (20:00–24:00):

| Controller | Daily Energy | Annual Energy | Annual Cost (₹) | Annual CO₂ | Safety Coverage | AI Energy Savings |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Always-ON (24/7 Naive) | 16.800 kWh | 6,132.0 kWh | ₹52,122 | 4,353.7 kg | 95.44% | **81.11% less** |
| Fixed Timer (18:00–06:00) | 8.160 kWh | 2,978.4 kWh | ₹25,316 | 2,114.7 kg | 84.17% | **61.12% less** |
| Rule-Based LDR Sensor | 8.400 kWh | 3,066.0 kWh | ₹26,061 | 2,176.9 kg | 85.28% | **62.23% less** |
| **AI Adaptive (MLP + CV)** | **3.173 kWh** | **1,158.2 kWh** | **₹9,845** | **822.3 kg** | **95.35%** | **Best Overall** |

*Assumptions: ₹8.50/kWh (~$0.10/kWh) tariff and 0.71 kg CO₂/kWh grid factor. Compared against a standard municipal Fixed Timer, the AI controller saves **₹15,471/year** and avoids **1,292.4 kg CO₂/year** on just a 6-pole stretch while lifting safety coverage by **+11.18 percentage points**.*

<p align="center">
  <img src="assets/chart_energy_benchmark.png" alt="24-Hour Energy Benchmark" width="49%" />
  <img src="assets/chart_24h_timeline.png" alt="24-Hour Closed-Loop Power Timeline" width="49%" />
</p>

### 3. Computer Vision Lamp & Fault Detection Benchmark
Evaluated across **10 multi-weather synthetic camera frames** (**60 pole observations** spanning clear day, cloudy dusk, night, rain, fog, and injected `BULB_OUT`, `LOW_OUTPUT`, and `STUCK_ON` faults):

| Metric | Value |
| --- | --- |
| Lamp ON/OFF Detection Accuracy | **100.0%** (60 / 60) |
| Exact Fault-Type Accuracy | **98.33%** (59 / 60) |
| Fault Detection Precision | **1.0000** (`TP=7, FP=0`) |
| Fault Detection Recall | **1.0000** (`FN=0, TN=53`) |
| Fault Detection F1-Score | **1.0000** |

---

## Sample Computer Vision Detection Frames

| Clear Day (All OFF, 989 lx) | Dusk + Rain (Adaptive Boost) |
| :---: | :---: |
| ![Clear Day CV Frame](assets/scene_day_clear.png) | ![Dusk Rain CV Frame](assets/scene_dusk_rain.png) |
| **Night (Local Dimming Around Traffic)** | **Dense Fog + `BULB_OUT` Fault on Pole 3** |
| ![Night AI Active CV Frame](assets/scene_night_ai_active.png) | ![Fault Detection CV Frame](assets/scene_fault_detection.png) |

---

## Project Structure

```text
ai-auto-streetlight-simulation/
├── .github/workflows/ci.yml        # Automated GitHub Actions unit test workflow
├── main.py                         # One-command CLI orchestrator
├── requirements.txt                # Minimal dependency: Pillow>=10.0.0
├── src/
│   ├── config.py                   # Corridor geometry, LED specs, tariffs & constants
│   ├── dataset.py                  # Lux physics model + noisy synthetic dataset generator
│   ├── ai_controller.py            # From-scratch MLP (Adam, ReLU, Softmax, early stopping)
│   ├── vision_detector.py          # Synthetic RGB renderer + CV detector + fault classifier
│   ├── simulator.py                # 24h multi-controller simulation & CV fault benchmark
│   ├── visualization.py            # 2× supersampled charts, annotated frames & demo GIF
│   └── web_export.py               # Syncs trained Python weights into docs/index.html
├── models/
│   └── model_weights.json          # Exported MLP weights + z-score scaler
├── results/
│   ├── metrics.json                # Full ML evaluation metrics & training history
│   ├── benchmark_summary.json      # Energy, cost, CO₂, safety & CV fault metrics
│   └── simulation_log.csv          # 24-hour telemetry (sampled every 5 minutes)
├── assets/                         # Generated charts, CV frames & animated demo GIF
├── docs/
│   └── index.html                  # Interactive HTML5 Canvas live simulator (zero build)
└── tests/
    └── test_project.py             # 9 unit tests (MLP, CV detector, faults, benchmark)
```

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/rohithvamshidcse/Automatic-Street-light-detection-using-AI.git
cd Automatic-Street-light-detection-using-AI

# 2. Install the single lightweight dependency
pip install -r requirements.txt

# 3. Run the entire pipeline (train MLP -> 24h benchmark -> charts/GIF -> sync web app)
python3 main.py --all

# 4. Run the unit test suite
python3 -m unittest discover -s tests -v
```

You can also run individual stages:
```bash
python3 main.py --train       # Retrain MLP & export models/model_weights.json
python3 main.py --simulate    # Re-run 24h benchmark & CV fault evaluation
python3 main.py --visuals     # Regenerate all PNG charts, CV frames & demo GIF
```

---

## Real-World Hardware Extension Roadmap

This software simulation mirrors the exact architecture used in smart-city street lighting deployments and can be ported directly to hardware:
1. **Sensors**: BH1750 / TSL2591 digital lux sensor + ESP32 microcontroller replacing `compute_ambient_lux`.
2. **Vision**: Raspberry Pi Camera / Jetson Nano running lightweight YOLOv8-nano for real traffic/pedestrian detection and ROI lamp monitoring.
3. **Actuation**: 0–10 V / PWM dimming driver (or DALI controller) taking the exported `models/model_weights.json` (only **708 parameters** — runs in microseconds on any MCU!).
4. **Telemetry**: MQTT + cloud dashboard reporting energy savings and automatic maintenance tickets when `BULB_OUT` / `LOW_OUTPUT` faults occur.

---

## License

Released under the [MIT License](LICENSE).
