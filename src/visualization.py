"""High-resolution chart, scene snapshot, and animated GIF generator (Pillow).

Produces crisp, 2x-supersampled dark-theme visualizations directly from real
training metrics, benchmark outputs, and CV-analyzed camera frames.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw

from .ai_controller import StreetLightMLP
from .config import ASSETS_DIR, CLASS_NAMES, DIM_LEVELS, NUM_POLES, POLE_POSITIONS_M, POLE_SPACING_M, WEATHER_PROFILES
from .dataset import build_feature_vector, compute_ambient_lux
from .vision_detector import (
    Pedestrian,
    SceneState,
    Vehicle,
    analyze_frame,
    annotate_frame,
    load_font,
    render_road_frame,
)

# Palette (modern slate-dark theme matching GitHub dark & web dashboard)
BG = (11, 17, 32)
CARD_BG = (18, 27, 46)
GRID = (38, 52, 78)
TEXT_PRI = (232, 240, 252)
TEXT_SEC = (148, 166, 194)
CYAN = (56, 189, 248)
AMBER = (251, 191, 36)
ORANGE = (249, 115, 22)
GREEN = (74, 222, 128)
RED = (248, 113, 113)
PURPLE = (167, 139, 250)
SLATE = (100, 116, 139)


def _new_canvas(w: int, h: int, scale: int = 2) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w * scale, h * scale), BG)
    return img, ImageDraw.Draw(img)


def _finalize(img: Image.Image, path: Path, scale: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = img.resize((img.width // scale, img.height // scale), Image.Resampling.LANCZOS)
    out.save(path, format="PNG", optimize=True)
    return path


def _draw_line_chart(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    series: List[Tuple[str, Sequence[float], Tuple[int, int, int]]],
    title: str,
    y_label: str,
    y_min: float,
    y_max: float,
    x_ticks: List[Tuple[float, str]],
    scale: int = 2,
    fill_first: bool = False,
) -> None:
    x0, y0, x1, y1 = [v * scale for v in box]
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12 * scale, fill=CARD_BG, outline=GRID, width=1 * scale)

    ft = load_font(14 * scale, bold=True)
    fa = load_font(10 * scale)
    fl = load_font(10 * scale, bold=True)

    draw.text((x0 + 20 * scale, y0 + 13 * scale), title, fill=TEXT_PRI, font=ft)

    px0 = x0 + 58 * scale
    py0 = y0 + 58 * scale
    px1 = x1 - 24 * scale
    py1 = y1 - 38 * scale
    pw = px1 - px0
    ph = py1 - py0

    # Horizontal grid lines & Y ticks
    steps = 4
    for s in range(steps + 1):
        frac = s / steps
        yy = py1 - int(frac * ph)
        val = y_min + frac * (y_max - y_min)
        draw.line([(px0, yy), (px1, yy)], fill=GRID, width=1 * scale)
        txt = f"{val:.2f}" if (y_max - y_min) <= 2.5 else f"{int(round(val))}"
        draw.text((x0 + 12 * scale, yy - 7 * scale), txt, fill=TEXT_SEC, font=fa)

    draw.text((x0 + 20 * scale, y0 + 36 * scale), y_label, fill=TEXT_SEC, font=fa)

    # X ticks
    for frac, label in x_ticks:
        xx = px0 + int(frac * pw)
        draw.line([(xx, py1), (xx, py1 + 5 * scale)], fill=TEXT_SEC, width=1 * scale)
        draw.text((xx - 14 * scale, py1 + 9 * scale), label, fill=TEXT_SEC, font=fa)

    # Axes
    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=SLATE, width=1 * scale)

    # Series
    for s_idx, (label, values, col) in enumerate(series):
        if len(values) < 2:
            continue
        pts = []
        n = len(values)
        for i, v in enumerate(values):
            fx = i / (n - 1)
            fy = (v - y_min) / max(1e-9, y_max - y_min)
            fy = max(0.0, min(1.0, fy))
            pts.append((px0 + fx * pw, py1 - fy * ph))

        if fill_first and s_idx == 0:
            poly = [(pts[0][0], py1)] + pts + [(pts[-1][0], py1)]
            overlay = Image.new("RGBA", (draw.im.size[0], draw.im.size[1]), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            od.polygon(poly, fill=(*col, 42))
            base_im = draw._image
            base_im.paste(Image.alpha_composite(base_im.convert("RGBA"), overlay).convert("RGB"))

        draw.line(pts, fill=col, width=2 * scale + 1)

    # Legend placed cleanly on the dedicated sub-row right-aligned above the plot
    lx = px1 - 4 * scale
    ly = y0 + 35 * scale
    for label, _, col in reversed(series):
        tw = int(draw.textlength(label, font=fl))
        lx -= tw
        draw.text((lx, ly), label, fill=TEXT_PRI, font=fl)
        lx -= 20 * scale
        draw.rectangle([lx, ly + 4 * scale, lx + 14 * scale, ly + 9 * scale], fill=col)
        lx -= 16 * scale


def chart_training_curves(metrics: Dict[str, object], out_path: Path) -> Path:
    history = metrics["history"]  # type: ignore[assignment]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    train_acc = [v * 100.0 for v in history["train_acc"]]
    val_acc = [v * 100.0 for v in history["val_acc"]]
    n_ep = len(train_loss)

    img, draw = _new_canvas(960, 420)
    f_title = load_font(36, bold=True)
    f_sub = load_font(22)
    draw.text((52, 26), "MLP Neural Network Training Curves", fill=TEXT_PRI, font=f_title)
    test_acc = metrics["test_metrics"]["accuracy"] * 100.0  # type: ignore[index]
    test_f1 = metrics["test_metrics"]["macro_f1"] * 100.0  # type: ignore[index]
    draw.text(
        (52, 74),
        f"Architecture: 9 -> 24 -> 16 -> 4 (ReLU + Softmax, Adam)  |  "
        f"Held-out Test Accuracy: {test_acc:.2f}%  |  Macro F1: {test_f1:.2f}%",
        fill=TEXT_SEC,
        font=f_sub,
    )

    x_ticks = [(0.0, "1"), (0.25, str(max(1, n_ep // 4))), (0.5, str(max(1, n_ep // 2))),
               (0.75, str(max(1, (3 * n_ep) // 4))), (1.0, str(n_ep))]

    max_loss = max(max(train_loss), max(val_loss), 0.5) * 1.12
    _draw_line_chart(
        draw,
        (26, 62, 468, 396),
        [("Train Loss", train_loss, CYAN), ("Val Loss", val_loss, ORANGE)],
        "Cross-Entropy Loss vs Epoch",
        "Loss",
        0.0,
        max_loss,
        x_ticks,
    )
    min_acc = max(0.0, min(min(train_acc), min(val_acc)) - 6.0)
    _draw_line_chart(
        draw,
        (492, 62, 934, 396),
        [("Train Acc", train_acc, GREEN), ("Val Acc", val_acc, AMBER)],
        "Classification Accuracy (%) vs Epoch",
        "Accuracy (%)",
        min_acc,
        100.0,
        x_ticks,
    )
    return _finalize(img, out_path)


def chart_confusion_matrix(metrics: Dict[str, object], out_path: Path) -> Path:
    tm = metrics["test_metrics"]  # type: ignore[assignment]
    cm = tm["confusion_matrix"]
    per_class = tm["per_class"]
    k = len(CLASS_NAMES)

    img, draw = _new_canvas(820, 440)
    f_title = load_font(36, bold=True)
    f_sub = load_font(21)
    f_bold = load_font(24, bold=True)
    f_cell = load_font(28, bold=True)
    f_pct = load_font(19)
    f_sm = load_font(20)

    draw.text((48, 28), "Test Set Confusion Matrix (4-Class Dimming)", fill=TEXT_PRI, font=f_title)
    draw.text(
        (48, 76),
        f"Test Samples: {tm['samples']}  |  Accuracy: {tm['accuracy']*100:.2f}%  |  "
        f"Baseline (majority): {tm['majority_baseline_accuracy']*100:.2f}%",
        fill=TEXT_SEC,
        font=f_sub,
    )

    # Heatmap card
    grid_x0, grid_y0 = 236, 194
    cell_w, cell_h = 144, 130

    draw.text((grid_x0 + 184, 120), "Predicted Class", fill=TEXT_SEC, font=f_bold)
    for c_idx, name in enumerate(CLASS_NAMES):
        tx = grid_x0 + c_idx * cell_w + cell_w // 2
        tw = int(draw.textlength(name, font=f_bold))
        draw.text((tx - tw // 2, 156), name, fill=TEXT_PRI, font=f_bold)

    draw.text((24, grid_y0 + 230), "Actual", fill=TEXT_SEC, font=f_bold)
    draw.text((24, grid_y0 + 260), "Class", fill=TEXT_SEC, font=f_bold)

    for r in range(k):
        row_sum = max(1, sum(cm[r]))
        draw.text((112, grid_y0 + r * cell_h + 50), CLASS_NAMES[r], fill=TEXT_PRI, font=f_bold)
        for c in range(k):
            val = cm[r][c]
            frac = val / row_sum
            if r == c:
                fill_col = (
                    int(18 + 38 * frac),
                    int(58 + 132 * frac),
                    int(78 + 160 * frac),
                )
            else:
                fill_col = (
                    int(28 + 190 * frac),
                    int(34 + 55 * frac),
                    int(54 + 45 * frac),
                )
            x0 = grid_x0 + c * cell_w + 4
            y0 = grid_y0 + r * cell_h + 4
            draw.rounded_rectangle([x0, y0, x0 + cell_w - 8, y0 + cell_h - 8], radius=14, fill=fill_col, outline=GRID, width=2)
            v_str = str(val)
            p_str = f"{frac*100:.1f}%"
            vw = int(draw.textlength(v_str, font=f_cell))
            pw = int(draw.textlength(p_str, font=f_pct))
            draw.text((x0 + (cell_w - 8 - vw) // 2, y0 + 30), v_str, fill=TEXT_PRI, font=f_cell)
            draw.text((x0 + (cell_w - 8 - pw) // 2, y0 + 70), p_str, fill=(215, 228, 244), font=f_pct)

    # Right-side per-class F1 summary card
    sx0, sy0 = 840, 148
    draw.rounded_rectangle([sx0, sy0, 1590, 720], radius=24, fill=CARD_BG, outline=GRID, width=2)
    draw.text((sx0 + 36, sy0 + 30), "Per-Class Metrics", fill=TEXT_PRI, font=load_font(28, bold=True))
    draw.text((sx0 + 36, sy0 + 82), "Class        Prec    Recall    F1      Support", fill=TEXT_SEC, font=f_sm)
    draw.line([(sx0 + 32, sy0 + 114), (1558, sy0 + 114)], fill=GRID, width=2)

    for i, name in enumerate(CLASS_NAMES):
        pc = per_class[name]
        yy = sy0 + 140 + i * 96
        draw.text((sx0 + 36, yy), f"{name:<7}", fill=TEXT_PRI, font=f_bold)
        draw.text((sx0 + 180, yy + 2), f"{pc['precision']*100:5.1f}%  {pc['recall']*100:5.1f}%  {pc['f1']*100:5.1f}%    {pc['support']:4d}", fill=CYAN, font=f_sm)
        # F1 bar
        bx0, by0, bw = sx0 + 36, yy + 42, 670
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + 18], radius=8, fill=(32, 44, 68))
        col = [SLATE, CYAN, AMBER, ORANGE][i]
        draw.rounded_rectangle([bx0, by0, bx0 + int(bw * pc["f1"]), by0 + 18], radius=8, fill=col)

    draw.text(
        (sx0 + 36, sy0 + 522),
        f"Macro F1: {tm['macro_f1']*100:.2f}%   |   Params: {metrics['total_parameters']}",
        fill=GREEN,
        font=f_bold,
    )
    return _finalize(img, out_path)


def chart_energy_benchmark(benchmark: Dict[str, object], out_path: Path) -> Path:
    ctrls = benchmark["controllers"]  # type: ignore[assignment]
    savings = benchmark["ai_savings"]  # type: ignore[assignment]

    order = [
        ("always_on", "Always-ON\n(24/7 Naive)", SLATE),
        ("timer", "Fixed Timer\n(18:00–06:00)", PURPLE),
        ("ldr_rule", "Rule-Based\nLDR Sensor", AMBER),
        ("ai_mlp", "AI Adaptive\n(MLP + CV)", GREEN),
    ]

    img, draw = _new_canvas(960, 430)
    f_title = load_font(36, bold=True)
    f_sub = load_font(22)
    f_bold = load_font(22, bold=True)
    f_val = load_font(26, bold=True)
    f_sm = load_font(19)

    draw.text((48, 28), "24-Hour Energy Consumption & Sustainability Benchmark", fill=TEXT_PRI, font=f_title)
    draw.text(
        (48, 76),
        f"6 Smart LED Poles (120W each, 120m corridor)  |  "
        f"AI saves {savings['vs_always_on_pct']:.1f}% vs Always-ON, {savings['vs_timer_pct']:.1f}% vs Timer, {savings['vs_ldr_rule_pct']:.1f}% vs LDR",
        fill=TEXT_SEC,
        font=f_sub,
    )

    # Left card: Daily kWh Bar Chart
    bx0, by0, bx1, by1 = 48, 134, 1140, 800
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=24, fill=CARD_BG, outline=GRID, width=2)
    draw.text((bx0 + 38, by0 + 26), "Daily Energy Usage (kWh / day) — Lower is Better", fill=TEXT_PRI, font=load_font(26, bold=True))

    max_kwh = max(float(ctrls[k]["daily_kwh"]) for k, _, _ in order) * 1.18
    plot_x0, plot_y0, plot_x1, plot_y1 = bx0 + 100, by0 + 100, bx1 - 44, by1 - 110
    pw, ph = plot_x1 - plot_x0, plot_y1 - plot_y0

    for s in range(5):
        frac = s / 4.0
        yy = plot_y1 - int(frac * ph)
        draw.line([(plot_x0, yy), (plot_x1, yy)], fill=GRID, width=2)
        lbl = f"{frac * max_kwh:.1f}"
        draw.text((bx0 + 32, yy - 13), lbl, fill=TEXT_SEC, font=f_sm)

    bar_slot = pw // 4
    bar_w = int(bar_slot * 0.56)
    for i, (key, label, col) in enumerate(order):
        val = float(ctrls[key]["daily_kwh"])
        bh = int((val / max_kwh) * ph)
        cx = plot_x0 + i * bar_slot + bar_slot // 2
        x0 = cx - bar_w // 2
        y0 = plot_y1 - bh
        draw.rounded_rectangle([x0, y0, x0 + bar_w, plot_y1], radius=12, fill=col)
        v_txt = f"{val:.2f} kWh"
        vw = int(draw.textlength(v_txt, font=f_val))
        draw.text((cx - vw // 2, y0 - 38), v_txt, fill=TEXT_PRI, font=f_val)
        for li, line in enumerate(label.split("\n")):
            lw = int(draw.textlength(line, font=f_sm))
            draw.text((cx - lw // 2, plot_y1 + 18 + li * 26), line, fill=TEXT_SEC, font=f_sm)

    # Right card: Annual Savings Impact
    cx0, cy0, cx1, cy1 = 1178, 134, 1872, 800
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=24, fill=CARD_BG, outline=GRID, width=2)
    draw.text((cx0 + 36, cy0 + 28), "AI Controller Annual Impact", fill=TEXT_PRI, font=load_font(26, bold=True))
    draw.text((cx0 + 36, cy0 + 68), "vs Fixed Timer (standard municipality)", fill=TEXT_SEC, font=f_sm)

    kpis = [
        ("Energy Saved vs Timer", f"{savings['vs_timer_pct']:.1f}%", GREEN),
        ("Energy Saved vs LDR", f"{savings['vs_ldr_rule_pct']:.1f}%", CYAN),
        ("Annual Cost Saved (₹)", f"₹{int(savings['vs_timer_annual_inr']):,}", AMBER),
        ("Annual CO₂ Avoided", f"{savings['vs_timer_annual_co2_kg']:.1f} kg", PURPLE),
        ("Safety Coverage (AI)", f"{ctrls['ai_mlp']['safety_coverage_pct']:.1f}%", ORANGE),
    ]
    for idx, (lbl, val, col) in enumerate(kpis):
        yy = cy0 + 126 + idx * 102
        draw.rounded_rectangle([cx0 + 34, yy, cx1 - 34, yy + 82], radius=16, fill=(24, 35, 58), outline=GRID, width=2)
        draw.rectangle([cx0 + 34, yy + 14, cx0 + 42, yy + 68], fill=col)
        draw.text((cx0 + 62, yy + 25), lbl, fill=TEXT_SEC, font=f_bold)
        vw = int(draw.textlength(val, font=load_font(30, bold=True)))
        draw.text((cx1 - 60 - vw, yy + 21), val, fill=col, font=load_font(30, bold=True))

    return _finalize(img, out_path)


def chart_24h_timeline(all_logs: Dict[str, List[Dict[str, object]]], out_path: Path) -> Path:
    ai_logs = all_logs["ai_mlp"]
    ldr_logs = all_logs["ldr_rule"]
    timer_logs = all_logs["timer"]

    # Sample every 10 minutes (144 points) for smooth curves
    step = 10
    ai_w = [float(ai_logs[i]["power_w"]) for i in range(0, len(ai_logs), step)]
    ldr_w = [float(ldr_logs[i]["power_w"]) for i in range(0, len(ldr_logs), step)]
    timer_w = [float(timer_logs[i]["power_w"]) for i in range(0, len(timer_logs), step)]
    lux = [float(ai_logs[i]["lux"]) for i in range(0, len(ai_logs), step)]
    vehs = [float(ai_logs[i]["vehicles"]) for i in range(0, len(ai_logs), step)]

    img, draw = _new_canvas(960, 440)
    draw.text((48, 24), "24-Hour Closed-Loop Power Response & Corridor Conditions", fill=TEXT_PRI, font=load_font(36, bold=True))
    draw.text(
        (48, 72),
        "Shared corridor trace with fog (04:30–07:00), rain (19:30–21:30), and Pole 3 bulb fault (20:00–24:00)",
        fill=TEXT_SEC,
        font=load_font(22),
    )

    h_ticks = [(0.0, "00:00"), (0.25, "06:00"), (0.5, "12:00"), (0.75, "18:00"), (1.0, "24:00")]
    _draw_line_chart(
        draw,
        (26, 62, 934, 242),
        [("AI MLP (W)", ai_w, GREEN), ("LDR Rule (W)", ldr_w, AMBER), ("Timer (W)", timer_w, PURPLE)],
        "Total Corridor Power Draw (Watts, 6 x 120W = 720W max)",
        "Watts",
        0.0,
        780.0,
        h_ticks,
        fill_first=True,
    )

    # Bottom dual panels
    _draw_line_chart(
        draw,
        (26, 256, 468, 420),
        [("Ambient Lux (log)", [math.log10(max(0.4, v)) for v in lux], CYAN)],
        "Ambient Light Level (log10 Lux)",
        "log10(lux)",
        -0.5,
        3.2,
        h_ticks,
        fill_first=True,
    )
    _draw_line_chart(
        draw,
        (492, 256, 934, 420),
        [("Active Vehicles", vehs, ORANGE)],
        "Traffic Load on 120m Road Corridor",
        "Vehicles",
        0.0,
        max(8.0, max(vehs) + 1.0),
        h_ticks,
        fill_first=True,
    )
    return _finalize(img, out_path)


def _predict_poles_for_scene(
    model: StreetLightMLP,
    hour: float,
    weather: str,
    lux: float,
    vehicles: List[Vehicle],
    pedestrians: List[Pedestrian],
    known_faults: List[str] | None = None,
) -> List[float]:
    sev = WEATHER_PROFILES[weather]["severity"]
    fault_flags = [f == "BULB_OUT" for f in (known_faults or ["HEALTHY"] * NUM_POLES)]
    local_vehs = [
        sum(1 for v in vehicles if abs(v.x_m - pos) <= POLE_SPACING_M * 0.72)
        for pos in POLE_POSITIONS_M
    ]
    local_peds = [
        any(abs(p.x_m - pos) <= POLE_SPACING_M * 0.72 for p in pedestrians)
        for pos in POLE_POSITIONS_M
    ]
    cmds = [0.0] * NUM_POLES
    # Two light passes so neighbor_light_level stabilizes cleanly
    for _ in range(2):
        prev = list(cmds)
        for i in range(NUM_POLES):
            nbs = [j for j in (i - 1, i + 1) if 0 <= j < NUM_POLES]
            approaching = max(local_vehs[j] for j in nbs) / 4.0
            healthy_nbs = [prev[j] for j in nbs if not fault_flags[j]]
            nb_light = sum(healthy_nbs) / len(healthy_nbs) if healthy_nbs else 0.0
            nb_fault = any(fault_flags[j] for j in nbs)
            x = build_feature_vector(
                lux=lux,
                hour=hour,
                weather_severity=sev,
                vehicle_count_local=local_vehs[i],
                pedestrian_nearby=local_peds[i],
                approaching_traffic=min(1.0, approaching),
                neighbor_light_level=nb_light,
                neighbor_fault_flag=nb_fault,
            )
            cmds[i] = DIM_LEVELS[model.predict(x)]
    return cmds


def generate_scene_snapshots(model: StreetLightMLP, assets_dir: Path = ASSETS_DIR) -> List[Path]:
    """Generate 4 annotated CV demonstration camera frames."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "scene_day_clear.png",
            12.5,
            "clear",
            ["HEALTHY"] * NUM_POLES,
            [
                Vehicle(x_m=32.0, speed_mps=9.0, direction=1, kind="car", color=(68, 128, 196)),
                Vehicle(x_m=84.0, speed_mps=7.5, direction=-1, kind="truck", color=(190, 92, 62)),
            ],
            [Pedestrian(x_m=58.0, speed_mps=1.1, direction=1, coat_color=(214, 88, 96))],
        ),
        (
            "scene_dusk_rain.png",
            18.4,
            "rain",
            ["HEALTHY"] * NUM_POLES,
            [
                Vehicle(x_m=24.0, speed_mps=7.0, direction=1, kind="car", color=(212, 218, 224)),
                Vehicle(x_m=68.0, speed_mps=6.5, direction=-1, kind="car", color=(192, 68, 68)),
                Vehicle(x_m=95.0, speed_mps=8.0, direction=1, kind="bike", color=(82, 168, 124)),
            ],
            [Pedestrian(x_m=42.0, speed_mps=1.1, direction=-1, coat_color=(232, 184, 68))],
        ),
        (
            "scene_night_ai_active.png",
            22.2,
            "clear",
            ["HEALTHY"] * NUM_POLES,
            [
                Vehicle(x_m=52.0, speed_mps=8.5, direction=1, kind="car", color=(68, 128, 196)),
                Vehicle(x_m=72.0, speed_mps=6.5, direction=-1, kind="truck", color=(124, 102, 178)),
            ],
            [Pedestrian(x_m=62.0, speed_mps=1.2, direction=1, coat_color=(214, 96, 84))],
        ),
        (
            "scene_fault_detection.png",
            23.0,
            "fog",
            ["HEALTHY", "HEALTHY", "BULB_OUT", "HEALTHY", "HEALTHY", "HEALTHY"],
            [
                Vehicle(x_m=48.0, speed_mps=7.0, direction=1, kind="car", color=(218, 164, 58)),
                Vehicle(x_m=88.0, speed_mps=7.0, direction=-1, kind="car", color=(82, 168, 124)),
            ],
            [Pedestrian(x_m=32.0, speed_mps=1.1, direction=1, coat_color=(214, 96, 84))],
        ),
    ]

    paths: List[Path] = []
    for fname, hour, weather, faults, vehs, peds in specs:
        lux = compute_ambient_lux(hour, weather)
        # On fault frame, pass detected fault so AI demonstrates neighbor safety compensation!
        known = faults if "fault" in fname else None
        cmds = _predict_poles_for_scene(model, hour, weather, lux, vehs, peds, known_faults=known)
        scene = SceneState(
            hour=hour,
            weather=weather,
            ambient_lux=lux,
            commanded_levels=cmds,
            actual_faults=faults,
            vehicles=vehs,
            pedestrians=peds,
            frame_index=12,
        )
        raw = render_road_frame(scene)
        bg_scene = SceneState(
            hour=hour,
            weather=weather,
            ambient_lux=lux,
            commanded_levels=cmds,
            actual_faults=faults,
            vehicles=[],
            pedestrians=[],
            frame_index=12,
        )
        bg_raw = render_road_frame(bg_scene)
        report = analyze_frame(raw, cmds, expected_weather=weather, background_frame=bg_raw)
        annotated = annotate_frame(raw, scene, report, controller_name="AI Adaptive MLP")
        out = assets_dir / fname
        annotated.save(out, format="PNG", optimize=True)
        paths.append(out)
    return paths


def generate_demo_gif(model: StreetLightMLP, out_path: Path) -> Path:
    """Create a smooth animated GIF showcasing AI dimming, traffic, weather & fault boost."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames: List[Image.Image] = []

    vehs = [
        Vehicle(x_m=8.0, speed_mps=4.8, direction=1, kind="car", color=(68, 128, 196)),
        Vehicle(x_m=108.0, speed_mps=4.0, direction=-1, kind="truck", color=(190, 92, 62)),
        Vehicle(x_m=48.0, speed_mps=5.6, direction=1, kind="bike", color=(82, 168, 124)),
    ]
    peds = [
        Pedestrian(x_m=16.0, speed_mps=1.6, direction=1, coat_color=(214, 96, 84)),
    ]

    # Timeline across 44 frames: Dusk -> Night Clear -> Night Rain -> Fault on Pole 3 -> Dawn
    total_frames = 44
    for idx in range(total_frames):
        # Smooth sweep from 17:15 to 06:30 next morning
        hour = (17.25 + idx * (13.25 / (total_frames - 1))) % 24.0
        if idx < 10:
            weather = "clear"
        elif idx < 22:
            weather = "clear"
        elif idx < 32:
            weather = "rain"
        elif idx < 38:
            weather = "fog"
        else:
            weather = "clear"

        # Inject a bulb-out fault on Pole 3 during frames 26..37
        faults = ["HEALTHY"] * NUM_POLES
        known_faults = ["HEALTHY"] * NUM_POLES
        if 26 <= idx <= 37:
            faults[2] = "BULB_OUT"
            if idx >= 27:  # Detected after 1 frame -> neighbor boost kicks in!
                known_faults[2] = "BULB_OUT"

        lux = compute_ambient_lux(hour, weather)
        cmds = _predict_poles_for_scene(model, hour, weather, lux, vehs, peds, known_faults=known_faults)

        scene = SceneState(
            hour=hour,
            weather=weather,
            ambient_lux=lux,
            commanded_levels=cmds,
            actual_faults=faults,
            vehicles=list(vehs),
            pedestrians=list(peds),
            frame_index=idx,
        )
        raw = render_road_frame(scene)
        bg_raw = render_road_frame(
            SceneState(
                hour=hour,
                weather=weather,
                ambient_lux=lux,
                commanded_levels=cmds,
                actual_faults=faults,
                vehicles=[],
                pedestrians=[],
                frame_index=idx,
            )
        )
        report = analyze_frame(raw, cmds, expected_weather=weather, background_frame=bg_raw)
        ann = annotate_frame(raw, scene, report, controller_name="AI Adaptive MLP")
        # Convert to adaptive palette for compact, crisp GitHub GIF
        frames.append(ann.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

        # Move vehicles & pedestrians smoothly with wrap-around
        for v in vehs:
            v.x_m += v.direction * v.speed_mps
            if v.x_m > 128.0:
                v.x_m = -8.0
            elif v.x_m < -8.0:
                v.x_m = 128.0
        for p in peds:
            p.x_m += p.direction * p.speed_mps
            if p.x_m > 118.0:
                p.direction = -1
            elif p.x_m < 4.0:
                p.direction = 1

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=180,
        loop=0,
        optimize=True,
    )
    return out_path


def generate_all_visuals(
    model: StreetLightMLP,
    metrics: Dict[str, object],
    benchmark: Dict[str, object],
    all_logs: Dict[str, List[Dict[str, object]]],
    assets_dir: Path = ASSETS_DIR,
) -> List[Path]:
    """Generate all charts, scene snapshots, and the animated demo GIF."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        chart_training_curves(metrics, assets_dir / "chart_training_curves.png"),
        chart_confusion_matrix(metrics, assets_dir / "chart_confusion_matrix.png"),
        chart_energy_benchmark(benchmark, assets_dir / "chart_energy_benchmark.png"),
        chart_24h_timeline(all_logs, assets_dir / "chart_24h_timeline.png"),
    ]
    outputs.extend(generate_scene_snapshots(model, assets_dir))
    outputs.append(generate_demo_gif(model, assets_dir / "demo_simulation.gif"))
    return outputs
