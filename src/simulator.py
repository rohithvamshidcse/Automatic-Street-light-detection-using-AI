"""24-hour closed-loop smart street light simulator and benchmarking engine.

Compares four lighting control strategies under identical synthetic traffic,
pedestrian, weather, and fault traces:
  1. Always-ON (naive 100% 24/7)
  2. Fixed Timer (100% between 18:00 and 06:00)
  3. Rule-Based LDR Sensor (100% when ambient lux < 25)
  4. AI Adaptive Controller (MLP neural network + CV fault detection + neighbor boost)
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .ai_controller import StreetLightMLP
from .config import (
    CO2_KG_PER_KWH,
    DIM_LEVELS,
    ELECTRICITY_RATE_INR_PER_KWH,
    ELECTRICITY_RATE_USD_PER_KWH,
    LDR_LUX_THRESHOLD,
    NUM_POLES,
    POLE_POSITIONS_M,
    POLE_SPACING_M,
    RATED_POWER_W,
    RESULTS_DIR,
    ROAD_LENGTH_M,
    TIMER_OFF_HOUR,
    TIMER_ON_HOUR,
    WEATHER_PROFILES,
)
from .dataset import build_feature_vector, compute_ambient_lux
from .vision_detector import (
    Pedestrian,
    SceneState,
    Vehicle,
    analyze_frame,
    render_road_frame,
)


def _traffic_spawn_prob(hour: float) -> float:
    """Realistic urban arterial traffic arrival curve over 24 hours."""
    morning_rush = math.exp(-((hour - 8.5) / 1.8) ** 2)
    evening_rush = math.exp(-((hour - 18.5) / 2.2) ** 2)
    midday = 0.35 * math.exp(-((hour - 13.0) / 3.5) ** 2)
    night_base = 0.045
    return min(0.65, night_base + 0.36 * morning_rush + 0.44 * evening_rush + midday)


def _ped_spawn_prob(hour: float) -> float:
    morning = math.exp(-((hour - 8.0) / 2.0) ** 2)
    evening = math.exp(-((hour - 19.0) / 2.5) ** 2)
    night = 0.02
    return min(0.32, night + 0.14 * morning + 0.18 * evening)


def _weather_at_hour(hour: float, scenario: str = "mixed") -> str:
    if scenario == "clear":
        return "clear"
    if scenario == "monsoon":
        if 5.0 <= hour <= 9.0:
            return "fog"
        if 17.0 <= hour <= 23.0:
            return "rain"
        return "cloudy"
    # Mixed realistic 24-hour weather pattern
    if 4.5 <= hour < 7.0:
        return "fog"
    if 15.0 <= hour < 17.0:
        return "cloudy"
    if 19.5 <= hour < 21.5:
        return "rain"
    return "clear"


def generate_traffic_trace(
    minutes: int = 1440,
    dt_sec: float = 60.0,
    seed: int = 123,
    scenario: str = "mixed",
) -> List[Dict[str, object]]:
    """Pre-generate deterministic 24h traffic, pedestrian & weather states.

    Sharing the exact same trace across all four controllers guarantees a fair
    apples-to-apples energy and safety comparison.
    """
    rng = random.Random(seed)
    vehicles: List[Vehicle] = []
    pedestrians: List[Pedestrian] = []
    trace: List[Dict[str, object]] = []

    veh_colors = [
        (68, 128, 196),
        (192, 68, 68),
        (212, 218, 224),
        (82, 168, 124),
        (218, 164, 58),
        (124, 102, 178),
    ]
    ped_colors = [(214, 96, 84), (72, 166, 176), (218, 184, 72), (168, 124, 212)]

    for m in range(minutes):
        hour = (m / 60.0) % 24.0
        weather = _weather_at_hour(hour, scenario=scenario)
        lux = compute_ambient_lux(hour, weather)

        # Advance existing vehicles across road corridor (step smaller than full minute for realism)
        step_m_factor = 6.0  # Snapshot spacing represents active vehicles passing in this minute
        next_vehicles: List[Vehicle] = []
        for v in vehicles:
            v.x_m += v.direction * v.speed_mps * step_m_factor
            if -6.0 <= v.x_m <= ROAD_LENGTH_M + 6.0:
                next_vehicles.append(v)
        vehicles = next_vehicles

        # Advance pedestrians
        next_peds: List[Pedestrian] = []
        for p in pedestrians:
            p.x_m += p.direction * p.speed_mps * step_m_factor
            if -3.0 <= p.x_m <= ROAD_LENGTH_M + 3.0:
                next_peds.append(p)
        pedestrians = next_peds

        # Spawn new vehicles (up to 7 simultaneously on 120 m corridor)
        if len(vehicles) < 7 and rng.random() < _traffic_spawn_prob(hour):
            direction = rng.choice([1, -1])
            kind = rng.choices(["car", "truck", "bike"], weights=[0.66, 0.14, 0.20], k=1)[0]
            speed = rng.uniform(5.5, 11.0) if kind != "truck" else rng.uniform(4.2, 7.5)
            start_x = 0.0 if direction > 0 else ROAD_LENGTH_M
            vehicles.append(
                Vehicle(
                    x_m=start_x,
                    speed_mps=speed,
                    direction=direction,
                    kind=kind,
                    color=rng.choice(veh_colors),
                )
            )

        # Spawn pedestrians (up to 3 simultaneously)
        if len(pedestrians) < 3 and rng.random() < _ped_spawn_prob(hour):
            direction = rng.choice([1, -1])
            pedestrians.append(
                Pedestrian(
                    x_m=0.0 if direction > 0 else ROAD_LENGTH_M,
                    speed_mps=rng.uniform(0.9, 1.5),
                    direction=direction,
                    coat_color=rng.choice(ped_colors),
                )
            )

        # Count local vehicles & pedestrians per pole zone
        local_vehs = [0] * NUM_POLES
        local_peds = [False] * NUM_POLES
        for i, pos in enumerate(POLE_POSITIONS_M):
            local_vehs[i] = sum(1 for v in vehicles if abs(v.x_m - pos) <= POLE_SPACING_M * 0.72)
            local_peds[i] = any(abs(p.x_m - pos) <= POLE_SPACING_M * 0.72 for p in pedestrians)

        trace.append(
            {
                "minute": m,
                "hour": hour,
                "weather": weather,
                "lux": lux,
                "local_vehs": local_vehs,
                "local_peds": local_peds,
                "total_vehicles": len(vehicles),
                "total_pedestrians": len(pedestrians),
                "vehicles_snapshot": [
                    {"x_m": round(v.x_m, 2), "direction": v.direction, "kind": v.kind}
                    for v in vehicles
                ],
            }
        )
    _ = dt_sec
    return trace


def _safety_requirement(lux: float, weather_sev: float, veh_count: int, ped_here: bool) -> float:
    """Minimum recommended illumination fraction for road-user safety."""
    dark_cut = 30.0 + 35.0 * weather_sev
    if lux >= dark_cut + 20.0:
        return 0.0
    if veh_count == 0 and not ped_here:
        return 0.0
    if ped_here and (lux < 16.0 or weather_sev >= 0.45):
        return 0.70
    if veh_count >= 2 or weather_sev >= 0.60:
        return 0.70
    return 0.35


def simulate_controller(
    name: str,
    trace: Sequence[Dict[str, object]],
    model: StreetLightMLP | None = None,
    fault_schedule: Dict[int, str] | None = None,
    fault_window: Tuple[int, int] = (1200, 1440),  # 20:00 to 24:00
) -> Tuple[Dict[str, float | int | str], List[Dict[str, object]]]:
    """Run one controller over the full trace and return summary metrics + logs."""
    prev_levels = [0.0] * NUM_POLES
    fault_flags = [False] * NUM_POLES
    fault_map = fault_schedule or {}

    total_kwh = 0.0
    safety_required_ticks = 0
    safety_met_ticks = 0
    logs: List[Dict[str, object]] = []

    for row in trace:
        m = int(row["minute"])
        hour = float(row["hour"])
        weather = str(row["weather"])
        lux = float(row["lux"])
        sev = WEATHER_PROFILES[weather]["severity"]
        local_vehs = row["local_vehs"]  # type: ignore[assignment]
        local_peds = row["local_peds"]  # type: ignore[assignment]

        # Apply active faults only during the scheduled fault window
        in_fault_window = fault_window[0] <= m < fault_window[1]
        active_faults = [
            fault_map.get(i, "HEALTHY") if in_fault_window else "HEALTHY"
            for i in range(NUM_POLES)
        ]

        # Fault detection feedback for AI controller (CV detects faults within ~2 frames)
        if name == "ai_mlp":
            for i in range(NUM_POLES):
                if active_faults[i] == "BULB_OUT" and prev_levels[i] >= 0.30:
                    fault_flags[i] = True
                elif active_faults[i] == "HEALTHY":
                    fault_flags[i] = False

        cmd_levels = [0.0] * NUM_POLES
        if name == "always_on":
            cmd_levels = [1.0] * NUM_POLES
        elif name == "timer":
            on = hour >= TIMER_ON_HOUR or hour < TIMER_OFF_HOUR
            cmd_levels = [1.0 if on else 0.0] * NUM_POLES
        elif name == "ldr_rule":
            on = lux < LDR_LUX_THRESHOLD
            cmd_levels = [1.0 if on else 0.0] * NUM_POLES
        elif name == "ai_mlp":
            assert model is not None
            for i in range(NUM_POLES):
                neighbors = [j for j in (i - 1, i + 1) if 0 <= j < NUM_POLES]
                approaching = max(local_vehs[j] for j in neighbors) / 4.0
                healthy_neighbors = [prev_levels[j] for j in neighbors if not fault_flags[j]]
                nb_light = sum(healthy_neighbors) / len(healthy_neighbors) if healthy_neighbors else 0.0
                nb_fault = any(fault_flags[j] for j in neighbors)
                x = build_feature_vector(
                    lux=lux,
                    hour=hour,
                    weather_severity=sev,
                    vehicle_count_local=int(local_vehs[i]),
                    pedestrian_nearby=bool(local_peds[i]),
                    approaching_traffic=min(1.0, approaching),
                    neighbor_light_level=nb_light,
                    neighbor_fault_flag=nb_fault,
                )
                cls_idx = model.predict(x)
                cmd_levels[i] = DIM_LEVELS[cls_idx]
        else:
            raise ValueError(f"Unknown controller: {name}")

        # Calculate power & safety (1-minute tick = 1/60 h)
        tick_watts = 0.0
        for i in range(NUM_POLES):
            # Electrical draw (STUCK_ON draws 100%, BULB_OUT open-circuit draws 0%)
            fault = active_faults[i]
            if fault == "BULB_OUT":
                actual_out = 0.0
                elec_frac = 0.0
            elif fault == "LOW_OUTPUT":
                actual_out = cmd_levels[i] * 0.28
                elec_frac = cmd_levels[i]
            elif fault == "STUCK_ON":
                actual_out = 1.0
                elec_frac = 1.0
            else:
                actual_out = cmd_levels[i]
                elec_frac = cmd_levels[i]

            tick_watts += elec_frac * RATED_POWER_W

            # Neighbor compensation gives effective safety coverage near a broken bulb
            effective_illum = actual_out
            if fault == "BULB_OUT":
                nb_outs = [
                    cmd_levels[j]
                    for j in (i - 1, i + 1)
                    if 0 <= j < NUM_POLES and active_faults[j] != "BULB_OUT"
                ]
                if nb_outs:
                    effective_illum = 0.45 * max(nb_outs)

            req = _safety_requirement(lux, sev, int(local_vehs[i]), bool(local_peds[i]))
            if req > 0.0:
                safety_required_ticks += 1
                if effective_illum >= req - 1e-6:
                    safety_met_ticks += 1

        tick_kwh = (tick_watts / 1000.0) * (1.0 / 60.0)
        total_kwh += tick_kwh
        prev_levels = cmd_levels

        logs.append(
            {
                "minute": m,
                "hour": round(hour, 3),
                "weather": weather,
                "lux": round(lux, 2),
                "vehicles": int(row["total_vehicles"]),
                "pedestrians": int(row["total_pedestrians"]),
                "avg_dim_pct": round(100.0 * sum(cmd_levels) / NUM_POLES, 1),
                "power_w": round(tick_watts, 1),
                "pole_levels": [round(v, 2) for v in cmd_levels],
                "faults_active": sum(1 for f in active_faults if f != "HEALTHY"),
            }
        )

    safety_pct = 100.0 * safety_met_ticks / max(1, safety_required_ticks)
    annual_kwh = total_kwh * 365.0
    summary = {
        "controller": name,
        "daily_kwh": round(total_kwh, 3),
        "annual_kwh": round(annual_kwh, 1),
        "annual_cost_inr": round(annual_kwh * ELECTRICITY_RATE_INR_PER_KWH, 0),
        "annual_cost_usd": round(annual_kwh * ELECTRICITY_RATE_USD_PER_KWH, 2),
        "annual_co2_kg": round(annual_kwh * CO2_KG_PER_KWH, 1),
        "safety_coverage_pct": round(safety_pct, 2),
        "avg_power_w": round((total_kwh * 1000.0) / 24.0, 1),
    }
    return summary, logs


def evaluate_cv_fault_detection(seed: int = 99) -> Dict[str, object]:
    """Run pixel-level CV lamp state & fault accuracy benchmark on synthetic frames."""
    rng = random.Random(seed)
    scenarios = [
        (12.5, "clear", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ["HEALTHY"] * 6),
        (12.5, "clear", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ["HEALTHY", "STUCK_ON", "HEALTHY", "HEALTHY", "HEALTHY", "HEALTHY"]),
        (18.6, "cloudy", [0.35, 0.35, 0.70, 0.70, 0.35, 0.35], ["HEALTHY"] * 6),
        (20.5, "rain", [0.70, 1.0, 1.0, 0.70, 0.70, 0.35], ["HEALTHY", "HEALTHY", "BULB_OUT", "HEALTHY", "HEALTHY", "HEALTHY"]),
        (22.0, "clear", [0.35, 0.70, 1.0, 0.70, 0.35, 0.35], ["HEALTHY"] * 6),
        (23.5, "clear", [0.35, 0.35, 0.70, 1.0, 0.35, 0.35], ["HEALTHY", "HEALTHY", "HEALTHY", "LOW_OUTPUT", "HEALTHY", "HEALTHY"]),
        (2.0, "fog", [0.70, 1.0, 1.0, 0.70, 0.70, 0.70], ["HEALTHY", "BULB_OUT", "HEALTHY", "HEALTHY", "HEALTHY", "HEALTHY"]),
        (5.5, "fog", [0.70, 0.70, 1.0, 0.70, 0.70, 0.35], ["HEALTHY"] * 6),
        (1.0, "clear", [0.35, 0.35, 0.35, 0.35, 0.35, 0.35], ["BULB_OUT", "HEALTHY", "HEALTHY", "HEALTHY", "LOW_OUTPUT", "HEALTHY"]),
        (3.5, "rain", [0.70, 0.70, 1.0, 1.0, 0.70, 0.70], ["HEALTHY", "HEALTHY", "HEALTHY", "HEALTHY", "BULB_OUT", "HEALTHY"]),
    ]

    total_poles = 0
    correct_fault_cls = 0
    tp = fp = fn = tn = 0
    correct_lamp_state = 0

    for idx, (hour, weather, cmds, faults) in enumerate(scenarios):
        lux = compute_ambient_lux(hour, weather)
        vehs = [
            Vehicle(x_m=rng.uniform(12.0, 108.0), speed_mps=8.0, direction=rng.choice([1, -1]), kind="car")
            for _ in range(rng.randint(0, 3))
        ]
        peds = [
            Pedestrian(x_m=rng.uniform(15.0, 105.0), speed_mps=1.2, direction=1)
            for _ in range(rng.randint(0, 1))
        ]
        scene = SceneState(
            hour=hour,
            weather=weather,
            ambient_lux=lux,
            commanded_levels=cmds,
            actual_faults=faults,
            vehicles=vehs,
            pedestrians=peds,
            frame_index=idx,
        )
        frame = render_road_frame(scene)
        report = analyze_frame(frame, cmds, expected_weather=weather)

        for p_idx, p_res in enumerate(report.poles):
            total_poles += 1
            gt_fault = faults[p_idx]
            if p_res.fault_status == gt_fault:
                correct_fault_cls += 1

            is_gt_fault = gt_fault != "HEALTHY"
            is_pred_fault = p_res.fault_status != "HEALTHY"
            if is_gt_fault and is_pred_fault:
                tp += 1
            elif not is_gt_fault and is_pred_fault:
                fp += 1
            elif is_gt_fault and not is_pred_fault:
                fn += 1
            else:
                tn += 1

            # Check lamp ON/OFF binary state detection accuracy
            phys_on = scene.physical_output(p_idx) >= 0.15
            pred_on = p_res.detected_state != "OFF"
            if phys_on == pred_on:
                correct_lamp_state += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "frames_tested": len(scenarios),
        "pole_observations": total_poles,
        "lamp_on_off_accuracy_pct": round(100.0 * correct_lamp_state / total_poles, 2),
        "fault_type_accuracy_pct": round(100.0 * correct_fault_cls / total_poles, 2),
        "fault_precision": round(precision, 4),
        "fault_recall": round(recall, 4),
        "fault_f1": round(f1, 4),
        "confusion_counts": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
    }


def run_benchmarks(
    model: StreetLightMLP,
    seed: int = 123,
    verbose: bool = True,
) -> Tuple[Dict[str, object], Dict[str, List[Dict[str, object]]]]:
    """Run full 24-hour multi-controller & CV fault detection benchmarks."""
    if verbose:
        print("[1/3] Generating shared 24-hour urban traffic & weather trace...")
    trace = generate_traffic_trace(minutes=1440, seed=seed, scenario="mixed")

    fault_schedule = {2: "BULB_OUT"}  # Pole 3 bulb out during night window (20:00–24:00)

    if verbose:
        print("[2/3] Simulating Always-ON, Timer, LDR Rule, and AI MLP controllers...")
    all_summaries: Dict[str, Dict[str, float | int | str]] = {}
    all_logs: Dict[str, List[Dict[str, object]]] = {}

    for ctrl in ("always_on", "timer", "ldr_rule", "ai_mlp"):
        summary, logs = simulate_controller(
            name=ctrl,
            trace=trace,
            model=model,
            fault_schedule=fault_schedule,
            fault_window=(1200, 1440),
        )
        all_summaries[ctrl] = summary
        all_logs[ctrl] = logs

    # Add relative savings percentages for AI controller
    ai_kwh = float(all_summaries["ai_mlp"]["daily_kwh"])
    savings = {}
    for ref in ("always_on", "timer", "ldr_rule"):
        ref_kwh = float(all_summaries[ref]["daily_kwh"])
        pct = 100.0 * (ref_kwh - ai_kwh) / max(1e-9, ref_kwh)
        savings[f"vs_{ref}_pct"] = round(pct, 2)
        savings[f"vs_{ref}_annual_inr"] = round(
            float(all_summaries[ref]["annual_cost_inr"]) - float(all_summaries["ai_mlp"]["annual_cost_inr"]),
            0,
        )
        savings[f"vs_{ref}_annual_co2_kg"] = round(
            float(all_summaries[ref]["annual_co2_kg"]) - float(all_summaries["ai_mlp"]["annual_co2_kg"]),
            1,
        )

    if verbose:
        print("[3/3] Evaluating pixel-level CV lamp & fault detection accuracy...")
    cv_eval = evaluate_cv_fault_detection()

    benchmark_payload = {
        "corridor": {
            "num_poles": NUM_POLES,
            "road_length_m": ROAD_LENGTH_M,
            "rated_power_w_per_pole": RATED_POWER_W,
            "dim_levels": list(DIM_LEVELS),
            "scenario": "24h mixed weather (clear, fog, cloudy, rain) + 1 fault event",
        },
        "controllers": all_summaries,
        "ai_savings": savings,
        "cv_detection_benchmark": cv_eval,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "benchmark_summary.json"
    summary_path.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")

    # Export AI + comparison CSV log (every 5 minutes keeps CSV compact and readable)
    csv_path = RESULTS_DIR / "simulation_log.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "minute", "hour", "weather", "ambient_lux", "vehicles", "pedestrians",
            "ai_power_w", "ai_avg_dim_pct", "ldr_power_w", "timer_power_w", "always_on_power_w", "faults_active"
        ])
        for i in range(0, len(all_logs["ai_mlp"]), 5):
            la = all_logs["ai_mlp"][i]
            ll = all_logs["ldr_rule"][i]
            lt = all_logs["timer"][i]
            lo = all_logs["always_on"][i]
            writer.writerow([
                la["minute"], la["hour"], la["weather"], la["lux"], la["vehicles"], la["pedestrians"],
                la["power_w"], la["avg_dim_pct"], ll["power_w"], lt["power_w"], lo["power_w"], la["faults_active"]
            ])

    if verbose:
        print(f"  Daily Energy (6 poles): Always-ON={all_summaries['always_on']['daily_kwh']} kWh | "
              f"Timer={all_summaries['timer']['daily_kwh']} kWh | "
              f"LDR={all_summaries['ldr_rule']['daily_kwh']} kWh | "
              f"AI={ai_kwh} kWh")
        print(f"  AI Energy Savings: {savings['vs_always_on_pct']}% vs Always-ON | "
              f"{savings['vs_timer_pct']}% vs Timer | {savings['vs_ldr_rule_pct']}% vs LDR")
        print(f"  AI Safety Coverage: {all_summaries['ai_mlp']['safety_coverage_pct']}%")
        print(f"  CV Lamp ON/OFF Accuracy: {cv_eval['lamp_on_off_accuracy_pct']}% | "
              f"Fault F1: {cv_eval['fault_f1']:.4f}")
        print(f"  Saved summary -> {summary_path}")
        print(f"  Saved CSV log -> {csv_path}")

    return benchmark_payload, all_logs
