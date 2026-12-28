"""Synthetic dataset generation for AI automatic street light control.

Produces labeled multi-sensor samples combining ambient luminance, cyclic
time-of-day, weather severity, local & approaching traffic, pedestrian
presence, neighboring light state, and fault-compensation signals.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from .config import CLASS_NAMES, WEATHER_PROFILES


def compute_ambient_lux(hour: float, weather: str = "clear") -> float:
    """Compute realistic outdoor ambient lux (0.4 to ~1000) from solar elevation."""
    profile = WEATHER_PROFILES[weather]
    # Solar noon at 12:30, sunrise ~06:00, sunset ~18:30
    solar_angle = math.sin(math.pi * (hour - 6.0) / 12.5)
    if solar_angle > 0.0:
        base_lux = 12.0 + 980.0 * (solar_angle ** 1.35)
    else:
        # Smooth twilight transition around dusk/dawn
        twilight = max(0.0, 1.0 + solar_angle * 4.2)
        base_lux = 0.6 + 18.0 * (twilight ** 2.2)
    return max(0.4, base_lux * profile["lux_factor"])


def normalize_lux(lux: float) -> float:
    """Log-compress ambient lux into [0, 1] matching human/camera perception."""
    # log10(0.4) ~ -0.4, log10(1000) = 3.0 -> map [0.4, 1000] smoothly to [0, 1]
    clamped = max(0.4, min(1000.0, lux))
    return (math.log10(clamped) - math.log10(0.4)) / (math.log10(1000.0) - math.log10(0.4))


def oracle_lighting_class(
    lux: float,
    weather_severity: float,
    vehicle_local: float,
    pedestrian_nearby: float,
    approaching_traffic: float,
    neighbor_light: float,
    neighbor_fault: float,
) -> int:
    """Safety-first policy used to label synthetic training samples.

    Classes:
      0 = OFF (0%)     - Sufficient natural daylight
      1 = DIM (35%)    - Dark, calm corridor with no active road users
      2 = MEDIUM (70%) - Dusk/inclement weather, approaching traffic, or light usage
      3 = BRIGHT (100%)- Active vehicles + poor visibility, pedestrians in dark,
                         heavy traffic, or compensating for a neighboring faulty pole
    """
    # Effective darkness threshold rises slightly in rain/fog due to reduced contrast
    dark_trigger_lux = 26.0 + 38.0 * weather_severity
    dusk_trigger_lux = 68.0 + 75.0 * weather_severity

    if lux >= dusk_trigger_lux and weather_severity < 0.80:
        return 0  # OFF

    if lux >= dusk_trigger_lux and weather_severity >= 0.80:
        # Dense daytime fog: turn ON only when road users are present
        if vehicle_local > 0.25 or pedestrian_nearby > 0.5:
            return 2
        return 0

    if lux >= dark_trigger_lux:
        # Twilight / heavy rain transition zone
        if (vehicle_local > 0.45 or pedestrian_nearby > 0.5) and weather_severity >= 0.6:
            return 3
        if vehicle_local > 0.15 or pedestrian_nearby > 0.5 or approaching_traffic > 0.35:
            return 2
        if weather_severity >= 0.55 or neighbor_fault > 0.5:
            return 1
        return 0

    # Nighttime / dark corridor
    if neighbor_fault > 0.5 and (vehicle_local > 0.05 or pedestrian_nearby > 0.5 or approaching_traffic > 0.15):
        return 3
    if vehicle_local >= 0.52:
        return 3
    if pedestrian_nearby > 0.5 and (weather_severity >= 0.30 or lux < 12.0):
        return 3
    if vehicle_local > 0.12 and weather_severity >= 0.55:
        return 3
    if vehicle_local > 0.08 or pedestrian_nearby > 0.5 or approaching_traffic > 0.22:
        return 2
    if weather_severity >= 0.60 or neighbor_fault > 0.5:
        return 2
    if neighbor_light > 0.82:
        return 2
    return 1


def build_feature_vector(
    lux: float,
    hour: float,
    weather_severity: float,
    vehicle_count_local: int,
    pedestrian_nearby: bool,
    approaching_traffic: float,
    neighbor_light_level: float,
    neighbor_fault_flag: bool,
) -> List[float]:
    """Build the 9-element feature vector expected by the MLP model."""
    angle = 2.0 * math.pi * (hour % 24.0) / 24.0
    return [
        normalize_lux(lux),
        math.sin(angle),
        math.cos(angle),
        max(0.0, min(1.0, weather_severity)),
        max(0.0, min(1.0, vehicle_count_local / 4.0)),
        1.0 if pedestrian_nearby else 0.0,
        max(0.0, min(1.0, approaching_traffic)),
        max(0.0, min(1.0, neighbor_light_level)),
        1.0 if neighbor_fault_flag else 0.0,
    ]


def generate_synthetic_dataset(
    num_samples: int = 6000,
    seed: int = 42,
) -> Tuple[List[List[float]], List[int]]:
    """Generate noisy, diverse sensor scenarios covering all 4 lighting classes."""
    rng = random.Random(seed)
    weather_keys = list(WEATHER_PROFILES.keys())
    weather_weights = [0.46, 0.22, 0.18, 0.14]

    features: List[List[float]] = []
    labels: List[int] = []

    for i in range(num_samples):
        # Mix uniform hours with extra focus on dusk/dawn & night transitions
        mode = rng.random()
        if mode < 0.28:
            hour = rng.choice([rng.uniform(5.0, 8.0), rng.uniform(16.5, 20.0)])
        elif mode < 0.72:
            hour = rng.uniform(18.5, 29.5) % 24.0
        else:
            hour = rng.uniform(0.0, 24.0)

        weather = rng.choices(weather_keys, weights=weather_weights, k=1)[0]
        base_sev = WEATHER_PROFILES[weather]["severity"]
        true_lux = compute_ambient_lux(hour, weather)

        # Generate varied traffic and pedestrian states
        traffic_bucket = rng.random()
        if traffic_bucket < 0.36:
            veh_count = 0
        elif traffic_bucket < 0.65:
            veh_count = 1
        elif traffic_bucket < 0.85:
            veh_count = 2
        else:
            veh_count = rng.choice([3, 4])

        ped_nearby = rng.random() < (0.34 if 6.0 <= hour <= 23.0 else 0.14)
        approaching = max(0.0, min(1.0, (veh_count * 0.18) + rng.uniform(-0.1, 0.45)))
        if rng.random() < 0.25:
            approaching = 0.0

        neighbor_light = rng.choice([0.0, 0.35, 0.70, 1.0]) + rng.uniform(-0.08, 0.08)
        neighbor_light = max(0.0, min(1.0, neighbor_light))
        neighbor_fault = rng.random() < 0.16

        # True label from underlying physical state
        label = oracle_lighting_class(
            lux=true_lux,
            weather_severity=base_sev,
            vehicle_local=min(1.0, veh_count / 4.0),
            pedestrian_nearby=1.0 if ped_nearby else 0.0,
            approaching_traffic=approaching,
            neighbor_light=neighbor_light,
            neighbor_fault=1.0 if neighbor_fault else 0.0,
        )

        # Add realistic sensor / CV measurement noise to inputs
        noisy_lux = max(0.4, true_lux * rng.gauss(1.0, 0.06))
        noisy_sev = max(0.0, min(1.0, base_sev + rng.gauss(0.0, 0.03)))
        noisy_approaching = max(0.0, min(1.0, approaching + rng.gauss(0.0, 0.04)))
        noisy_neighbor = max(0.0, min(1.0, neighbor_light + rng.gauss(0.0, 0.03)))

        x = build_feature_vector(
            lux=noisy_lux,
            hour=hour,
            weather_severity=noisy_sev,
            vehicle_count_local=veh_count,
            pedestrian_nearby=ped_nearby,
            approaching_traffic=noisy_approaching,
            neighbor_light_level=noisy_neighbor,
            neighbor_fault_flag=neighbor_fault,
        )
        # Small label noise (1%) isn't used so evaluation reflects clean policy learning
        _ = i
        features.append(x)
        labels.append(label)

    return features, labels


def stratified_split(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, Tuple[List[List[float]], List[int]]]:
    """Perform stratified train / validation / test split."""
    rng = random.Random(seed)
    by_class: Dict[int, List[int]] = {c: [] for c in range(len(CLASS_NAMES))}
    for idx, label in enumerate(y):
        by_class[label].append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for c_indices in by_class.values():
        rng.shuffle(c_indices)
        n = len(c_indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_idx.extend(c_indices[:n_train])
        val_idx.extend(c_indices[n_train : n_train + n_val])
        test_idx.extend(c_indices[n_train + n_val :])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return {
        "train": ([list(X[i]) for i in train_idx], [y[i] for i in train_idx]),
        "val": ([list(X[i]) for i in val_idx], [y[i] for i in val_idx]),
        "test": ([list(X[i]) for i in test_idx], [y[i] for i in test_idx]),
    }


def class_distribution(y: Sequence[int]) -> Dict[str, int]:
    """Return human-readable class counts."""
    counts = {name: 0 for name in CLASS_NAMES}
    for label in y:
        counts[CLASS_NAMES[label]] += 1
    return counts
