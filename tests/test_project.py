"""Unit tests for AI Automatic Street Light Detection & Smart Control Simulation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.ai_controller import StreetLightMLP, evaluate_predictions
from src.config import MODELS_DIR, NUM_POLES, RESULTS_DIR
from src.dataset import build_feature_vector, compute_ambient_lux, generate_synthetic_dataset, stratified_split
from src.simulator import evaluate_cv_fault_detection, generate_traffic_trace, simulate_controller
from src.vision_detector import Pedestrian, SceneState, Vehicle, analyze_frame, render_road_frame


class TestDatasetAndMLP(unittest.TestCase):
    def test_ambient_lux_day_vs_night(self) -> None:
        noon_lux = compute_ambient_lux(12.5, "clear")
        night_lux = compute_ambient_lux(1.0, "clear")
        rain_noon = compute_ambient_lux(12.5, "rain")
        self.assertGreater(noon_lux, 500.0)
        self.assertLess(night_lux, 2.0)
        self.assertLess(rain_noon, noon_lux)

    def test_mlp_probabilities_sum_to_one(self) -> None:
        X, y = generate_synthetic_dataset(num_samples=240, seed=7)
        splits = stratified_split(X, y, seed=7)
        model = StreetLightMLP(layer_sizes=(9, 12, 8, 4), seed=7)
        model.fit(*splits["train"], *splits["val"], epochs=6, batch_size=32, verbose=False)
        probs = model.predict_proba(splits["test"][0][0])
        self.assertEqual(len(probs), 4)
        self.assertAlmostEqual(sum(probs), 1.0, places=5)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_save_and_load_identical_predictions(self) -> None:
        X, y = generate_synthetic_dataset(num_samples=160, seed=11)
        splits = stratified_split(X, y, seed=11)
        model = StreetLightMLP(layer_sizes=(9, 12, 8, 4), seed=11)
        model.fit(*splits["train"], *splits["val"], epochs=4, batch_size=32, verbose=False)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "weights.json"
            model.save(path)
            loaded = StreetLightMLP.load(path)
            for sample in splits["test"][0][:10]:
                self.assertEqual(model.predict(sample), loaded.predict(sample))

    def test_trained_model_accuracy_artifact(self) -> None:
        model_path = MODELS_DIR / "model_weights.json"
        metrics_path = RESULTS_DIR / "metrics.json"
        if not model_path.exists() or not metrics_path.exists():
            self.skipTest("Run python3 main.py --train first to generate artifacts.")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertGreater(metrics["test_metrics"]["accuracy"], 0.90)
        self.assertGreater(metrics["test_metrics"]["macro_f1"], 0.88)

        # Daylight clear scene should predict OFF (class 0)
        model = StreetLightMLP.load(model_path)
        x_day = build_feature_vector(
            lux=850.0, hour=12.5, weather_severity=0.0, vehicle_count_local=2,
            pedestrian_nearby=True, approaching_traffic=0.5, neighbor_light_level=0.0, neighbor_fault_flag=False,
        )
        self.assertEqual(model.predict(x_day), 0)

        # Pitch dark + vehicle + pedestrian + rain should predict BRIGHT (class 3)
        x_night = build_feature_vector(
            lux=0.8, hour=22.0, weather_severity=0.65, vehicle_count_local=2,
            pedestrian_nearby=True, approaching_traffic=0.5, neighbor_light_level=0.7, neighbor_fault_flag=False,
        )
        self.assertEqual(model.predict(x_night), 3)

    def test_empty_street_and_pedestrian_policy(self) -> None:
        model_path = MODELS_DIR / "model_weights.json"
        if not model_path.exists():
            self.skipTest("Run python3 main.py --train first to generate artifacts.")
        model = StreetLightMLP.load(model_path)

        # Clear night + NO traffic + NO people + NO approaching -> OFF (0)
        x_empty_clear = build_feature_vector(
            lux=0.6, hour=2.0, weather_severity=0.0, vehicle_count_local=0,
            pedestrian_nearby=False, approaching_traffic=0.0, neighbor_light_level=0.0, neighbor_fault_flag=False,
        )
        self.assertIn(model.predict(x_empty_clear), (0, 1))
        self.assertEqual(model.predict(x_empty_clear), 0)

        # Rain/fog night + NO traffic + NO people -> DIM (1), never MEDIUM/BRIGHT
        x_empty_fog = build_feature_vector(
            lux=0.4, hour=23.0, weather_severity=0.90, vehicle_count_local=0,
            pedestrian_nearby=False, approaching_traffic=0.0, neighbor_light_level=0.0, neighbor_fault_flag=False,
        )
        self.assertEqual(model.predict(x_empty_fog), 1)

        # Dusk + pedestrian walking (no cars) -> MEDIUM (2) or BRIGHT (3)
        x_ped_dusk = build_feature_vector(
            lux=32.0, hour=18.2, weather_severity=0.0, vehicle_count_local=0,
            pedestrian_nearby=True, approaching_traffic=0.0, neighbor_light_level=0.0, neighbor_fault_flag=False,
        )
        self.assertIn(model.predict(x_ped_dusk), (2, 3))

        # Deep night + pedestrian walking (no cars) -> BRIGHT (3)
        x_ped_night = build_feature_vector(
            lux=0.8, hour=22.5, weather_severity=0.0, vehicle_count_local=0,
            pedestrian_nearby=True, approaching_traffic=0.0, neighbor_light_level=0.0, neighbor_fault_flag=False,
        )
        self.assertEqual(model.predict(x_ped_night), 3)

    def test_evaluate_predictions_metrics(self) -> None:
        res = evaluate_predictions([0, 1, 2, 3, 0, 1], [0, 1, 2, 3, 0, 2])
        self.assertAlmostEqual(res["accuracy"], 5 / 6, places=3)


class TestComputerVisionDetector(unittest.TestCase):
    def test_detect_healthy_and_faulty_poles(self) -> None:
        cmds = [1.0, 1.0, 0.70, 0.0, 0.35, 1.0]
        faults = ["HEALTHY", "BULB_OUT", "HEALTHY", "STUCK_ON", "HEALTHY", "HEALTHY"]
        scene = SceneState(
            hour=23.0,
            weather="clear",
            ambient_lux=compute_ambient_lux(23.0, "clear"),
            commanded_levels=cmds,
            actual_faults=faults,
            vehicles=[Vehicle(x_m=30.0, speed_mps=8.0, direction=1, kind="car")],
            pedestrians=[Pedestrian(x_m=90.0, speed_mps=1.2, direction=-1)],
        )
        frame = render_road_frame(scene)
        report = analyze_frame(frame, cmds, expected_weather="clear")
        self.assertEqual(len(report.poles), NUM_POLES)
        self.assertEqual(report.poles[0].fault_status, "HEALTHY")
        self.assertEqual(report.poles[1].fault_status, "BULB_OUT")
        self.assertEqual(report.poles[3].fault_status, "STUCK_ON")
        self.assertGreaterEqual(report.total_detected_vehicles, 1)

    def test_daytime_unlit_poles_not_false_alarm(self) -> None:
        cmds = [0.0] * NUM_POLES
        scene = SceneState(
            hour=12.5,
            weather="clear",
            ambient_lux=compute_ambient_lux(12.5, "clear"),
            commanded_levels=cmds,
            actual_faults=["HEALTHY"] * NUM_POLES,
        )
        frame = render_road_frame(scene)
        report = analyze_frame(frame, cmds, expected_weather="clear")
        for pole in report.poles:
            self.assertEqual(pole.detected_state, "OFF")
            self.assertEqual(pole.fault_status, "HEALTHY")

    def test_cv_fault_benchmark_high_accuracy(self) -> None:
        stats = evaluate_cv_fault_detection()
        self.assertGreaterEqual(stats["lamp_on_off_accuracy_pct"], 90.0)
        self.assertGreaterEqual(stats["fault_f1"], 0.85)


class TestSimulatorBenchmark(unittest.TestCase):
    def test_ai_saves_energy_vs_baselines(self) -> None:
        model_path = MODELS_DIR / "model_weights.json"
        if not model_path.exists():
            self.skipTest("Run python3 main.py --train first to generate artifacts.")
        model = StreetLightMLP.load(model_path)
        trace = generate_traffic_trace(minutes=360, seed=5, scenario="mixed")
        s_on, _ = simulate_controller("always_on", trace)
        s_timer, _ = simulate_controller("timer", trace)
        s_ai, _ = simulate_controller("ai_mlp", trace, model=model)
        self.assertLess(s_ai["daily_kwh"], s_on["daily_kwh"])
        self.assertLess(s_ai["daily_kwh"], s_timer["daily_kwh"])
        self.assertGreaterEqual(s_ai["safety_coverage_pct"], 90.0)


if __name__ == "__main__":
    unittest.main()
