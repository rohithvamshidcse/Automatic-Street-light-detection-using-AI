"""CLI entry point for the AI Automatic Street Light Detection simulation.

Usage:
    python3 main.py --all
    python3 main.py --train --simulate --visuals --web
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ai_controller import StreetLightMLP, train_and_evaluate
from src.config import ASSETS_DIR, DOCS_DIR, MODELS_DIR, RESULTS_DIR
from src.simulator import run_benchmarks
from src.visualization import generate_all_visuals


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI-Based Automatic Street Light Detection & Smart Control (Software Simulation)"
    )
    parser.add_argument("--all", action="store_true", help="Run training, benchmarks, and visualizations")
    parser.add_argument("--train", action="store_true", help="Train the from-scratch MLP neural controller")
    parser.add_argument("--simulate", action="store_true", help="Run 24h benchmark and CV fault detection evaluation")
    parser.add_argument("--visuals", action="store_true", help="Generate charts, CV frames, and animated demo GIF")
    parser.add_argument("--samples", type=int, default=6000, help="Number of synthetic training samples")
    parser.add_argument("--epochs", type=int, default=55, help="Maximum training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    # Default to running full pipeline if no flags specified
    run_all = args.all or not (args.train or args.simulate or args.visuals)
    do_train = run_all or args.train
    do_simulate = run_all or args.simulate
    do_visuals = run_all or args.visuals

    print("=" * 68)
    print("  AI Automatic Street Light Detection & Smart Control Simulator")
    print("=" * 68)

    model: StreetLightMLP | None = None
    metrics: dict | None = None

    if do_train:
        model, metrics = train_and_evaluate(
            num_samples=args.samples,
            epochs=args.epochs,
            seed=args.seed,
            verbose=True,
        )
    else:
        model_path = MODELS_DIR / "model_weights.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found at {model_path}. Run with --train first.")
        model = StreetLightMLP.load(model_path)
        metrics_path = RESULTS_DIR / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    benchmark = None
    all_logs = None
    if do_simulate:
        print("\n--- 24-Hour Closed-Loop Simulation & CV Fault Benchmark ---")
        benchmark, all_logs = run_benchmarks(model=model, seed=123, verbose=True)

    if do_visuals:
        if metrics is None:
            metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
        if benchmark is None or all_logs is None:
            benchmark, all_logs = run_benchmarks(model=model, seed=123, verbose=False)
        print("\n--- Rendering Charts, Annotated CV Frames & Demo GIF ---")
        outputs = generate_all_visuals(model, metrics, benchmark, all_logs, assets_dir=ASSETS_DIR)
        for p in outputs:
            print(f"  Generated -> {Path(p).relative_to(ASSETS_DIR.parent)}")

    # Optional: inject latest model weights into docs/index.html if helper exists
    web_export_path = Path(__file__).parent / "src" / "web_export.py"
    if web_export_path.exists() and (DOCS_DIR / "index.html").exists():
        from src.web_export import sync_weights_to_web
        sync_weights_to_web(MODELS_DIR / "model_weights.json", RESULTS_DIR / "benchmark_summary.json", DOCS_DIR / "index.html")
        print(f"  Synced trained weights into -> docs/index.html")

    print("\nDone! Simulation artifacts ready.")


if __name__ == "__main__":
    main()
