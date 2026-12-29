"""Compare statistical forecasts and LSTM-corrected ARIMA(X) forecasts."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid_modeling.statistical import CURRENT_BASELINE, NEXT_BASELINE, add_exogenous, fit_baseline
from lstm_modeling.main import argument_parser, prepare_experiment, run_model, save_comparison
from lstm_modeling.model import SpeedLSTM
from lstm_modeling.telemetry import load_telemetry, split_laps

LABELS = {"arima-lstm": "ARIMA + LSTM", "arimax-lstm": "ARIMAX + LSTM"}


def hybrid_args(model_names: list[str], default: str, description: str) -> argparse.Namespace:
    parser = argument_parser(model_names, default)
    parser.description = description
    parser.add_argument("--order", type=int, nargs=3, metavar=("P", "D", "Q"), default=(2, 1, 1))
    args = parser.parse_args()
    if min(args.order) < 0:
        parser.error("--order requires three non-negative integers.")
    return args


def run_hybrid(
    name: str,
    label: str,
    args: argparse.Namespace,
    splits: dict[str, pd.DataFrame],
    results: Path,
    figures: Path,
    *,
    use_exogenous: bool = False,
    num_layers: int = 1,
) -> tuple[pd.DataFrame, np.ndarray, int, int]:
    stats_label = "ARIMAX" if use_exogenous else "ARIMA"
    order = tuple(args.order)
    print(f"\nFitting {stats_label}{order} on training laps")
    baseline = fit_baseline(splits["train"], order, args.lookback, use_exogenous)
    config = baseline.checkpoint_config(order)
    print(f"{stats_label} optimizer converged: {config['statistical_converged']}")
    with_forecasts = {part: baseline.forecasts(frame) for part, frame in splits.items()}
    data = prepare_experiment(args.lookback, splits=with_forecasts, speed_features=(NEXT_BASELINE,))
    if not all(
        np.isfinite(window.history).all() and np.isfinite(window.targets[CURRENT_BASELINE]).all()
        for window in data.windows.values()
    ):
        raise ValueError(f"{stats_label} produced non-finite forecasts in a usable window.")

    def build_hybrid(name, feature_count, hidden_size, lookback):
        return SpeedLSTM(
            feature_count, hidden_size, num_layers=num_layers, baseline_feature=-1,
        ), {**config, "num_layers": num_layers, "baseline_feature": -1}

    forecast, epoch, parameters = run_model(name, label, build_hybrid, data, args, results, figures)
    return data.windows["test"].targets, forecast, epoch, parameters


def main() -> None:
    args = hybrid_args(
        list(LABELS), "all", "Forecast speed 0.1 s ahead with ARIMA or ARIMAX and an LSTM correction.",
    )
    torch.set_num_threads(args.threads)
    data_dir = args.data_dir
    telemetry = load_telemetry(data_dir)
    names = list(LABELS) if args.model == "all" else [args.model]
    if "arimax-lstm" in names:
        telemetry = add_exogenous(telemetry, data_dir)
    splits = split_laps(telemetry)

    results = args.output_dir / "results" / "hybrid_modeling"
    figures = args.output_dir / "figures" / "hybrid_modeling"
    if args.model == "all":
        results /= "comparison"
        figures /= "comparison"
    comparison = None
    model_columns = {}
    model_details = []

    for name in names:
        use_exogenous = name == "arimax-lstm"
        stats_label = "ARIMAX" if use_exogenous else "ARIMA"
        label = LABELS[name]
        targets, forecast, epoch, parameters = run_hybrid(
            name, label, args, splits, results / name, figures / name, use_exogenous=use_exogenous,
        )
        keys = ["LapID", "LapNumber", "Time_s", "ObservedSpeed_kmh", "PersistenceSpeed_kmh"]
        if comparison is None:
            comparison = targets[keys].copy()
        elif not comparison[keys].equals(targets[keys]):
            raise ValueError("Hybrid models did not produce identical test windows.")
        baseline_column = f"{stats_label.lower()}_speed_kmh"
        hybrid_column = f"{name.replace('-', '_')}_speed_kmh"
        comparison[baseline_column] = targets[CURRENT_BASELINE].to_numpy()
        comparison[hybrid_column] = forecast
        model_columns[stats_label] = baseline_column
        model_columns[label] = hybrid_column
        model_details.append({"Model": label, "SelectedEpoch": epoch, "Parameters": parameters})

    if args.model == "all":
        model_columns["Persistence"] = "PersistenceSpeed_kmh"
        save_comparison(comparison, model_columns, pd.DataFrame(model_details), results, figures)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Hybrid experiment could not run: {error}") from error
