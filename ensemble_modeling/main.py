"""Average saved ARIMA + Deep LSTM and Deep LSTM forecasts at equal weights."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lstm_modeling.main import test_metrics
from model_comparison.plots import plot_one_step

ROOT = Path(__file__).resolve().parents[1]
KEY = ["LapID", "LapNumber", "Time_s"]
OBSERVED = "ObservedSpeed_kmh"
PERSISTENCE = "PersistenceSpeed_kmh"
MODEL_COLUMNS = {
    "ARIMA + Deep LSTM": "HybridSpeed_kmh",
    "Deep LSTM": "DeepLSTMSpeed_kmh",
    "50/50 Ensemble": "EnsembleSpeed_kmh",
    "Persistence": PERSISTENCE,
}


def read_predictions(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=[*KEY, *columns])
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{path} has empty or non-finite predictions.")
    frame["Time_s"] = frame["Time_s"].round(6)
    return frame.set_index(KEY, verify_integrity=True)


def build_ensemble(results: Path) -> pd.DataFrame:
    columns = [OBSERVED, PERSISTENCE, "PredictedSpeed_kmh"]
    hybrid = read_predictions(results / "arima_deep_lstm_modeling/test_predictions.csv", columns)
    deep = read_predictions(results / "lstm_modeling/comparison/deep-lstm/test_predictions.csv", columns)
    return blend_predictions(hybrid, deep)


def blend_predictions(hybrid: pd.DataFrame, deep: pd.DataFrame) -> pd.DataFrame:
    common = hybrid.index.intersection(deep.index)
    if common.empty:
        raise ValueError("The two models have no common lap and time targets.")
    if not np.allclose(
        hybrid.loc[common, [OBSERVED, PERSISTENCE]],
        deep.loc[common, [OBSERVED, PERSISTENCE]],
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("The two runs disagree on observed or persistence speeds for matching targets.")

    aligned = hybrid.loc[common].rename(columns={"PredictedSpeed_kmh": "HybridSpeed_kmh"})
    aligned["DeepLSTMSpeed_kmh"] = deep.loc[common, "PredictedSpeed_kmh"]
    aligned["EnsembleSpeed_kmh"] = 0.5 * (aligned["HybridSpeed_kmh"] + aligned["DeepLSTMSpeed_kmh"])
    aligned["EnsembleError_kmh"] = aligned["EnsembleSpeed_kmh"] - aligned[OBSERVED]
    print(f"Matched {len(aligned):,} targets from {len(hybrid):,} hybrid and {len(deep):,} Deep LSTM rows.")
    return aligned.sort_index(level=["LapNumber", "Time_s"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-label", default="", help="Optional session name displayed in the figure.")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Parent of results/ and figures/.")
    args = parser.parse_args()

    results = args.output_dir / "results"
    aligned = build_ensemble(results)
    all_scores = test_metrics(aligned, MODEL_COLUMNS).sort_values("MAE_kmh")
    by_lap = pd.concat([
        test_metrics(lap, MODEL_COLUMNS).assign(LapID=lap_id, LapNumber=int(lap_number))
        for (lap_id, lap_number), lap in aligned.groupby(level=["LapID", "LapNumber"])
    ], ignore_index=True)

    project_path = results / "model_comparison/aligned_predictions.csv"
    project_scores = None
    if project_path.is_file():
        project = read_predictions(project_path, [OBSERVED])
        if not project.index.isin(aligned.index).all():
            raise ValueError("The project comparison has targets missing from the ensemble.")
        subset = aligned.loc[project.index]
        if not np.allclose(subset[OBSERVED], project[OBSERVED], atol=1e-6, rtol=0):
            raise ValueError("The project comparison and the ensemble have different observed speeds.")
        project_scores = test_metrics(subset, MODEL_COLUMNS).sort_values("MAE_kmh")

    tables = results / "ensemble_modeling"
    figures = args.output_dir / "figures" / "ensemble_modeling"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    aligned.reset_index().to_csv(tables / "test_predictions.csv", index=False)
    all_scores.to_csv(tables / "test_metrics.csv", index=False)
    by_lap.to_csv(tables / "scores_by_lap.csv", index=False)
    if project_scores is not None:
        project_scores.to_csv(tables / "metrics_on_project_targets.csv", index=False)

    plot_one_step(
        all_scores, len(aligned), aligned.index.get_level_values("LapID").nunique(),
        figures, args.session_label,
    )
    print(f"\nAll matched targets\n{all_scores.to_string(index=False)}")
    if project_scores is not None:
        print(f"\nProject comparison targets\n{project_scores.to_string(index=False)}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(f"Ensemble could not run: {error}") from error
