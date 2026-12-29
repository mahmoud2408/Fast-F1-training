"""Build comparison tables and figures from saved predictions and metrics."""

from pathlib import Path
import argparse
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lstm_modeling.main import test_metrics
from model_comparison.plots import plot_historical, plot_horizons, plot_laps, plot_one_step, plot_spatial

ROOT = Path(__file__).resolve().parents[1]
KEY = ["LapID", "LapNumber", "Time_s"]
OBSERVED = "ObservedSpeed_kmh"
PERSISTENCE = "PersistenceSpeed_kmh"
PREDICTED = "PredictedSpeed_kmh"
SCORE_COLUMNS = ["Model", "MAE_kmh", "RMSE_kmh", "R2", "TestSamples"]

SOURCES = {
    "lstm_modeling/comparison/comparison_predictions.csv": {
        "LSTM": "lstm_speed_kmh", "BiLSTM": "bilstm_speed_kmh", "Deep LSTM": "deep_lstm_speed_kmh",
    },
    "xlstm_modeling/comparison/comparison_predictions.csv": {
        "sLSTM": "slstm_speed_kmh", "mLSTM": "mlstm_speed_kmh", "xLSTM": "xlstm_speed_kmh",
    },
    "attention_modeling/test_predictions.csv": {"LSTM + Attention": PREDICTED},
    "cnn_lstm_modeling/test_predictions.csv": {"CNN-LSTM": PREDICTED},
    "cnn_bilstm_modeling/test_predictions.csv": {"CNN-BiLSTM": PREDICTED},
    "hybrid_modeling/comparison/comparison_predictions.csv": {
        "ARIMA (hybrid baseline)": "arima_speed_kmh",
        "ARIMAX (hybrid baseline)": "arimax_speed_kmh",
        "ARIMA + LSTM": "arima_lstm_speed_kmh",
        "ARIMAX + LSTM": "arimax_lstm_speed_kmh",
    },
    "arima_deep_lstm_modeling/test_predictions.csv": {"ARIMA + Deep LSTM": PREDICTED},
    "ensemble_modeling/test_predictions.csv": {"50/50 Ensemble": "EnsembleSpeed_kmh"},
}
SEQUENCE_SOURCE = "seq2seq_modeling/test_predictions.csv"
HISTORICAL_SCORES = "arima_modeling/arima_vs_arimax_ablation.csv"
HISTORICAL_PROTOCOL = "arima_modeling/experiment_summary.csv"
SPATIAL_SOURCE = "spatial_cnn_bilstm_modeling/test_profiles.csv"
SPATIAL_PROTOCOL = "Full-lap spatial profile"


def align_predictions(results: Path, sequence: pd.DataFrame):
    sources = []
    coverage = []
    for path, model_columns in (*SOURCES.items(), (SEQUENCE_SOURCE, {"Seq2Seq LSTM": PREDICTED})):
        frame = sequence.loc[sequence["HorizonSteps"].eq(1)].copy() if path == SEQUENCE_SOURCE else pd.read_csv(results / path)
        required = [*KEY, OBSERVED, PERSISTENCE, *model_columns.values()]
        frame = frame.loc[:, required]
        if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"{path} contains empty or non-finite one-step predictions.")
        frame["Time_s"] = frame["Time_s"].round(6)
        frame = frame.set_index(KEY, verify_integrity=True)
        predictions = frame.rename(columns={column: model for model, column in model_columns.items()})
        sources.append((path, predictions))
        coverage.extend({
            "Model": name, "Source": f"results/{path}", "SourceSamples": len(frame),
        } for name in model_columns)

    common = sources[0][1].index
    for _, frame in sources[1:]:
        common = common.intersection(frame.index)
    if common.empty:
        raise ValueError("The saved runs have no matching lap and time targets.")

    reference = sources[0][1].loc[common, [OBSERVED, PERSISTENCE]]
    aligned = [reference]
    for path, frame in sources:
        matched = frame.loc[common]
        if not np.allclose(reference, matched[[OBSERVED, PERSISTENCE]], rtol=0, atol=1e-6):
            raise ValueError(f"{path} has different observed or persistence speeds for matching targets.")
        aligned.append(matched.drop(columns=[OBSERVED, PERSISTENCE]))
    aligned = pd.concat(aligned, axis=1).reset_index().sort_values(["LapNumber", "Time_s"])
    aligned = aligned.rename(columns={PERSISTENCE: "Persistence"})

    coverage.append({
        "Model": "Persistence",
        "Source": f"results/{next(iter(SOURCES))}",
        "SourceSamples": len(sources[0][1]),
    })
    coverage = pd.DataFrame(coverage).assign(AlignedSamples=len(aligned))
    coverage["ExcludedSamples"] = coverage["SourceSamples"] - coverage["AlignedSamples"]
    return aligned, coverage


def score_one_step(aligned: pd.DataFrame):
    model_columns = {name: name for name in aligned.columns if name not in [*KEY, OBSERVED]}
    overall = test_metrics(aligned, model_columns)
    overall["MAE_Rank"] = overall["MAE_kmh"].rank(method="min").astype(int)
    overall["RMSE_Rank"] = overall["RMSE_kmh"].rank(method="min").astype(int)
    persistence_mae = overall.loc[overall["Model"].eq("Persistence"), "MAE_kmh"].iloc[0]
    overall["MAE_Reduction_vs_Persistence_pct"] = (
        (1 - overall["MAE_kmh"] / persistence_mae) * 100 if persistence_mae > 0 else np.nan
    )
    overall = overall.sort_values("MAE_Rank")
    per_lap = pd.concat([
        test_metrics(lap, model_columns).assign(LapNumber=int(lap_number))
        for lap_number, lap in aligned.groupby("LapNumber")
    ], ignore_index=True)
    return overall, per_lap[["LapNumber", *SCORE_COLUMNS]]


def score_horizons(sequence: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([
        test_metrics(frame, {"Seq2Seq LSTM": PREDICTED, "Persistence": PERSISTENCE}).assign(
            HorizonSteps=int(step), Horizon_s=float(frame["Horizon_s"].iloc[0]),
        )
        for step, frame in sequence.groupby("HorizonSteps")
    ], ignore_index=True)


def read_historical_scores(results: Path) -> pd.DataFrame:
    scores = pd.read_csv(results / HISTORICAL_SCORES)
    protocol = pd.read_csv(results / HISTORICAL_PROTOCOL)
    scores = scores.merge(protocol[["Experiment", "BestOrder", "N_train", "N_test"]],
                          on="Experiment", validate="many_to_one")
    return scores.rename(columns={
        "Experiment": "Protocol", "MAE": "MAE_kmh", "RMSE": "RMSE_kmh",
        "N_train": "DevelopmentSamples", "N_test": "TestSamples",
    })


def score_spatial(results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    profiles = pd.read_csv(results / SPATIAL_SOURCE)
    observed = profiles.loc[profiles["Observed"].eq(True)].copy()
    model_columns = {
        "Spatial CNN-BiLSTM": PREDICTED,
        "Mean training profile": "MeanProfileSpeed_kmh",
    }
    if observed.empty or not np.isfinite(observed[[OBSERVED, *model_columns.values()]]).all().all():
        raise ValueError(f"{SPATIAL_SOURCE} has missing predictions on observed positions.")
    if observed.duplicated(["LapID", "Distance_m"]).any():
        raise ValueError(f"{SPATIAL_SOURCE} has duplicate positions within a lap.")
    overall = test_metrics(observed, model_columns).assign(
        Protocol=SPATIAL_PROTOCOL, TestLaps=observed.LapNumber.nunique(),
    )
    per_lap = pd.concat([
        test_metrics(lap, model_columns).assign(LapNumber=int(lap_number))
        for lap_number, lap in observed.groupby("LapNumber")
    ], ignore_index=True)
    return overall, per_lap[["LapNumber", *SCORE_COLUMNS]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-label", default="", help="Optional session name displayed in the main figure.")
    args = parser.parse_args()
    results = ROOT / "results"
    sequence = pd.read_csv(results / SEQUENCE_SOURCE)
    aligned, coverage = align_predictions(results, sequence)
    overall, per_lap = score_one_step(aligned)
    horizons = score_horizons(sequence)
    historical = read_historical_scores(results)
    spatial, spatial_by_lap = score_spatial(results)

    common = overall.assign(Protocol="Common 0.1 s targets", Horizon_s=0.1, TestLaps=aligned.LapNumber.nunique())
    published = historical.assign(Horizon_s=0.1)
    joined = pd.concat([common, published, spatial], ignore_index=True)
    fields = [
        "Protocol", "Horizon_s", "Model", "TestSamples", "TestLaps",
        "MAE_kmh", "RMSE_kmh", "R2", "MAE_Rank", "RMSE_Rank",
        "MAE_Reduction_vs_Persistence_pct", "BestOrder", "DevelopmentSamples",
    ]
    joined = joined[fields]
    for column in ("MAE_Rank", "RMSE_Rank", "TestLaps", "DevelopmentSamples"):
        joined[column] = joined[column].astype("Int64")

    tables = results / "model_comparison"
    figures = ROOT / "figures" / "model_comparison"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    for name, frame in {
        "all_model_scores": joined,
        "scores_by_lap": per_lap,
        "seq2seq_by_horizon": horizons,
        "aligned_predictions": aligned,
        "source_coverage": coverage,
        "spatial_scores_by_lap": spatial_by_lap,
    }.items():
        frame.to_csv(tables / f"{name}.csv", index=False)

    plot_one_step(overall, len(aligned), aligned.LapNumber.nunique(), figures, args.session_label)
    plot_laps(per_lap, overall.Model.tolist(), figures)
    plot_horizons(horizons, figures)
    plot_historical(historical, figures)
    plot_spatial(spatial_by_lap, spatial, figures)
    print(f"Compared {len(overall)} forecasts on {len(aligned)} targets across {aligned.LapNumber.nunique()} laps.")
    print(f"Also reported {len(historical)} historical ARIMA and ARIMAX scores and {len(horizons) // 2} Seq2Seq horizons.")
    print(f"Reported the full-lap spatial model separately on {spatial.TestSamples.iloc[0]} observed positions.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(f"Comparison could not run: {error}") from error
