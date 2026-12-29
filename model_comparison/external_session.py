"""Build matched comparisons and observed-versus-predicted figures for an evaluation run."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ensemble_modeling.main import KEY, OBSERVED, PERSISTENCE
from lstm_modeling.main import test_metrics
from model_comparison.plots import COLORS, INK, plot_horizons, plot_one_step, plot_spatial, save, style_axes

MODELS = {
    "lstm": "LSTM", "bilstm": "BiLSTM", "deep-lstm": "Deep LSTM",
    "cnn-lstm": "CNN-LSTM", "cnn-bilstm": "CNN-BiLSTM",
    "slstm": "sLSTM", "mlstm": "mLSTM", "xlstm": "xLSTM",
    "attention": "LSTM + Attention", "seq2seq": "Seq2Seq LSTM",
    "arima": "ARIMA (hybrid baseline)", "arimax": "ARIMAX (hybrid baseline)",
    "arima-lstm": "ARIMA + LSTM", "arimax-lstm": "ARIMAX + LSTM",
    "arima-deep-lstm": "ARIMA + Deep LSTM", "ensemble": "50/50 Ensemble",
    "persistence": "Persistence",
}


def align(directory):
    sources = {}
    for model_id, name in MODELS.items():
        frame = pd.read_csv(directory / f"{model_id}_predictions.csv")
        if model_id == "seq2seq":
            frame = frame.loc[frame["HorizonSteps"].eq(1)].copy()
        frame["Time_s"] = frame["Time_s"].round(6)
        sources[name] = frame.set_index(KEY, verify_integrity=True)[[OBSERVED, PERSISTENCE, "PredictedSpeed_kmh"]]
    reference = sources["LSTM"][[OBSERVED, PERSISTENCE]]
    common = reference.index
    for source in sources.values():
        common = common.intersection(source.index)
    if common.empty:
        raise ValueError("No common one-step forecast targets.")
    reference = reference.loc[common]
    aligned = reference[[OBSERVED]].copy()
    for name, source in sources.items():
        matched = source.loc[common]
        if not np.allclose(reference, matched[[OBSERVED, PERSISTENCE]], atol=1e-6, rtol=0):
            raise ValueError(f"{name} has different observed or persistence speeds on shared targets.")
        if not np.isfinite(matched.to_numpy()).all():
            raise ValueError(f"{name} has non-finite matched data.")
        aligned[name] = matched["PredictedSpeed_kmh"]
    return aligned.reset_index().sort_values(["LapNumber", "Time_s"])


def plot_years(current, baseline, label, reference_label, output):
    historic = baseline.loc[baseline.Protocol.eq("Common 0.1 s targets")].set_index("Model")
    current = current.set_index("Model")
    history = current.join(historic[["MAE_kmh", "RMSE_kmh", "TestSamples"]], rsuffix="_reference")
    history["MAE_change_kmh"] = history["MAE_kmh"] - history["MAE_kmh_reference"]
    history["RMSE_change_kmh"] = history["RMSE_kmh"] - history["RMSE_kmh_reference"]
    history.to_csv(output / "change_vs_reference.csv")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.8, 8.3), layout="constrained")
    y = np.arange(len(history))
    for axis, field in zip(axes, ["MAE_kmh", "RMSE_kmh"]):
        earlier, later = history[f"{field}_reference"], history[field]
        axis.hlines(y, earlier, later, color="#bac6ce", linewidth=1.6)
        axis.scatter(earlier, y, color="#758699", s=28, label=reference_label, zorder=3)
        axis.scatter(later, y, color="#167f72", s=28, label=label, zorder=3)
        axis.set(xlabel=f"{field.split('_')[0]} (km/h)")
        style_axes(axis, "x")
    axes[0].set_yticks(y, history.index)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("How accuracy changed between race editions", fontweight="bold", color=INK)
    save(fig, output, "comparison_between_years.png")


def plot_example(aligned, scores, lap_number, label, output, raw_telemetry):
    lap = aligned.loc[aligned.LapNumber.eq(lap_number)]
    best = scores.iloc[0]["Model"]
    shown = list(dict.fromkeys([best, "LSTM", "ARIMA (hybrid baseline)", "Persistence"]))
    palette = dict(zip(shown, ["#008477", "#2876a7", "#ae622c", "#8a8e96"]))
    time = lap["Time_s"]
    speed = lap[OBSERVED]
    braking = time.loc[speed.diff().idxmin()]

    fig, axes = plt.subplots(2, 1, figsize=(12.4, 7.3), layout="constrained")
    fig.suptitle(f"{label} · observed and predicted speed on lap {lap_number:g}", fontweight="bold", color=INK)
    for axis in axes:
        for model in shown:
            axis.plot(time, lap[model], linewidth=1.1, color=palette[model], label=model, alpha=0.88)
        axis.plot(time, speed, color=INK, linewidth=1.2, linestyle="--", label="Observed telemetry (resampled)")
        style_axes(axis, "y")
        axis.set(xlabel="Time since lap start (s)", ylabel="Speed (km/h)")
    axes[0].legend(frameon=False, ncol=3, loc="lower center")
    zoom = speed.loc[time.between(braking - 1.8, braking + 2.1)]
    if raw_telemetry is not None:
        raw = pd.read_csv(raw_telemetry, usecols=["LapNumber", "Time_s", "Speed"])
        raw = raw.loc[raw.LapNumber.eq(lap_number) & raw.Time_s.between(braking - 1.8, braking + 2.1)]
        axes[1].scatter(raw["Time_s"], raw["Speed"], color=INK, s=22, zorder=5, label="Raw speed samples")
        axes[1].legend(handles=[axes[1].collections[-1]], loc="upper right", frameon=False)
    axes[1].set(xlim=(braking - 1.8, braking + 2.1), ylim=(zoom.min() - 13, zoom.max() + 13),
                title="Detail around the sharpest deceleration of this lap")
    save(fig, output, "observed_vs_predicted.png")

    residuals = lap[scores["Model"].tolist()].sub(speed, axis=0)
    limit = 1.1 * np.abs(residuals.to_numpy()).max()
    fig, axes = plt.subplots(6, 3, figsize=(13.6, 11.5), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"{label} · signed errors on lap {lap_number:g}", fontweight="bold", color=INK)
    for axis, model in zip(axes.flat, residuals):
        axis.axhline(0, linewidth=0.7, color="#8f9ba7")
        axis.plot(time, residuals[model], linewidth=0.9, color=COLORS[model])
        axis.set_title(model, fontsize=9, color=INK)
        axis.set_ylim(-limit, limit)
        style_axes(axis, "y")
    axes.flat[-1].set_visible(False)
    fig.supxlabel("Time since lap start (s)")
    fig.supylabel("Predicted minus observed speed (km/h)")
    save(fig, output, "residuals_each_model.png")


def spatial_results(directory, scores, lap_number, label, output):
    spatial = pd.read_csv(directory / "spatial-cnn-bilstm_predictions.csv")
    columns = {"Spatial CNN-BiLSTM": "PredictedSpeed_kmh", "Mean training profile": "MeanProfileSpeed_kmh"}
    observed = spatial.loc[spatial["Observed"]]
    per_lap = pd.concat([
        test_metrics(frame, columns).assign(LapNumber=lap)
        for lap, frame in observed.groupby("LapNumber")
    ], ignore_index=True)
    per_lap.to_csv(output / "spatial_scores_by_lap.csv", index=False)
    spatial_scores = scores.loc[scores["Protocol"].eq("spatial profile")].copy()
    spatial_scores["Model"] = spatial_scores["ModelID"].map({
        "spatial-cnn-bilstm": "Spatial CNN-BiLSTM", "mean-profile": "Mean training profile",
    })
    plot_spatial(per_lap, spatial_scores, output)
    lap = spatial.loc[spatial.LapNumber.eq(lap_number)]
    fig, axis = plt.subplots(figsize=(11, 4.8), layout="constrained")
    series = (
        (OBSERVED, "Observed telemetry", INK),
        ("PredictedSpeed_kmh", "Spatial CNN-BiLSTM", "#168479"),
        ("MeanProfileSpeed_kmh", "Mean training profile", "#8f9ba7"),
    )
    for column, name, color in series:
        axis.plot(lap["Distance_m"], lap[column], linewidth=1.45, color=color, label=name)
    fig.suptitle(f"{label} · full-lap speed profile on lap {lap_number:g}", fontweight="bold", color=INK)
    axis.set(xlabel="Distance along the lap (m)", ylabel="Speed (km/h)")
    axis.legend(frameon=False)
    style_axes(axis, "y")
    save(fig, output, "spatial_observed_vs_predicted.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--session-label", required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-label", default="Monza 2022")
    parser.add_argument("--raw-telemetry", type=Path, help="Optional original speed samples for the example zoom.")
    args = parser.parse_args()
    aligned = align(args.evaluation)
    columns = {name: name for name in MODELS.values()}
    scores = test_metrics(aligned, columns).sort_values("MAE_kmh")
    by_lap = pd.concat([
        test_metrics(frame, columns).assign(LapNumber=lap)
        for lap, frame in aligned.groupby("LapNumber")
    ], ignore_index=True)
    lstm = by_lap.loc[by_lap.Model.eq("LSTM"), ["LapNumber", "MAE_kmh"]]
    example = lstm.loc[(lstm["MAE_kmh"] - lstm["MAE_kmh"].median()).abs().idxmin(), "LapNumber"]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(output / "aligned_predictions.csv", index=False)
    scores.to_csv(output / "common_one_step_scores.csv", index=False)
    by_lap.to_csv(output / "one_step_scores_by_lap.csv", index=False)
    plot_one_step(scores, len(aligned), len(lstm), output, args.session_label)
    plot_example(aligned, scores, example, args.session_label, output, args.raw_telemetry)
    metrics = pd.read_csv(args.evaluation / "metrics.csv")
    plot_horizons(metrics.loc[metrics.Protocol.eq("multi-step temporal")], output)
    spatial_results(args.evaluation, metrics, example, args.session_label, output)
    if args.reference:
        plot_years(scores, pd.read_csv(args.reference), args.session_label, args.reference_label, output)
    print(f"{len(aligned):,} common points across {len(lstm)} laps. Example lap: {example:g}.")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
