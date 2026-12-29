"""Publication-style plots for saved forecast comparisons."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#162638"
MUTED = "#536579"
GRID = "#dce5ed"
COLORS = {
    "LSTM": "#3678b4",
    "BiLSTM": "#3678b4",
    "Deep LSTM": "#3678b4",
    "sLSTM": "#168479",
    "mLSTM": "#168479",
    "xLSTM": "#168479",
    "LSTM + Attention": "#7654a1",
    "CNN-LSTM": "#275e99",
    "CNN-BiLSTM": "#275e99",
    "Seq2Seq LSTM": "#7654a1",
    "ARIMA + LSTM": "#b45d24",
    "ARIMAX + LSTM": "#b45d24",
    "ARIMA + Deep LSTM": "#b45d24",
    "50/50 Ensemble": "#168479",
    "ARIMA (hybrid baseline)": "#52667a",
    "ARIMAX (hybrid baseline)": "#52667a",
    "Persistence": "#8f9ba7",
    "ARIMA": "#52667a",
    "ARIMAX": "#168479",
}


def style_axes(axis, grid_axis: str) -> None:
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    axis.tick_params(colors=MUTED, length=0, pad=5)
    for spine in axis.spines.values():
        spine.set_visible(False)


def save(fig, output: Path, name: str) -> None:
    fig.savefig(output / name, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_one_step(
    scores: pd.DataFrame, sample_count: int, lap_count: int, output: Path, session_label: str,
) -> None:
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(12.8, max(7.0, 0.40 * len(scores) + 1.4)), layout="constrained",
    )
    subtitle = f"0.1 s ahead · {sample_count:,} samples across {lap_count} laps"
    if session_label:
        subtitle = f"{session_label} · {subtitle}"
    fig.suptitle(
        f"One-step speed forecasts on common targets\n{subtitle}",
        fontsize=16, fontweight="bold", color=INK,
    )
    positions = np.arange(len(scores))
    colors = [COLORS[name] for name in scores["Model"]]
    for axis, field, title in zip(axes, ["MAE_kmh", "RMSE_kmh"], ["MAE", "RMSE"]):
        bars = axis.barh(positions, scores[field], color=colors, height=0.65)
        axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=9, color=INK)
        axis.set(xlim=(0, scores[field].max() * 1.16), xlabel="Error (km/h)")
        axis.set_title(title, fontsize=12, color=INK)
        style_axes(axis, "x")
    axes[0].set_yticks(positions, scores["Model"])
    axes[0].invert_yaxis()
    save(fig, output, "one_step_comparison.png")


def plot_laps(scores: pd.DataFrame, model_order: list[str], output: Path) -> None:
    table = scores.pivot(index="Model", columns="LapNumber", values="MAE_kmh")
    table = table.reindex([name for name in model_order if name != "Persistence"])
    matrix = table.to_numpy()
    fig, axis = plt.subplots(figsize=(11.8, 6.6), layout="constrained")
    fig.suptitle("One-step error by test lap", fontsize=16, fontweight="bold", color=INK)
    image = axis.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
    axis.set_xticks(np.arange(len(table.columns)), [f"{number:g}" for number in table.columns])
    axis.set_yticks(np.arange(len(table.index)), table.index)
    axis.set_xlabel("Race lap")
    axis.set_title("MAE on shared targets (km/h) · persistence shown in the overall chart", color=MUTED)
    for (row, column), value in np.ndenumerate(matrix):
        shade = image.norm(value)
        axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                  color="white" if shade > 0.56 else INK, fontsize=9)
    axis.tick_params(length=0, pad=6, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=axis, label="MAE (km/h)", shrink=0.75)
    save(fig, output, "mae_by_lap.png")


def plot_horizons(scores: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    fig.suptitle("Seq2Seq error by forecast horizon", fontsize=16, fontweight="bold", color=INK)
    for axis, field, label in zip(axes, ("MAE_kmh", "RMSE_kmh"), ("MAE", "RMSE")):
        for model, rows in scores.groupby("Model", sort=False):
            axis.plot(rows["Horizon_s"], rows[field], marker="o", markersize=4, linewidth=2,
                      color=COLORS[model], linestyle="--" if model == "Persistence" else "-", label=model)
        axis.set(xlabel="Forecast horizon (s)", ylabel=f"{label} (km/h)", ylim=(0, None))
        style_axes(axis, "y")
        axis.legend(frameon=False, loc="upper left")
    save(fig, output, "seq2seq_horizons.png")


def plot_historical(scores: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True, layout="constrained")
    fig.suptitle("Historical ARIMA and ARIMAX experiments", fontsize=16, fontweight="bold", color=INK)
    for axis, (protocol, group) in zip(axes, scores.groupby("Protocol", sort=False)):
        locations = np.arange(2)
        ordered = group.set_index("Model")
        for index, name in enumerate(("ARIMA", "ARIMAX")):
            errors = ordered.loc[name, ["MAE_kmh", "RMSE_kmh"]].to_numpy(dtype=float)
            bars = axis.bar(locations + (index - 0.5) * 0.33, errors, width=0.33,
                            color=COLORS[name], label=name)
            axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=INK)
        axis.set_xticks(locations, ["MAE", "RMSE"])
        axis.set_title(f"{protocol.split('. ', 1)[-1]} · {group.TestSamples.iloc[0]:,} test samples",
                       fontsize=10, color=INK)
        axis.set_ylim(0, scores["RMSE_kmh"].max() * 1.27)
        style_axes(axis, "y")
        axis.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Error (km/h)")
    save(fig, output, "historical_arima_comparison.png")


def plot_spatial(per_lap: pd.DataFrame, overall: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(11, 4.8), layout="constrained")
    fig.suptitle("Full-lap speed profiles", fontsize=16, fontweight="bold", color=INK)
    laps = sorted(per_lap["LapNumber"].unique())
    positions = np.arange(len(laps))
    for index, (model, rows) in enumerate(per_lap.groupby("Model", sort=False)):
        mae = overall.loc[overall["Model"].eq(model), "MAE_kmh"].iloc[0]
        axis.bar(positions + (index - 0.5) * 0.36, rows.set_index("LapNumber").loc[laps, "MAE_kmh"],
                 width=0.36, color=("#168479", "#8f9ba7")[index], label=f"{model} · overall {mae:.2f} km/h")
    axis.set_xticks(positions, laps)
    axis.set(xlabel="Race lap", ylabel="Mean absolute error (km/h)")
    axis.set_title("Observed spatial positions only · separate from the 0.1 s forecast task", color=MUTED)
    axis.legend(frameon=False)
    style_axes(axis, "y")
    save(fig, output, "spatial_profile_comparison.png")
