# Plot order search, forecasts, errors, and experiment comparisons.
import os

import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


def plot_order_search(df_trace, order_selected, output_dir, filename, title):
    """Plot the finite AIC scores in ascending order and highlight the selected ARIMA
    order.
    """
    table = df_trace[np.isfinite(df_trace["AIC"])].sort_values("AIC").reset_index(drop=True)
    x = np.arange(len(table))
    colors = ["#d62728" if order == str(order_selected) else "#1f77b4" for order in table['Order']]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, table["AIC"], color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(table['Order'], rotation=30, ha="right")
    ax.set_ylabel("AIC")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_predicted_vs_actual(result, output_dir, filename, title, n_points=300):
    """Plot the first test samples with both observed speed and the one-step forecast."""
    observations = result['observations'][:n_points]
    predictions = result['predictions'][:n_points]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(observations, label='Observed speed', color="black", linewidth=1.2)
    ax.plot(predictions, label='One-step ARIMA forecast', color="#d62728", linewidth=1.0, alpha=0.8)
    ax.set_xlabel('Sample index in the test set')
    ax.set_ylabel('Speed (km/h)')
    ax.set_title(f"{title}\n(first {min(n_points, len(result['observations']))} of {len(result['observations'])} test samples)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_zoom_distance(result, distance_test, output_dir, filename, title,
                             distance_min, distance_max, marker_distance=None, marker_label=None):
    """Compare observed and predicted speed in a distance window on the first test lap that
    reaches the window.
    """
    dist = np.asarray(distance_test)
    in_window = (dist >= distance_min) & (dist <= distance_max)
    idx = np.where(in_window)[0]
    if len(idx) == 0:
        print(f"   (zoom {filename}: no test samples fall within [{distance_min}, {distance_max}])")
        return

    start = idx[0]
    end = start
    while end + 1 < len(dist) and in_window[end + 1] and dist[end + 1] > dist[end]:
        end += 1

    dist_window = dist[start:end + 1]
    observations = result['observations'][start:end + 1]
    predictions = result['predictions'][start:end + 1]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dist_window, observations, label='Observed speed', color="black", linewidth=1.4, marker="o", markersize=3)
    ax.plot(dist_window, predictions, label='One-step ARIMA forecast', color="#d62728", linewidth=1.1, alpha=0.8, marker="o", markersize=3)
    if marker_distance is not None:
        ax.axvline(marker_distance, color="gray", linestyle="--", linewidth=1)
        ax.text(marker_distance, max(observations.max(), predictions.max()), marker_label or "",
                 ha="center", va="bottom", fontsize=9, color="gray")
    ax.set_xlabel('Distance within the lap (m)')
    ax.set_ylabel('Speed (km/h)')
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_zoom_lap(result, lap_test, lap, output_dir, filename, title):
    """Compare observed and predicted speed over the chosen test lap."""
    lap_test = np.asarray(lap_test)
    in_lap = lap_test == lap
    if not in_lap.any():
        print(f"   (zoom {filename}: lap {lap} is outside the test set)")
        return

    observations = result['observations'][in_lap]
    predictions = result['predictions'][in_lap]
    sample = np.arange(len(observations)) * 0.1  # At 10 Hz, samples are 0.1 seconds apart.

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sample, observations, label='Observed speed', color="black", linewidth=1.4, marker="o", markersize=3)
    ax.plot(sample, predictions, label='One-step ARIMA forecast', color="#d62728", linewidth=1.1, alpha=0.8, marker="o", markersize=3)
    ax.set_xlabel('Time within the lap (s)')
    ax.set_ylabel('Speed (km/h)')
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_errors(result, output_dir, filename, title):
    """Plot the distribution of prediction errors, computed as predicted minus observed
    speed.
    """
    errors = result['predictions'] - result['observations']

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(errors, bins=40, color="#9467bd", edgecolor="black", alpha=0.8)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel('Prediction error (km/h)')
    ax.set_ylabel('Frequency')
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_error_over_time(result, output_dir, filename, title):
    """Plot the prediction error in test sample order."""
    errors = result['predictions'] - result['observations']

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(errors, color="#9467bd", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel('Sample index in the test set')
    ax.set_ylabel('Prediction error (km/h)')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_acf_pacf(series, output_dir, filename, title, lags=40):
    """Plot autocorrelation and partial autocorrelation of the speed series at the modeling
    sample rate.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_acf(series, lags=lags, ax=ax1, color="#1f77b4")
    ax1.set_title("ACF")
    ax1.set_xlabel('Lag (samples at 10 Hz)')
    plot_pacf(series, lags=lags, ax=ax2, method="ywm", color="#d62728")
    ax2.set_title("PACF")
    ax2.set_xlabel('Lag (samples at 10 Hz)')
    fig.suptitle(title)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_error_vs_distance(distance_test, residuals, output_dir, filename, n_bins=20):
    """Aggregate absolute test errors into distance bins and return the bin statistics."""
    import pandas as pd
    distance_test = np.asarray(distance_test)
    error_abs = np.abs(np.asarray(residuals))
    bins = np.linspace(distance_test.min(), distance_test.max(), n_bins + 1)
    idx = np.digitize(distance_test, bins)
    mae_by_bin = [error_abs[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins))]
    n_by_bin = [int(np.sum(idx == i)) for i in range(1, len(bins))]
    centers = (bins[:-1] + bins[1:]) / 2

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(centers, mae_by_bin, marker="o", color="#1f77b4")
    ax.set_xlabel('Distance within the lap (m) \u2014 test section')
    ax.set_ylabel("MAE (km/h)")
    ax.set_title('Experiment 1 prediction error by track position')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")

    table = pd.DataFrame({
        'Segment': range(1, n_bins + 1),
        'StartDistance_m': bins[:-1], 'EndDistance_m': bins[1:],
        "MAE_kmh": mae_by_bin, 'PointCount': n_by_bin,
    })
    return table


def plot_error_vs_lap(lap_test, residuals, output_dir, filename):
    """Calculate and plot the mean absolute error for each test lap in chronological order."""
    import pandas as pd
    df_err = pd.DataFrame({"Lap": np.asarray(lap_test), "AbsErr": np.abs(np.asarray(residuals))})
    mae_by_lap = df_err.groupby("Lap")["AbsErr"].mean()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(mae_by_lap.index.astype(int).astype(str), mae_by_lap.values, marker="o", color="#d62728")
    ax.set_xlabel('Lap number (test set, chronological order)')
    ax.set_ylabel("MAE (km/h)")
    ax.set_title('Experiment 2 prediction error by test lap')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")
    return mae_by_lap


def plot_experiment_comparison(df_summary, output_dir, filename):
    """Compare the experiments using test MAE, RMSE, and the coefficient of determination."""
    x = np.arange(len(df_summary))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(x - width / 2, df_summary["MAE"], width=width, label="MAE", color="#1f77b4")
    ax1.bar(x + width / 2, df_summary["RMSE"], width=width, label="RMSE", color="#d62728")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_summary['Experiment'])
    ax1.set_ylabel('Test error (km/h)')
    ax1.set_title('Test MAE / RMSE')
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, df_summary["R2"], color="#2ca02c")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_summary['Experiment'])
    ax2.set_ylabel("$R^2$")
    ax2.set_title('Test coefficient of determination')
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle('Comparison of the two test experiments')
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")
