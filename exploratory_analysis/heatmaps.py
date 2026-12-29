# Plot race pace by driver and lap and correlations between telemetry channels.
import os

import matplotlib.pyplot as plt
import seaborn as sns


def driver_lap_pace_heatmap(laps, output_dir):
    table = laps.pivot_table(index="Driver", columns="LapNumber", values="LapTime_s")
    plt.figure(figsize=(14, 8))
    ax = sns.heatmap(table, cmap="RdYlGn_r", cbar_kws={"label": 'Lap time (s)'})
    cbar = ax.collections[0].colorbar
    cbar.set_label('Lap time (s)', fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    plt.xlabel('Lap number', fontsize=13)
    plt.ylabel('Driver', fontsize=13)
    plt.title('Race pace heatmap by driver and lap')
    plt.tight_layout()
    path = os.path.join(output_dir, 'driver_lap_pace_heatmap.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


LABELS_TELEMETRY = {"Speed": 'Speed', "Throttle": 'Throttle', "RPM": "RPM", "nGear": 'Gear'}


def telemetry_correlation_heatmap(telemetry, output_dir):
    columns = [c for c in ["Speed", "Throttle", "RPM", "nGear"] if c in telemetry.columns]
    if len(columns) < 2:
        return
    corr = telemetry[columns].corr().rename(columns=LABELS_TELEMETRY, index=LABELS_TELEMETRY)
    plt.figure(figsize=(7, 6))
    ax = sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
        annot_kws={"fontsize": 12},
    )
    ax.collections[0].colorbar.ax.tick_params(labelsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title("Telemetry correlations on each driver's three fastest laps")
    plt.tight_layout()
    path = os.path.join(output_dir, 'telemetry_correlation_heatmap.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")
