# Plot within-lap variability metrics.
import os

import matplotlib.pyplot as plt
import seaborn as sns

METRICS_DISTRIBUTION = [
    "CV_Speed_pct", "MAGE", "CONGA", "IFV_GFI",
]

LABELS = {
    "CV_Speed_pct": 'Speed CV (%)',
    "MAGE": "MAGE (km/h)",
    "CONGA": "CONGA (km/h)",
    "IFV_GFI": "IFV / GFI (km/h)",
    "TB_p25_pct": 'Time below p25 (%)',
    "AS_p75_m": 'Area above p75 (m)',
    "LapTime_s": 'Lap time (s)',
    "TyreLife": 'Tyre age (laps)',
}


def _label(col):
    return LABELS.get(col, col)


def plot_metric_distributions(df, output_dir, metrics=METRICS_DISTRIBUTION):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, metric in zip(axes.flat, metrics):
        sns.histplot(df[metric].dropna(), bins=12, ax=ax)
        ax.set_xlabel(_label(metric))
        ax.set_ylabel('Number of laps')
    fig.suptitle('Distribution of within-lap speed variability metrics')
    plt.tight_layout()
    path = os.path.join(output_dir, 'variability_metric_distributions.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def correlation_with_pace(df, metric):
    data = df.dropna(subset=[metric, "LapTime_s"])
    if len(data) < 2:
        return None
    return float(data[metric].corr(data["LapTime_s"]))


def correlation_with_tyrelife(df, metric):
    data = df.dropna(subset=[metric, "TyreLife"])
    if len(data) < 2:
        return None
    return float(data[metric].corr(data["TyreLife"]))


def plot_boxplot_by_compound(df, metric, output_dir):
    if "Compound" not in df.columns or df["Compound"].nunique() < 2:
        return
    plt.figure(figsize=(7, 6))
    sns.boxplot(x="Compound", y=metric, data=df, hue="Compound", legend=False)
    sns.stripplot(x="Compound", y=metric, data=df, color="black", alpha=0.5, size=4)
    plt.xlabel('Compound')
    plt.ylabel(_label(metric))
    plt.title(f"{_label(metric)} by tyre compound")
    plt.tight_layout()
    path = os.path.join(output_dir, f"boxplot_{metric.lower()}_by_compound.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_correlation_speed_tyrelife(table, output_dir):
    """Plot the correlation between speed and tyre age along the track, highlighting the
    lowest observed correlation.
    """
    centre = (table['StartDistance_m'] + table['EndDistance_m']) / 2
    worst = table['SpeedTyreLifeCorrelation'].idxmin()

    plt.figure(figsize=(12, 5))
    plt.plot(centre, table['SpeedTyreLifeCorrelation'], color="steelblue", linewidth=1.5)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.scatter(
        [centre.loc[worst]], [table.loc[worst, 'SpeedTyreLifeCorrelation']],
        color="firebrick", zorder=3, s=60,
        label=f"Minimum: r={table.loc[worst, 'SpeedTyreLifeCorrelation']:.2f} at {centre.loc[worst]:.0f} m",
    )
    plt.xlabel('Distance travelled (m)')
    plt.ylabel('$r$(Speed, tyre age)')
    plt.title('Correlation between speed and tyre age by track section')
    plt.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, 'speed_tyre_life_correlation_by_position.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_extreme_speed_profiles(df_telemetry, df_metrics, metric, output_dir):
    """Compare the speed profiles of the laps with the highest and lowest values of a
    variability metric.
    """
    data = df_metrics.dropna(subset=[metric])
    if len(data) < 2:
        return
    lap_max = data.loc[data[metric].idxmax(), "LapID"]
    lap_min = data.loc[data[metric].idxmin(), "LapID"]

    plt.figure(figsize=(12, 6))
    for lap_id, series_label in [(lap_max, 'Highest'), (lap_min, 'Lowest')]:
        lap = df_telemetry[df_telemetry["LapID"] == lap_id].sort_values("Distance")
        value = data.loc[data["LapID"] == lap_id, metric].iloc[0]
        plt.plot(lap["Distance"], lap["Speed"], label=f"{series_label} {_label(metric)} (lap {lap_id}, {value:.2f})")
    plt.xlabel('Distance (m)')
    plt.ylabel('Speed (km/h)')
    plt.title(f"Speed profiles for the highest and lowest {_label(metric)}")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, f"extreme_lap_speed_profiles_{metric.lower()}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")
