# Summarize and plot lap times, sector times, and tyre strategy.
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _sector_columns_to_seconds(laps):
    laps = laps.copy()
    for col in ["Sector1Time", "Sector2Time", "Sector3Time"]:
        if col in laps.columns:
            laps[col + "_s"] = pd.to_timedelta(laps[col]).dt.total_seconds()
    return laps


def driver_lap_summary(laps):
    return (
        laps.groupby("Driver")["LapTime_s"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .sort_values("median")
        .reset_index()
    )


def team_lap_summary(laps):
    if "Team" not in laps.columns:
        return pd.DataFrame()
    return (
        laps.groupby("Team")["LapTime_s"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .sort_values("median")
        .reset_index()
    )


def plot_lap_times_by_driver_boxplot(laps, output_dir):
    order = laps.groupby("Driver")["LapTime_s"].median().sort_values().index
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=laps, x="Driver", y="LapTime_s", order=order, hue="Driver", legend=False)
    plt.xticks(rotation=45)
    plt.xlabel('Driver')
    plt.ylabel('Lap time (s)')
    plt.title('Lap time distribution by driver')
    plt.tight_layout()
    path = os.path.join(output_dir, 'lap_times_by_driver_boxplot.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_lap_times_by_team_boxplot(laps, output_dir):
    if "Team" not in laps.columns:
        return
    order = laps.groupby("Team")["LapTime_s"].median().sort_values().index
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=laps, x="Team", y="LapTime_s", order=order, hue="Team", legend=False)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel('Team')
    plt.ylabel('Lap time (s)')
    plt.title('Lap time distribution by team')
    plt.tight_layout()
    path = os.path.join(output_dir, 'lap_times_by_team_boxplot.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_race_pace(laps, output_dir, top_n=6):
    fastest = laps.groupby("Driver")["LapTime_s"].median().sort_values().index[:top_n]
    subset = laps[laps["Driver"].isin(fastest)]
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=subset, x="LapNumber", y="LapTime_s", hue="Driver", marker="o")
    plt.xlabel('Lap number')
    plt.ylabel('Lap time (s)')
    plt.title(f"Race pace over time (top {top_n} drivers by median lap time)")
    plt.tight_layout()
    path = os.path.join(output_dir, 'race_pace_over_time.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_compound_effect(laps, output_dir):
    if "Compound" not in laps.columns:
        return
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=laps, x="Compound", y="LapTime_s", hue="Compound", legend=False)
    plt.xlabel('Tyre compound')
    plt.ylabel('Lap time (s)')
    plt.title('Lap time by tyre compound')
    plt.tight_layout()
    path = os.path.join(output_dir, 'lap_times_by_compound_boxplot.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_tyre_age_effect(laps, output_dir):
    if "TyreLife" not in laps.columns or "Compound" not in laps.columns:
        return
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=laps, x="TyreLife", y="LapTime_s", hue="Compound", alpha=0.6)
    plt.xlabel('Tyre age (laps)')
    plt.ylabel('Lap time (s)')
    plt.title('Tyre degradation by lap time and tyre age')
    plt.tight_layout()
    path = os.path.join(output_dir, 'tyre_degradation_scatter.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


COLOR_COMPOUND = {
    "SOFT": "#da291c",
    "MEDIUM": "#ffd12e",
    "HARD": "#8c8c8c",
    "INTERMEDIATE": "#43b02a",
    "WET": "#0067ad",
}


def _build_stints(laps):
    """Group consecutive laps by driver and tyre compound to reconstruct compound stints.
    The dataset does not identify a tyre change between sets of the same compound.
    """
    laps = laps.sort_values(["Driver", "LapNumber"]).copy()
    changed = laps.groupby("Driver")["Compound"].shift() != laps["Compound"]
    laps["_stint_id"] = changed.groupby(laps["Driver"]).cumsum()
    stints = (
        laps.groupby(["Driver", "_stint_id", "Compound"], observed=True)["LapNumber"]
        .agg(StartLap="min", EndLap="max")
        .reset_index()
        .drop(columns="_stint_id")
    )
    return stints


def summarize_tyre_strategy(laps):
    """Return the driver, compound, start lap, and end lap for each reconstructed stint."""
    if "Compound" not in laps.columns:
        return pd.DataFrame()
    return _build_stints(laps).sort_values(["Driver", 'StartLap']).reset_index(drop=True)


def plot_tyre_strategy(laps, output_dir):
    """Draw a horizontal bar for each driver's stint and colour it by tyre compound."""
    if "Compound" not in laps.columns:
        return
    stints = _build_stints(laps)
    order = laps.groupby("Driver")["LapTime_s"].median().sort_values().index.tolist()
    compounds_present = [c for c in COLOR_COMPOUND if c in stints["Compound"].unique()]

    fig, ax = plt.subplots(figsize=(12, 0.35 * len(order) + 2))
    for i, driver in enumerate(order):
        for _, stint in stints[stints["Driver"] == driver].iterrows():
            color = COLOR_COMPOUND.get(stint["Compound"], "#999999")
            ax.barh(
                i, stint['EndLap'] - stint['StartLap'] + 1,
                left=stint['StartLap'] - 0.5, height=0.7,
                color=color, edgecolor="black", linewidth=0.5,
            )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel('Lap number')
    ax.set_ylabel('Driver')
    ax.set_title('Tyre strategy by driver')
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR_COMPOUND[c], edgecolor="black") for c in compounds_present]
    ax.legend(handles, compounds_present, title='Compound', bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    path = os.path.join(output_dir, 'tyre_strategy.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_sector_times(laps, output_dir, top_n=8):
    laps = _sector_columns_to_seconds(laps)
    sector_cols = [c for c in ["Sector1Time_s", "Sector2Time_s", "Sector3Time_s"] if c in laps.columns]
    if not sector_cols:
        return
    fastest = laps.groupby("Driver")["LapTime_s"].median().sort_values().index[:top_n]
    subset = laps[laps["Driver"].isin(fastest)]
    melted = subset.melt(
        id_vars="Driver", value_vars=sector_cols, var_name="Sector", value_name='Time_s'
    ).dropna()
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=melted, x="Driver", y='Time_s', hue="Sector")
    plt.xticks(rotation=45)
    plt.xlabel('Driver')
    plt.ylabel('Sector time (s)')
    plt.title(f"Sector times (top {top_n} drivers by median lap time)")
    plt.tight_layout()
    path = os.path.join(output_dir, 'sector_times_boxplot.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")
