# Summarize and plot speed, throttle, brakes, gears, and DRS.
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection

# FastF1 DRS values of 10 or higher indicate that the movable rear wing is open. Lower values
# indicate available or disabled DRS.
DRS_ACTIVE_THRESHOLD = 10


def driver_speed_summary(telemetry):
    return (
        telemetry.groupby("Driver")["Speed"]
        .agg(["mean", "max", "std"])
        .sort_values("max", ascending=False)
        .reset_index()
    )


def plot_speed_profile(telemetry, output_dir, max_drivers=6):
    drivers = telemetry["Driver"].unique()[:max_drivers]
    plt.figure(figsize=(12, 6))
    for drv in drivers:
        data_driver = telemetry[telemetry["Driver"] == drv]
        best_lap_id = data_driver.loc[data_driver["LapTime_s"].idxmin(), "LapID"]
        data_lap = data_driver[data_driver["LapID"] == best_lap_id].sort_values("Distance")
        plt.plot(data_lap["Distance"], data_lap["Speed"], label=drv)
    plt.xlabel('Distance (m)')
    plt.ylabel('Speed (km/h)')
    plt.title("Speed profile on each driver's fastest lap")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, 'speed_by_distance.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_track_speed_map(reference_driver_telemetry, output_dir):
    """Colour the track by observed speed on the reference driver's fastest lap."""
    if reference_driver_telemetry.empty or "X" not in reference_driver_telemetry.columns:
        return
    lap_id = reference_driver_telemetry.loc[reference_driver_telemetry["LapTime_s"].idxmin(), "LapID"]
    data = reference_driver_telemetry[reference_driver_telemetry["LapID"] == lap_id].sort_values("Distance")
    x, y, speed = data["X"].values, data["Y"].values, data["Speed"].values

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    fig, ax = plt.subplots(figsize=(12, 9))
    lc = LineCollection(segments, cmap="viridis", linewidths=6)
    lc.set_array(speed[:-1])
    ax.add_collection(lc)
    ax.set_xlim(x.min() - 100, x.max() + 100)
    ax.set_ylim(y.min() - 100, y.max() + 100)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Track speed map on the reference driver's fastest lap")
    cbar = fig.colorbar(lc, ax=ax, shrink=0.7)
    cbar.set_label('Speed (km/h)', fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, 'track_speed_map.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_speed_distribution(telemetry, output_dir):
    plt.figure(figsize=(8, 6))
    sns.histplot(telemetry["Speed"], bins=50)
    plt.xlabel('Speed (km/h)')
    plt.title("Speed distribution on each driver's three fastest laps")
    plt.tight_layout()
    path = os.path.join(output_dir, 'speed_histogram.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_throttle_and_brake_profile(reference_driver_telemetry, output_dir):
    if reference_driver_telemetry.empty:
        return
    lap_id = reference_driver_telemetry["LapID"].min()
    data = reference_driver_telemetry[reference_driver_telemetry["LapID"] == lap_id].sort_values("Distance")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(data["Distance"], data["Throttle"], color="green")
    axes[0].set_ylabel('Throttle (%)')
    axes[1].plot(data["Distance"], data["Brake"].astype(float), color="red")
    axes[1].set_ylabel('Brake (active = 1)')
    axes[1].set_xlabel('Distance (m)')
    fig.suptitle('Throttle and brake profile over one lap of the reference driver')
    plt.tight_layout()
    path = os.path.join(output_dir, 'throttle_and_brake_profile.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_top_speed_by_driver(telemetry, output_dir):
    summary = telemetry.groupby("Driver")["Speed"].max().sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=summary.index, y=summary.values, hue=summary.index, legend=False)
    plt.xticks(rotation=45)
    plt.xlabel('Driver')
    plt.ylabel('Top speed (km/h)')
    plt.title("Top speed on each driver's three fastest laps")
    plt.tight_layout()
    path = os.path.join(output_dir, 'top_speed_bar_chart.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_drs_usage(telemetry, output_dir):
    if "DRS" not in telemetry.columns:
        return
    telemetry = telemetry.copy()
    telemetry['DRSActive'] = telemetry["DRS"] >= DRS_ACTIVE_THRESHOLD
    summary = telemetry.groupby("Driver")['DRSActive'].mean().sort_values(ascending=False) * 100
    plt.figure(figsize=(10, 6))
    sns.barplot(x=summary.index, y=summary.values, hue=summary.index, legend=False)
    plt.xticks(rotation=45)
    plt.xlabel('Driver')
    plt.ylabel('Telemetry points with active DRS (%)')
    plt.title("DRS use on each driver's three fastest laps")
    plt.tight_layout()
    path = os.path.join(output_dir, 'drs_usage_bar_chart.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_gear_usage_distribution(telemetry, output_dir):
    if "nGear" not in telemetry.columns:
        return
    gears = telemetry["nGear"].dropna().astype(int)
    plt.figure(figsize=(8, 6))
    sns.countplot(x=gears, hue=gears, legend=False)
    plt.xlabel('Gear')
    plt.ylabel('Number of telemetry samples')
    plt.title("Gear use on each driver's three fastest laps")
    plt.tight_layout()
    path = os.path.join(output_dir, 'gear_usage_distribution.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")
