"""Read the prepared telemetry and create time windows within individual laps."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["Speed", "Throttle", "Brake", "Distance"]
SAMPLE_HZ = 10
DOWNSAMPLE_FACTOR = 10


@dataclass
class Windows:
    history: np.ndarray
    targets: pd.DataFrame
    future_speed: np.ndarray | None = None
    future_time: np.ndarray | None = None

    def observed_speed(self) -> np.ndarray:
        if self.future_speed is not None:
            return self.future_speed
        return self.targets["ObservedSpeed_kmh"].to_numpy()


def load_telemetry(
    data_dir: Path, *, downsample_factor: int = DOWNSAMPLE_FACTOR, features=FEATURES,
) -> pd.DataFrame:
    arima_dir = data_dir / "arima"
    telemetry = pd.read_csv(
        arima_dir / "reference_driver_all_laps_interpolated_telemetry.csv",
        usecols=["LapID", "Time_s", *features],
    )
    season = (data_dir / "season_2022.csv").is_file()
    session_columns = ["Round", "GrandPrix"] if season else []
    if season:
        downsample_factor = 1
    lap_numbers = pd.read_csv(
        arima_dir / "reference_driver_all_laps_telemetry.csv",
        usecols=["LapID", "LapNumber", *session_columns],
    ).drop_duplicates()

    telemetry = telemetry.merge(lap_numbers, on="LapID", how="left", validate="many_to_one")
    if telemetry["LapNumber"].isna().any():
        raise ValueError("Some telemetry laps have no matching race lap number.")
    if telemetry.duplicated(["LapID", "Time_s"]).any():
        raise ValueError("Interpolated telemetry contains duplicate times within a lap.")
    if not np.isfinite(telemetry[["Time_s", *features]].to_numpy(dtype=float)).all():
        raise ValueError("Interpolated telemetry contains missing or non-finite values.")

    telemetry = telemetry.sort_values([*session_columns, "LapNumber", "LapID", "Time_s"])
    sampled = telemetry.groupby("LapID").cumcount().mod(downsample_factor).eq(0)
    return telemetry.loc[sampled].reset_index(drop=True)


def split_laps(telemetry: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Reserve the last 20% of race laps for testing and split development chronologically."""
    if "Round" in telemetry:
        by_race = [split_laps(race.drop(columns="Round")) for _, race in telemetry.groupby("Round")]
        return {
            name: telemetry.loc[telemetry.LapID.isin(pd.concat([race[name].LapID for race in by_race]))]
            for name in by_race[0]
        }
    laps = np.sort(telemetry["LapNumber"].unique())
    development_end = int(0.8 * len(laps))
    train_end = int(0.8 * development_end)
    partitions = {
        "train": laps[:train_end],
        "validation": laps[train_end:development_end],
        "test": laps[development_end:],
    }
    if any(len(part) == 0 for part in partitions.values()):
        raise ValueError("At least three distinct laps are required for these splits.")
    return {name: telemetry[telemetry["LapNumber"].isin(part)] for name, part in partitions.items()}


def build_windows(
    telemetry: pd.DataFrame,
    lookback: int,
    mean: np.ndarray,
    scale: np.ndarray,
    *,
    features: list[str] = FEATURES,
    horizon: int = 1,
) -> Windows:
    histories = []
    targets = []
    future_speeds = []
    future_times = []
    offsets = np.arange(lookback)
    window_steps = lookback + horizon - 1

    for _, lap in telemetry.groupby("LapID", sort=False):
        if len(lap) <= window_steps:
            continue
        times = lap["Time_s"].to_numpy()
        regular = np.isclose(np.diff(times), 1 / SAMPLE_HZ, rtol=0, atol=1e-4)
        valid = np.lib.stride_tricks.sliding_window_view(regular, window_steps).all(axis=1)
        starts = np.flatnonzero(valid)
        if not len(starts):
            continue

        values = (lap[features].to_numpy(dtype=np.float32) - mean) / scale
        histories.append(values[starts[:, None] + offsets])
        target_columns = ["LapID", "LapNumber", "Time_s", "Speed"]
        if "StatisticalSpeed_kmh" in lap:
            target_columns.append("StatisticalSpeed_kmh")
        target_rows = lap.iloc[starts + lookback][target_columns].copy()
        target_rows = target_rows.rename(columns={"Speed": "ObservedSpeed_kmh"})
        target_rows["PersistenceSpeed_kmh"] = lap["Speed"].to_numpy()[starts + lookback - 1]
        if horizon > 1:
            indexes = starts[:, None] + lookback + np.arange(horizon)
            target_rows["ForecastOrigin_s"] = times[starts + lookback - 1]
            future_speeds.append(lap["Speed"].to_numpy()[indexes])
            future_times.append(times[indexes])
        targets.append(target_rows)

    if not histories:
        raise ValueError(f"No continuous window with {lookback} inputs and {horizon} targets in this split.")
    return Windows(
        np.concatenate(histories),
        pd.concat(targets, ignore_index=True),
        np.concatenate(future_speeds) if future_speeds else None,
        np.concatenate(future_times) if future_times else None,
    )

