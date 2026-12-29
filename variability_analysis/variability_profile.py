# Compute one set of variability metrics per lap and add tyre compound, tyre age, and lap time.
import numpy as np
import pandas as pd

from variability_metrics import calculate_all_metrics

PCT_LOWER = 25
PCT_UPPER = 75


def load_lap_telemetry(path_interp, path_raw):
    """Load the interpolated lap telemetry at 100 Hz and join official lap numbers from the
    raw telemetry.
    """
    interp = pd.read_csv(path_interp)
    raw = pd.read_csv(path_raw)
    lap_number_map = raw[["LapID", "LapNumber"]].drop_duplicates().set_index("LapID")["LapNumber"]
    interp["LapNumber"] = interp["LapID"].map(lap_number_map)
    return interp


def calculate_speed_thresholds(df, p_lower=PCT_LOWER, p_upper=PCT_UPPER):
    """Calculate the lower and upper speed percentiles across the session."""
    speed_aggregated = df["Speed"].to_numpy()
    threshold_lower = float(pd.Series(speed_aggregated).quantile(p_lower / 100))
    threshold_upper = float(pd.Series(speed_aggregated).quantile(p_upper / 100))
    return threshold_lower, threshold_upper


def calculate_per_lap_metrics(df, threshold_lower, threshold_upper):
    """Compute variability metrics separately for each lap."""
    rows = []
    for lap_id, group in df.groupby("LapID"):
        group = group.sort_values("Time_s")
        speed = group["Speed"].to_numpy()
        dt = float(group["Time_s"].diff().median())
        metrics = calculate_all_metrics(speed, threshold_lower, threshold_upper, dt=dt)
        metrics["LapID"] = lap_id
        metrics["LapNumber"] = group["LapNumber"].iloc[0]
        rows.append(metrics)
    return pd.DataFrame(rows).sort_values("LapNumber").reset_index(drop=True)


def merge_with_metadata(df_metrics, laps_path, driver):
    """Join each lap with its lap time, tyre compound, and tyre age."""
    laps = pd.read_csv(laps_path)
    laps_driver = laps[laps["Driver"] == driver][
        ["LapNumber", "LapTime_s", "Compound", "TyreLife"]
    ]
    return df_metrics.merge(laps_driver, on="LapNumber", how="left")


def correlation_speed_by_position(df_telemetry, laps_path, driver, size_bin=100.0):
    """Group samples by distance and lap, then correlate each lap's average speed with tyre
    age within each track segment.
    """
    laps = pd.read_csv(laps_path)
    tyrelife_by_lap = laps[laps["Driver"] == driver].set_index("LapNumber")["TyreLife"]

    df = df_telemetry.copy()
    df["TyreLife"] = df["LapNumber"].map(tyrelife_by_lap)
    df = df.dropna(subset=["TyreLife"])

    track_length = df["Distance"].max()
    edges = np.arange(0, track_length + size_bin, size_bin)
    df['Segment'] = pd.cut(df["Distance"], edges)

    speed_by_lap_and_segment = df.groupby(["LapID", 'Segment'], observed=True)["Speed"].mean().unstack()
    tyrelife_by_lapid = df.groupby("LapID")["TyreLife"].first()

    r_by_segment = speed_by_lap_and_segment.corrwith(tyrelife_by_lapid).dropna()
    result = pd.DataFrame({
        'StartDistance_m': [segment.left for segment in r_by_segment.index],
        'EndDistance_m': [segment.right for segment in r_by_segment.index],
        'SpeedTyreLifeCorrelation': r_by_segment.to_numpy(),
    }).sort_values('StartDistance_m').reset_index(drop=True)
    return result
