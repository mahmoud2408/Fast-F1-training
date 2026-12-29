# Build pooled telemetry series for the held-out track section and held-out lap experiments.
import numpy as np
import pandas as pd

FACTOR_DOWNSAMPLING = 10
# Downsample from 100 Hz to 10 Hz. This preserves a 0.1 s interval and makes AIC order search practical.


def load_all_interpolated_laps(path_interp, path_raw):
    """Read the interpolated telemetry and attach the official lap number from the raw lap
    telemetry.
    """
    interp = pd.read_csv(path_interp)
    raw = pd.read_csv(path_raw)
    lap_number_map = raw[["LapID", "LapNumber"]].drop_duplicates().set_index("LapID")["LapNumber"]
    interp["LapNumber"] = interp["LapID"].map(lap_number_map)
    return interp


def downsample_by_lap(df, factor=FACTOR_DOWNSAMPLING):
    """Keep one sample per factor within each lap, preserving regular sampling."""
    parts = [group.sort_values("Time_s").iloc[::factor] for _, group in df.groupby("LapID")]
    return pd.concat(parts, ignore_index=True)


def add_track_difficulty(df, path_curvature):
    """Interpolate the corner complexity index (ICC) onto the distance of each telemetry
    sample. This track feature can be assigned before observing the speed target.
    """
    curvature = pd.read_csv(path_curvature)
    arc_distance = curvature["s"].to_numpy()
    icc = curvature["ICC"].to_numpy()

    df = df.copy()
    df["ICC"] = np.interp(df["Distance"], arc_distance, icc)
    return df


def add_tyre_features(df, path_laps_clean, driver_reference="HAM"):
    """Join tyre metadata for the reference driver by lap number. TyreLife gives the lap
    age and Compound_HARD indicates whether the car is on the hard compound. Both
    features remain constant within a lap.
    """
    laps = pd.read_csv(path_laps_clean)
    laps_driver = laps[laps["Driver"] == driver_reference].set_index("LapNumber")

    df = df.copy()
    df["TyreLife"] = df["LapNumber"].map(laps_driver["TyreLife"])
    df["Compound_HARD"] = df["LapNumber"].map((laps_driver["Compound"] == "HARD").astype(float))
    return df


EXOG_COLS = ["ICC", "TyreLife", "Compound_HARD"]


def build_track_section_experiment(df, development_fraction=0.8, exog_cols=EXOG_COLS):
    """Use the first development fraction of distance on each lap for development and
    reserve the rest for testing. Concatenate the respective sections across all laps
    and keep telemetry, features, and test distance aligned.
    """
    val_chunks, test_chunks = [], []
    val_exog_chunks, test_exog_chunks = [], []
    test_dist_chunks = []
    for _, group in df.groupby("LapID"):
        group = group.sort_values("Time_s")
        threshold = development_fraction * group["Distance"].max()
        is_development = group["Distance"] <= threshold
        val_chunks.append(group.loc[is_development, "Speed"])
        test_chunks.append(group.loc[~is_development, "Speed"])
        val_exog_chunks.append(group.loc[is_development, exog_cols])
        test_exog_chunks.append(group.loc[~is_development, exog_cols])
        test_dist_chunks.append(group.loc[~is_development, "Distance"])

    series_development = pd.concat(val_chunks, ignore_index=True)
    series_test = pd.concat(test_chunks, ignore_index=True)
    exog_development = pd.concat(val_exog_chunks, ignore_index=True)
    exog_test = pd.concat(test_exog_chunks, ignore_index=True)
    distance_test = pd.concat(test_dist_chunks, ignore_index=True)
    return series_development, series_test, exog_development, exog_test, distance_test


def build_lap_split_experiment(df, development_fraction=0.8, exog_cols=EXOG_COLS):
    """Use the earliest complete laps for development and the latest complete laps for
    testing. Keep lap numbers for reporting error by lap and align the features with
    each speed series.
    """
    laps_sorted = sorted(df["LapNumber"].dropna().unique())
    n_val = int(len(laps_sorted) * development_fraction)
    laps_development = laps_sorted[:n_val]
    laps_test = laps_sorted[n_val:]

    df_sorted = df.sort_values(["LapNumber", "Time_s"])
    is_development = df_sorted["LapNumber"].isin(laps_development)
    is_test = df_sorted["LapNumber"].isin(laps_test)
    series_development = df_sorted.loc[is_development, "Speed"].reset_index(drop=True)
    series_test = df_sorted.loc[is_test, "Speed"].reset_index(drop=True)
    exog_development = df_sorted.loc[is_development, exog_cols].reset_index(drop=True)
    exog_test = df_sorted.loc[is_test, exog_cols].reset_index(drop=True)
    lap_test = df_sorted.loc[is_test, "LapNumber"].reset_index(drop=True)
    return series_development, series_test, exog_development, exog_test, laps_development, laps_test, lap_test
