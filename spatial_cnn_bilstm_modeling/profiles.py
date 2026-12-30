"""Create spatial grids and targets with geometry and scaling learned on training laps."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation.telemetry import interpolate_track_geometry_and_telemetry
from lstm_modeling.telemetry import split_laps
from spatial_cnn_bilstm_modeling.model import FEATURE_COUNT, POINTS_PER_LAP

COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "OTHER")
FEATURE_NAMES = [
    "LapProgress", "ProgressSin", "ProgressCos", "TrackX_m", "TrackY_m",
    "TangentX", "TangentY", "SignedCurvature", "LogRadius", "CurvatureGradient",
    "CurvatureBehind30m", "CurvatureAhead30m", "CurvatureAhead80m", "CurvatureAhead150m",
    "MaxAbsCurvatureAhead80m",
    "LapNumber", "TyreAgeAtLapStart", "FreshTyre",
    *[f"Compound_{name}" for name in COMPOUNDS],
]


@dataclass
class LapProfiles:
    inputs: np.ndarray
    speeds: np.ndarray
    laps: pd.DataFrame
    distances: np.ndarray | None = None


@dataclass
class ProfileExperiment:
    splits: dict[str, LapProfiles]
    distance: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    mean_speed: np.ndarray
    residual_scale: float
    reference_lap: int


def track_features(reference: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    track, _ = interpolate_track_geometry_and_telemetry(reference)
    span = float(reference["Distance"].max())
    if span <= 0 or track["s"].iloc[-1] <= 0:
        raise ValueError("The training reference lap has no usable track length.")

    progress = (np.arange(POINTS_PER_LAP) + 0.5) / POINTS_PER_LAP
    distance = progress * span
    arc = track["s"].to_numpy()
    length = arc[-1]
    query = progress * length
    dx, dy = track["dx"].to_numpy(), track["dy"].to_numpy()
    tangent = np.hypot(dx, dy)
    if (tangent <= 1e-8).any():
        raise ValueError("Track spline contains a degenerate tangent.")
    signed_curve = (dx * track["ddy"].to_numpy() - dy * track["ddx"].to_numpy()) / tangent**3

    def curvature_at(offset_m: float) -> np.ndarray:
        return np.interp((query + offset_m) % length, arc, signed_curve)

    curve = curvature_at(0)
    max_ahead = np.max(np.abs([curvature_at(offset) for offset in range(0, 81, 10)]), axis=0)
    geometry = np.column_stack((
        progress, np.sin(2 * np.pi * progress), np.cos(2 * np.pi * progress),
        np.interp(query, arc, track["X"]), np.interp(query, arc, track["Y"]),
        np.interp(query, arc, dx / tangent), np.interp(query, arc, dy / tangent),
        curve, np.log1p(1 / np.maximum(np.abs(curve), 1e-6)),
        (curvature_at(5) - curvature_at(-5)) / 10,
        curvature_at(-30), curvature_at(30), curvature_at(80), curvature_at(150), max_ahead,
    ))
    return distance, geometry


def make_profiles(
    metadata: pd.DataFrame,
    telemetry: pd.DataFrame,
    distance: np.ndarray,
    geometry: np.ndarray,
) -> LapProfiles:
    inputs, speeds = [], []
    by_lap = dict(tuple(telemetry.groupby("LapID", sort=False)))
    for lap in metadata.itertuples(index=False):
        if lap.LapID not in by_lap:
            raise ValueError(f"No interpolated telemetry for lap {lap.LapNumber:g}.")
        observed = by_lap[lap.LapID].sort_values("Distance").drop_duplicates("Distance")
        if len(observed) < 2:
            raise ValueError(f"Too few distance samples on lap {lap.LapNumber:g}.")
        profile = np.interp(
            distance, observed["Distance"], observed["Speed"], left=np.nan, right=np.nan,
        )
        if not np.isfinite(profile).any():
            raise ValueError(f"Lap {lap.LapNumber:g} does not cover the reference grid.")
        compound = lap.Compound if lap.Compound in COMPOUNDS else "OTHER"
        context = [lap.LapNumber, max(float(lap.TyreLife) - 1, 0), float(lap.FreshTyre)]
        context.extend(float(compound == value) for value in COMPOUNDS)
        inputs.append(np.column_stack((geometry, np.tile(context, (POINTS_PER_LAP, 1)))))
        speeds.append(profile)
    return LapProfiles(np.asarray(inputs, dtype=np.float32), np.asarray(speeds, dtype=np.float32), metadata)


def load_profile_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    arima = data_dir / "arima"
    lap_keys = ["LapID", "LapNumber", "Driver", "Year", "GrandPrix", "Session"]
    season = (data_dir / "season_2022.csv").is_file()
    if season:
        lap_keys.append("Round")
    raw = pd.read_csv(
        arima / "reference_driver_all_laps_telemetry.csv",
        usecols=[*lap_keys, "LapTime_s", "Distance", "X", "Y"],
    )
    metadata = raw[[*lap_keys, "LapTime_s"]].drop_duplicates().sort_values("LapNumber")
    if not season and metadata[["Driver", "Year", "Session"]].drop_duplicates().shape[0] != 1:
        raise ValueError("The module expects one reference driver in one session.")
    if not season and metadata.GrandPrix.nunique() != 1:
        raise ValueError("Multiple races require a prepared season dataset.")
    if metadata["LapID"].duplicated().any() or metadata.duplicated(["GrandPrix", "LapNumber"]).any():
        raise ValueError("Lap IDs and race lap numbers must identify distinct laps.")
    join_keys = ["Driver", "Year", "GrandPrix", "Session", "LapNumber"]
    tyre_columns = ["TyreLife", "FreshTyre", "Compound"]
    tyres = pd.read_csv(data_dir / "laps_clean.csv", usecols=[*join_keys, *tyre_columns])
    metadata = metadata.merge(tyres, on=join_keys, how="left", validate="one_to_one")
    if metadata[["TyreLife", "FreshTyre"]].isna().any().any():
        raise ValueError("Missing tyre age or fresh-tyre status in laps_clean.csv.")
    metadata["FreshTyre"] = metadata["FreshTyre"].astype(str).str.lower().map({"true": 1.0, "false": 0.0})
    if metadata["FreshTyre"].isna().any():
        raise ValueError("FreshTyre must contain boolean values.")
    telemetry = pd.read_csv(
        arima / "reference_driver_all_laps_interpolated_telemetry.csv",
        usecols=["LapID", "Distance", "Speed"],
    )
    if not np.isfinite(telemetry[["Distance", "Speed"]]).all().all():
        raise ValueError("Distance and speed samples must be finite.")
    return raw, metadata, telemetry


def prepare_profiles(data_dir: Path) -> ProfileExperiment:
    raw, metadata, telemetry = load_profile_data(data_dir)
    split_metadata = split_laps(metadata)
    reference = split_metadata["train"].sort_values("LapTime_s").iloc[0]
    distance, geometry = track_features(raw.loc[raw["LapID"].eq(reference.LapID)])
    if "Round" in metadata:
        tracks = {}
        for round_number, race in split_metadata["train"].groupby("Round"):
            fastest = race.sort_values("LapTime_s").iloc[0]
            tracks[round_number] = track_features(raw.loc[raw.LapID.eq(fastest.LapID)])
        splits = {}
        for name, laps in split_metadata.items():
            parts = []
            for round_number, race in laps.groupby("Round"):
                grid, features = tracks[round_number]
                observations = telemetry.loc[telemetry.LapID.isin(race.LapID)]
                part = make_profiles(race, observations, grid, features)
                part.distances = np.tile(grid, (len(race), 1))
                parts.append(part)
            splits[name] = LapProfiles(
                np.concatenate([part.inputs for part in parts]),
                np.concatenate([part.speeds for part in parts]),
                pd.concat([part.laps for part in parts], ignore_index=True),
                np.concatenate([part.distances for part in parts]),
            )
        distance = (np.arange(POINTS_PER_LAP) + 0.5) / POINTS_PER_LAP
    else:
        splits = {name: make_profiles(laps, telemetry, distance, geometry)
                  for name, laps in split_metadata.items()}
    train = splits["train"]
    if train.inputs.shape[1:] != (POINTS_PER_LAP, FEATURE_COUNT) or len(FEATURE_NAMES) != FEATURE_COUNT:
        raise ValueError("Unexpected spatial feature dimensions.")
    mean = train.inputs.mean(axis=(0, 1))
    scale = train.inputs.std(axis=(0, 1))
    scale[scale < 1e-6] = 1
    for name, part in splits.items():
        part.inputs = (part.inputs - mean) / scale
        if not np.isfinite(part.inputs).all():
            raise ValueError(f"Non-finite features in the {name} split.")

    counts = np.isfinite(train.speeds).sum(axis=0)
    covered = counts > 0
    covered_mean = np.nansum(train.speeds[:, covered], axis=0) / counts[covered]
    mean_speed = np.interp(distance, distance[covered], covered_mean).astype(np.float32)
    residual_scale = float(np.nanstd(train.speeds - mean_speed))
    if residual_scale < 1e-6:
        residual_scale = 1.0
    return ProfileExperiment(splits, distance, mean, scale, mean_speed, residual_scale, int(reference.LapNumber))
