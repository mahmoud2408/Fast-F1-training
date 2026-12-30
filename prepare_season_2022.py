"""Download and prepare all 22 races from the 2022 season."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import fastf1
import numpy as np
import pandas as pd

from data_preparation.laps import clean_laps
from data_preparation.telemetry import (
    clean_telemetry, extract_telemetry, interpolate_telemetry_over_time,
    interpolate_track_geometry_and_telemetry,
)

YEAR = 2022
DRIVER = "HAM"
RACE_DRIVERS = {14: "RUS"}  # Hamilton retired on lap one at Spa.
RAW = "reference_driver_all_laps_telemetry.csv"
GRID = "reference_driver_all_laps_interpolated_telemetry.csv"
FILES = (f"arima/{RAW}", f"arima/{GRID}", "laps_clean.csv", "interpolated_curvature.csv")
RAW_COLUMNS = [
    "Time", "Distance", "X", "Y", "Speed", "Throttle", "Brake", "RPM", "nGear", "DRS",
    "LapID", "PointIndex", "Year", "GrandPrix", "Session", "Driver", "LapNumber",
    "LapTime_s", "Time_s", "Round",
]
GRID_COLUMNS = ["Time_s", "LapID", "Speed", "Distance", "Throttle", "Brake"]
LAP_COLUMNS = [
    "Driver", "Team", "LapNumber", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
    "Compound", "TyreLife", "FreshTyre", "PitInTime", "PitOutTime", "Year", "GrandPrix",
    "Session", "LapTime_s",
]
TRACK_COLUMNS = ["u", "s", "X", "Y", "dx", "dy", "ddx", "ddy", "Curvature", "ICC", "Radius_m", "GrandPrix"]


def prepare_race(event, root):
    name = event.EventName
    driver = RACE_DRIVERS.get(event.RoundNumber, DRIVER)
    destination = root / f"{event.RoundNumber:02d}"
    if all((destination / file).is_file() for file in FILES):
        return destination
    session = fastf1.get_session(YEAR, int(event.RoundNumber), "R")
    session.load(weather=False, messages=False)
    laps = clean_laps(session, YEAR, name, "R")
    laps = laps.loc[laps.Driver.eq(driver)].dropna(subset=["TyreLife", "FreshTyre", "Compound"])
    raw = clean_telemetry(extract_telemetry(session, YEAR, name, "R", driver, max_laps_per_driver=999))
    if raw.empty:
        raise ValueError(f"No telemetry for {driver}.")
    raw = raw.loc[raw.LapNumber.isin(laps.LapNumber)]
    samples = []
    for _, lap in raw.groupby("LapID"):
        good = lap.dropna(subset=["Time_s", "Speed", "Distance", "Throttle", "Brake", "X", "Y"])
        if good.Time_s.nunique() < 4:
            continue
        sampled = interpolate_telemetry_over_time(good, frequency_s=0.1)
        if len(sampled) >= 30 and np.isfinite(sampled.to_numpy(dtype=float)).all():
            samples.append(sampled)
    if len(samples) < 3:
        raise ValueError("Too few usable laps.")
    grid = pd.concat(samples, ignore_index=True)
    raw = raw.loc[raw.LapID.isin(grid.LapID)].dropna(subset=["Distance", "X", "Y"])
    laps = laps.loc[laps.LapNumber.isin(raw.LapNumber)]
    first_training_laps = sorted(raw.LapNumber.unique())[:int(0.8 * int(0.8 * len(samples)))]
    fastest = laps.loc[laps.LapNumber.isin(first_training_laps)].sort_values("LapTime_s").iloc[0].LapNumber
    curvature, _ = interpolate_track_geometry_and_telemetry(
        raw.loc[raw.LapNumber.eq(fastest)], smoothing=80.0, number_points=1500, per=True,
    )
    staging = root / f"{event.RoundNumber:02d}.partial"
    (staging / "arima").mkdir(parents=True, exist_ok=True)
    for frame, file in zip((raw, grid, laps, curvature), FILES):
        frame.to_csv(staging / file, index=False)
    staging.rename(destination)
    return destination


def assemble(races, output):
    if (output / "season_2022.csv").is_file():
        return
    if output.exists():
        raise FileExistsError(f"Dataset directory already exists without a manifest: {output}")
    staging = output.with_name(output.name + ".partial")
    (staging / "arima").mkdir(parents=True, exist_ok=True)
    coverage = []
    for index, (event, race) in enumerate(races):
        frames = [pd.read_csv(race / file) for file in FILES]
        raw, grid, laps, curvature = frames
        for frame in (raw, grid):
            frame["LapID"] = frame.LapID + int(event.RoundNumber) * 1000
        raw["Round"] = int(event.RoundNumber)
        curvature["GrandPrix"] = event.EventName
        for frame, file, columns in zip(frames, FILES, (RAW_COLUMNS, GRID_COLUMNS, LAP_COLUMNS, TRACK_COLUMNS)):
            frame.reindex(columns=columns).to_csv(
                staging / file, mode="a" if index else "w", header=not index, index=False,
            )
        coverage.append({"Round": event.RoundNumber, "GrandPrix": event.EventName, "Driver": raw.Driver.iloc[0],
                         "Laps": raw.LapID.nunique(), "Samples_10Hz": len(grid)})
    pd.DataFrame(coverage).to_csv(staging / "season_2022.csv", index=False)
    staging.rename(output)


def download_round(root, round_number, name):
    fastf1.Cache.enable_cache(str(root / "cache"))
    print(f"Round {round_number:02d} - {name}", flush=True)
    event = SimpleNamespace(RoundNumber=round_number, EventName=name)
    return prepare_race(event, root / "races")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory for cache, races and combined data.")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    cache = args.root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    races_dir = args.root / "races"
    races_dir.mkdir(exist_ok=True)
    schedule = fastf1.get_event_schedule(YEAR, include_testing=False, backend="fastf1")
    if list(schedule.RoundNumber) != list(range(1, 23)):
        raise ValueError("Expected 22 official race rounds in the 2022 schedule.")
    races, failed = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            (event, pool.submit(download_round, args.root, int(event.RoundNumber), event.EventName))
            for event in schedule.itertuples(index=False)
        ]
        for event, job in jobs:
            try:
                races.append((event, job.result()))
            except Exception as error:
                failed.append(event.EventName)
                print(f"  {event.EventName}: {error}", flush=True)
    if failed:
        parser.exit(1, "Missing races: " + ", ".join(failed) + "\n")
    assemble(races, args.root / "dataset")
    print(f"Prepared all {len(races)} races in {args.root / 'dataset'}.", flush=True)


if __name__ == "__main__":
    main()
