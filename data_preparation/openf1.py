"""Adapt historical OpenF1 race telemetry to the model evaluation CSV schema."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from telemetry import interpolate_telemetry_over_time, interpolate_track_geometry_and_telemetry


def load_resource(folder, resource, **filters):
    path = folder / f"{resource}.json"
    if not path.exists():
        url = f"https://api.openf1.org/v1/{resource}?{urlencode(filters)}"
        with urlopen(url, timeout=90) as response:
            data = json.load(response)
        if not isinstance(data, list) or not data:
            raise ValueError(f"No data returned for {url}.")
        path.write_text(json.dumps(data), encoding="utf-8")
    frame = pd.read_json(path)
    if frame.empty or any(key not in frame or not frame[key].eq(value).all() for key, value in filters.items()):
        raise ValueError(f"{path} does not match the requested session and driver. Use a new output directory.")
    return frame


def sorted_telemetry(frame):
    frame["date"] = pd.to_datetime(frame["date"], format="mixed", utc=True)
    return frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def prepare(args):
    output = args.output_dir
    archive = output / "openf1"
    archive.mkdir(parents=True, exist_ok=True)
    session = load_resource(archive, "sessions", session_key=args.session_key)
    if len(session) != 1 or session["session_name"].iat[0] != "Race":
        raise ValueError("Expected one OpenF1 race session.")
    filters = {"session_key": args.session_key, "driver_number": args.driver_number}
    laps = load_resource(archive, "laps", **filters).sort_values("lap_number")
    stints = load_resource(archive, "stints", **filters)
    car = sorted_telemetry(load_resource(archive, "car_data", **filters))
    location = sorted_telemetry(load_resource(archive, "location", **filters))
    location = location.loc[location["x"].ne(0) | location["y"].ne(0)]
    start = pd.to_datetime(laps["date_start"], format="mixed", utc=True)
    stop = start + pd.to_timedelta(laps["lap_duration"], unit="s")
    laps = laps.assign(start=start, stop=stop.where(~stop.gt(start.shift(-1)), start.shift(-1)))
    pit_out = laps["is_pit_out_lap"].eq(True)
    eligible = laps.loc[~(pit_out | pit_out.shift(-1, fill_value=False) | laps["lap_number"].eq(1))]
    eligible = eligible.dropna(subset=["start", "stop"])

    raw_laps, lap_metadata = [], []
    for lap in eligible.itertuples(index=False):
        samples = car.loc[car["date"].between(lap.start, lap.stop, inclusive="left")].copy()
        if len(samples) < 4:
            print(f"Excluded lap {lap.lap_number}: fewer than four car telemetry samples.")
            continue
        time = (samples["date"] - lap.start).dt.total_seconds().to_numpy()
        if max(time[0], np.diff(time).max(), (lap.stop - lap.start).total_seconds() - time[-1]) > 1:
            print(f"Excluded lap {lap.lap_number}: car telemetry gap exceeds one second.")
            continue
        position_dates = (location["date"] - lap.start).dt.total_seconds()
        speed = samples["speed"].to_numpy()
        distance = cumulative_trapezoid(speed / 3.6, time, initial=0) + speed[0] / 3.6 * time[0]
        stint = stints.loc[stints["lap_start"].le(lap.lap_number) & stints["lap_end"].ge(lap.lap_number)]
        if len(stint) != 1:
            raise ValueError(f"Expected one tyre stint for lap {lap.lap_number}.")
        tyre = stint.iloc[0]
        age = int(tyre["tyre_age_at_start"] + lap.lap_number - tyre["lap_start"])
        metadata = {
            "LapID": lap.lap_number, "LapNumber": lap.lap_number, "LapTime_s": lap.lap_duration,
            "Year": int(session["year"].iat[0]), "GrandPrix": args.grand_prix, "Session": "R", "Driver": args.driver,
        }
        raw_laps.append(pd.DataFrame({
            **metadata, "Time_s": time, "Distance": distance, "Speed": speed,
            "Throttle": samples["throttle"].clip(0, 100).to_numpy(),
            "Brake": samples["brake"].gt(0).to_numpy(),
            "X": np.interp(time, position_dates, location["x"]),
            "Y": np.interp(time, position_dates, location["y"]),
        }))
        lap_metadata.append({
            **metadata, "TyreLife": age + 1, "FreshTyre": tyre["tyre_age_at_start"] == 0,
            "Compound": tyre["compound"],
        })

    raw = pd.concat(raw_laps, ignore_index=True)
    reference = raw.loc[raw["LapNumber"].eq(args.geometry_lap)]
    if reference.empty:
        raise ValueError(f"Geometry lap {args.geometry_lap} is unavailable.")
    curve, geometry = interpolate_track_geometry_and_telemetry(reference)
    arima = output / "arima"
    arima.mkdir(exist_ok=True)
    raw.to_csv(arima / "reference_driver_all_laps_telemetry.csv", index=False)
    pd.concat([interpolate_telemetry_over_time(lap, frequency_s=0.1) for lap in raw_laps], ignore_index=True).to_csv(
        arima / "reference_driver_all_laps_interpolated_telemetry.csv", index=False,
    )
    pd.DataFrame(lap_metadata).to_csv(output / "laps_clean.csv", index=False)
    curve.to_csv(output / "interpolated_curvature.csv", index=False)
    print(f"Prepared {len(raw_laps)} laps from {len(raw):,} car samples.")
    print(f"Reference lap {args.geometry_lap} gives a {geometry['track_length_m']:.1f} m track spline.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-key", type=int, required=True)
    parser.add_argument("--grand-prix", required=True)
    parser.add_argument("--driver-number", type=int, required=True)
    parser.add_argument("--driver", required=True, help="Three-letter driver abbreviation.")
    parser.add_argument("--geometry-lap", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
