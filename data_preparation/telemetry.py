# Extract and clean telemetry, resample it in time with CubicSpline, and reconstruct track
# geometry with splprep and splev.
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, splev, splprep

def clean_telemetry(tel):
    # A valid sample must have a speed reading.
    if "Speed" in tel.columns:
        tel = tel.dropna(subset=["Speed"]).copy()
        tel = tel[tel["Speed"] >= 0].copy()
    return tel

def extract_telemetry(session, year, gp, session_type, drivers=None, max_laps_per_driver=3):
    """Extract and combine telemetry from each selected driver's fastest valid laps. Keep
    lap identifiers and session metadata so later modules can match samples back to
    their laps.
    """
    laps = session.laps.pick_quicklaps()

    if drivers is not None:
        if isinstance(drivers, str):
            drivers = [drivers]
        laps = laps[laps["Driver"].isin(drivers)]
        if laps.empty:
            print(f"Warning: none of the drivers {drivers} has any valid laps in {year} {gp} ({session_type}).")
            return pd.DataFrame()

    rows = []
    lap_id = 1
    for drv in laps["Driver"].unique():
        best = laps[laps["Driver"] == drv].sort_values("LapTime").head(max_laps_per_driver)
        for _, lap in best.iterrows():
            try:
                tel = lap.get_telemetry()

                if tel.empty:
                    continue

                # Keep telemetry channels that exist in the source.
                keep = [c for c in ["Time","Distance","X","Y","Speed","Throttle","Brake","RPM","nGear","DRS"] if c in tel.columns]
                tel = tel[keep].copy()
                tel["LapID"] = lap_id
                tel["PointIndex"] = range(len(tel))
                tel["Year"] = year
                tel["GrandPrix"] = gp
                tel["Session"] = session_type
                tel["Driver"] = drv
                tel["LapNumber"] = lap["LapNumber"]
                tel["LapTime_s"] = lap["LapTime"].total_seconds()
                tel["Time_s"] = tel["Time"].dt.total_seconds()
                lap_id += 1
                rows.append(tel)
            except Exception as e:
                print(f"Warning: telemetry extraction failed for lap {lap['LapNumber']} of {drv}: {e}")
                continue

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def interpolate_telemetry_over_time(
    df_lap: pd.DataFrame, frequency_s: float = 0.1
) -> pd.DataFrame:
    """Resample one lap on a regular time grid with cubic splines. Use the requested sample
    interval and retain the original samples when the input has too few unique times or
    spans too little time.
    """
    columns_critical = ["Time_s", "Speed", "LapID"]
    if not all(col in df_lap.columns for col in columns_critical):
        return df_lap

    # 1. Sort by Time_s and remove duplicates so CubicSpline receives strictly increasing times.
    df_lap = (
        df_lap.sort_values("Time_s")
        .drop_duplicates(subset=["Time_s"])
        .copy()
    )

    # Require at least four unique samples for the default not-a-knot cubic interpolation.
    if len(df_lap) < 4:
        print(f"Warning: lap has only {len(df_lap)} valid points. Using the original samples because interpolation requires more points.")
        return df_lap

    # 2. Build the uniform time grid.
    time_min = df_lap["Time_s"].min()
    time_max = df_lap["Time_s"].max()
    time_regular = np.arange(time_min, time_max, frequency_s)

    if len(time_regular) == 0:
        print('Warning: the lap is too short to resample at the requested frequency. Using the original samples.')
        return df_lap

    df_interpolated = pd.DataFrame({"Time_s": time_regular})
    df_interpolated["LapID"] = df_lap["LapID"].iloc[0]

    # 3. Interpolate the telemetry channels on the uniform time grid.
    cs_speed = CubicSpline(
        df_lap["Time_s"].values, df_lap["Speed"].values
    )
    df_interpolated["Speed"] = cs_speed(time_regular)

    if "Distance" in df_lap.columns:
        cs_dist = CubicSpline(
            df_lap["Time_s"].values, df_lap["Distance"].values
        )
        df_interpolated["Distance"] = cs_dist(time_regular)

    # Interpolate pedal channels if present.
    for channel in ["Throttle", "Brake"]:
        if channel in df_lap.columns:
            channel_spline = CubicSpline(
                df_lap["Time_s"].values, df_lap[channel].values
            )
            df_interpolated[channel] = channel_spline(time_regular)

    return df_interpolated


def interpolate_track_geometry_and_telemetry(
    df_tel: pd.DataFrame,
    smoothing: float = 80.0,
    number_points: int = 1500,
    per: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Fit a parametric cubic spline to the lap coordinates and sample the track at regular
    progress intervals. Recompute cumulative distance, curvature, radius, and the corner
    complexity index (ICC), then align telemetry channels with the geometry. Return the
    samples and metadata about the fit.
    """
    # Sort samples by distance before fitting the track spline.
    df_tel = df_tel.sort_values(by="Distance").copy()

    # Convert FastF1 coordinates from decimetres to metres to match Distance and keep arc length,
    # curvature, and radius on the correct scale.
    axis_x = df_tel["X"].values / 10.0
    axis_y = df_tel["Y"].values / 10.0

    # 1. Fit parametric splines to X(u) and Y(u).
    tck, u_original = splprep([axis_x, axis_y], s=float(smoothing), per=per, k=3)

    # 2. Build a uniform progress grid on [0, 1].
    u_new = np.linspace(0.0, 1.0, number_points)

    # 3. Evaluate the coordinates and their analytical derivatives.
    x_corner, y_corner = splev(u_new, tck)
    dx, dy = splev(u_new, tck, der=1)
    ddx, ddy = splev(u_new, tck, der=2)

    x_arr, y_arr = np.array(x_corner, dtype=float), np.array(
        y_corner, dtype=float
    )
    dx_arr, dy_arr = np.array(dx, dtype=float), np.array(dy, dtype=float)
    ddx_arr, ddy_arr = np.array(ddx, dtype=float), np.array(ddy, dtype=float)

    # 4. Compute distance along the smoothed track.
    ds = np.hypot(np.diff(x_arr), np.diff(y_arr))
    s_cum = np.r_[0.0, np.cumsum(ds)]

    # 5. Calculate curvature from the spline derivatives.
    denom = np.power(dx_arr**2 + dy_arr**2, 1.5)
    denom = np.where(denom == 0, np.nan, denom)
    curvature = np.abs(dx_arr * ddy_arr - dy_arr * ddx_arr) / denom

    # 6. Combine the geometry and associated telemetry.
    data_dict = {
        "u": u_new,
        "s": s_cum,
        "X": x_arr,
        "Y": y_arr,
        "dx": dx_arr,
        "dy": dy_arr,
        "ddx": ddx_arr,
        "ddy": ddy_arr,
        "Curvature": curvature,
        "ICC": curvature,  # Corner Complexity Index (ICC).
        "Radius_m": 1.0 / np.where(curvature == 0, np.nan, curvature),
    }

    spline_track = pd.DataFrame(data_dict)

    meta = {
        "raw_points": int(len(df_tel)),
        "spline_points": int(len(spline_track)),
        "track_length_m": float(spline_track["s"].max()),
    }

    return spline_track, meta
