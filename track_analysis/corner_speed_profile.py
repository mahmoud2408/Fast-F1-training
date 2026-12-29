# Combine corner geometry with observed minimum and entry speeds and brake use.
import numpy as np
import pandas as pd

WINDOW_ENTRY_M = 100.0


def _approach_window(tel_lap, s_start, window_m, track_length_m):
    """Select the approach samples before the start of a corner, wrapping at the finish
    line where necessary.
    """
    approach_start = (s_start - window_m) % track_length_m
    if approach_start < s_start:
        return tel_lap[(tel_lap["Distance"] >= approach_start) & (tel_lap["Distance"] < s_start)]
    return tel_lap[(tel_lap["Distance"] >= approach_start) | (tel_lap["Distance"] < s_start)]


def calculate_corner_speed_profile(telemetry, corners, track_length_m, window_entry_m=WINDOW_ENTRY_M):
    """For each corner, aggregate the minimum speed, entry speed, speed drop under braking,
    and brake use over the available reference driver laps.
    """
    if telemetry.empty or "Distance" not in telemetry.columns:
        return pd.DataFrame()

    lap_ids = telemetry["LapID"].unique()
    results = []

    for corner in corners:
        s_start, s_end = corner['s_start_m'], corner['s_end_m']
        vels_min, vels_entry, brakes_pct = [], [], []

        for lap_id in lap_ids:
            tel_lap = telemetry[telemetry["LapID"] == lap_id]
            in_corner = tel_lap[(tel_lap["Distance"] >= s_start) & (tel_lap["Distance"] <= s_end)]
            if in_corner.empty:
                continue

            vels_min.append(in_corner["Speed"].min())
            if "Brake" in in_corner.columns:
                brakes_pct.append(float((in_corner["Brake"] > 0.5).mean()) * 100)

            window = _approach_window(tel_lap, s_start, window_entry_m, track_length_m)
            if not window.empty:
                vels_entry.append(window["Speed"].max())

        if not vels_min:
            continue

        vel_min_mean = float(np.mean(vels_min))
        vel_entry_mean = float(np.mean(vels_entry)) if vels_entry else None

        results.append(
            {
                'CornerNumber': corner['CornerNumber'],
                'LapCount': len(vels_min),
                'MinSpeed_kmh': round(vel_min_mean, 1),
                'MinSpeedStd_kmh': round(float(np.std(vels_min)), 1) if len(vels_min) > 1 else 0.0,
                'EntrySpeed_kmh': round(vel_entry_mean, 1) if vel_entry_mean is not None else None,
                'BrakingSpeedDrop_kmh': round(vel_entry_mean - vel_min_mean, 1) if vel_entry_mean is not None else None,
                'BrakeUse_pct': round(float(np.mean(brakes_pct)), 1) if brakes_pct else None,
            }
        )

    return pd.DataFrame(results)
