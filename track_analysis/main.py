# Detect and classify corners, match them with telemetry, and validate geometry across circuits.
import argparse
import os

import pandas as pd

from corner_detection import detect_corners, classify_difficulty
from track_map import (
    plot_track_curvature_map,
    plot_numbered_corner_map,
    plot_corner_radius_vs_speed,
)
from corner_speed_profile import calculate_corner_speed_profile
from multi_circuit_validation import CIRCUITS, validate_circuit

# Monza corner names in track order. Other circuits should use corner numbers alone.
NAMES_MONZA = {
    1: "Rettifilo", 2: "Rettifilo",
    3: "Curva Grande",
    4: "Roggia", 5: "Roggia",
    6: "Lesmo 1",
    7: "Lesmo 2",
    8: "Ascari", 9: "Ascari", 10: "Ascari",
    11: "Parabolica",
}

# Use fixed output directories for each mode.
DATA_DIR = '../data'
FIGURES_DIR = '../figures/track_analysis'
TABLES_DIR = '../results/track_analysis'
MULTI_CIRCUIT_DATA_DIR = '../data/multi_circuit'
MULTI_CIRCUIT_FIGURES_DIR = '../figures/track_analysis/multi_circuit'
MULTI_CIRCUIT_TABLES_DIR = '../results/track_analysis/multi_circuit'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Analyze track difficulty from interpolated curvature.'
    )
    parser.add_argument(
        '--mode', type=str, default='track', choices=['track', 'multi_circuit'],
        help='layout: reference session difficulty map (default). '
             'multicircuit: it validates the geometric reconstruction in several circuits.',
    )
    parser.add_argument(
        '--radius-threshold', type=float, default=300.0,
        help='Radius threshold (m) for classifying a point as part of a corner',
    )
    return parser.parse_args()


def run_track_analysis(args):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    print('Loading track geometry...')
    spline_track = pd.read_csv(os.path.join(DATA_DIR, 'interpolated_curvature.csv'))

    corners = detect_corners(spline_track, radius_threshold=args.radius_threshold)
    corners = classify_difficulty(corners)
    print(f"🏁 {len(corners)} corners detected (radius threshold: {args.radius_threshold} m).")

    summary = pd.DataFrame(
        [
            {
                'CornerNumber': c['CornerNumber'],
                'CornerName': NAMES_MONZA.get(c['CornerNumber'], ""),
                'MinRadius_m': round(c['MinRadius_m'], 1),
                'ApexDistance_m': round(c["s_apex_m"], 1),
                'Difficulty': c['Difficulty'],
            }
            for c in corners
        ]
    )

    # Use all clean laps of the reference driver, as in the modeling module, so each corner
    # profile represents more than the three fastest laps.
    telemetry_path = os.path.join(DATA_DIR, "arima", 'reference_driver_all_laps_interpolated_telemetry.csv')
    if os.path.exists(telemetry_path):
        print("Matching the track geometry to the driver's telemetry across all clean laps...")
        all_laps_telemetry = pd.read_csv(telemetry_path)
        track_length_m = float(spline_track["s"].max())
        profile = calculate_corner_speed_profile(all_laps_telemetry, corners, track_length_m)
        if not profile.empty:
            summary = summary.merge(profile, on='CornerNumber', how="left")
        else:
            print('Warning: corner speed profiles require telemetry with a Distance column.')
    else:
        print(f"Warning: could not find {telemetry_path}: skipping the comparison with observed telemetry.")

    r_radius_speed = None
    if 'MinSpeed_kmh' in summary.columns:
        data_valid = summary.dropna(subset=['MinRadius_m', 'MinSpeed_kmh'])
        if len(data_valid) >= 2:
            r_radius_speed = round(float(data_valid['MinRadius_m'].corr(data_valid['MinSpeed_kmh'])), 3)
            summary['RadiusSpeedCorrelation'] = r_radius_speed

    summary.to_csv(os.path.join(TABLES_DIR, 'track_corner_summary.csv'), index=False)
    print(summary.to_string(index=False))

    plot_track_curvature_map(spline_track, FIGURES_DIR, title_fontsize=18)
    plot_numbered_corner_map(spline_track, corners, FIGURES_DIR, names=NAMES_MONZA)
    if 'MinSpeed_kmh' in summary.columns:
        plot_corner_radius_vs_speed(summary, FIGURES_DIR, r=r_radius_speed)

    print('Track difficulty map complete.')


def run_multi_circuit(args):
    os.makedirs(MULTI_CIRCUIT_FIGURES_DIR, exist_ok=True)
    os.makedirs(MULTI_CIRCUIT_TABLES_DIR, exist_ok=True)

    print('Validating geometry reconstruction by circuit...')
    results = [
        r for r in (
            validate_circuit(name, MULTI_CIRCUIT_DATA_DIR, MULTI_CIRCUIT_FIGURES_DIR)
            for name in CIRCUITS
        )
        if r is not None
    ]

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(MULTI_CIRCUIT_TABLES_DIR, 'multi_circuit_validation.csv'), index=False)
    print("\n" + df.to_string(index=False))
    print('\nMulti-circuit validation complete.')


if __name__ == "__main__":
    args = parse_args()
    if args.mode == 'track':
        run_track_analysis(args)
    elif args.mode == 'multi_circuit':
        run_multi_circuit(args)
