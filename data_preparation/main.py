# Run the standard data pipeline, interpolation frequency comparison, or multi-circuit
# extraction.
import argparse
import os

import pandas as pd
import matplotlib.pyplot as plt

from laps import clean_laps
from save_csv import write_csv
from telemetry import extract_telemetry, clean_telemetry, interpolate_track_geometry_and_telemetry, interpolate_telemetry_over_time

from weather import extract_conditions, clean_conditions
from circuit import estimate_track_length

from compare_interpolation_frequencies import FREQUENCIES_S, COLOR_FREQUENCY, summarize_by_frequency
from extract_multiple_circuits import CIRCUITS, extract_circuit

# Each mode writes to a fixed output directory.
OUTPUT_DIR = '../data'
FIGURES_DIR = '../figures/data_preparation'
TABLES_DIR = '../data/compare_frequencies'
MULTI_CIRCUIT_DIR = '../data/multi_circuit'
LAP_ID_REFERENCE = 1
# Fastest lap used for the interpolation frequency comparison.


def parse_args():
    parser = argparse.ArgumentParser(
        description='Extract, clean, and prepare Formula 1 session data.'
    )
    parser.add_argument(
        '--mode', type=str, default="pipeline",
        choices=["pipeline", 'compare-frequencies', 'multi_circuit'],
        help='pipeline: standard extraction and cleaning (by default). '
             'compare -frequencies: compare interpolation frequencies (1s\u01480. 1s\u01480. 01s). '
             'multicircuit: it validates the geometric reconstruction in several circuits.',
    )
    parser.add_argument("--year", type=int, default=2023, help='Season year')
    parser.add_argument("--gp", type=str, default="Italian Grand Prix", help='Grand Prix name')
    parser.add_argument("--session", type=str, default="R", help='Session type (R, Q, FP1, FP2, FP3, S...)')
    parser.add_argument("--driver", type=str, default="HAM", help='Reference driver for telemetry and track geometry')
    parser.add_argument("--output-dir", help="Save a separate prepared session directory (pipeline mode).")
    args = parser.parse_args()
    if args.output_dir and args.mode != "pipeline":
        parser.error("--output-dir is only available in pipeline mode.")
    return args


def run_pipeline(args):
    # Import FastF1 only when loading a session. The frequency comparison uses local data.
    from session import load_session

    YEAR, GP, SESSION, DRIVER = args.year, args.gp, args.session, args.driver
    output_dir = args.output_dir or OUTPUT_DIR
    figures_dir = os.path.join(output_dir, "figures") if args.output_dir else FIGURES_DIR
    os.makedirs(output_dir, exist_ok=True)

    print('Starting data extraction, cleaning, and feature engineering...')

    # 1. Initialize and load the session.
    session = load_session(YEAR, GP, SESSION)

    # 2. Clean lap times.
    laps_clean = clean_laps(session, year=YEAR, gp=GP, session_type=SESSION)
    write_csv(laps_clean, "laps_clean.csv", output_dir)

    # 3. Extract high-frequency telemetry.
    top3_laps_telemetry = extract_telemetry(session, YEAR, GP, SESSION, drivers=None, max_laps_per_driver=3)
    top3_laps_telemetry = clean_telemetry(top3_laps_telemetry)

    reference_driver_telemetry = extract_telemetry(session, YEAR, GP, SESSION, drivers=DRIVER, max_laps_per_driver=3)
    reference_driver_telemetry = clean_telemetry(reference_driver_telemetry)

    if len(top3_laps_telemetry) > 0:
        write_csv(top3_laps_telemetry, 'all_drivers_top3_laps_telemetry.csv', output_dir)
    else:
        print('Warning: no valid telemetry for the three fastest laps per driver.')

    if len(reference_driver_telemetry) > 0:
        write_csv(reference_driver_telemetry, 'reference_driver_top3_laps_telemetry.csv', output_dir)
    else:
        print("Warning: no valid telemetry for the reference driver's three fastest laps.")

    # 4. Extract weather conditions.
    weather = extract_conditions(session, YEAR, GP, SESSION)
    weather = clean_conditions(weather)
    if len(weather) > 0:
        write_csv(weather, "weather.csv", output_dir)
    else:
        print('Warning: no weather data for this session.')

    # 5. Estimate track length.
    track_len = estimate_track_length(session)
    # 6. Reconstruct the track geometry from telemetry.
    if len(reference_driver_telemetry) > 0:

        # Fit a 2D parametric spline for the track and curvature.
        print(
            'Generating a 2D curvature map with splprep and splev...'
        )
        # Use the reference driver's fastest lap to reconstruct the track.
        lap_fastest_id = (
            laps_clean[laps_clean["Driver"] == DRIVER].sort_values("LapTime_s")
            .iloc[0]["LapNumber"]
        )
        df_lap_reference = reference_driver_telemetry[
            reference_driver_telemetry["LapNumber"] == lap_fastest_id
        ]

        if df_lap_reference.empty:
            df_lap_reference = reference_driver_telemetry[
                reference_driver_telemetry["LapID"] == reference_driver_telemetry["LapID"].iloc[0]
            ]

        spline_track, meta_track = interpolate_track_geometry_and_telemetry(
            df_lap_reference, smoothing=80.0, number_points=1500, per=True
        )

        spline_track.to_csv(
            os.path.join(output_dir, 'interpolated_curvature.csv'), index=False
        )
        print(
            f"Reconstructed 2D geometry. Estimated length: {meta_track['track_length_m']:.2f} m")

        # Plot the raw telemetry channels for the thesis section on data sources.
        os.makedirs(figures_dir, exist_ok=True)
        print('Plotting samples from the raw telemetry...')

        channels = [
            ("Speed", 'Speed (km/h)'),
            ("Throttle", 'Throttle (%)'),
            ("Brake", 'Brake (active)'),
            ("RPM", 'Engine speed (rpm)'),
            ("nGear", 'Gear'),
        ]
        fig, axes = plt.subplots(len(channels), 1, figsize=(10, 11), sharex=True)
        for ax, (col, label) in zip(axes, channels):
            ax.plot(df_lap_reference["Distance"], df_lap_reference[col],
                     marker="o", markersize=2.5, linewidth=0.8, color="tab:blue")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel('Distance (m)')
        fig.suptitle(
            f"Sample raw telemetry channels — {DRIVER}, lap "
            f"{int(lap_fastest_id)} ({GP} {YEAR}, {len(df_lap_reference)} samples)"
        )
        plt.tight_layout()
        path_channels = os.path.join(figures_dir, 'raw_telemetry_channels.png')
        plt.savefig(path_channels, dpi=150)
        plt.close(fig)
        print(f"   {path_channels}")

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(df_lap_reference["X"], df_lap_reference["Y"], s=12, color="black")
        ax.set_aspect("equal")
        # FastF1 supplies X and Y in decimetres. This figure uses the raw values. The track
        # interpolation routine converts them to metres.
        ax.set_xlabel('X (dm, FastF1 native unit)')
        ax.set_ylabel('Y (dm, FastF1 native unit)')
        ax.set_title(
            f"Raw position samples (X, Y) — {len(df_lap_reference)} samples, "
            f"{DRIVER}, lap {int(lap_fastest_id)}"
        )
        ax.grid(alpha=0.3)
        plt.tight_layout()
        path_pos = os.path.join(figures_dir, 'raw_position_samples.png')
        plt.savefig(path_pos, dpi=150)
        plt.close(fig)
        print(f"   {path_pos}")

    # 7. Save session metadata.
    info_path = os.path.join(output_dir, "circuit_info.txt")
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(f"Year: {YEAR}\nGP: {GP}\nSession: {SESSION}\n")
        f.write(f"Estimated track length (m): {track_len}\n")
    print(f"Saved circuit_info.txt in {info_path}")

    # 8. Export all clean laps of the reference driver for modeling and corner speed profiles.
    # Keep the three-fastest-laps CSV separate for exploratory analysis.
    arima_output_dir = os.path.join(output_dir, "arima")
    os.makedirs(arima_output_dir, exist_ok=True)

    print(f"Extracting all clean laps for {DRIVER} (for ARIMA modeling and track analysis)...")
    all_laps_telemetry = extract_telemetry(session, YEAR, GP, SESSION, drivers=DRIVER, max_laps_per_driver=999)
    all_laps_telemetry = clean_telemetry(all_laps_telemetry)
    print(f"   Laps extracted: {all_laps_telemetry['LapID'].nunique()} ({len(all_laps_telemetry)} raw telemetry samples)")
    write_csv(all_laps_telemetry, 'reference_driver_all_laps_telemetry.csv', arima_output_dir)

    print('Resampling each lap at 100 Hz...')
    laps_all_interp = []
    for lap_id in all_laps_telemetry["LapID"].unique():
        df_lap = all_laps_telemetry[all_laps_telemetry["LapID"] == lap_id]
        laps_all_interp.append(interpolate_telemetry_over_time(df_lap, frequency_s=0.01))

    df_all_interp = pd.concat(laps_all_interp, ignore_index=True)
    df_all_interp.to_csv(os.path.join(arima_output_dir, 'reference_driver_all_laps_interpolated_telemetry.csv'), index=False)
    print(f"   Done. {df_all_interp['LapID'].nunique()} interpolated laps, {len(df_all_interp)} samples.")

    print('Data preparation complete.')


def run_compare_frequencies(args):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    telemetry = pd.read_csv(os.path.join(OUTPUT_DIR, 'reference_driver_top3_laps_telemetry.csv'))
    df_lap = telemetry[telemetry["LapID"] == LAP_ID_REFERENCE].sort_values("Time_s")
    print(f"Reference lap (LapID={LAP_ID_REFERENCE}): {len(df_lap)} raw samples.")

    rows = []
    interpolations = {}
    for frequency_s in FREQUENCIES_S:
        row, interp = summarize_by_frequency(df_lap, frequency_s)
        rows.append(row)
        interpolations[frequency_s] = interp
        print(f"  {frequency_s} s ({row['SampleFrequency_Hz']} Hz): {row['PointsPerLap']} samples, "
              f"~{row['MeanSampleSpacing_m']} m between samples, "
              f"{row['PointsIn1.5sBrakingWindow']} samples in a 1.5 s braking window.")

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(TABLES_DIR, 'interpolation_frequency_comparison.csv'), index=False)

    # Zoom in on the Rettifilo braking zone, around 850 to 1000 m into the reference lap.
    ini, end = 850.0, 1000.0
    raw_zone = df_lap[(df_lap["Distance"] >= ini) & (df_lap["Distance"] <= end)]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(raw_zone["Distance"], raw_zone["Speed"], color="black", s=18, zorder=5, label='Raw telemetry (FastF1)')
    for frequency_s in FREQUENCIES_S:
        interp = interpolations[frequency_s]
        zone = interp[(interp["Distance"] >= ini) & (interp["Distance"] <= end)]
        ax.plot(
            zone["Distance"], zone["Speed"], marker="o", markersize=3,
            color=COLOR_FREQUENCY[frequency_s], label=f"Resampled at {frequency_s} s ({round(1/frequency_s,2)} Hz)",
        )
    ax.set_xlabel('Distance (m)')
    ax.set_ylabel('Speed (km/h)')
    ax.set_title('Interpolation rates in the Rettifilo braking zone')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'interpolation_frequency_comparison.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")

    print(table.to_string(index=False))
    print('Interpolation frequency comparison complete.')


def run_multi_circuit(args):
    os.makedirs(MULTI_CIRCUIT_DIR, exist_ok=True)

    for circuit in CIRCUITS:
        try:
            extract_circuit(circuit, MULTI_CIRCUIT_DIR)
        except Exception as e:
            print(f"   ERROR in {circuit['name']}: {e}")

    print('\nMulti-circuit extraction complete.')


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "pipeline":
        run_pipeline(args)
    elif args.mode == 'compare-frequencies':
        run_compare_frequencies(args)
    elif args.mode == 'multi_circuit':
        run_multi_circuit(args)
