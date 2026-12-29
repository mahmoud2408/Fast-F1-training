# Reconstruct 2D track geometry for several circuits to validate the parametric spline method.
# Run main.py --mode multi_circuit.
import os

from telemetry import extract_telemetry, clean_telemetry, interpolate_track_geometry_and_telemetry
from circuit import estimate_track_length
from save_csv import write_csv

# Use two spacious circuits with well-separated corners and two tight circuits to compare how a
# fixed global smoothing setting performs.
CIRCUITS = [
    {'name': "spa", "gp": "Belgian Grand Prix", 'hypothesis': 'good'},
    {'name': "silverstone", "gp": "British Grand Prix", 'hypothesis': 'good'},
    {'name': "monaco", "gp": "Monaco Grand Prix", 'hypothesis': 'poor'},
    {'name': 'singapore', "gp": "Singapore Grand Prix", 'hypothesis': 'poor'},
]
YEAR = 2023
SESSION = "R"


def extract_circuit(circuit, output_dir):
    # Delay the FastF1 import so the frequency comparison can run from local CSVs.
    from session import load_session

    name, gp = circuit['name'], circuit["gp"]
    print(f"\n=== {name} ({gp} {YEAR}) ===")
    circuit_dir = os.path.join(output_dir, name)
    os.makedirs(circuit_dir, exist_ok=True)

    session = load_session(YEAR, gp, SESSION)
    length_independent = estimate_track_length(session)

    # Take the fastest lap per driver, then use the fastest available lap to reconstruct the
    # track.
    telemetry = extract_telemetry(session, YEAR, gp, SESSION, drivers=None, max_laps_per_driver=1)
    telemetry = clean_telemetry(telemetry)
    if telemetry.empty:
        print('   Skipping this circuit because it has no valid telemetry.')
        return None

    best_lap_id = telemetry.loc[telemetry["LapTime_s"].idxmin(), "LapID"]
    df_lap_reference = telemetry[telemetry["LapID"] == best_lap_id]

    spline_track, meta = interpolate_track_geometry_and_telemetry(
        df_lap_reference, smoothing=80.0, number_points=1500, per=True
    )
    write_csv(spline_track, 'interpolated_curvature.csv', circuit_dir)

    error_pct = 100.0 * abs(meta["track_length_m"] - length_independent) / length_independent
    info_path = os.path.join(circuit_dir, "circuit_info.txt")
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(f"Circuit name: {name}\nGP: {gp}\nYear: {YEAR}\nSession: {SESSION}\n")
        f.write(f"Hypothesis: {circuit['hypothesis']}\n")
        f.write(f"Independent length (Distance, m): {length_independent}\n")
        f.write(f"Reconstructed length (spline, m): {meta['track_length_m']}\n")
        f.write(f"Length error (%): {error_pct}\n")

    print(f"   Independent length: {length_independent:.1f} m")
    print(f"   Reconstructed length:  {meta['track_length_m']:.1f} m (error {error_pct:.2f} %)")
    return circuit_dir
