# Validate reconstructed tracks from data_preparation/main.py --mode multi_circuit. Run the same
# mode in this module to compare circuits.
import os

import pandas as pd

from corner_detection import detect_corners, classify_difficulty
from track_map import plot_track_curvature_map

CIRCUITS = ["spa", "silverstone", "monaco", 'singapore']


def read_circuit_info(circuit_dir):
    info = {}
    with open(os.path.join(circuit_dir, "circuit_info.txt"), encoding="utf-8") as f:
        for line in f:
            key, _, value = line.strip().partition(":")
            info[key.strip()] = value.strip()
    return info


def validate_circuit(name, data_dir, figures_dir):
    circuit_dir = os.path.join(data_dir, name)
    csv_path = os.path.join(circuit_dir, 'interpolated_curvature.csv')
    if not os.path.exists(csv_path):
        print(f"   {name}: no extracted data. Run data_preparation/main.py --mode multi_circuit first.")
        return None

    spline_track = pd.read_csv(csv_path)
    info = read_circuit_info(circuit_dir)

    corners = detect_corners(spline_track, radius_threshold=300.0)
    corners = classify_difficulty(corners)

    filename = f"track_difficulty_map_{name}.png"
    plot_track_curvature_map(
        spline_track, figures_dir, filename=filename,
        title=f"Track difficulty map — {info.get('Circuit name', name)}",
        title_fontsize=22,
    )

    print(f"   {name}: {len(corners)} corners detected, "
          f"length error {info.get('Length error (%)', '?')} %")

    return {
        'Circuit': info.get('Circuit name', name),
        "GP": info.get("GP", ""),
        'Hypothesis': info.get('Hypothesis', ""),
        'IndependentLength_m': round(float(info['Independent length (Distance, m)']), 1),
        'SplineLength_m': round(float(info['Reconstructed length (spline, m)']), 1),
        'LengthError_pct': round(float(info['Length error (%)']), 2),
        'DetectedCornerCount': len(corners),
        'Figure': filename,
    }
