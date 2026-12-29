# Load the shared data inputs for exploratory analysis.
import os
import pandas as pd


def load_csv(filename, data_dir='../data'):
    path = os.path.join(data_dir, filename)
    return pd.read_csv(path)


def load_data_eda(data_dir='../data'):
    """Load the prepared lap, telemetry, and weather CSVs used in exploratory analysis."""
    laps = load_csv("laps_clean.csv", data_dir)
    top3_laps_telemetry = load_csv('all_drivers_top3_laps_telemetry.csv', data_dir)
    reference_driver_telemetry = load_csv('reference_driver_top3_laps_telemetry.csv', data_dir)
    weather = load_csv("weather.csv", data_dir)
    return laps, top3_laps_telemetry, reference_driver_telemetry, weather
