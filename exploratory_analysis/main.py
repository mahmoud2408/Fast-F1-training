# Analyze lap performance, telemetry, weather, and correlations from the prepared CSVs.
import os

import seaborn as sns

from load_data import load_data_eda
from lap_statistics import (
    driver_lap_summary,
    team_lap_summary,
    plot_lap_times_by_driver_boxplot,
    plot_lap_times_by_team_boxplot,
    plot_race_pace,
    plot_compound_effect,
    plot_tyre_age_effect,
    plot_sector_times,
    plot_tyre_strategy,
    summarize_tyre_strategy,
)
from telemetry_statistics import (
    driver_speed_summary,
    plot_speed_profile,
    plot_speed_distribution,
    plot_throttle_and_brake_profile,
    plot_top_speed_by_driver,
    plot_drs_usage,
    plot_gear_usage_distribution,
    plot_track_speed_map,
)
from weather_statistics import (
    weather_summary,
    plot_weather_over_time,
)
from heatmaps import driver_lap_pace_heatmap, telemetry_correlation_heatmap


DATA_DIR = '../data'
FIGURES_DIR = '../figures/exploratory_analysis'
TABLES_DIR = '../results/exploratory_analysis'


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    sns.set_theme(style="whitegrid")

    print('Starting exploratory analysis...')

    laps, top3_laps_telemetry, reference_driver_telemetry, weather = load_data_eda(DATA_DIR)

    # 1. Lap performance.
    print('Analyzing lap times...')
    driver_lap_summary(laps).to_csv(os.path.join(TABLES_DIR, 'driver_lap_summary.csv'), index=False)
    team_lap_summary(laps).to_csv(os.path.join(TABLES_DIR, 'team_lap_summary.csv'), index=False)
    plot_lap_times_by_driver_boxplot(laps, FIGURES_DIR)
    plot_lap_times_by_team_boxplot(laps, FIGURES_DIR)
    plot_race_pace(laps, FIGURES_DIR)
    plot_compound_effect(laps, FIGURES_DIR)
    plot_tyre_age_effect(laps, FIGURES_DIR)
    plot_sector_times(laps, FIGURES_DIR)
    summarize_tyre_strategy(laps).to_csv(os.path.join(TABLES_DIR, 'tyre_strategy.csv'), index=False)
    plot_tyre_strategy(laps, FIGURES_DIR)

    # 2. Telemetry, including speed, throttle, brakes, gears, and DRS.
    print('Analyzing telemetry...')
    driver_speed_summary(top3_laps_telemetry).to_csv(
        os.path.join(TABLES_DIR, 'driver_speed_summary.csv'), index=False
    )
    plot_speed_profile(top3_laps_telemetry, FIGURES_DIR)
    plot_speed_distribution(top3_laps_telemetry, FIGURES_DIR)
    plot_throttle_and_brake_profile(reference_driver_telemetry, FIGURES_DIR)
    plot_top_speed_by_driver(top3_laps_telemetry, FIGURES_DIR)
    plot_drs_usage(top3_laps_telemetry, FIGURES_DIR)
    plot_gear_usage_distribution(top3_laps_telemetry, FIGURES_DIR)
    plot_track_speed_map(reference_driver_telemetry, FIGURES_DIR)

    # 3. Weather conditions.
    print('Analyzing weather conditions...')
    weather_summary(weather).to_csv(os.path.join(TABLES_DIR, 'weather_summary.csv'), index=False)
    plot_weather_over_time(weather, FIGURES_DIR)

    # 4. Heatmaps for race pace and telemetry correlations.
    print('Generating heatmaps...')
    driver_lap_pace_heatmap(laps, FIGURES_DIR)
    telemetry_correlation_heatmap(top3_laps_telemetry, FIGURES_DIR)

    print('Exploratory analysis complete.')


if __name__ == "__main__":
    main()
