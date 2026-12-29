# Measure speed variability by lap and compare it with lap time, tyre age, and tyre compound.
import argparse
import os

from variability_profile import (
    load_lap_telemetry,
    calculate_speed_thresholds,
    calculate_per_lap_metrics,
    merge_with_metadata,
    correlation_speed_by_position,
    PCT_LOWER,
    PCT_UPPER,
)
from variability_plots import (
    plot_metric_distributions,
    correlation_with_pace,
    correlation_with_tyrelife,
    plot_boxplot_by_compound,
    plot_correlation_speed_tyrelife,
    plot_extreme_speed_profiles,
)

# Use the same fixed directory conventions as the other modules.
DATA_DIR = '../data'
ARIMA_DATA_DIR = '../data/arima'
FIGURES_DIR = '../figures/variability_analysis'
TABLES_DIR = '../results/variability_analysis'

# Choose one representative metric from each group for comparisons with lap time and tyre age.
METRICS_KEY = ["CV_Speed_pct", "MAGE", "TB_p25_pct"]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Metric of variability of the intra- return speed profile '
                     '(adaptation of glycaemic variability metrics, see PLOS ONE 14 (5): e0225817).'
    )
    parser.add_argument("--driver", type=str, default="HAM")
    parser.add_argument('--lower-percentile', type=float, default=PCT_LOWER)
    parser.add_argument('--upper-percentile', type=float, default=PCT_UPPER)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    print('Loading interpolated telemetry for all laps...')
    df_telemetry = load_lap_telemetry(
        os.path.join(ARIMA_DATA_DIR, 'reference_driver_all_laps_interpolated_telemetry.csv'),
        os.path.join(ARIMA_DATA_DIR, 'reference_driver_all_laps_telemetry.csv'),
    )
    print(f"   {df_telemetry['LapID'].nunique()} laps, {len(df_telemetry)} telemetry samples.")

    threshold_lower, threshold_upper = calculate_speed_thresholds(df_telemetry, args.lower_percentile, args.upper_percentile)
    print(f"Speed thresholds (percentiles {args.lower_percentile:.0f}/{args.upper_percentile:.0f} of speed, across the full session): "
          f"{threshold_lower:.1f} km/h / {threshold_upper:.1f} km/h")

    print('Calculating speed variability by lap...')
    df_metrics = calculate_per_lap_metrics(df_telemetry, threshold_lower, threshold_upper)
    df_metrics = merge_with_metadata(df_metrics, os.path.join(DATA_DIR, "laps_clean.csv"), args.driver)

    table_path = os.path.join(TABLES_DIR, 'per_lap_variability_metrics.csv')
    df_metrics.to_csv(table_path, index=False)
    print(f"💾 {table_path}")
    print(df_metrics.describe().T.to_string())

    print('Generating plots...')
    plot_metric_distributions(df_metrics, FIGURES_DIR)

    print('Correlations with lap time and tyre age:')
    for metric in METRICS_KEY:
        r_pace = correlation_with_pace(df_metrics, metric)
        r_tyre = correlation_with_tyrelife(df_metrics, metric)
        if r_pace is not None:
            print(f"   {metric}: r(LapTime_s)={r_pace:.3f}  r(TyreLife)={r_tyre:.3f}")
        plot_boxplot_by_compound(df_metrics, metric, FIGURES_DIR)

    plot_extreme_speed_profiles(df_telemetry, df_metrics, "CV_Speed_pct", FIGURES_DIR)

    print('Calculating the speed and tyre age correlation by position...')
    table_position = correlation_speed_by_position(
        df_telemetry, os.path.join(DATA_DIR, "laps_clean.csv"), args.driver,
    )
    table_position_path = os.path.join(TABLES_DIR, 'speed_tyre_life_correlation_by_position.csv')
    table_position.to_csv(table_position_path, index=False)
    print(f"💾 {table_position_path}")
    worst = table_position.loc[table_position['SpeedTyreLifeCorrelation'].idxmin()]
    print(
        f"   Section with the strongest negative correlation: [{worst['StartDistance_m']:.0f}, "
        f"{worst['EndDistance_m']:.0f}] m, r={worst['SpeedTyreLifeCorrelation']:.3f}"
    )
    plot_correlation_speed_tyrelife(table_position, FIGURES_DIR)

    print('Speed variability analysis complete.')
