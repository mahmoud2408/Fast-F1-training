# Run the track-section and lap-split experiments, compare ARIMA and ARIMAX, and report test
# errors.
import argparse
import os

import pandas as pd

from experiments import (
    load_all_interpolated_laps,
    downsample_by_lap,
    add_track_difficulty,
    add_tyre_features,
    build_track_section_experiment,
    build_lap_split_experiment,
)
from arima_model import search_arima_order, evaluate_generalization
from arima_plots import (
    plot_order_search,
    plot_predicted_vs_actual,
    plot_errors,
    plot_experiment_comparison,
    plot_acf_pacf,
    plot_error_vs_distance,
    plot_error_vs_lap,
    plot_zoom_distance,
    plot_zoom_lap,
    plot_error_over_time,
)


# Use fixed paths for shared input, tables, and plots.
DATA_DIR = '../data/arima'
TRACK_PATH = '../data/interpolated_curvature.csv'
LAPS_CLEAN_PATH = '../data/laps_clean.csv'
FIGURES_DIR = '../figures/arima_modeling'
TABLES_DIR = '../results/arima_modeling'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate ARIMA and ARIMAX on a held-out track section and on separate laps.'
    )
    parser.add_argument('--development-fraction', type=float, default=0.8)
    return parser.parse_args()


def run_experiment(name, series_development, series_test, args, prefix, exog_development=None, exog_test=None):
    label_model = "ARIMAX" if exog_development is not None else "ARIMA"
    print(f"\n=== {name} ===")
    print(f"Development: {len(series_development)} samples | Test: {len(series_test)} samples")

    print(f"Searching for the best {label_model} order on the development set using AIC...")
    best_order, table_trace, metrics_development = search_arima_order(
        series_development, exog_development=exog_development
    )
    print(f"Best order: {label_model}{best_order}  (AIC={table_trace.loc[table_trace['Selected'], 'AIC'].iloc[0]:.1f}, "
          f"{len(table_trace)} orders evaluated)")
    print(f"Development walk-forward MAE ={metrics_development['MAE']:.3f}  RMSE={metrics_development['RMSE']:.3f}  R2={metrics_development['R2']:.3f}")
    table_trace.to_csv(os.path.join(TABLES_DIR, f"{prefix}_hyperparameter_search.csv"), index=False)
    plot_order_search(
        table_trace, best_order, FIGURES_DIR, f"{prefix}_hyperparameter_search.png",
        title=f"{name}: AIC by {label_model} evaluated (auto-ARIMA)",
    )

    print('Evaluating the selected model on the held-out test data...')
    result = evaluate_generalization(series_development, series_test, best_order, exog_development, exog_test)
    print(f"Final test MAE ={result['MAE']:.3f}  MSE={result['MSE']:.3f}  RMSE={result['RMSE']:.3f}  R2={result['R2']:.3f}")

    plot_predicted_vs_actual(
        result, FIGURES_DIR, f"{prefix}_predicted_vs_actual.png",
        title=f"{name}: predicted vs observed speed on the test set ({label_model}{best_order})",
    )
    plot_errors(
        result, FIGURES_DIR, f"{prefix}_errors.png",
        title=f"{name}: test prediction error distribution",
    )

    return best_order, result


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print('Loading interpolated telemetry for all laps...')
    df = load_all_interpolated_laps(
        os.path.join(DATA_DIR, 'reference_driver_all_laps_interpolated_telemetry.csv'),
        os.path.join(DATA_DIR, 'reference_driver_all_laps_telemetry.csv'),
    )
    df = downsample_by_lap(df)
    print(f"Available laps: {df['LapID'].nunique()} | samples after downsampling (10 Hz): {len(df)}")

    print('Adding track difficulty, tyre age, and tyre compound...')
    df = add_track_difficulty(df, TRACK_PATH)
    df = add_tyre_features(df, LAPS_CLEAN_PATH)
    n_without_tyre = df["TyreLife"].isna().sum()
    if n_without_tyre:
        print(f"   Warning: {n_without_tyre} samples are missing tyre data because their lap is absent from laps_clean.csv")

    print('Plotting ACF and PACF for the fastest lap to assess candidate orders...')
    raw = pd.read_csv(os.path.join(DATA_DIR, 'reference_driver_all_laps_telemetry.csv'))
    fastest_lap_id = raw.loc[raw["LapTime_s"].idxmin(), "LapID"]
    series_lap_fastest = df.loc[df["LapID"] == fastest_lap_id, "Speed"].reset_index(drop=True)
    plot_acf_pacf(
        series_lap_fastest, FIGURES_DIR, 'speed_acf_pacf.png',
        title='Speed ACF and PACF for the fastest lap (10 Hz)',
    )

    # Experiment 1 holds out the final section of each lap.
    series_val_1, series_test_1, exog_val_1, exog_test_1, distance_test_1 = build_track_section_experiment(df, args.development_fraction)
    order_1, result_1 = run_experiment(
        'Experiment 1 (track section)', series_val_1, series_test_1, args, prefix="exp1",
        exog_development=exog_val_1, exog_test=exog_test_1,
    )

    # Experiment 2 holds out complete laps in chronological order.
    series_val_2, series_test_2, exog_val_2, exog_test_2, laps_val, laps_test, lap_test_2 = build_lap_split_experiment(df, args.development_fraction)
    print(f"\nDevelopment laps ({len(laps_val)}): {laps_val}")
    print(f"Test laps ({len(laps_test)}): {laps_test}")
    order_2, result_2 = run_experiment(
        'Experiment 2 (separate laps)', series_val_2, series_test_2, args, prefix="exp2",
        exog_development=exog_val_2, exog_test=exog_test_2,
    )

    df_summary = pd.DataFrame([
        {'Experiment': '1. Track section', 'BestOrder': str(order_1), "MAE": result_1["MAE"],
         "MSE": result_1["MSE"], "RMSE": result_1["RMSE"], "R2": result_1["R2"],
         "N_train": result_1["n_train"], "N_test": result_1["n_test"]},
        {'Experiment': '2. Separate laps', 'BestOrder': str(order_2), "MAE": result_2["MAE"],
         "MSE": result_2["MSE"], "RMSE": result_2["RMSE"], "R2": result_2["R2"],
         "N_train": result_2["n_train"], "N_test": result_2["n_test"]},
    ])
    df_summary.to_csv(os.path.join(TABLES_DIR, 'experiment_summary.csv'), index=False)
    plot_experiment_comparison(df_summary, FIGURES_DIR, 'experiment_comparison.png')

    print('\n=== Final summary ===')
    print(df_summary.to_string(index=False))

    # Measure the effect of the exogenous features by repeating both experiments at the same
    # orders without them.
    print('\n=== Ablation: ARIMA vs ARIMAX (track difficulty and tyre features) ===')
    result_1_arima = evaluate_generalization(series_val_1, series_test_1, order_1, None, None)
    result_2_arima = evaluate_generalization(series_val_2, series_test_2, order_2, None, None)
    df_ablation = pd.DataFrame([
        {'Experiment': '1. Track section', 'Model': "ARIMA", **{k: result_1_arima[k] for k in ("MAE", "MSE", "RMSE", "R2")}},
        {'Experiment': '1. Track section', 'Model': "ARIMAX", **{k: result_1[k] for k in ("MAE", "MSE", "RMSE", "R2")}},
        {'Experiment': '2. Separate laps', 'Model': "ARIMA", **{k: result_2_arima[k] for k in ("MAE", "MSE", "RMSE", "R2")}},
        {'Experiment': '2. Separate laps', 'Model': "ARIMAX", **{k: result_2[k] for k in ("MAE", "MSE", "RMSE", "R2")}},
    ])
    df_ablation.to_csv(os.path.join(TABLES_DIR, 'arima_vs_arimax_ablation.csv'), index=False)
    print(df_ablation.to_string(index=False))

    # Summarize prediction error by distance in experiment 1 and by test lap in experiment 2.
    print('\n=== Prediction error by position and by lap ===')
    residuals_1 = result_1['predictions'] - result_1['observations']
    residuals_2 = result_2['predictions'] - result_2['observations']
    table_error_distance_1 = plot_error_vs_distance(distance_test_1, residuals_1, FIGURES_DIR, 'exp1_error_vs_distance.png')
    table_error_distance_1.to_csv(os.path.join(TABLES_DIR, 'exp1_error_by_distance.csv'), index=False)
    print(table_error_distance_1)

    mae_by_lap = plot_error_vs_lap(lap_test_2, residuals_2, FIGURES_DIR, 'exp2_error_vs_lap.png')
    mae_by_lap.rename("MAE").to_csv(os.path.join(TABLES_DIR, 'exp2_error_by_lap.csv'))
    print(mae_by_lap)

    # Plot errors for individual test samples to locate peaks within the test sequence.
    plot_error_over_time(
        result_1, FIGURES_DIR, 'exp1_error_over_time.png',
        title='Experiment 1 prediction error over time on the test set',
    )
    plot_error_over_time(
        result_2, FIGURES_DIR, 'exp2_error_over_time.png',
        title='Experiment 2 prediction error over time on the test set',
    )

    # Inspect the first test lap that reaches the Parabolica window around the error peaks.
    plot_zoom_distance(
        result_1, distance_test_1, FIGURES_DIR, 'exp1_parabolica_detail.png',
        title='Experiment 1 predicted vs observed speed at Parabolica (corner 11)',
        distance_min=4700, distance_max=5400,
        marker_distance=5132.7, marker_label='Parabolica apex',
    )

    # Inspect the test lap with the largest mean absolute error in experiment 2.
    lap_worst = int(mae_by_lap.idxmax())
    plot_zoom_lap(
        result_2, lap_test_2, lap_worst, FIGURES_DIR, 'exp2_worst_lap_detail.png',
        title=f"Experiment 2: predicted vs observed speed on lap {lap_worst} (highest mean error)",
    )

    print('\nARIMA experiments complete.')
