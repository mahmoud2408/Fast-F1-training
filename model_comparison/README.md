# Model comparison

This report reads saved predictions and scores. Regenerate it from the project root after saving new model outputs.

If either ensemble branch gets new predictions, regenerate the [50/50 ensemble](../ensemble_modeling/README.md) before rebuilding this report.

```powershell
.\.venv\Scripts\python.exe model_comparison\main.py --session-label "Monza 2022"
```

Omit the optional label or change it to match the saved session.

## What is compared

- **Common targets at 0.1 s.** LSTM, BiLSTM, Deep LSTM, CNN-LSTM, CNN-BiLSTM, sLSTM, mLSTM, xLSTM, LSTM with attention, Seq2Seq at its first horizon, ARIMA + LSTM, ARIMAX + LSTM, ARIMA + Deep LSTM, the 50/50 ensemble, the two statistical baselines, and persistence. Predictions are joined on lap ID, race lap number, and target time rounded to six decimal places. Observed speeds and persistence predictions must agree across the matched files. The report recalculates MAE, RMSE, and R² on their intersection. Lower error is better. A model can rank differently under MAE and RMSE.
- **Seq2Seq by horizon.** Predictions for each future step are compared with the last observed speed at that forecast origin. This uses the saved Seq2Seq forecasts for all available horizons.
- **Historical ARIMA and ARIMAX.** The track section and held-out lap experiments retain their original scores. Those runs only saved aggregate scores for both models, so the report lists them by protocol and leaves them out of the matched ranking. The ARIMA and ARIMAX baselines saved by the hybrid module do have point-by-point forecasts and appear in the matched comparison.
- **Full-lap spatial profile.** The spatial CNN-BiLSTM and mean training profile are evaluated on the same observed positions in the test laps. These scores use a separate protocol and are not ranked against the time-series forecasts.

The telemetry is interpolated offline. The scores describe these saved test runs.

## Tables

| File in `results/model_comparison/` | Contents |
| --- | --- |
| `all_model_scores.csv` | Matched scores and ranks, historical scores, and the separately evaluated spatial profiles. |
| `scores_by_lap.csv` | MAE, RMSE, and R² for each model and each shared test lap. |
| `seq2seq_by_horizon.csv` | Seq2Seq and persistence metrics at each forecast horizon. |
| `aligned_predictions.csv` | Observed speed and one prediction column per model, with the exact lap and aligned target time. |
| `source_coverage.csv` | Prediction source and sample counts before and after alignment. |
| `spatial_scores_by_lap.csv` | Spatial model and mean profile scores on the observed test positions in each lap. |

## Figures

`figures/model_comparison/` contains the overall one-step comparison, a heatmap of MAE by test lap, the Seq2Seq error by horizon, the historical ARIMA/ARIMAX comparisons, and the spatial profile comparison.

## External validation

After evaluating a race, run the external comparison from the project root:

```powershell
.\.venv\Scripts\python.exe -m model_comparison.external_session --help
```

Generated reports, tables, figures and checkpoints are stored locally. See the [project README](../README.md#run-and-reuse-all-models) for training and evaluation commands.
