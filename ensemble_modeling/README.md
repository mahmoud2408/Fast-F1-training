# 50/50 forecast ensemble

The ensemble averages the saved ARIMA + Deep LSTM and Deep LSTM speed forecasts at a horizon of 0.1 seconds. Both weights are fixed at 0.5. The script reads CSV files and computes scores without fitting models or loading checkpoints.

It reads the predictions in `results/arima_deep_lstm_modeling/test_predictions.csv` and `results/lstm_modeling/comparison/deep-lstm/test_predictions.csv`. The two files are aligned by lap ID, race lap number, and target time rounded to six decimal places. Observed and persistence speeds must agree on the matched rows.

Run from the root of the project.

```powershell
.\.venv\Scripts\python.exe ensemble_modeling\main.py --session-label "Monza 2022"
```

The `results/ensemble_modeling/` folder holds the aligned forecasts, overall scores for the two branches, the ensemble and persistence, and scores by lap. When the saved project comparison exists, `metrics_on_project_targets.csv` scores the ensemble on that exact subset as well. The comparison figure is in `figures/ensemble_modeling/`.

The two branches were selected using the existing Monza 2022 scores. Evaluate the fixed ensemble on an independent session before drawing conclusions about generalization.
