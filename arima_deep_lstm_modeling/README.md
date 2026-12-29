# ARIMA + Deep LSTM

This experiment uses the ARIMA + LSTM pipeline with two stacked recurrent layers instead of one. The second layer reads the sequence of hidden states produced by the first. Its final state feeds the speed correction head, which starts at zero.

The inputs stay the same as in the original hybrid. Each window contains 20 past samples at 10 Hz with speed, throttle, brake, distance, and one-step ARIMA forecasts. The default ARIMA order stays at `(2, 1, 1)`. The chronological split for Monza 2022 remains 26 training laps, 7 validation laps, and 9 test laps. The training loss and validation RMSE selection rule are also shared.

Run from the project root using the existing Python environment:

```powershell
.\.venv\Scripts\python.exe arima_deep_lstm_modeling\main.py
```

By default, the module uses 32 hidden units per layer and 60 epochs. The existing `--order`, `--lookback`, `--hidden-size`, `--epochs`, `--batch-size`, and `--threads` options are available.

The run writes metrics for the hybrid, ARIMA baseline, and persistence to `results/arima_deep_lstm_modeling/test_metrics.csv`. The same folder holds test predictions, the lap split, training history, and a checkpoint with the layer count and ARIMA settings. Forecast and validation plots go to `figures/arima_deep_lstm_modeling/`.

Compare against the original hybrid using the same options and matching predictions by lap number and time.
