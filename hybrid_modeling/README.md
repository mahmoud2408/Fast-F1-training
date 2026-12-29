# ARIMA / ARIMAX + LSTM

The statistical model forecasts speed 0.1 seconds ahead. An LSTM learns to correct that forecast using the history of speed, throttle, brake, distance, and statistical forecasts. The LSTM starts with a zero correction.

- `arima-lstm` uses speed in the statistical stage.
- `arimax-lstm` adds tyre age, a hard-compound indicator, and track difficulty at the **previous** observed position. The target position is held out.

The statistical parameters are fitted on pooled training runs with missing intervals between runs. Forecast generation then restarts the filter for each continuous run with those parameters fixed. Validation and test forecasts are one-step-ahead predictions conditional on observations through the previous instant. The same chronological lap split is used for the LSTM correction. The default order is `(2, 1, 1)` for both statistical models. It is fixed for this experiment and can be changed with `--order P D Q`.

Use the existing project environment with root dependencies and PyTorch CPU. See the [LSTM setup](../lstm_modeling/README.md) if needed. The ARIMAX variant also reads the prepared lap and track CSVs. From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe hybrid_modeling\main.py --model all
```

Pass `--model arima-lstm` or `--model arimax-lstm` to run a single variant. Output includes the hybrid and statistical forecasts and the persistence baseline on identical targets. The combined scores and predictions from `--model all` go to `results/hybrid_modeling/comparison/`. Per-model plots and the comparison chart are written under `figures/hybrid_modeling/`. Checkpoints record the statistical coefficients, convergence status, and neural weights.

[Statsmodels one-step prediction API](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMAResults.get_prediction.html)
