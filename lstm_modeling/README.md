# LSTM, BiLSTM, and Deep LSTM speed forecasting

This optional module compares three PyTorch recurrent architectures on the same reference driver telemetry used by ARIMA. It reads the existing interpolated and original-sample CSVs in `data/arima/`. Run data preparation first if those inputs are missing.

## Setup and run

In the PyCharm PowerShell terminal, start from the project root and use its Python 3.12 environment.

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt
& $python -m pip install -r lstm_modeling/requirements.txt --index-url https://download.pytorch.org/whl/cpu
& $python lstm_modeling/main.py
```

The PyTorch command uses the CPU wheel index for Windows and Linux. On macOS, install the module requirements from the default pip index.

The default command runs the original LSTM. To train and compare all three models, use:

```powershell
& $python lstm_modeling/main.py --model all
```

Use `--model bilstm` or `--model deep-lstm` to train one variant. Each model trains for 60 epochs by default. Pass `--epochs 2` for a short run or `--help` to see the other options. Repeating a run writes to the same output paths for that mode.

| Model | Architecture |
| --- | --- |
| `lstm` | One recurrent layer reads the history in chronological order. |
| `bilstm` | One bidirectional layer reads the same history forward and backward. The forecast uses the final hidden state from each direction. Both directions see only the input window, which ends before the target sample. |
| `deep-lstm` | Two stacked, unidirectional layers. The second layer reads the sequence of hidden states produced by the first. |

## Training and evaluation

- The module downsamples the 100 Hz telemetry to 10 Hz. It uses 20 past samples by default (two seconds of history) and predicts the next speed sample, 0.1 s after the last input.
- The inputs are past speed, throttle, brake, and distance. Each window stays within a single lap and contains evenly spaced samples. Each architecture learns a correction to the most recently observed speed.
- The final 20% of race laps are held out for testing. The earlier laps are split chronologically into training and validation. Scaling uses training data and model weights are selected by validation RMSE.
- All three models use the same train, validation, and test windows, feature scaling, epoch budget, and hidden size per direction. The comparison reports parameter counts because the architectures have different capacities.
- The persistence baseline predicts that the next speed equals the last measured speed. It is evaluated on the same samples as the recurrent models. The windowed models skip each lap's first 20 samples by default, so the existing ARIMA scores use different samples.

The CSVs were interpolated offline. The spline can use raw measurements on both sides of a sample time, so these scores describe the prepared series and do not establish live forecasting performance.

## Outputs

- `results/lstm_modeling/test_metrics.csv` contains MAE, RMSE and R² for the LSTM and persistence baseline.
- `results/lstm_modeling/test_predictions.csv` contains one row per predicted sample with the race lap, time, observed speed, predictions, and signed error.
- `results/lstm_modeling/training_history.csv` and `lap_splits.csv` record validation scores and the split membership.
- `results/lstm_modeling/lstm_checkpoint.pt` saves the selected model weights and scaling parameters.
- `figures/lstm_modeling/` contains the training curve and a forecast plot for the first test lap.

Standalone BiLSTM and Deep LSTM runs write to their own `bilstm/` and `deep-lstm/` subdirectories. The `all` mode writes each model's artifacts under `comparison/<model>/` and creates the combined files below:

- `results/lstm_modeling/comparison/model_comparison.csv` lists MAE, RMSE, R², selected epoch, and parameter count.
- `results/lstm_modeling/comparison/comparison_predictions.csv` aligns the three predictions and the persistence baseline with the observed speed for each test sample.
- `figures/lstm_modeling/comparison/model_comparison.png` plots test MAE and RMSE.

