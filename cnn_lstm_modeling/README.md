# CNN-LSTM speed forecasting

A causal one-dimensional convolution extracts local patterns from speed, throttle, brake, and distance. It uses three adjacent samples, left padding, and a GELU activation. The output preserves the length of the input window. A single forward LSTM then reads the convolved sequence, and its final state predicts a correction to the last observed speed.

The default experiment uses 20 past samples at 10 Hz, 32 convolution channels and hidden units, and a forecast horizon of 0.1 seconds. It shares the chronological lap split, training-only scaling, validation RMSE selection rule, and persistence baseline with the original LSTM.

Run from the root of the project using the existing Python environment.

```powershell
.\.venv\Scripts\python.exe cnn_lstm_modeling\main.py
```

The shared options include `--epochs`, `--lookback`, `--hidden-size`, `--batch-size`, and `--threads`. Test scores, predictions, and the checkpoint go to `results/cnn_lstm_modeling/`. Plots go to `figures/cnn_lstm_modeling/`.
