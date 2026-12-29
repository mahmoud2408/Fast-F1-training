# CNN-BiLSTM speed forecasting

This model shares the causal temporal convolution and input channels of [CNN-LSTM](../cnn_lstm_modeling/README.md). A single bidirectional LSTM reads the convolved history in both directions. Its two final states are concatenated before the correction head. Both directions receive only the past input window, which ends before the target sample.

The model forecasts speed 0.1 seconds ahead. It shares the CNN-LSTM lookback, lap split, preprocessing, training options, and test metrics, so the recurrent direction can be compared on the same samples.

Run from the root of the project using the existing Python environment.

```powershell
.\.venv\Scripts\python.exe cnn_bilstm_modeling\main.py
```

Test scores, predictions, and the checkpoint go to `results/cnn_bilstm_modeling/`. Plots go to `figures/cnn_bilstm_modeling/`.
