# Encoder–Decoder / Seq2Seq LSTM

The encoder reads the same four-channel telemetry history as the original LSTM and passes its final hidden and cell states to a separate decoder. The decoder starts from the last observed speed and feeds back its own predictions at each step. The training targets are used to compute the loss and are never fed to the decoder.

The default window contains 20 past samples at 10 Hz. Each forecast origin produces the next 10 speeds, from 0.1 to 1.0 seconds ahead. Both the input and target windows stay within a continuous part of one lap. Weights are selected using validation RMSE across forecast horizons.

Use the existing project environment with the root dependencies and PyTorch CPU. See the [LSTM setup](../lstm_modeling/README.md) if needed. From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe seq2seq_modeling\main.py
```

Use `--horizon` to change the number of future samples. `--epochs`, `--lookback`, `--hidden-size`, `--batch-size`, and `--threads` use the shared runner defaults.

`results/seq2seq_modeling/metrics_by_horizon.csv` compares the forecast with persistence at each horizon. The directory also contains predictions, the lap split, training history, and a checkpoint. Plots in `figures/seq2seq_modeling/` include the first-horizon forecast. For a comparison with a one-step model, align predictions on lap and target time, since the multi-step model skips origins too close to the end of a lap.

[Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)
