# Spatial CNN-BiLSTM speed profile

The model predicts one speed at each of 576 spatial positions in a lap. It reads track geometry and lap context known before the predicted lap. The output is a correction to a mean training speed profile.

| Stage | Output per lap |
| --- | --- |
| Input on a fixed distance grid | 576 × 24 |
| Two spatial Conv1d layers, kernel 9, GELU, same length | 576 × 48 |
| Concatenate the original inputs and convolution output | 576 × 72 |
| Two-layer BiLSTM, 64 hidden units per direction, dropout 0.2 between layers | 576 × 128 |
| Linear head at every position | 576 corrections |
| Add the mean training speed profile | 576 predicted speeds in km/h |

The 24 channels consist of 15 geometry features, lap number, tyre age at lap start, a fresh-tyre indicator, and six tyre compound indicators. The geometry features describe track progress, position, tangent, curvature, radius, and nearby curvature. The convolution uses symmetric zero padding because the complete geometry is known before the lap.

## Data and evaluation

The split is chronological. Monza 2022 uses 26 training laps, 7 validation laps, and 9 test laps. The grid and spline use the fastest **training** lap of the reference driver. The geometry is rebuilt inside this module because the project's precomputed track spline can use a held-out lap. The input scaler and average speed profile also use training laps only.

Observed targets are interpolated onto the grid by distance. Points outside an observed lap's coverage are masked in the loss and metrics. The training code keeps the epoch with the lowest validation RMSE. The test table compares the predicted profile and the mean training profile on the same observed positions.

This is a full-lap profile task. The speed at each location is estimated from the known circuit and lap context. The existing 0.1-second forecasters use a different task and their scores should be reported separately.

## Run

Use the existing project environment and prepared telemetry. Run from the project root.

```powershell
.\.venv\Scripts\python.exe spatial_cnn_bilstm_modeling\main.py
```

The options include `--epochs`, `--batch-size` in laps, and `--threads`. Test profiles, scores, lap splits, training history, and the checkpoint go to `results/spatial_cnn_bilstm_modeling/`. Plots go to `figures/spatial_cnn_bilstm_modeling/`.
