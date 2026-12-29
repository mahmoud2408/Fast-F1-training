# Formula 1 speed and lap time analysis and prediction

Bachelor's thesis project for the Dual Degree in Mathematics and Computer Engineering at the University of Málaga (UMA).

The pipeline processes real [FastF1](https://github.com/theOehrly/Fast-F1) telemetry. It prepares the data, explores driver performance and weather, estimates corner difficulty, measures within-lap speed variability, and evaluates ARIMA and ARIMAX models.

## Project structure

| Directory | Contents |
| --- | --- |
| `data_preparation/` | Download, clean, and resample session data |
| `exploratory_analysis/` | Lap time, telemetry, tyre, and weather analysis |
| `track_analysis/` | Corner detection and geometric difficulty |
| `variability_analysis/` | Within-lap speed variability |
| `arima_modeling/` | ARIMA and ARIMAX training and evaluation |
| `lstm_modeling/` | Optional LSTM, BiLSTM, and Deep LSTM speed forecasting |
| `xlstm_modeling/` | Optional sLSTM, mLSTM, and mixed xLSTM speed forecasting |
| `seq2seq_modeling/` | Optional multi-step LSTM encoder-decoder |
| `attention_modeling/` | Optional LSTM with temporal attention |
| `cnn_lstm_modeling/` | Optional causal temporal CNN with a forward LSTM |
| `cnn_bilstm_modeling/` | Optional causal temporal CNN with a bidirectional LSTM |
| `spatial_cnn_bilstm_modeling/` | Full-lap speed profiles on a fixed grid of 576 track positions |
| `hybrid_modeling/` | Optional ARIMA and ARIMAX forecasting with LSTM corrections |
| `arima_deep_lstm_modeling/` | Optional ARIMA forecasting with a two-layer LSTM correction |
| `ensemble_modeling/` | Fixed 50/50 combination of saved ARIMA + Deep LSTM and Deep LSTM forecasts |
| `model_comparison/` | Cross-model tables and figures generated from saved forecasts |
| `data/` | CSV inputs shared by the analysis modules |
| `results/` | Analysis tables |
| `figures/` | Generated plots |

The preparation module writes the shared inputs. The other modules read these files. The commands below follow the original execution order.

## Setup

Use Python 3.12. Run these commands from the project root in PowerShell, including in the PyCharm terminal.

```powershell
# Create the environment if it does not exist.
if (-not (Test-Path '.\.venv\Scripts\python.exe')) {
    py -3.12 -m venv .venv
}
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt
```

On macOS or Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python`.

## Run the pipeline

Each script uses paths relative to its working directory. Start from the project root and run one block at a time. Continue after each script finishes successfully.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLBACKEND = 'Agg'

Set-Location '.\data_preparation'
& $python main.py --year 2022

Set-Location '..\exploratory_analysis'
& $python main.py

Set-Location '..\track_analysis'
& $python main.py --mode track

Set-Location '..\variability_analysis'
& $python main.py

Set-Location '..\arima_modeling'
& $python main.py

Set-Location '..'
```

This example reproduces the run for the **2022 Italian Grand Prix** with Lewis Hamilton (`HAM`) as the reference driver. The script's default session is the 2023 Italian Grand Prix race. The default session requires accessible source data or an existing FastF1 cache. This project's 2023 run received HTTP 401 from the Formula 1 archive and HTTP 404 from the FastF1 mirror. See [FastF1 issue #978](https://github.com/theOehrly/Fast-F1/issues/978).

Use `main.py --help` in the data preparation, track analysis, variability analysis, or modeling directory to inspect its options. Exploratory analysis takes no arguments. If the matching session CSVs already exist in `data/`, you can start at exploratory analysis. The model search can take several minutes.

## Modeling and outputs

`arima_modeling/main.py` prepares speed at 10 Hz. The ARIMAX models add a track difficulty index, tyre age, and a hard-compound indicator. The script selects the ARIMA order using AIC on the development data. It evaluates one-step forecasts on a held-out track section and on separate laps, then compares ARIMA and ARIMAX at the selected orders.

The modeling summary is written to `results/arima_modeling/experiment_summary.csv`. The ARIMA versus ARIMAX comparison is written to `results/arima_modeling/arima_vs_arimax_ablation.csv`. The plots are saved under `figures/`.

## Optional LSTM experiment

See [the LSTM module guide](lstm_modeling/README.md) to install PyTorch, train on the prepared telemetry, and compare LSTM, BiLSTM, and Deep LSTM on the same test data.

See [the xLSTM module guide](xlstm_modeling/README.md) to compare sLSTM, mLSTM, and a mixed xLSTM stack under the same evaluation protocol.

The [Seq2Seq](seq2seq_modeling/README.md), [attention](attention_modeling/README.md), and [hybrid](hybrid_modeling/README.md) modules reuse the prepared telemetry and write to separate output directories.

The [ARIMA + Deep LSTM experiment](arima_deep_lstm_modeling/README.md) shares the original hybrid's inputs and evaluation protocol.

The [50/50 forecast ensemble](ensemble_modeling/README.md) combines saved ARIMA + Deep LSTM and Deep LSTM predictions.

The [model comparison report](model_comparison/README.md) builds shared-target tables and figures from the saved forecasts.

The [CNN-LSTM](cnn_lstm_modeling/README.md) and [CNN-BiLSTM](cnn_bilstm_modeling/README.md) experiments share the same temporal convolution and evaluation protocol.

The [spatial CNN-BiLSTM](spatial_cnn_bilstm_modeling/README.md) predicts an entire lap profile from track geometry and tyre context.

