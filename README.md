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

## Run and reuse all models

From the project root in the PyCharm PowerShell terminal, use `train_models.py` for training and `evaluate_models.py` for testing saved models. Install the neural model dependencies from `lstm_modeling/requirements.txt` and `xlstm_modeling/requirements.txt` before training or evaluating all models.

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path

# Evaluate the race described in race_input.json.
& $python evaluate_models.py --race-config .\race_input.json --checkpoints .\runs\monza-models --output-dir .\runs\monza-2024-from-config

# Export all model artifacts from existing checkpoints without training.
& $python main.py export --checkpoints .\runs\monza-checkpoints --output-dir .\runs\monza-models-copy

# Evaluate selected models and score only the specified race laps.
& $python evaluate_models.py --data-dir .\data\other-session --model lstm --model arima --laps 20 21 --output-dir .\runs\selected-evaluation

# Preview the full training workflow. Remove --dry-run to train.
& $python train_models.py --data-dir .\data --output-dir .\runs\new-training --dry-run
```

`train_models.py` runs all 14 neural variants, fits the ARIMA and ARIMAX baselines used by the hybrids, and computes the fixed 50/50 ensemble. It writes the model outputs under `results/` and `figures/` inside the chosen run directory. The `checkpoints/` directory contains one `.pt` file for each of the 14 networks, ARIMA, ARIMAX, the ensemble, persistence and the mean profile. The ensemble file stores the two member names and their weights, so keep it with the members' files. The older track-section and lap-split ARIMA/ARIMAX experiments can still be reproduced from `arima_modeling/` with their original protocols.

`evaluate_models.py` loads saved weights, statistical coefficients and training normalization. It makes forecasts on all supplied laps by default and writes one prediction CSV per selected model, `metrics.csv`, and the consolidated `speeds_by_time.csv`. The metric table identifies the protocol and sample count for each row. With no `--checkpoints` argument, evaluation and export read the original local `results/` directory. Supply the exported directory, a run's `checkpoints/` directory, or its `results/` directory to switch models. Older 14-file bundles also work. Checkpoints are local artifacts and are excluded from Git.

`speeds_by_time.csv` has one row per lap and 10 Hz timestamp, with `LapID`, `LapNumber`, `Time_s`, `Distance_m`, `ObservedSpeed_kmh` and one speed column per selected model. Seq2Seq has one column per horizon. For example, `seq2seq_h03_kmh` gives the 0.3-second forecast for the target instant in that row. Empty values mark instants without an eligible forecast, including the initial history for temporal models. The spatial columns interpolate each saved lap prediction at the distances observed in the new session. The individual spatial CSVs retain the native distance grid, and the reported spatial metrics still use that grid.

To keep a model in a reusable Python variable, load a single artifact or a dictionary of models.

```python
from pathlib import Path
from model_comparison.inference import load_model, load_models

checkpoints = Path("runs/monza-models")
lstm = load_model("lstm", checkpoints)
models = load_models(checkpoints, ("arima", "deep-lstm", "ensemble"))
```

Use `lstm.network` for the PyTorch module in evaluation mode and `lstm.config` for the feature order, window length and normalization. `models["arima"].statistical` exposes the fixed statistical model and `models["ensemble"].members` exposes its two loaded branches. The command-line evaluator uses the same loader and prepares the appropriate windows for each model.

Edit or copy `race_input.json` to choose another race. Set `year`, `grand_prix`, `session`, `driver`, `data_dir` and `input_hz` to match the prepared telemetry. Relative data paths are resolved from the JSON file's directory. The evaluator checks the race metadata against the raw CSV. The optional `laps` field selects the laps to score, and `geometry_lap` selects the spatial reference. The supplied example reproduces the Monza 2024 lap selection. To evaluate all available laps on another race, remove the example's `laps` list.

For other data, supply a single prepared session and reference driver using the existing CSV schema. The temporal models read the two reference-driver telemetry CSVs in `arima/`. The interpolated file defaults to 100 Hz and is downsampled to 10 Hz. Use `--input-hz 10` if it is already on a 10 Hz grid. ARIMAX uses `laps_clean.csv` and `interpolated_curvature.csv`. The spatial model also uses lap metadata and raw position data to build geometry for the new circuit. Its default geometry reference is the first available lap, or use `--geometry-lap` to choose another. It retains the training mean speed at each relative position.

To prepare another FastF1 session without overwriting the existing input files, run the preparation script with a separate output directory. Set the session and driver arguments as appropriate.

```powershell
Push-Location .\data_preparation
& $python main.py --year 2022 --gp "Italian Grand Prix" --session R --driver VER --output-dir ..\data\other-session
Pop-Location
```

In PyCharm, create a Python run configuration for each script. Use the repository root as the working directory and put the script arguments in **Parameters**. For the FastF1 preparation script, use `data_preparation/` as its working directory. Choose a new output directory for each run. The existing `main.py train`, `main.py evaluate` and `main.py export` commands remain available.


## Train on the 2022 season

Run from the project root in PowerShell. Use a drive with room for the FastF1 cache,
prepared telemetry, training logs and forecasts.

```powershell
.\.venv\Scripts\python.exe prepare_season_2022.py --root "D:\FastF1-2022"
.\.venv\Scripts\python.exe train_models.py --data-dir "D:\FastF1-2022\dataset" --output-dir "D:\FastF1-2022\runs\season-2022"
```

Preparation resumes from the completed race directories and publishes
`dataset/season_2022.csv` after assembling all 22 races. The manifest lists the
driver and retained laps per race. Hamilton is the reference except in Belgium,
where Russell supplies complete race laps after Hamilton's first-lap retirement.
The 10 Hz data uses timed, usable laps with matching tyre metadata.

Each race is split chronologically by complete lap into training, validation and
test sets. Every race contributes training laps, so this measures performance on
held-out laps of known circuits. Each lap has a unique ID across the season.
ARIMAX uses the matching circuit geometry and tyre data. The spatial CNN-BiLSTM
uses a grid per circuit and a pooled baseline at equivalent fractions of lap distance.

Load the new checkpoints into a separate Python dictionary after training.

```python
from pathlib import Path
from model_comparison.inference import load_models

models_2022 = load_models(Path(r"D:\FastF1-2022\runs\season-2022\checkpoints"))
lstm_2022 = models_2022["lstm"]
```

The existing Monza bundle can still be loaded independently from
`runs/monza-models`. For external evaluation use a single prepared race and
point `evaluate_models.py --checkpoints` at the new checkpoint directory.
