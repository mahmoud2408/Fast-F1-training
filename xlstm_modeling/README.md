# sLSTM, mLSTM, and xLSTM speed forecasting

The module uses the [official xLSTM package](https://github.com/NX-AI/xlstm) from the [2024 xLSTM paper](https://papers.nips.cc/paper_files/paper/2024/hash/c2ce2f2701c10a2b2f2ea0bfa43cfaa3-Abstract-Conference.html). It adapts the block stack to continuous Formula 1 telemetry and initializes its own weights.

| Option | Architecture |
| --- | --- |
| `slstm` | One residual sLSTM block with scalar memory and normalized exponential gating. |
| `mlstm` | One residual mLSTM block with matrix memory and query, key, and value projections. |
| `xlstm` | Two residual blocks, an mLSTM block followed by an sLSTM block. |

`models.py` projects the four input channels to a 32-dimensional representation by default. It takes the final output of the selected stack and maps it to a correction to the most recent speed. The sLSTM backend is `vanilla` with float32 on CPU. The model uses four heads, so `--hidden-size` must be a positive multiple of four.

## Setup and run

Use the project Python 3.12 environment with the root requirements and PyTorch installed. The [LSTM setup](../lstm_modeling/README.md) gives the PyTorch CPU installation command.

From the project root in PowerShell:

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install -r xlstm_modeling/requirements.txt
& $python xlstm_modeling/main.py --model all
```

Use `--model slstm`, `--model mlstm`, or `--model xlstm` for one model. The default budget is 60 epochs per model. The `--epochs`, `--lookback`, `--hidden-size`, `--batch-size`, and `--threads` options mirror the LSTM runner.

## Evaluation and outputs

The module shares the LSTM runner's data preparation, training, and evaluation code. With the default window, it uses 20 past samples at 10 Hz to forecast speed 0.1 s ahead. The Monza 2022 split contains 26 training laps, 7 validation laps, and 9 test laps. Each run also evaluates persistence on the same test samples.

The `all` mode writes per-model predictions, validation curves, and checkpoints under `results/xlstm_modeling/comparison/<model>/`. The combined reports are:

- `results/xlstm_modeling/comparison/model_comparison.csv` for MAE, RMSE, R², selected epoch, and parameter count.
- `results/xlstm_modeling/comparison/comparison_predictions.csv` for aligned predictions and observed speeds.
- `figures/xlstm_modeling/comparison/model_comparison.png` for the MAE and RMSE comparison.

Single-model runs write to their own `results/xlstm_modeling/<model>/` and `figures/xlstm_modeling/<model>/` folders. To compare with the original LSTM family, use the same CSV inputs and window settings in both runners. The scores describe forecasts on offline-interpolated telemetry.
