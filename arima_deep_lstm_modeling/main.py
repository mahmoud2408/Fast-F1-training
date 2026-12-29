"""Run the ARIMA hybrid with a two-layer LSTM correction."""

from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid_modeling.main import hybrid_args, run_hybrid
from lstm_modeling.telemetry import load_telemetry, split_laps

MODEL_NAME = "arima-deep-lstm"


def main() -> None:
    args = hybrid_args(
        [], MODEL_NAME, "Forecast speed 0.1 s ahead with ARIMA and a two-layer LSTM correction.",
    )
    torch.set_num_threads(args.threads)
    splits = split_laps(load_telemetry(args.data_dir))
    run_hybrid(
        MODEL_NAME,
        "ARIMA + Deep LSTM",
        args,
        splits,
        args.output_dir / "results" / "arima_deep_lstm_modeling",
        args.output_dir / "figures" / "arima_deep_lstm_modeling",
        num_layers=2,
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"ARIMA + Deep LSTM experiment could not run: {error}") from error
