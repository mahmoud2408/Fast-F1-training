"""Run the CNN-BiLSTM speed forecaster."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnn_lstm_modeling.model import CNNSpeedLSTM, KERNEL_SIZE
from lstm_modeling.main import argument_parser, run_experiment

MODEL_NAME = "cnn-bilstm"


def build_cnn_bilstm(name: str, feature_count: int, hidden_size: int, lookback: int):
    model = CNNSpeedLSTM(feature_count, hidden_size, bidirectional=True)
    return model, {"cnn_kernel_size": KERNEL_SIZE, "num_layers": 1, "bidirectional": True}


def main() -> None:
    parser = argument_parser([], default=MODEL_NAME)
    parser.description = "Predict speed 0.1 s ahead with a temporal CNN and a bidirectional LSTM."
    run_experiment(
        parser.parse_args(), {MODEL_NAME: "CNN-BiLSTM"}, build_cnn_bilstm,
        "cnn_bilstm_modeling", root_model=MODEL_NAME,
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"CNN-BiLSTM experiment could not run: {error}") from error
