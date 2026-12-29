"""Run the one-step speed forecaster with additive attention."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention_modeling.model import AttentionSpeedLSTM
from lstm_modeling.main import argument_parser, run_experiment


def build_attention(name: str, feature_count: int, hidden_size: int, lookback: int):
    return AttentionSpeedLSTM(feature_count, hidden_size), {"attention": "additive_temporal"}


def main() -> None:
    parser = argument_parser([], default="attention")
    parser.description = "Predict speed 0.1 s ahead using an LSTM with temporal attention."
    run_experiment(
        parser.parse_args(), {"attention": "LSTM + Attention"}, build_attention,
        "attention_modeling", root_model="attention",
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Attention experiment could not run: {error}") from error
