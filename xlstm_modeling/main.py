"""Run sLSTM, mLSTM, or the mixed xLSTM network on the prepared telemetry."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lstm_modeling.main import argument_parser, run_experiment

LABELS = {"slstm": "sLSTM", "mlstm": "mLSTM", "xlstm": "xLSTM"}


def main() -> None:
    parser = argument_parser(list(LABELS), default="all")
    args = parser.parse_args()
    try:
        from xlstm_modeling.models import build_xlstm
    except ModuleNotFoundError as error:
        if error.name != "xlstm":
            raise
        parser.error("Install xlstm_modeling/requirements.txt in the project environment first.")
    run_experiment(args, LABELS, build_xlstm, "xlstm_modeling")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"xLSTM experiment could not run: {error}") from error
