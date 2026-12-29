"""Compatibility entry point for training, evaluation and checkpoint export."""

import argparse
from pathlib import Path
import subprocess

from evaluate_models import add_evaluation_arguments, run_evaluation
from model_comparison.checkpoints import export_checkpoints
from train_models import add_training_arguments, train_all

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="Train every model and collect its checkpoint.")
    add_training_arguments(train)
    evaluate = actions.add_parser("evaluate", help="Score saved models on prepared telemetry with no fitting.")
    add_evaluation_arguments(evaluate)
    export = actions.add_parser("export", help="Copy existing checkpoints into one portable directory.")
    export.add_argument("--checkpoints", type=Path, default=ROOT / "results")
    export.add_argument("--output-dir", type=Path, required=True, help="New directory for the exported checkpoints.")
    args = parser.parse_args()
    try:
        if args.action == "train":
            train_all(args)
        elif args.action == "evaluate":
            run_evaluation(args)
        else:
            export_checkpoints(args.checkpoints, args.output_dir)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{args.action.capitalize()} failed: {error}\n")


if __name__ == "__main__":
    main()
