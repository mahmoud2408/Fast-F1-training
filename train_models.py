"""Train all Formula 1 speed forecasting models and save their checkpoints."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import shlex
import subprocess
import sys

from model_comparison.checkpoints import export_checkpoints

ROOT = Path(__file__).resolve().parent


def add_training_arguments(parser):
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the training run.")
    parser.add_argument("--epochs", type=int, default=60, help="Epochs per neural model.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    parser.add_argument("--resume", action="store_true", help="Keep completed model groups when resuming the same run.")


def train_all(args: argparse.Namespace) -> None:
    if args.threads < 1 or args.epochs < 1:
        raise ValueError("--threads and --epochs must be positive.")
    data = args.data_dir.resolve()
    output = args.output_dir.resolve()
    common = ["--data-dir", str(data), "--output-dir", str(output),
              "--epochs", str(args.epochs), "--threads", str(args.threads)]
    modules = (
        ("lstm_modeling", ["--model", "all"]),
        ("cnn_lstm_modeling", []),
        ("cnn_bilstm_modeling", []),
        ("xlstm_modeling", ["--model", "all"]),
        ("attention_modeling", []),
        ("seq2seq_modeling", []),
        ("hybrid_modeling", ["--model", "all"]),
        ("arima_deep_lstm_modeling", []),
        ("spatial_cnn_bilstm_modeling", []),
    )
    commands = [
        [sys.executable, str(ROOT / module / "main.py"), *common, *options]
        for module, options in modules
    ]
    commands.append([sys.executable, str(ROOT / "ensemble_modeling/main.py"), "--output-dir", str(output)])
    if args.dry_run:
        for command in commands:
            print(subprocess.list2cmdline(command) if sys.platform == "win32" else shlex.join(command))
        print(f"Export checkpoints to {output / 'checkpoints'}")
        return
    for filename in (
        "arima/reference_driver_all_laps_telemetry.csv",
        "arima/reference_driver_all_laps_interpolated_telemetry.csv",
        "laps_clean.csv", "interpolated_curvature.csv",
    ):
        if not (data / filename).is_file():
            raise FileNotFoundError(data / filename)
    for module, requirements in (("torch", "lstm_modeling"), ("xlstm", "xlstm_modeling")):
        if find_spec(module) is None:
            raise ValueError(f"Install {requirements}/requirements.txt before training.")
    if args.resume:
        output.mkdir(parents=True, exist_ok=True)
        progress = output / ".training-progress"
        settings = progress / "settings.json"
        configuration = {"data_dir": str(data), "epochs": args.epochs, "modules": [Path(c[1]).parent.name for c in commands]}
        if settings.is_file():
            if json.loads(settings.read_text(encoding="utf-8")) != configuration:
                raise ValueError("The saved run uses different training settings. Choose another output directory.")
        else:
            if any(output.iterdir()):
                raise ValueError("Choose an empty output directory to start a resumable run.")
            progress.mkdir()
            settings.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    else:
        output.mkdir(parents=True)
    for command in commands:
        module = Path(command[1]).parent.name
        if args.resume:
            done = progress / f"{module}.done"
            if done.is_file():
                print(f"Already completed: {module}", flush=True)
                continue
        print(f"Running {module}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        if args.resume:
            done.touch()
    export_checkpoints(output / "results", output / "checkpoints")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    try:
        train_all(parser.parse_args())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
