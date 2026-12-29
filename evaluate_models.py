"""Evaluate saved Formula 1 speed forecasts against telemetry from a prepared race."""

import argparse
import csv
import json
from pathlib import Path

from model_comparison.checkpoints import (
    BASELINE_SOURCES, CHECKPOINT_FOLDERS, ENSEMBLE_MEMBERS, MODELS, checkpoint_path,
)

ROOT = Path(__file__).resolve().parent
RACE_FIELDS = {"year": "Year", "grand_prix": "GrandPrix", "session": "Session", "driver": "Driver"}


def add_evaluation_arguments(parser):
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data-dir", type=Path, help="Directory containing prepared telemetry CSVs.")
    inputs.add_argument("--race-config", type=Path, help="JSON file describing the race and its prepared data.")
    parser.add_argument("--model", action="append", choices=MODELS, help="Repeat to select models. Default: all.")
    parser.add_argument("--laps", type=int, nargs="+", help="Race lap numbers to score. Default: all supplied laps.")
    parser.add_argument("--input-hz", type=int, choices=(10, 100),
                        help="Rate of the prepared CSV. Default: race config value or 100 Hz.")
    parser.add_argument("--geometry-lap", type=int, help="Reference race lap for spatial geometry.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for predictions and metrics.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "results",
                        help="Flat checkpoint folder or the experiment results/ directory.")


def load_race_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    required = {*RACE_FIELDS, "data_dir", "input_hz"}
    missing = required - config.keys()
    unknown = config.keys() - required - {"laps", "geometry_lap"}
    if missing or unknown:
        raise ValueError(f"{path} has missing fields {sorted(missing)} or unknown fields {sorted(unknown)}.")
    if type(config["year"]) is not int or config["year"] < 1:
        raise ValueError("Race config year must be a positive integer.")
    for field in ("grand_prix", "session", "driver", "data_dir"):
        if not isinstance(config[field], str) or not config[field].strip():
            raise ValueError(f"Race config {field} must be a non-empty string.")
    if type(config["input_hz"]) is not int or config["input_hz"] not in (10, 100):
        raise ValueError("Race config input_hz must be 10 or 100.")
    if "geometry_lap" in config and (type(config["geometry_lap"]) is not int or config["geometry_lap"] < 1):
        raise ValueError("Race config geometry_lap must be a positive integer.")
    if "laps" in config:
        laps = config["laps"]
        if not isinstance(laps, list) or not laps or any(type(lap) is not int or lap < 1 for lap in laps):
            raise ValueError("Race config laps must be a non-empty list of positive integers.")
    config["data_dir"] = (path.resolve().parent / config["data_dir"]).resolve()
    return config


def check_race_metadata(config: dict) -> None:
    raw = config["data_dir"] / "arima/reference_driver_all_laps_telemetry.csv"
    expected = tuple(str(config[field]).strip().casefold() for field in RACE_FIELDS)
    with raw.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not set(RACE_FIELDS.values()).issubset(rows.fieldnames or []):
            raise ValueError(f"{raw} must contain Year, GrandPrix, Session and Driver.")
        observed = {
            tuple((row[column] or "").strip().casefold() for column in RACE_FIELDS.values())
            for row in rows
        }
    if observed != {expected}:
        raise ValueError(f"Race metadata in {raw} does not match the configured year, Grand Prix, session and driver.")


def run_evaluation(args: argparse.Namespace) -> None:
    if args.threads < 1:
        raise ValueError("--threads must be positive.")
    if args.race_config is not None:
        race = load_race_config(args.race_config)
        check_race_metadata(race)
        args.data_dir = race["data_dir"]
        for field in ("input_hz", "geometry_lap", "laps"):
            if getattr(args, field) is None:
                setattr(args, field, race.get(field))
        print(f"Evaluating {race['grand_prix']} {race['year']} ({race['session']}, {race['driver']})", flush=True)
    if args.input_hz is None:
        args.input_hz = 100

    selected = tuple(dict.fromkeys(args.model or MODELS))
    needed = set(selected)
    if "ensemble" in needed:
        needed.update(ENSEMBLE_MEMBERS)
    if "mean-profile" in needed:
        needed.add("spatial-cnn-bilstm")
    needed.update(BASELINE_SOURCES[name] for name in selected if name in BASELINE_SOURCES)
    paths = {name: checkpoint_path(args.checkpoints, name)
             for name in CHECKPOINT_FOLDERS if name in needed}

    from model_comparison.inference import evaluate_models

    evaluate_models(args, selected, paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_arguments(parser)
    try:
        run_evaluation(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
