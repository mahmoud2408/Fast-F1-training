"""Run one recurrent model or compare all architectures on the same lap split."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__:
    from .model import SpeedLSTM, predict, train_model
    from .telemetry import FEATURES, SAMPLE_HZ, Windows, build_windows, load_telemetry, split_laps
else:
    from model import SpeedLSTM, predict, train_model
    from telemetry import FEATURES, SAMPLE_HZ, Windows, build_windows, load_telemetry, split_laps

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = {
    "lstm": ("LSTM", 1, False),
    "bilstm": ("BiLSTM", 1, True),
    "deep-lstm": ("Deep LSTM", 2, False),
}
ModelFactory = Callable[[str, int, int, int], tuple[torch.nn.Module, dict]]


@dataclass
class ExperimentData:
    windows: dict[str, Windows]
    lap_splits: pd.DataFrame
    mean: np.ndarray
    scale: np.ndarray
    features: list[str] = field(default_factory=FEATURES.copy)


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def argument_parser(model_names: list[str], default: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict the reference driver's speed 0.1 s ahead.")
    if model_names:
        parser.add_argument("--model", choices=[*model_names, "all"], default=default)
    else:
        parser.set_defaults(model=default)
    parser.add_argument("--epochs", type=positive_integer, default=60)
    parser.add_argument("--lookback", type=positive_integer, default=20, help="History samples at 10 Hz.")
    parser.add_argument("--hidden-size", type=positive_integer, default=32)
    parser.add_argument("--batch-size", type=positive_integer, default=256)
    parser.add_argument("--threads", type=positive_integer, default=2, help="CPU threads for PyTorch.")
    add_io_arguments(parser)
    return parser


def add_io_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Parent of results/ and figures/.")


def build_lstm(name: str, feature_count: int, hidden_size: int, lookback: int):
    _, num_layers, bidirectional = ARCHITECTURES[name]
    config = {"num_layers": num_layers, "bidirectional": bidirectional}
    return SpeedLSTM(feature_count, hidden_size, **config), config


def test_metrics(predictions: pd.DataFrame, model_columns: dict[str, str]) -> pd.DataFrame:
    observed = predictions["ObservedSpeed_kmh"].to_numpy()
    variance = np.mean((observed - observed.mean()) ** 2)
    rows = []
    for model, column in model_columns.items():
        errors = predictions[column].to_numpy() - observed
        mse = np.mean(errors ** 2)
        rows.append({
            "Model": model,
            "MAE_kmh": np.mean(np.abs(errors)),
            "RMSE_kmh": np.sqrt(mse),
            "R2": 1 - mse / variance if variance > 0 else np.nan,
            "TestSamples": len(observed),
        })
    return pd.DataFrame(rows)


def save_figures(
    predictions: pd.DataFrame, history: pd.DataFrame, output: Path, label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    axis.plot(history["Epoch"], history["TrainRMSE_kmh"], label="Training")
    axis.plot(history["Epoch"], history["ValidationRMSE_kmh"], label="Validation")
    axis.set(xlabel="Epoch", ylabel="RMSE (km/h)", title=f"{label} training and validation")
    axis.legend()
    fig.savefig(output / "training_history.png", dpi=150)
    plt.close(fig)

    lap_number = predictions["LapNumber"].iloc[0]
    lap = predictions.loc[predictions.LapID.eq(predictions.LapID.iloc[0])]
    fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    axis.plot(lap["Time_s"], lap["ObservedSpeed_kmh"], label="Observed")
    axis.plot(lap["Time_s"], lap["PredictedSpeed_kmh"], label=label, linestyle="--")
    axis.set(xlabel="Time within lap (s)", ylabel="Speed (km/h)", title=f"One-step forecasts on lap {lap_number:g}")
    axis.legend()
    fig.savefig(output / "test_lap_forecast.png", dpi=150)
    plt.close(fig)


def run_model(
    name: str,
    label: str,
    build_model: ModelFactory,
    data: ExperimentData,
    args: argparse.Namespace,
    results: Path,
    figures: Path,
) -> tuple[np.ndarray, int, int]:
    print(f"\nTraining {label}")
    torch.manual_seed(42)
    model, model_config = build_model(name, len(data.features), args.hidden_size, args.lookback)
    mean, scale = data.mean, data.scale
    history, best_epoch = train_model(
        model, data.windows["train"], data.windows["validation"],
        float(mean[0]), float(scale[0]), args.epochs, args.batch_size,
    )

    test = data.windows["test"]
    predictions = test.targets.copy()
    predictions["PredictedSpeed_kmh"] = predict(model, test.history, args.batch_size) * scale[0] + mean[0]
    predictions["Error_kmh"] = predictions["PredictedSpeed_kmh"] - predictions["ObservedSpeed_kmh"]
    model_columns = {
        label: "PredictedSpeed_kmh",
        "Persistence": "PersistenceSpeed_kmh",
    }
    if "StatisticalSpeed_kmh" in predictions:
        model_columns["Statistical baseline"] = "StatisticalSpeed_kmh"
    scores = test_metrics(predictions, model_columns)

    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    scores.to_csv(results / "test_metrics.csv", index=False)
    predictions.to_csv(results / "test_predictions.csv", index=False)
    training_history = pd.DataFrame(history)
    training_history.to_csv(results / "training_history.csv", index=False)
    data.lap_splits.to_csv(results / "lap_splits.csv", index=False)
    torch.save({
        "model_state_dict": model.state_dict(),
        "architecture": name,
        **model_config,
        "features": data.features,
        "sample_hz": SAMPLE_HZ,
        "lookback": args.lookback,
        "hidden_size": args.hidden_size,
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "best_epoch": best_epoch,
    }, results / f"{name.replace('-', '_')}_checkpoint.pt")
    save_figures(predictions, training_history, figures, label)
    print(f"\nSelected epoch: {best_epoch}\n{scores.to_string(index=False)}")
    print(f"\nResults saved in {results}")
    return predictions["PredictedSpeed_kmh"].to_numpy(), best_epoch, sum(
        parameter.numel() for parameter in model.parameters()
    )


def save_comparison(
    predictions: pd.DataFrame,
    model_columns: dict[str, str],
    model_details: pd.DataFrame,
    results: Path,
    figures: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = test_metrics(predictions, model_columns).merge(model_details, on="Model", how="left")
    for column in ("SelectedEpoch", "Parameters"):
        scores[column] = scores[column].astype("Int64")
    scores.to_csv(results / "model_comparison.csv", index=False)
    predictions.to_csv(results / "comparison_predictions.csv", index=False)

    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    scores.plot.bar(x="Model", y=["MAE_kmh", "RMSE_kmh"], rot=0, ax=axis)
    axis.set(xlabel="", ylabel="Test error (km/h)", title="One-step speed forecast comparison")
    axis.legend(["MAE", "RMSE"])
    fig.savefig(figures / "model_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nComparison on identical test samples\n{scores.to_string(index=False)}")


def prepare_experiment(
    lookback: int,
    horizon: int = 1,
    splits: dict[str, pd.DataFrame] | None = None,
    speed_features: tuple[str, ...] = (),
) -> ExperimentData:
    if splits is None:
        splits = split_laps(load_telemetry(ROOT / "data"))
    training_features = splits["train"][FEATURES].to_numpy(dtype=np.float32)
    mean = training_features.mean(axis=0)
    scale = training_features.std(axis=0)
    scale[scale == 0] = 1
    features = [*FEATURES, *speed_features]
    mean = np.concatenate((mean, np.repeat(mean[0], len(speed_features))))
    scale = np.concatenate((scale, np.repeat(scale[0], len(speed_features))))

    windows = {}
    for name, split in splits.items():
        windows[name] = build_windows(split, lookback, mean, scale, features=features, horizon=horizon)
        print(f"{name.capitalize()}: {split['LapID'].nunique()} laps, {len(windows[name].history)} windows")
    lap_splits = pd.concat([
        split[["LapID", "LapNumber"]].drop_duplicates().assign(Split=name)
        for name, split in splits.items()
    ], ignore_index=True)
    return ExperimentData(windows, lap_splits, mean, scale, features)


def run_experiment(
    args: argparse.Namespace,
    model_labels: dict[str, str],
    build_model: ModelFactory,
    output_module: str,
    root_model: str | None = None,
) -> None:
    torch.set_num_threads(args.threads)
    data = prepare_experiment(args.lookback, splits=split_laps(load_telemetry(args.data_dir)))
    results = args.output_dir / "results" / output_module
    figures = args.output_dir / "figures" / output_module
    if args.model != "all":
        if args.model != root_model:
            results /= args.model
            figures /= args.model
        run_model(args.model, model_labels[args.model], build_model, data, args, results, figures)
        return

    results /= "comparison"
    figures /= "comparison"
    predictions = data.windows["test"].targets.copy()
    model_columns = {}
    model_details = []
    for name, label in model_labels.items():
        forecast, best_epoch, parameters = run_model(
            name, label, build_model, data, args, results / name, figures / name,
        )
        column = f"{name.replace('-', '_')}_speed_kmh"
        predictions[column] = forecast
        model_columns[label] = column
        model_details.append({"Model": label, "SelectedEpoch": best_epoch, "Parameters": parameters})
    model_columns["Persistence"] = "PersistenceSpeed_kmh"
    save_comparison(predictions, model_columns, pd.DataFrame(model_details), results, figures)


def main() -> None:
    labels = {name: config[0] for name, config in ARCHITECTURES.items()}
    args = argument_parser(list(labels), default="all").parse_args()
    run_experiment(args, labels, build_lstm, "lstm_modeling", root_model="lstm")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"LSTM experiment could not run: {error}") from error
