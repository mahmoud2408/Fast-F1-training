"""Fit and evaluate the spatial CNN-BiLSTM on complete lap profiles."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lstm_modeling.main import add_io_arguments, positive_integer, test_metrics
from lstm_modeling.model import predict
from spatial_cnn_bilstm_modeling.model import POINTS_PER_LAP, SpatialCNNBiLSTM
from spatial_cnn_bilstm_modeling.profiles import FEATURE_NAMES, LapProfiles, prepare_profiles

LABEL = "Spatial CNN-BiLSTM"
BASELINE = "Mean training profile"


def train_profiles(
    model: SpatialCNNBiLSTM,
    train: LapProfiles,
    validation: LapProfiles,
    epochs: int,
    batch_size: int,
) -> tuple[pd.DataFrame, int]:
    known = np.isfinite(train.speeds)
    batches = DataLoader(
        TensorDataset(
            torch.from_numpy(train.inputs),
            torch.from_numpy(np.where(known, train.speeds, 0)),
            torch.from_numpy(known),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    validation_mask = np.isfinite(validation.speeds)
    best_rmse = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_sse = 0.0
        for inputs, targets, mask in batches:
            optimizer.zero_grad()
            squared_errors = (model(inputs)[mask] - targets[mask]).square()
            loss = squared_errors.mean() / model.residual_scale.square()
            loss.backward()
            optimizer.step()
            train_sse += squared_errors.detach().sum().item()

        validation_speed = predict(model, validation.inputs, batch_size)
        validation_errors = validation_speed[validation_mask] - validation.speeds[validation_mask]
        train_rmse = np.sqrt(train_sse / known.sum())
        validation_rmse = np.sqrt(np.mean(validation_errors**2))
        if not np.isfinite([train_rmse, validation_rmse]).all():
            raise ValueError("Non-finite training or validation loss.")
        history.append({
            "Epoch": epoch,
            "TrainRMSE_kmh": train_rmse,
            "ValidationRMSE_kmh": validation_rmse,
        })
        print(f"Epoch {epoch}/{epochs} | train RMSE {train_rmse:.3f} | validation RMSE {validation_rmse:.3f} km/h")
        if validation_rmse < best_rmse:
            best_rmse = validation_rmse
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return pd.DataFrame(history), best_epoch


def make_report(
    test: LapProfiles,
    predicted: np.ndarray,
    distance: np.ndarray,
    mean_speed: np.ndarray,
) -> pd.DataFrame:
    point_count = len(distance)
    lap_count = len(test.laps)
    report = pd.DataFrame({
        "LapID": np.repeat(test.laps["LapID"].to_numpy(), point_count),
        "LapNumber": np.repeat(test.laps["LapNumber"].to_numpy(), point_count),
        "Distance_m": np.tile(distance, lap_count) if test.distances is None else test.distances.ravel(),
        "ObservedSpeed_kmh": test.speeds.ravel(),
        "Observed": np.isfinite(test.speeds.ravel()),
        "MeanProfileSpeed_kmh": np.tile(mean_speed, lap_count),
        "PredictedSpeed_kmh": predicted.ravel(),
    })
    if "Round" in test.laps:
        report["GrandPrix"] = np.repeat(test.laps.GrandPrix.to_numpy(), point_count)
    return report


def save_figures(predictions: pd.DataFrame, history: pd.DataFrame, figures: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_lap = predictions["LapNumber"].iloc[0]
    profile = predictions.loc[predictions["LapID"].eq(predictions["LapID"].iloc[0])]
    fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    for column, label in (
        ("ObservedSpeed_kmh", "Observed"),
        ("PredictedSpeed_kmh", LABEL),
        ("MeanProfileSpeed_kmh", BASELINE),
    ):
        axis.plot(profile["Distance_m"], profile[column], label=label)
    axis.set(title=f"Speed profile on test lap {first_lap:g}", xlabel="Track distance (m)", ylabel="Speed (km/h)")
    axis.legend()
    fig.savefig(figures / "test_lap_profile.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    axis.plot(history["Epoch"], history["TrainRMSE_kmh"], label="Training")
    axis.plot(history["Epoch"], history["ValidationRMSE_kmh"], label="Validation")
    axis.set(title="Spatial CNN-BiLSTM training", xlabel="Epoch", ylabel="RMSE (km/h)")
    axis.legend()
    fig.savefig(figures / "training_history.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=positive_integer, default=60)
    parser.add_argument("--batch-size", type=positive_integer, default=4, help="Number of laps per batch.")
    parser.add_argument("--threads", type=positive_integer, default=2)
    add_io_arguments(parser)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    data = prepare_profiles(args.data_dir)
    for name, part in data.splits.items():
        print(f"{name.capitalize()}: {len(part.laps)} laps of {POINTS_PER_LAP} positions")
    print(f"Geometry reference: training lap {data.reference_lap}")

    model = SpatialCNNBiLSTM(torch.from_numpy(data.mean_speed), data.residual_scale)
    history, best_epoch = train_profiles(
        model, data.splits["train"], data.splits["validation"], args.epochs, args.batch_size,
    )
    test = data.splits["test"]
    predicted = predict(model, test.inputs, args.batch_size)
    predictions = make_report(test, predicted, data.distance, data.mean_speed)
    scores = test_metrics(predictions.loc[predictions["Observed"]], {
        LABEL: "PredictedSpeed_kmh", BASELINE: "MeanProfileSpeed_kmh",
    })

    results = args.output_dir / "results" / "spatial_cnn_bilstm_modeling"
    figures = args.output_dir / "figures" / "spatial_cnn_bilstm_modeling"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(results / "test_profiles.csv", index=False)
    scores.to_csv(results / "test_metrics.csv", index=False)
    history.to_csv(results / "training_history.csv", index=False)
    pd.concat([
        part.laps[["LapID", "LapNumber"]].assign(Split=name)
        for name, part in data.splits.items()
    ], ignore_index=True).to_csv(results / "lap_splits.csv", index=False)
    torch.save({
        "model_state_dict": model.state_dict(),
        "features": FEATURE_NAMES,
        "feature_mean": data.feature_mean.tolist(),
        "feature_scale": data.feature_scale.tolist(),
        ("distance_m" if test.distances is None else "lap_progress"): data.distance.tolist(),
        "geometry_reference_lap": data.reference_lap,
        "best_epoch": best_epoch,
    }, results / "spatial_cnn_bilstm_checkpoint.pt")
    save_figures(predictions, history, figures)
    print(f"\nSelected epoch: {best_epoch}\n{scores.to_string(index=False)}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Spatial CNN-BiLSTM experiment could not run: {error}") from error
