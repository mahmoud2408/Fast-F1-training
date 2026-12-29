"""Train an encoder-decoder and report metrics for each forecast horizon."""

from pathlib import Path
import sys

import pandas as pd
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lstm_modeling.main import (
    argument_parser, positive_integer, prepare_experiment, save_figures, test_metrics,
)
from lstm_modeling.model import predict, train_model
from lstm_modeling.telemetry import SAMPLE_HZ, load_telemetry, split_laps
from seq2seq_modeling.model import Seq2SeqSpeedLSTM


def horizon_reports(test, forecasts):
    predictions = []
    metrics = []
    for step in range(1, forecasts.shape[1] + 1):
        frame = test.targets.copy()
        frame["Time_s"] = test.future_time[:, step - 1]
        frame["HorizonSteps"] = step
        frame["Horizon_s"] = step / SAMPLE_HZ
        frame["ObservedSpeed_kmh"] = test.observed_speed()[:, step - 1]
        frame["PredictedSpeed_kmh"] = forecasts[:, step - 1]
        frame["Error_kmh"] = frame["PredictedSpeed_kmh"] - frame["ObservedSpeed_kmh"]
        predictions.append(frame)
        metrics.append(test_metrics(frame, {
            "Seq2Seq LSTM": "PredictedSpeed_kmh",
            "Persistence": "PersistenceSpeed_kmh",
        }).assign(HorizonSteps=step, Horizon_s=step / SAMPLE_HZ))
    return pd.concat(predictions, ignore_index=True), pd.concat(metrics, ignore_index=True)


def main() -> None:
    parser = argument_parser([], default="seq2seq")
    parser.description = "Forecast a sequence of future speeds with an LSTM encoder-decoder."
    parser.add_argument("--horizon", type=positive_integer, default=10, help="Number of future samples at 10 Hz.")
    args = parser.parse_args()
    if args.horizon < 2:
        parser.error("--horizon must be at least 2 for sequence forecasting.")

    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    splits = split_laps(load_telemetry(args.data_dir))
    data = prepare_experiment(args.lookback, horizon=args.horizon, splits=splits)
    speed_mean, speed_scale = float(data.mean[0]), float(data.scale[0])
    model = Seq2SeqSpeedLSTM(len(data.features), args.hidden_size, args.horizon)
    history, best_epoch = train_model(
        model, data.windows["train"], data.windows["validation"],
        speed_mean, speed_scale, args.epochs, args.batch_size,
    )
    test = data.windows["test"]
    forecasts = predict(model, test.history, args.batch_size) * speed_scale + speed_mean
    predictions, metrics = horizon_reports(test, forecasts)

    results = args.output_dir / "results" / "seq2seq_modeling"
    figures = args.output_dir / "figures" / "seq2seq_modeling"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(results / "test_predictions.csv", index=False)
    metrics.to_csv(results / "metrics_by_horizon.csv", index=False)
    data.lap_splits.to_csv(results / "lap_splits.csv", index=False)
    history = pd.DataFrame(history)
    history.to_csv(results / "training_history.csv", index=False)
    torch.save({
        "model_state_dict": model.state_dict(),
        "features": data.features,
        "sample_hz": SAMPLE_HZ,
        "lookback": args.lookback,
        "hidden_size": args.hidden_size,
        "horizon": args.horizon,
        "feature_mean": data.mean.tolist(),
        "feature_scale": data.scale.tolist(),
        "best_epoch": best_epoch,
    }, results / "seq2seq_checkpoint.pt")
    save_figures(predictions[predictions["HorizonSteps"] == 1], history, figures, "Seq2Seq LSTM")
    print(metrics.to_string(index=False))
    print(f"\nResults saved in {results}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Seq2Seq experiment could not run: {error}") from error
