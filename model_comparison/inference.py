"""Evaluate saved speed forecasters without fitting on the supplied data."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from attention_modeling.main import build_attention
from cnn_bilstm_modeling.main import build_cnn_bilstm
from cnn_lstm_modeling.main import build_cnn_lstm
from ensemble_modeling.main import KEY, blend_predictions
from hybrid_modeling.statistical import StatisticalBaseline, add_exogenous, restore_baseline
from lstm_modeling.main import test_metrics
from lstm_modeling.model import SpeedLSTM, predict
from lstm_modeling.telemetry import FEATURES, SAMPLE_HZ, build_windows, load_telemetry
from model_comparison.checkpoints import CHECKPOINT_FOLDERS, ENSEMBLE_MEMBERS, MODELS, load_checkpoint
from seq2seq_modeling.main import horizon_reports
from seq2seq_modeling.model import Seq2SeqSpeedLSTM
from spatial_cnn_bilstm_modeling.main import make_report
from spatial_cnn_bilstm_modeling.model import SpatialCNNBiLSTM
from spatial_cnn_bilstm_modeling.profiles import FEATURE_NAMES, load_profile_data, make_profiles, track_features

PREDICTED = "PredictedSpeed_kmh"
OBSERVED = "ObservedSpeed_kmh"
SPATIAL_NAMES = {"spatial-cnn-bilstm", "mean-profile"}


@dataclass
class SavedModel:
    config: dict
    network: torch.nn.Module | None = None
    statistical: StatisticalBaseline | None = None
    members: dict[str, "SavedModel"] = field(default_factory=dict)


def load_models(checkpoints: Path, names=MODELS) -> dict[str, SavedModel]:
    """Return ready-to-use models by CLI name, with their training configuration."""
    cache = {}

    def load(name):
        if name in cache:
            return cache[name]
        config = load_checkpoint(checkpoints, name)
        saved = SavedModel(config)
        if name == "ensemble":
            if tuple(config["members"]) != ENSEMBLE_MEMBERS or config["weights"] != [0.5, 0.5]:
                raise ValueError("The ensemble checkpoint must specify the two fixed 50/50 branches.")
            saved.members = {member: load(member) for member in config["members"]}
        if "statistical_order" in config:
            saved.statistical = restore_baseline(config)
        if name == "spatial-cnn-bilstm":
            weights = config["model_state_dict"]
            model = SpatialCNNBiLSTM(weights["mean_profile"], weights["residual_scale"].item())
            model.load_state_dict(weights)
            saved.network = model.eval()
        elif name in CHECKPOINT_FOLDERS:
            saved.network = restore_temporal(name, config).eval()
        cache[name] = saved
        return saved

    return {name: load(name) for name in names}


def load_model(name: str, checkpoints: Path) -> SavedModel:
    """Load one reusable model using the same restore logic as the evaluator."""
    return load_models(checkpoints, [name])[name]


def select_laps(frame, laps):
    if laps is None:
        return frame
    missing = sorted(set(laps) - set(frame["LapNumber"]))
    if missing:
        raise ValueError(f"The supplied data does not contain race lap(s) {missing}.")
    return frame.loc[frame["LapNumber"].isin(laps)]


def restore_temporal(name, checkpoint):
    dims = (len(checkpoint["features"]), checkpoint["hidden_size"])
    lookback = checkpoint["lookback"]
    factories = {
        "attention": build_attention,
        "cnn-lstm": build_cnn_lstm,
        "cnn-bilstm": build_cnn_bilstm,
    }
    if name in {"slstm", "mlstm", "xlstm"}:
        try:
            from xlstm_modeling.models import build_xlstm
        except ModuleNotFoundError as error:
            if error.name != "xlstm":
                raise
            raise ValueError("Install xlstm_modeling/requirements.txt to evaluate the xLSTM family.") from error
        model, _ = build_xlstm(name, *dims, lookback)
    elif name in factories:
        model, _ = factories[name](name, *dims, lookback)
    elif name == "seq2seq":
        model = Seq2SeqSpeedLSTM(*dims, checkpoint["horizon"])
    else:
        model = SpeedLSTM(
            *dims, num_layers=checkpoint.get("num_layers", 1),
            bidirectional=checkpoint.get("bidirectional", False),
            baseline_feature=checkpoint.get("baseline_feature", 0),
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def temporal_windows(frame, checkpoint):
    if checkpoint.get("sample_hz", SAMPLE_HZ) != SAMPLE_HZ:
        raise ValueError(f"Only {SAMPLE_HZ} Hz model checkpoints are supported.")
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["feature_scale"], dtype=np.float32)
    windows = build_windows(
        frame, checkpoint["lookback"], mean, scale,
        features=checkpoint["features"], horizon=checkpoint.get("horizon", 1),
    )
    if not np.isfinite(windows.history).all():
        raise ValueError("The evaluation windows contain non-finite features.")
    return windows, mean[0], scale[0]


def evaluate_spatial(saved, profiles, distance, reference):
    checkpoint = saved.config
    if checkpoint["features"] != FEATURE_NAMES:
        raise ValueError("The spatial checkpoint uses a different feature layout.")
    if saved.network is None:
        mean_profile = checkpoint["mean_profile"].numpy()
        speeds = np.broadcast_to(mean_profile, profiles.speeds.shape)
    else:
        mean_profile = saved.network.mean_profile.numpy()
        mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        scale = np.asarray(checkpoint["feature_scale"], dtype=np.float32)
        speeds = predict(saved.network, (profiles.inputs - mean) / scale, batch_size=4)
    result = make_report(profiles, speeds, distance, mean_profile)
    return result.assign(GeometryReferenceLap=reference)


def speeds_by_time(telemetry, predictions, selected):
    """Align predictions to each measured lap and time, keeping unsupported targets empty."""
    observed = telemetry[[*KEY, "Distance", "Speed"]].rename(columns={"Distance": "Distance_m", "Speed": OBSERVED})
    timeline = observed.assign(Time_s=observed["Time_s"].round(6)).set_index(KEY, verify_integrity=True)
    for name in selected:
        frame = predictions[name]
        if name in SPATIAL_NAMES:
            column = f"{name.replace('-', '_')}_kmh"
            for lap, profile in frame.groupby("LapID", sort=False):
                mask = timeline.index.get_level_values("LapID") == lap
                timeline.loc[mask, column] = np.interp(
                    timeline.loc[mask, "Distance_m"], profile["Distance_m"], profile[PREDICTED],
                    left=np.nan, right=np.nan,
                )
        elif name == "seq2seq":
            times = frame.assign(Time_s=frame["Time_s"].round(6))
            for step, forecasts in times.groupby("HorizonSteps", sort=True):
                timeline[f"seq2seq_h{step:02d}_kmh"] = forecasts.set_index(KEY, verify_integrity=True)[PREDICTED]
        else:
            times = frame.assign(Time_s=frame["Time_s"].round(6))
            timeline[f"{name.replace('-', '_')}_kmh"] = times.set_index(KEY, verify_integrity=True)[PREDICTED]
    return timeline.sort_index(level=["LapNumber", "Time_s"]).reset_index()


def evaluate_models(args, selected):
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    torch.set_num_threads(args.threads)
    models = load_models(args.checkpoints, selected)
    ensemble = models.get("ensemble")
    if ensemble is not None:
        models.update(ensemble.members)
    predictions = {}
    metrics = {}
    temporal = set(selected) - SPATIAL_NAMES
    telemetry = select_laps(load_telemetry(
        args.data_dir, downsample_factor=args.input_hz // SAMPLE_HZ,
        features=FEATURES if temporal else ("Speed", "Distance"),
    ), args.laps)
    if temporal:
        requires_exogenous = any(saved.statistical and saved.statistical.columns for saved in models.values())
        with_exogenous = add_exogenous(telemetry, args.data_dir) if requires_exogenous else None
        for name, saved in models.items():
            if name in SPATIAL_NAMES or name in {"ensemble", "persistence"}:
                continue
            frame = telemetry
            baseline = saved.statistical
            if baseline is not None:
                frame = baseline.forecasts(with_exogenous if baseline.columns else telemetry)
            windows, mean, scale = temporal_windows(frame, saved.config)
            if saved.network is None:
                predictions[name] = windows.targets.assign(PredictedSpeed_kmh=windows.targets["StatisticalSpeed_kmh"])
                continue
            forecast = predict(saved.network, windows.history, batch_size=256) * scale + mean
            if name == "seq2seq":
                predictions[name], metrics[name] = horizon_reports(windows, forecast)
                metrics[name] = metrics[name].assign(Protocol="multi-step temporal")
            else:
                predictions[name] = windows.targets.assign(PredictedSpeed_kmh=forecast)

        if "persistence" in temporal:
            lookback = models["persistence"].config["lookback"]
            windows = build_windows(telemetry, lookback, np.zeros(len(FEATURES)), np.ones(len(FEATURES)))
            predictions["persistence"] = windows.targets.assign(
                PredictedSpeed_kmh=windows.targets["PersistenceSpeed_kmh"],
            )
        if ensemble is not None:
            hybrid, deep = (predictions[name].set_index(KEY, verify_integrity=True) for name in ensemble.members)
            blended = blend_predictions(hybrid, deep).reset_index()
            predictions["ensemble"] = blended.assign(PredictedSpeed_kmh=blended["EnsembleSpeed_kmh"])

    spatial = SPATIAL_NAMES.intersection(selected)
    if spatial:
        raw, metadata, observations = load_profile_data(args.data_dir)
        reference = args.geometry_lap if args.geometry_lap is not None else metadata["LapNumber"].min()
        distance, geometry = track_features(select_laps(raw, [reference]))
        profiles = make_profiles(select_laps(metadata, args.laps), observations, distance, geometry)
        for name in spatial:
            predictions[name] = evaluate_spatial(models[name], profiles, distance, reference)

    for name in selected:
        frame = predictions[name]
        if not np.isfinite(frame[PREDICTED]).all():
            raise ValueError(f"{name} produced non-finite forecasts.")
        frame["Error_kmh"] = frame[PREDICTED] - frame["ObservedSpeed_kmh"]
        if name not in metrics:
            spatial = "Observed" in frame
            scored = frame.loc[frame["Observed"]] if spatial else frame
            metrics[name] = test_metrics(scored, {name: PREDICTED}).assign(
                Protocol="spatial profile" if spatial else "0.1 s temporal",
            )
        metrics[name]["ModelID"] = name

    timeline = speeds_by_time(telemetry, predictions, selected)
    args.output_dir.mkdir(parents=True)
    for name in selected:
        predictions[name].to_csv(args.output_dir / f"{name}_predictions.csv", index=False)
    scores = pd.concat([metrics[name] for name in selected], ignore_index=True)
    scores.to_csv(args.output_dir / "metrics.csv", index=False)
    timeline.to_csv(args.output_dir / "speeds_by_time.csv", index=False)
    print(scores.to_string(index=False))
    print(f"Saved evaluation in {args.output_dir}")
