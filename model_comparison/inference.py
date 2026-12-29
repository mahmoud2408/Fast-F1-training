"""Evaluate saved speed forecasters without fitting on the supplied data."""

import numpy as np
import pandas as pd
import torch

from attention_modeling.main import build_attention
from cnn_bilstm_modeling.main import build_cnn_bilstm
from cnn_lstm_modeling.main import build_cnn_lstm
from ensemble_modeling.main import KEY, blend_predictions
from hybrid_modeling.statistical import add_exogenous, restore_baseline
from lstm_modeling.main import test_metrics
from lstm_modeling.model import SpeedLSTM, predict
from lstm_modeling.telemetry import FEATURES, SAMPLE_HZ, build_windows, load_telemetry
from model_comparison.checkpoints import BASELINE_SOURCES, ENSEMBLE_MEMBERS
from seq2seq_modeling.main import horizon_reports
from seq2seq_modeling.model import Seq2SeqSpeedLSTM
from spatial_cnn_bilstm_modeling.main import make_report
from spatial_cnn_bilstm_modeling.model import SpatialCNNBiLSTM
from spatial_cnn_bilstm_modeling.profiles import FEATURE_NAMES, load_profile_data, make_profiles, track_features

PREDICTED = "PredictedSpeed_kmh"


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


def evaluate_spatial(args, checkpoint, *, predict_model):
    raw, metadata, observations = load_profile_data(args.data_dir)
    reference = args.geometry_lap if args.geometry_lap is not None else metadata["LapNumber"].min()
    geometry_lap = select_laps(raw, [reference])
    distance, geometry = track_features(geometry_lap)
    profiles = make_profiles(select_laps(metadata, args.laps), observations, distance, geometry)
    if checkpoint["features"] != FEATURE_NAMES:
        raise ValueError("The spatial checkpoint uses a different feature layout.")
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["feature_scale"], dtype=np.float32)
    weights = checkpoint["model_state_dict"]
    mean_profile = weights["mean_profile"]
    speeds = np.broadcast_to(mean_profile.numpy(), profiles.speeds.shape)
    if predict_model:
        model = SpatialCNNBiLSTM(mean_profile, weights["residual_scale"].item())
        model.load_state_dict(weights)
        speeds = predict(model, (profiles.inputs - mean) / scale, batch_size=4)
    result = make_report(profiles, speeds, distance, mean_profile.numpy())
    return result.assign(GeometryReferenceLap=reference)


def evaluate_models(args, selected, checkpoint_paths):
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    torch.set_num_threads(args.threads)
    checkpoints = {name: torch.load(path, map_location="cpu", weights_only=True)
                   for name, path in checkpoint_paths.items()}
    predictions = {}
    metrics = {}
    temporal = set(selected) - {"spatial-cnn-bilstm", "mean-profile"}
    if temporal:
        telemetry = select_laps(load_telemetry(
            args.data_dir, downsample_factor=args.input_hz // SAMPLE_HZ,
        ), args.laps)
        with_exogenous = None
        if "arimax-lstm" in checkpoints:
            with_exogenous = add_exogenous(telemetry, args.data_dir)
        for name, checkpoint in checkpoints.items():
            if name == "spatial-cnn-bilstm":
                continue
            frame = telemetry
            if "statistical_order" in checkpoint:
                baseline = restore_baseline(checkpoint)
                frame = baseline.forecasts(with_exogenous if baseline.columns else telemetry)
            windows, mean, scale = temporal_windows(frame, checkpoint)
            for label, source in BASELINE_SOURCES.items():
                if label in temporal and source == name:
                    predictions[label] = windows.targets.assign(
                        PredictedSpeed_kmh=windows.targets["StatisticalSpeed_kmh"],
                    )
            if name not in temporal and not ("ensemble" in temporal and name in ENSEMBLE_MEMBERS):
                continue
            model = restore_temporal(name, checkpoint)
            forecast = predict(model, windows.history, batch_size=256) * scale + mean
            if name == "seq2seq":
                predictions[name], metrics[name] = horizon_reports(windows, forecast)
                metrics[name] = metrics[name].assign(Protocol="multi-step temporal")
            else:
                predictions[name] = windows.targets.assign(PredictedSpeed_kmh=forecast)

        if "persistence" in temporal:
            windows = build_windows(telemetry, 20, np.zeros(len(FEATURES)), np.ones(len(FEATURES)))
            predictions["persistence"] = windows.targets.assign(
                PredictedSpeed_kmh=windows.targets["PersistenceSpeed_kmh"],
            )
        if "ensemble" in temporal:
            hybrid, deep = (predictions[name].set_index(KEY, verify_integrity=True) for name in ENSEMBLE_MEMBERS)
            ensemble = blend_predictions(hybrid, deep).reset_index()
            predictions["ensemble"] = ensemble.assign(PredictedSpeed_kmh=ensemble["EnsembleSpeed_kmh"])

    if "spatial-cnn-bilstm" in checkpoints:
        name = "spatial-cnn-bilstm"
        spatial = evaluate_spatial(args, checkpoints[name], predict_model=name in selected)
        if name in selected:
            predictions[name] = spatial
        if "mean-profile" in selected:
            predictions["mean-profile"] = spatial.assign(PredictedSpeed_kmh=spatial["MeanProfileSpeed_kmh"])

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

    args.output_dir.mkdir(parents=True)
    for name in selected:
        predictions[name].to_csv(args.output_dir / f"{name}_predictions.csv", index=False)
    scores = pd.concat([metrics[name] for name in selected], ignore_index=True)
    scores.to_csv(args.output_dir / "metrics.csv", index=False)
    print(scores.to_string(index=False))
    print(f"Saved evaluation in {args.output_dir}")
