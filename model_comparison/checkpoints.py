"""Names and locations of model checkpoints used by the general entry point."""

from pathlib import Path
import shutil

CHECKPOINT_FOLDERS = {
    "lstm": "lstm_modeling/comparison/lstm",
    "bilstm": "lstm_modeling/comparison/bilstm",
    "deep-lstm": "lstm_modeling/comparison/deep-lstm",
    "cnn-lstm": "cnn_lstm_modeling",
    "cnn-bilstm": "cnn_bilstm_modeling",
    "slstm": "xlstm_modeling/comparison/slstm",
    "mlstm": "xlstm_modeling/comparison/mlstm",
    "xlstm": "xlstm_modeling/comparison/xlstm",
    "attention": "attention_modeling",
    "seq2seq": "seq2seq_modeling",
    "arima-lstm": "hybrid_modeling/comparison/arima-lstm",
    "arimax-lstm": "hybrid_modeling/comparison/arimax-lstm",
    "arima-deep-lstm": "arima_deep_lstm_modeling",
    "spatial-cnn-bilstm": "spatial_cnn_bilstm_modeling",
}
BASELINE_SOURCES = {"arima": "arima-lstm", "arimax": "arimax-lstm"}
ENSEMBLE_MEMBERS = ("arima-deep-lstm", "deep-lstm")
MODELS = (*CHECKPOINT_FOLDERS, *BASELINE_SOURCES, "persistence", "mean-profile", "ensemble")


def checkpoint_path(source: Path, model: str) -> Path:
    filename = f"{model.replace('-', '_')}_checkpoint.pt"
    for candidate in (
        source / filename,
        source / CHECKPOINT_FOLDERS[model] / filename,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing checkpoint for {model} in {source}. Expected {filename}.")


def load_checkpoint(source: Path, model: str) -> dict:
    """Read an exported artifact or recover its configuration from an older bundle."""
    import torch

    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    source = Path(source)
    artifact = source / f"{model.replace('-', '_')}_checkpoint.pt"
    if model in CHECKPOINT_FOLDERS:
        artifact = checkpoint_path(source, model)
    if artifact.is_file():
        return torch.load(artifact, map_location="cpu", weights_only=True)
    if model in BASELINE_SOURCES:
        config = load_checkpoint(source, BASELINE_SOURCES[model])
        config.pop("model_state_dict")
        return {**config, "architecture": model}
    if model == "mean-profile":
        config = load_checkpoint(source, "spatial-cnn-bilstm")
        profile = config.pop("model_state_dict")["mean_profile"]
        return {**config, "architecture": model, "mean_profile": profile}
    if model == "ensemble":
        return {"architecture": model, "members": list(ENSEMBLE_MEMBERS), "weights": [0.5, 0.5]}
    return {"architecture": model, "lookback": 20}


def export_checkpoints(source: Path, output: Path) -> None:
    import torch

    checkpoints = [checkpoint_path(source, model) for model in CHECKPOINT_FOLDERS]
    derived = {model: load_checkpoint(source, model) for model in MODELS if model not in CHECKPOINT_FOLDERS}
    output.mkdir(parents=True)
    for path in checkpoints:
        shutil.copy2(path, output / path.name)
    for model, config in derived.items():
        torch.save(config, output / f"{model.replace('-', '_')}_checkpoint.pt")
    print(f"Saved {len(MODELS)} reusable model artifacts in {output}")
