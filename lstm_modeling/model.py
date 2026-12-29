"""Train recurrent models for one-step speed forecasts."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .telemetry import Windows
else:
    from telemetry import Windows


class SpeedLSTM(nn.Module):
    def __init__(
        self,
        feature_count: int,
        hidden_size: int,
        num_layers: int = 1,
        bidirectional: bool = False,
        baseline_feature: int = 0,
    ):
        super().__init__()
        self.directions = 2 if bidirectional else 1
        self.baseline_feature = baseline_feature
        self.lstm = nn.LSTM(
            feature_count,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.head = nn.Linear(hidden_size * self.directions, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def speed_correction(self, history: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(history)
        # Use the final state of each direction in the top layer.
        summary = hidden[-self.directions:].transpose(0, 1).flatten(start_dim=1)
        return self.head(summary).squeeze(-1)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # Add the learned correction to the selected speed baseline.
        return history[:, -1, self.baseline_feature] + self.speed_correction(history)


@torch.inference_mode()
def predict(model: nn.Module, history: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    return np.concatenate([
        model(batch).numpy() for batch in torch.from_numpy(history).split(batch_size)
    ])


def train_model(
    model: nn.Module,
    train: Windows,
    validation: Windows,
    speed_mean: float,
    speed_scale: float,
    epochs: int,
    batch_size: int,
) -> tuple[list[dict], int]:
    train_targets = train.observed_speed().astype(np.float32, copy=False)
    normalized_targets = (train_targets - speed_mean) / speed_scale
    validation_targets = validation.observed_speed()
    batches = DataLoader(
        TensorDataset(torch.from_numpy(train.history), torch.from_numpy(normalized_targets)),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    history = []
    best_rmse = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_squared_error = 0.0
        for inputs, expected in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), expected)
            loss.backward()
            optimizer.step()
            train_squared_error += loss.item() * len(inputs)

        train_rmse = np.sqrt(train_squared_error / len(train.history)) * speed_scale
        predictions = predict(model, validation.history, batch_size) * speed_scale + speed_mean
        validation_rmse = np.sqrt(np.mean((predictions - validation_targets) ** 2))
        if not np.isfinite(train_rmse) or not np.isfinite(validation_rmse):
            raise ValueError("Training produced a non-finite loss.")
        history.append({
            "Epoch": epoch,
            "TrainRMSE_kmh": train_rmse,
            "ValidationRMSE_kmh": validation_rmse,
        })
        print(f"Epoch {epoch:2d}/{epochs} | train RMSE {train_rmse:.3f} | validation RMSE {validation_rmse:.3f} km/h")

        if validation_rmse < best_rmse:
            best_rmse = validation_rmse
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return history, best_epoch
