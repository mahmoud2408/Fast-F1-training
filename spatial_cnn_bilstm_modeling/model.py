"""Predict a full lap as a correction to an average speed profile."""

import torch
from torch import nn

POINTS_PER_LAP = 576
FEATURE_COUNT = 24


class SpatialCNNBiLSTM(nn.Module):
    def __init__(self, mean_profile: torch.Tensor, residual_scale: float):
        super().__init__()
        self.register_buffer("mean_profile", mean_profile.reshape(POINTS_PER_LAP))
        self.register_buffer("residual_scale", torch.tensor(residual_scale, dtype=torch.float32))
        self.convolution = nn.Sequential(
            nn.Conv1d(FEATURE_COUNT, 48, kernel_size=9, padding=4),
            nn.GELU(),
            nn.Conv1d(48, 48, kernel_size=9, padding=4),
            nn.GELU(),
        )
        self.recurrent = nn.LSTM(
            input_size=FEATURE_COUNT + 48,
            hidden_size=64,
            num_layers=2,
            dropout=0.2,
            bidirectional=True,
            batch_first=True,
        )
        self.head = nn.Linear(128, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        local = self.convolution(features.transpose(1, 2)).transpose(1, 2)
        states, _ = self.recurrent(torch.cat((features, local), dim=-1))
        correction = self.head(states).squeeze(-1) * self.residual_scale
        return self.mean_profile + correction
