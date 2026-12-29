"""Extract local telemetry patterns before the recurrent speed correction."""

import torch
from torch import nn
from torch.nn import functional as F

from lstm_modeling.model import SpeedLSTM

KERNEL_SIZE = 3


class CNNSpeedLSTM(SpeedLSTM):
    def __init__(
        self, feature_count: int, hidden_size: int, bidirectional: bool = False,
    ):
        super().__init__(hidden_size, hidden_size, bidirectional=bidirectional)
        self.convolution = nn.Conv1d(feature_count, hidden_size, kernel_size=KERNEL_SIZE)

    def convolve_history(self, history: torch.Tensor) -> torch.Tensor:
        # Conv1d expects channels before time. Left padding keeps the window length
        # and prevents a convolution output from reading later measurements.
        channels = history.transpose(1, 2)
        padded = F.pad(channels, (KERNEL_SIZE - 1, 0))
        return F.gelu(self.convolution(padded)).transpose(1, 2)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        features = self.convolve_history(history)
        return history[:, -1, 0] + self.speed_correction(features)
