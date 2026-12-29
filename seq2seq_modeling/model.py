"""LSTM encoder and autoregressive decoder for multi-step speed forecasts."""

import torch
from torch import nn


class Seq2SeqSpeedLSTM(nn.Module):
    def __init__(self, feature_count: int, hidden_size: int, horizon: int):
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.LSTM(feature_count, hidden_size, batch_first=True)
        self.decoder = nn.LSTMCell(1, hidden_size)
        self.head = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        _, (hidden, memory) = self.encoder(history)
        hidden, memory = hidden[0], memory[0]
        anchor = history[:, -1, :1]
        previous_speed = anchor
        forecasts = []
        for _ in range(self.horizon):
            hidden, memory = self.decoder(previous_speed, (hidden, memory))
            previous_speed = anchor + self.head(hidden)
            forecasts.append(previous_speed)
        return torch.cat(forecasts, dim=1)
