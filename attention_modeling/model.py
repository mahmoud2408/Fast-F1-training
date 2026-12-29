"""Apply additive temporal attention to the states of a speed LSTM."""

import torch
from torch import nn


class AttentionSpeedLSTM(nn.Module):
    def __init__(self, feature_count: int, hidden_size: int):
        super().__init__()
        self.lstm = nn.LSTM(feature_count, hidden_size, batch_first=True)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.query = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.head = nn.Linear(2 * hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward_with_attention(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        states, _ = self.lstm(history)
        last_state = states[:, -1]
        scores = self.score(torch.tanh(self.key(states) + self.query(last_state).unsqueeze(1)))
        weights = scores.squeeze(-1).softmax(dim=1)
        context = (weights.unsqueeze(-1) * states).sum(dim=1)
        correction = self.head(torch.cat((last_state, context), dim=1)).squeeze(-1)
        return history[:, -1, 0] + correction, weights

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        forecast, _ = self.forward_with_attention(history)
        return forecast
