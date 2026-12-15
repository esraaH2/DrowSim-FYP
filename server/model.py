"""BiLSTM + attention classifier (architecture must match model/training.ipynb)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

CLASS_NAMES = ("alert", "microsleep", "yawning")
SEQ_LEN = 32
NUM_FEATURES = 4


class BiLSTMAttention(nn.Module):
    def __init__(
        self,
        input_size: int = NUM_FEATURES,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = len(CLASS_NAMES),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)                                 # (B, T, 2H)
        weights = torch.softmax(self.attention(out), dim=1)   # (B, T, 1)
        context = (out * weights).sum(dim=1)                  # (B, 2H)
        return self.fc(self.dropout(context))                 # (B, C)


def load_model(path: str | Path, device: torch.device) -> BiLSTMAttention:
    model = BiLSTMAttention().to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
