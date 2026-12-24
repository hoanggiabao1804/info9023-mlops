"""Shared network architecture for training and evaluation."""
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1)
        )

    def forward(self, features):
        return self.layers(features).squeeze(-1)
