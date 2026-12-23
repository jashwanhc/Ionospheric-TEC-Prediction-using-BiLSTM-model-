"""PyTorch neural architectures (BiLSTM and unidirectional LSTM) and classical baselines."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class BiLSTMForecaster(nn.Module):
    """Two-layer stacked Bidirectional LSTM for multi-horizon TEC forecasting.

    Architecture:
        Input (batch, window_size, input_size)
        -> BiLSTM(hidden_size=lstm1_units per direction, return_sequences=True)
        -> Dropout(dropout)
        -> BiLSTM(hidden_size=lstm2_units per direction, return_sequences=False)
        -> Dropout(dropout)
        -> Dense(dense_units) + ReLU
        -> Linear(num_horizons)
    """

    def __init__(
        self,
        input_size: int,
        num_horizons: int,
        lstm1_units: int = 64,
        lstm2_units: int = 32,
        dense_units: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=lstm1_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(
            input_size=lstm1_units * 2,
            hidden_size=lstm2_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout2 = nn.Dropout(dropout)
        self.dense = nn.Linear(lstm2_units * 2, dense_units)
        self.relu = nn.ReLU()
        self.output_layer = nn.Linear(dense_units, num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass mapping ``(batch, seq_len, features)`` to ``(batch, horizons)``."""
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        # Take the final timestep representation containing both forward & backward states.
        out = out[:, -1, :]
        out = self.dropout2(out)
        out = self.relu(self.dense(out))
        return self.output_layer(out)


class UnidirectionalLSTMForecaster(nn.Module):
    """Unidirectional LSTM baseline with identical depth, units, and dense head as BiLSTM."""

    def __init__(
        self,
        input_size: int,
        num_horizons: int,
        lstm1_units: int = 64,
        lstm2_units: int = 32,
        dense_units: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=lstm1_units,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(
            input_size=lstm1_units,
            hidden_size=lstm2_units,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout2 = nn.Dropout(dropout)
        self.dense = nn.Linear(lstm2_units, dense_units)
        self.relu = nn.ReLU()
        self.output_layer = nn.Linear(dense_units, num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass mapping ``(batch, seq_len, features)`` to ``(batch, horizons)``."""
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = out[:, -1, :]
        out = self.dropout2(out)
        out = self.relu(self.dense(out))
        return self.output_layer(out)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def persistence_baseline(last_tec: np.ndarray, num_horizons: int) -> np.ndarray:
    """Persistence forecast: repeat last observed TEC value across all horizons."""
    return np.repeat(last_tec[:, None], repeats=num_horizons, axis=1)


def climatology_baseline(clim_tec: np.ndarray, num_horizons: int) -> np.ndarray:
    """Climatology forecast: causal 27-day same-target-hour average TEC (TECU)."""
    if clim_tec.ndim == 2:
        if clim_tec.shape[1] != num_horizons:
            raise ValueError(
                f"Expected clim_tec with {num_horizons} horizon columns, got {clim_tec.shape[1]}."
            )
        return clim_tec.copy()
    return np.repeat(clim_tec[:, None], repeats=num_horizons, axis=1)
