"""Model definitions: classical (sklearn) wrappers and PyTorch deep models."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Deep models
# ---------------------------------------------------------------------------


class CNN1D(nn.Module):
    """1D convolutional regressor over (window, n_features) sequences.

    Input shape: (batch, window, n_features). Internally permuted to
    (batch, n_features, window) for ``nn.Conv1d``.
    """

    def __init__(
        self,
        n_features: int,
        window: int,
        channels: list[int] | None = None,
        kernel_sizes: list[int] | None = None,
        dropout: float = 0.2,
        fc: list[int] | None = None,
    ):
        super().__init__()
        channels = channels or [32, 64, 64]
        kernel_sizes = kernel_sizes or [7, 5, 3]
        fc = fc or [64]
        assert len(channels) == len(kernel_sizes)

        layers: list[nn.Module] = []
        in_c = n_features
        for out_c, k in zip(channels, kernel_sizes):
            layers += [
                nn.Conv1d(in_c, out_c, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_c),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            in_c = out_c
        self.conv = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        head_layers: list[nn.Module] = []
        prev = in_c
        for h in fc:
            head_layers += [nn.Linear(prev, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        head_layers += [nn.Linear(prev, 1)]
        self.head = nn.Sequential(*head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)              # (B, F, T)
        x = self.conv(x)                   # (B, C, T)
        x = self.global_pool(x).squeeze(-1)  # (B, C)
        return self.head(x).squeeze(-1)


class RecurrentRegressor(nn.Module):
    """LSTM or GRU regressor that returns the final hidden state."""

    def __init__(
        self,
        n_features: int,
        kind: str = "lstm",
        hidden: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ):
        super().__init__()
        kind = kind.lower()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1),
        )
        self.kind = kind

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)               # (B, T, H)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


@dataclass
class ModelSpec:
    name: str
    kind: str            # 'cnn1d' | 'lstm' | 'gru'
    params: dict


def build_torch_model(spec: ModelSpec, n_features: int, window: int) -> nn.Module:
    if spec.kind == "cnn1d":
        return CNN1D(n_features=n_features, window=window, **spec.params)
    if spec.kind in {"lstm", "gru"}:
        return RecurrentRegressor(n_features=n_features, kind=spec.kind, **spec.params)
    raise ValueError(f"Unknown deep model kind: {spec.kind}")
