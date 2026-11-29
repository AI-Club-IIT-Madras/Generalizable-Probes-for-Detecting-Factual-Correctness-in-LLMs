"""
model.py — Probe network definitions
======================================
"""

from __future__ import annotations

import torch.nn as nn


class CustomMLP(nn.Module):
    """
    Custom MLP: input_dim -> 256 -> 64 -> 32 -> 1
    Activation: LeakyReLU (no BatchNorm, no Dropout)
    """
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(),

            nn.Linear(256, 64),
            nn.LeakyReLU(),

            nn.Linear(64, 32),
            nn.LeakyReLU(),

            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)

_PROBE_REGISTRY: dict[str, type] = {
    "custom": CustomMLP,
}


def build_probe(probe_type: str, input_dim: int) -> nn.Module:
    if probe_type not in _PROBE_REGISTRY:
        available = ", ".join(sorted(_PROBE_REGISTRY))
        raise ValueError(
            f"Unknown probe_type '{probe_type}'. "
            f"Available options: {available}"
        )
    return _PROBE_REGISTRY[probe_type](input_dim)


def available_probe_types() -> list[str]:
    return sorted(_PROBE_REGISTRY.keys())
