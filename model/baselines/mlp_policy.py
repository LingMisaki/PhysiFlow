from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class MLPPolicyConfig:
    z_vl_dim: int
    state_dim: int
    action_dim: int
    action_horizon: int
    width: int = 2048
    depth: int = 6
    dropout: float = 0.0


def _build_mlp(input_dim: int, output_dim: int, width: int, depth: int, dropout: float) -> nn.Sequential:
    if depth < 2:
        raise ValueError("MLP depth must be >= 2")
    layers: list[nn.Module] = [nn.Linear(input_dim, width), nn.SiLU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    for _ in range(depth - 2):
        layers.append(nn.Linear(width, width))
        layers.append(nn.SiLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


class MLPPolicy(nn.Module):
    def __init__(self, config: MLPPolicyConfig):
        super().__init__()
        self.config = config
        input_dim = config.z_vl_dim + config.state_dim
        output_dim = config.action_dim * config.action_horizon
        self.net = _build_mlp(input_dim, output_dim, config.width, config.depth, config.dropout)

    def forward(self, z_vl: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z_vl, state], dim=-1)
        out = self.net(x)
        return out.view(-1, self.config.action_horizon, self.config.action_dim)
