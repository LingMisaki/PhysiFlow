from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class VLADecoderConfig:
    z_vl_dim: int
    state_dim: int
    action_dim: int
    action_horizon: int
    vocab_size: int
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    dropout: float = 0.1
    ff_mult: int = 4
    prefix_tokens: int = 2


class ActionTokenizer(nn.Module):
    def __init__(self, action_min: torch.Tensor, action_max: torch.Tensor, bins: int):
        super().__init__()
        self.bins = int(bins)
        action_min = torch.as_tensor(action_min, dtype=torch.float32)
        action_max = torch.as_tensor(action_max, dtype=torch.float32)
        if action_min.shape != action_max.shape:
            raise ValueError("action_min and action_max must have the same shape")
        if action_min.ndim != 1:
            raise ValueError("action_min/action_max must be 1D (action_dim)")
        self.register_buffer("action_min", action_min)
        self.register_buffer("action_max", action_max)
        action_range = (action_max - action_min).clamp(min=1e-6)
        step = action_range / float(self.bins - 1)
        self.register_buffer("step", step)

    def encode(self, actions: torch.Tensor) -> torch.Tensor:
        # actions: (..., action_dim)
        x = (actions.to(dtype=torch.float32) - self.action_min) / self.step
        tokens = torch.round(x).long()
        return tokens.clamp(0, self.bins - 1)

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.action_min + tokens.to(dtype=torch.float32) * self.step


class VLAActionDecoder(nn.Module):
    def __init__(self, config: VLADecoderConfig, *, bos_token_id: int):
        super().__init__()
        self.config = config
        self.bos_token_id = int(bos_token_id)

        self.prefix_len = config.prefix_tokens
        self.action_tokens = config.action_horizon * config.action_dim
        self.max_seq_len = self.prefix_len + self.action_tokens + 1

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_seq_len, config.d_model))
        self.drop = nn.Dropout(config.dropout)

        self.z_proj = nn.Linear(config.z_vl_dim, config.d_model)
        self.state_proj = nn.Linear(config.state_dim, config.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * config.ff_mult,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)

        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, z_vl: torch.Tensor, state: torch.Tensor, action_tokens: torch.Tensor) -> torch.Tensor:
        if action_tokens.shape[1] > self.action_tokens:
            raise ValueError(
                f"action_tokens length {action_tokens.shape[1]} exceeds max {self.action_tokens}"
            )
        bsize = action_tokens.shape[0]
        bos = torch.full((bsize, 1), self.bos_token_id, device=action_tokens.device, dtype=torch.long)
        if action_tokens.shape[1] > 1:
            input_tokens = torch.cat([bos, action_tokens[:, :-1]], dim=1)
        else:
            input_tokens = bos

        token_emb = self.token_emb(input_tokens)
        z_token = self.z_proj(z_vl)
        state_token = self.state_proj(state)
        prefix = torch.stack([z_token, state_token], dim=1)

        x = torch.cat([prefix, token_emb], dim=1)
        x = x + self.pos_emb[:, : x.shape[1], :]
        x = self.drop(x)

        mask = self._build_causal_mask(x.shape[1], x.device)
        x = self.transformer(x, mask)
        x = self.norm(x)
        logits = self.head(x[:, self.prefix_len :, :])
        return logits

    @torch.no_grad()
    def sample(self, z_vl: torch.Tensor, state: torch.Tensor, max_steps: int | None = None) -> torch.Tensor:
        max_steps = self.action_tokens if max_steps is None else max_steps
        if max_steps > self.action_tokens:
            raise ValueError("max_steps exceeds configured action token length")
        bsize = z_vl.shape[0]
        tokens = torch.zeros((bsize, max_steps), device=z_vl.device, dtype=torch.long)
        for i in range(max_steps):
            logits = self(z_vl=z_vl, state=state, action_tokens=tokens[:, : i + 1])
            next_token = torch.argmax(logits[:, -1], dim=-1)
            tokens[:, i] = next_token
        return tokens
