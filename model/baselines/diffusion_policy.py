from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class DiffusionUNetConfig:
    z_vl_dim: int
    state_dim: int
    action_dim: int
    action_horizon: int
    base_channels: int = 128
    channel_mults: Iterable[int] = (1, 2, 4)
    num_res_blocks: int = 2
    dropout: float = 0.1
    emb_dim: int = 512


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("SinusoidalPosEmb dim must be even")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        device = t.device
        t = t.float()
        freqs = torch.exp(
            torch.linspace(0, math.log(10000), half, device=device, dtype=torch.float32)
            * (-1.0)
        )
        args = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def _group_norm_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.norm1 = nn.GroupNorm(_group_norm_groups(in_ch), in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_norm_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        scale_shift = self.emb_proj(emb)
        scale, shift = scale_shift.chunk(2, dim=-1)
        h = self.norm2(h)
        h = h * (1.0 + scale[:, :, None]) + shift[:, :, None]
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.skip(x)


class Downsample1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class DiffusionSchedule(nn.Module):
    def __init__(self, steps: int, schedule: str = "linear"):
        super().__init__()
        if steps < 1:
            raise ValueError("Diffusion steps must be >= 1")
        self.steps = steps
        if schedule == "linear":
            betas = torch.linspace(1e-4, 0.02, steps, dtype=torch.float32)
        elif schedule == "cosine":
            betas = self._cosine_betas(steps)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule}")
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    @staticmethod
    def _cosine_betas(steps: int, s: float = 0.008) -> torch.Tensor:
        x = torch.linspace(0, steps, steps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(1e-5, 0.999)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        b = x0.shape[0]
        alpha_bar = self.alpha_bars[t].view(b, 1, 1)
        return torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise


class DiffusionUNet1D(nn.Module):
    def __init__(self, config: DiffusionUNetConfig):
        super().__init__()
        self.config = config
        channel_mults = list(config.channel_mults)
        if not channel_mults:
            raise ValueError("channel_mults must not be empty")

        self.time_emb = SinusoidalPosEmb(config.base_channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(config.base_channels, config.emb_dim),
            nn.SiLU(),
            nn.Linear(config.emb_dim, config.emb_dim),
        )
        cond_in_dim = config.z_vl_dim + config.state_dim
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim, config.emb_dim),
            nn.SiLU(),
            nn.Linear(config.emb_dim, config.emb_dim),
        )

        self.in_conv = nn.Conv1d(config.action_dim, config.base_channels, kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.skip_channels: list[int] = []

        ch = config.base_channels
        for level, mult in enumerate(channel_mults):
            out_ch = config.base_channels * mult
            for _ in range(config.num_res_blocks):
                self.down_blocks.append(ResBlock1D(ch, out_ch, config.emb_dim, config.dropout))
                ch = out_ch
                self.skip_channels.append(ch)
            if level != len(channel_mults) - 1:
                self.downsamples.append(Downsample1D(ch))

        self.mid_block1 = ResBlock1D(ch, ch, config.emb_dim, config.dropout)
        self.mid_block2 = ResBlock1D(ch, ch, config.emb_dim, config.dropout)

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        skip_iter = list(self.skip_channels)
        for level, mult in enumerate(reversed(channel_mults)):
            out_ch = config.base_channels * mult
            if level != 0:
                self.upsamples.append(Upsample1D(ch))
            for _ in range(config.num_res_blocks):
                skip_ch = skip_iter.pop()
                self.up_blocks.append(ResBlock1D(ch + skip_ch, out_ch, config.emb_dim, config.dropout))
                ch = out_ch

        self.out_norm = nn.GroupNorm(_group_norm_groups(ch), ch)
        self.out_conv = nn.Conv1d(ch, config.action_dim, kernel_size=3, padding=1)

    def _pad_to_factor(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        factor = 2 ** (len(list(self.config.channel_mults)) - 1)
        if factor <= 1:
            return x, 0
        length = x.shape[-1]
        target = int(math.ceil(length / factor) * factor)
        pad = target - length
        if pad > 0:
            x = F.pad(x, (0, pad))
        return x, pad

    def forward(self, x: torch.Tensor, t: torch.Tensor, z_vl: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # x: (B, T, A) -> (B, A, T)
        x = x.permute(0, 2, 1)
        x, pad = self._pad_to_factor(x)

        t_emb = self.time_mlp(self.time_emb(t))
        cond = torch.cat([z_vl, state], dim=-1)
        cond_emb = self.cond_mlp(cond)
        emb = t_emb + cond_emb

        h = self.in_conv(x)
        skips: list[torch.Tensor] = []

        downsample_index = 0
        for block_index, block in enumerate(self.down_blocks):
            h = block(h, emb)
            skips.append(h)
            level = block_index + 1
            if level % self.config.num_res_blocks == 0 and downsample_index < len(self.downsamples):
                h = self.downsamples[downsample_index](h)
                downsample_index += 1

        h = self.mid_block1(h, emb)
        h = self.mid_block2(h, emb)

        upsample_index = 0
        for block_index, block in enumerate(self.up_blocks):
            if (
                block_index % self.config.num_res_blocks == 0
                and block_index > 0
                and upsample_index < len(self.upsamples)
            ):
                h = self.upsamples[upsample_index](h)
                upsample_index += 1
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            h = block(h, emb)

        h = self.out_norm(h)
        h = F.silu(h)
        h = self.out_conv(h)

        if pad > 0:
            h = h[..., :-pad]
        return h.permute(0, 2, 1)

    @torch.no_grad()
    def sample_ddim(
        self,
        schedule: DiffusionSchedule,
        z_vl: torch.Tensor,
        state: torch.Tensor,
        num_steps: int = 10,
        eta: float = 0.0,
    ) -> torch.Tensor:
        device = z_vl.device
        bsize = z_vl.shape[0]
        steps = schedule.steps
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        timesteps = torch.linspace(steps - 1, 0, num_steps, device=device).long()
        x = torch.randn(bsize, self.config.action_horizon, self.config.action_dim, device=device)

        for i in range(len(timesteps) - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            t_norm = t.float() / max(steps - 1, 1)
            eps = self(x, t_norm.expand(bsize), z_vl, state)
            alpha_bar = schedule.alpha_bars[t]
            alpha_bar_next = schedule.alpha_bars[t_next]
            pred_x0 = (x - torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha_bar)
            sigma = (
                eta
                * torch.sqrt((1.0 - alpha_bar_next) / (1.0 - alpha_bar))
                * torch.sqrt(1.0 - alpha_bar / alpha_bar_next)
            )
            noise = torch.randn_like(x) if eta > 0 else 0.0
            x = (
                torch.sqrt(alpha_bar_next) * pred_x0
                + torch.sqrt(1.0 - alpha_bar_next - sigma**2) * eps
                + sigma * noise
            )

        return x
