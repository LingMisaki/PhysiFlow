from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import GemmaConfig, GemmaForCausalLM


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = torch.exp(torch.arange(half_dim, device=device) * -(torch.log(torch.tensor(10000.0)) / (half_dim - 1)))
        emb = t[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class FlowMatchingModel(nn.Module):
    """
    单流架构的条件流匹配：
        输入 token 序列: [z_vl_token, state_token, action_tokens_with_time]
        模型: 单个 Gemma decoder（标准因果自注意力），动作 token 自然能看到最前面的 z_vl_token。
    输出: 仅对 action token 预测向量场 v (B, L, D_action)
    """

    def __init__(
        self,
        action_dim: int,
        cond_dim: int = 256,
        chunk_size: int = 10,
        state_dim: Optional[int] = None,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")

        self.state_dim = int(state_dim or action_dim)
        self.hidden_dim = int(hidden_dim)
        self.chunk_size = chunk_size

        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.state_proj = nn.Linear(self.state_dim, hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, action_dim))

        head_dim = hidden_dim // num_heads
        gemma_config = GemmaConfig(
            vocab_size=1,  # unused because we feed inputs_embeds
            hidden_size=hidden_dim,
            intermediate_size=hidden_dim * 4,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            head_dim=head_dim,
            use_cache=False,
            pad_token_id=0,
            bos_token_id=0,
            eos_token_id=0,
        )
        self.gemma = GemmaForCausalLM(gemma_config)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        z_vl: torch.Tensor,
        current_anchor: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_t: (B, L, D) 噪声-数据插值
            t: (B,) 时间 [0,1]
            z_vl: (B, cond_dim) 语义 latent
            current_anchor: (B, state_dim) 当前状态条件，作为 suffix 的 state token
            padding_mask: (B, L) 有效步为1，padding为0
        """
        batch_size, L, _ = x_t.shape

        action_emb = self.action_proj(x_t)
        time_emb = self.time_mlp(t).unsqueeze(1).to(dtype=action_emb.dtype)
        action_emb = action_emb + time_emb

        tokens = []
        attn_masks = []

        cond_token = self.cond_proj(z_vl).unsqueeze(1).to(dtype=action_emb.dtype)
        tokens.append(cond_token)
        attn_masks.append(torch.ones((batch_size, 1), device=x_t.device, dtype=torch.long))

        if current_anchor is None:
            current_anchor = torch.zeros(
                (batch_size, self.state_dim),
                device=x_t.device,
                dtype=x_t.dtype,
            )
        elif current_anchor.dim() == 3:
            current_anchor = current_anchor[:, 0]
        current_anchor = current_anchor.to(device=x_t.device, dtype=x_t.dtype)
        state_emb = self.state_proj(current_anchor).unsqueeze(1)
        tokens.append(state_emb)
        attn_masks.append(torch.ones((batch_size, 1), device=x_t.device, dtype=torch.long))

        if padding_mask is None:
            action_mask = torch.ones((batch_size, L), device=x_t.device, dtype=torch.long)
        else:
            action_mask = padding_mask.to(device=x_t.device, dtype=torch.long)

        tokens.append(action_emb)
        attn_masks.append(action_mask)

        inputs_embeds = torch.cat(tokens, dim=1)
        attention_mask = torch.cat(attn_masks, dim=1)
        position_ids = torch.cumsum(attention_mask, dim=1) - 1
        position_ids = position_ids.clamp_min(0).to(dtype=torch.long)

        outputs = self.gemma.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        h = outputs.last_hidden_state
        h = h[:, -L:]
        return self.out(h)


__all__ = ["SinusoidalPosEmb", "FlowMatchingModel"]
