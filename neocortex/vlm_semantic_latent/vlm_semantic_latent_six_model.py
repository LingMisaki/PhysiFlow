
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm_semantic_latent_six_utils import logger

class AttentionPooling(nn.Module):
    """多头注意力池化 - 将196个Patch Token压缩为1个全局特征Token"""
    
    def __init__(self, embed_dim=768, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, cls_token, patch_tokens):
        """
        Args:
            cls_token: (B, 768) - cls token作为查询
            patch_tokens: (B, N, 768) - patch tokens作为键值对
        Returns:
            (B, 768) - 压缩后的全局特征
        """
        B = cls_token.shape[0]
        N = patch_tokens.shape[1]  # 动态获取patch数量
        
        # Query from cls token
        q = self.q_proj(cls_token).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Key and Value from patch tokens
        k = self.k_proj(patch_tokens).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(patch_tokens).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        # Output
        out = (attn @ v).transpose(1, 2).reshape(B, 1, -1).squeeze(1)
        out = self.out_proj(out)
        
        return out


class FutureAnchorEncoder(nn.Module):
    """未来锚点编码器：H 步 anchor38 残差序列 → 动作后验 (mu_E, sigma_E)"""
    
    def __init__(
        self,
        anchor_dim: int = 38,
        horizon: int = 10,
        hidden_dim: int = 384,
        latent_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 6,
        dropout: float = 0.1,
        sigma_max: float = 1.5,
    ):
        super().__init__()
        self.horizon = horizon
        self.anchor_dim = anchor_dim
        self.hidden_dim = hidden_dim
        self.num_layers = max(1, int(num_layers))
        self.num_heads = max(1, int(num_heads))
        self.sigma_max = float(sigma_max)
        self.step_proj = nn.Linear(anchor_dim, hidden_dim)
        self.pos_emb = nn.Parameter(torch.zeros(horizon, hidden_dim))
        self.pre_ln = nn.LayerNorm(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
    
    def forward(
        self,
        future_anchor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            future_anchor: (B, H, 38) - 未来H步anchor38残差序列（相对当前 anchor）
        Returns:
            mu_E, sigma_E: (B, latent_dim)
        """
        B, H, D = future_anchor.shape
        if H != self.horizon:
            # 若长度不足，重复最后一步
            if H < self.horizon:
                pad = future_anchor[:, -1:, :].repeat(1, self.horizon - H, 1)
                future_anchor = torch.cat([future_anchor, pad], dim=1)
            else:
                future_anchor = future_anchor[:, :self.horizon, :]
            B, H, D = future_anchor.shape
        step_feat = self.step_proj(future_anchor)
        pos = self.pos_emb[:step_feat.shape[1]].unsqueeze(0)
        step_feat = self.pre_ln(step_feat + pos)
        enc = self.encoder(step_feat)  # [B,H,hidden]
        pooled = enc.mean(dim=1)
        mu_E = self.mu_head(pooled)
        logvar_E = self.logvar_head(pooled)
        sigma_E = torch.exp(0.5 * logvar_E).clamp(min=0.05, max=self.sigma_max)
        return mu_E, sigma_E


class MotionDecoder(nn.Module):
    """运动学解码器：仅用 z_vl → 未来H步 anchor38 残差"""
    
    def __init__(
        self,
        latent_dim: int = 256,
        anchor_dim: int = 38,
        hidden_dim: int = 256,
        horizon: int = 10,
        num_layers: int = 2,
    ):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.num_layers = max(1, int(num_layers))
        self.dropout = 0.15
        self.in_proj = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=self.dropout,
            activation='gelu',
            batch_first=True,
        )
        # Transformer 编码器与层数
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        self.pos_emb = nn.Parameter(torch.zeros(horizon, hidden_dim))
        self.out_proj = nn.Linear(hidden_dim, anchor_dim)
        # FiLM: 每层一个 (gamma, beta)，由 z 生成，形状 [B, num_layers, hidden_dim]
        self.film_gamma = nn.Linear(latent_dim, hidden_dim * self.num_layers)
        self.film_beta = nn.Linear(latent_dim, hidden_dim * self.num_layers)
        # 身份初始化：gamma≈1，beta≈0，避免训练初期破坏稳定性
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.ones_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.bias)
    
    def forward(self, z_vl: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_vl: (B, latent_dim)
        Returns:
            future_anchor_delta: (B, horizon, anchor_dim) - 相对当前anchor的残差
        """
        B = z_vl.shape[0]
        base = self.in_proj(z_vl)  # [B, hidden]
        # 位置编码展开
        seq = base.unsqueeze(1).expand(B, self.horizon, -1) + self.pos_emb.unsqueeze(0)
        # 生成 FiLM 参数
        gamma = self.film_gamma(z_vl).view(B, self.num_layers, self.hidden_dim)
        beta = self.film_beta(z_vl).view(B, self.num_layers, self.hidden_dim)
        # 逐层应用 FiLM 调制再送入对应 Transformer 层
        for i, layer in enumerate(self.temporal_encoder.layers):
            gi = gamma[:, i, :].unsqueeze(1)  # [B,1,hidden]
            bi = beta[:, i, :].unsqueeze(1)    # [B,1,hidden]
            seq = gi * seq + bi
            seq = layer(seq)
        # 若存在最终归一化层，保持一致
        if getattr(self.temporal_encoder, 'norm', None) is not None:
            seq = self.temporal_encoder.norm(seq)
        delta = self.out_proj(seq)
        # 残差预测：后续在当前姿态上累加得到绝对值
        return delta


class TrendDecoder(nn.Module):
    """z-only 趋势解码器：仅用 z_vl 预测低频趋势残差"""

    def __init__(self, latent_dim: int = 256, anchor_dim: int = 38, hidden_dim: int = 256, horizon: int = 10):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.pos_emb = nn.Parameter(torch.zeros(horizon, hidden_dim))
        self.out_proj = nn.Linear(hidden_dim, anchor_dim)

    def forward(self, z_vl: torch.Tensor) -> torch.Tensor:
        B = z_vl.shape[0]
        base = self.in_proj(z_vl)  # [B, hidden]
        seq = base.unsqueeze(1).expand(B, self.horizon, -1) + self.pos_emb.unsqueeze(0)
        seq = self.temporal_encoder(seq)
        delta = self.out_proj(seq)
        return delta


class VLMSemanticLatentModel(nn.Module):
    """VLM语义Latent模型 - 完整架构"""
    
    def __init__(
        self,
        siglip_vision_model,
        siglip_text_model,
        fusion_dim: int = 768,
        fusion_layers: int = 12,
        fusion_heads: int = 8,
        latent_dim: int = 256,
        anchor_dim: int = 38,
        horizon: int = 10,
        mu_fusion_init: float = 0.0,
        state_head_hidden_dim: int = 128,
        future_encoder_hidden_dim: int = 384,
        future_encoder_layers: int = 2,
        future_encoder_heads: int = 6,
        motion_decoder_layers: int = 2,
        sigma_rho_max: float = 2.0,
        sigma_E_max: float = 1.5,
        prior_sample_scale: float = 1.0,
        post_sample_scale: float = 1.0,
    ):
        super().__init__()
        
        # 冻结的SigLiP编码器（预训练权重）
        self.vision_encoder = siglip_vision_model
        self.text_encoder = siglip_text_model
        
        # 冻结编码器
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        
        # Attention Pooling（双视角）
        self.attn_pool_ego = AttentionPooling(embed_dim=768, num_heads=8)
        self.attn_pool_exo = AttentionPooling(embed_dim=768, num_heads=8)
        
        # 融合Transformer（ViT-Base规模：12层，8头，768隐藏层）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=fusion_heads,
            dim_feedforward=fusion_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.fusion_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=fusion_layers
        )
        
        self.anchor_dim = int(anchor_dim)
        self.token_ln = nn.LayerNorm(fusion_dim)
        self.fusion_token_dropout = nn.Dropout(0.1)
        self.fusion_modality_embed = nn.Parameter(torch.zeros(3, fusion_dim))
        
        # 中间特征投影（768维 -> 1024维）
        self.mid_proj = nn.Linear(fusion_dim, 1024)
        
        # 分布参数输出
        self.mu_rho_head = nn.Linear(1024, latent_dim)
        self.logvar_rho_head = nn.Linear(1024, latent_dim)
        
        # 未来锚点编码器（后验）
        self.future_encoder = FutureAnchorEncoder(
            anchor_dim=anchor_dim,
            horizon=horizon,
            hidden_dim=future_encoder_hidden_dim,
            latent_dim=latent_dim,
            num_layers=future_encoder_layers,
            num_heads=future_encoder_heads,
            sigma_max=sigma_E_max,
        )
        # 解码器：仅用 z_vl 预测未来残差
        self.motion_decoder = MotionDecoder(
            latent_dim=latent_dim,
            anchor_dim=anchor_dim,
            hidden_dim=256,
            horizon=horizon,
            num_layers=motion_decoder_layers,
        )
        # 趋势/细化头（默认启用趋势头，细化头按配置可选）
        self.trend_decoder = TrendDecoder(
            latent_dim=latent_dim,
            anchor_dim=anchor_dim,
            hidden_dim=256,
            horizon=horizon,
        )
        # 文本调制：让动作解码直接看到文本信号，减少“忽略文本”的捷径
        self.text_cond_mlp = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim * 2),
        )
        self.text_cond_scale = 1.0
        self.sigma_rho_max = float(sigma_rho_max)
        self.sigma_E_max = float(sigma_E_max)
        self.prior_sample_scale = float(prior_sample_scale)
        self.post_sample_scale = float(post_sample_scale)
        # 状态辅助头：从 mu_rho 预测当前 anchor38
        self.state_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, state_head_hidden_dim),
            nn.GELU(),
            nn.Linear(state_head_hidden_dim, anchor_dim),
        )
        # 可学习的 posterior 融合权重（sigmoid → w_rho，1-w_rho → w_E）
        self.mu_fusion_logit = nn.Parameter(torch.tensor(float(mu_fusion_init)))  # sigmoid≈0.7
        # 可选强制融合权重（阶段性冻结 posterior-only）
        self.force_w_rho: Optional[float] = None
        self.force_deterministic_post: bool = False
        # 训练期 latent dropout 概率（可在循环中动态调整）
        self.latent_drop_prob = 0.2
        
        logger.info(f"VLMSemanticLatentModel initialized with {self.count_parameters()/1e6:.2f}M parameters")
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _encode_multimodal(
        self,
        img_ego: torch.Tensor,
        img_exo: Optional[torch.Tensor],
        text_tokens: torch.Tensor,
        view_confidence: Optional[torch.Tensor] = None,
        text_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        共享的多模态编码流程：视觉 + 文本 → i_ego/i_exo/l_t/权重。
        """
        B = img_ego.shape[0]
        patches_ego: Optional[torch.Tensor] = None
        patches_exo: Optional[torch.Tensor] = None
        skip_vision = view_confidence is not None and torch.all(view_confidence <= 0)
        if skip_vision:
            i_ego = torch.zeros((B, 768), device="cuda:0" if torch.cuda.is_available() else "cpu", dtype=img_ego.dtype)
            i_exo = torch.zeros_like(i_ego)
            exo_valid = False
        else:
            device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
            vision_need_grad = torch.is_grad_enabled() and any(p.requires_grad for p in self.vision_encoder.parameters())
            with torch.set_grad_enabled(vision_need_grad):
                vision_ego_out = self.vision_encoder(img_ego)
                vision_ego = vision_ego_out.last_hidden_state  # (B, num_patches, 768)
                if img_exo is not None:
                    vision_exo_out = self.vision_encoder(img_exo)
                    vision_exo = vision_exo_out.last_hidden_state
                else:
                    vision_exo = None
            cls_ego = vision_ego.mean(dim=1)
            patches_ego = vision_ego
            i_ego = self.attn_pool_ego(cls_ego, patches_ego)

            exo_valid = vision_exo is not None
            if exo_valid:
                cls_exo = vision_exo.mean(dim=1)
                patches_exo = vision_exo
                i_exo = self.attn_pool_exo(cls_exo, patches_exo)
            else:
                i_exo = torch.zeros_like(i_ego)

        if not exo_valid:
            view_confidence = torch.cat(
                [
                    torch.ones((B, 1), device=i_ego.device, dtype=i_ego.dtype),
                    torch.zeros((B, 1), device=i_ego.device, dtype=i_ego.dtype),
                ],
                dim=-1,
            )
        weights = self._normalize_view_confidence(view_confidence, B, device=i_ego.device, dtype=i_ego.dtype)
        i_ego_w = i_ego * weights[:, 0:1]
        i_exo_w = i_exo * weights[:, 1:2]

        text_need_grad = torch.is_grad_enabled() and any(p.requires_grad for p in self.text_encoder.parameters())
        with torch.set_grad_enabled(text_need_grad):
            if text_attn_mask is None:
                text_attn_mask = torch.ones_like(text_tokens)
            text_output = self.text_encoder(input_ids=text_tokens, attention_mask=text_attn_mask)
            last_hidden = text_output.last_hidden_state  # (B, L, 768)
            eot_idx = text_attn_mask.sum(dim=1) - 1
            eot_idx = eot_idx.clamp(min=0)
            batch_indices = torch.arange(B, device=last_hidden.device)
            l_t = last_hidden[batch_indices, eot_idx, :]

        return i_ego_w, i_exo_w, l_t, weights, exo_valid, patches_ego, patches_exo
    
    def forward(
        self,
        img_ego: torch.Tensor,
        img_exo: Optional[torch.Tensor],
        text_tokens: torch.Tensor,
        future_anchor_delta: Optional[torch.Tensor] = None,
        view_confidence: Optional[torch.Tensor] = None,
        text_attn_mask: Optional[torch.Tensor] = None,
        use_posterior: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            img_ego: (B, 3, 224, 224) - 第一人称图像
            img_exo: (B, 3, 224, 224) - 第三人称图像（可为None）
            text_tokens: (B, max_len) - 文本token IDs
            future_anchor_delta: (B, H, 38) - 未来锚点增量序列（训练时posterior使用，推理可为None）
            view_confidence: (B,2) - [ego, exo] 置信度，可选
        
        Returns:
            Dict包含 z_vl, mu_rho, sigma_rho, mu_E, sigma_E, pred_future_anchor38_delta(残差)、pred_future_anchor38_delta_prior(先验均值路径，可为None)
        """
        i_ego_w, i_exo_w, l_t, weights, exo_valid, patches_ego, patches_exo = self._encode_multimodal(
            img_ego,
            img_exo,
            text_tokens,
            view_confidence=view_confidence,
            text_attn_mask=text_attn_mask,
        )
        
        # 3. 融合模块（文本 + 双视角全局特征）
        text_tok = self.token_ln(l_t)
        ego_tok = self.token_ln(i_ego_w)
        exo_tok = self.token_ln(i_exo_w)
        tokens = torch.stack([text_tok, ego_tok, exo_tok], dim=1)
        tokens = tokens + self.fusion_modality_embed.unsqueeze(0)
        tokens = self.fusion_token_dropout(tokens)
        fused_tokens = self.fusion_transformer(tokens)
        fused = fused_tokens.mean(dim=1)
        
        # 4. 语义分布参数
        mid_feat = self.mid_proj(fused)  # (B, 1024)
        mu_rho = self.mu_rho_head(mid_feat)  # (B, 256)
        logvar_rho = self.logvar_rho_head(mid_feat)  # (B, 256)
        sigma_rho = torch.exp(0.5 * logvar_rho).clamp(min=1e-3, max=self.sigma_rho_max)  # 收紧上界，进一步稳态
        
        # 5. 后验（未来锚点）编码
        if future_anchor_delta is not None and use_posterior:
            mu_E, sigma_E = self.future_encoder(future_anchor_delta)
        else:
            mu_E = torch.zeros_like(mu_rho)
            sigma_E = sigma_rho.detach() if isinstance(sigma_rho, torch.Tensor) else torch.ones_like(mu_rho)
        
        # 融合权重（sigmoid→w_rho, 1-w_rho→w_E）
        w_rho = torch.sigmoid(self.mu_fusion_logit)
        if self.force_w_rho is not None:
            w_rho = torch.tensor(
                float(self.force_w_rho),
                device=mu_rho.device,
                dtype=mu_rho.dtype,
            )
        w_E = 1.0 - w_rho
        mu_post = w_rho * mu_rho + w_E * mu_E
        sigma_post = sigma_E

        # 6. Latent融合（训练用posterior，推理默认prior）+ latent dropout
        if use_posterior and future_anchor_delta is not None:
            if self.training and getattr(self, "force_deterministic_post", False):
                z_vl = mu_post
            else:
                eps = torch.randn_like(mu_rho) * float(self.post_sample_scale)
                z_vl = mu_post + sigma_post * eps  # posterior采样
        else:
            eps = torch.randn_like(mu_rho) * float(self.prior_sample_scale)
            z_vl = mu_rho + sigma_rho * eps  # prior采样
        # Latent dropout：随机屏蔽部分维度，促使信息分散
        if self.training:
            drop_prob = getattr(self, "latent_drop_prob", 0.2)
            drop_mask = (torch.rand_like(z_vl) < drop_prob).float()
            z_vl = z_vl * (1.0 - drop_mask)

        # 文本调制：FiLM 风格的缩放/平移，强制动作分支显式使用文本
        def apply_text_condition(z: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
            cond = self.text_cond_mlp(text_emb)
            scale, shift = cond.chunk(2, dim=-1)
            scale = torch.tanh(scale) * (0.25 * float(self.text_cond_scale))
            shift = shift * (0.1 * float(self.text_cond_scale))
            return z * (1.0 + scale) + shift

        z_cond = apply_text_condition(z_vl, l_t)
        mu_rho_cond = apply_text_condition(mu_rho, l_t)
        
        # 7. 未来序列解码（仅训练/评估时使用）
        pred_future_delta = None
        pred_future_delta_prior = None
        pred_trend_delta = None
        if future_anchor_delta is not None:
            pred_future_delta = self.motion_decoder(z_cond)
            # 先验均值路径（用于先验一致性蒸馏与推理一致性评估）
            pred_future_delta_prior = self.motion_decoder(mu_rho_cond)
            pred_trend_delta = self.trend_decoder(mu_rho_cond if not self.training else z_cond)
        
        return {
            'z_vl': z_vl,
            'z_cond': z_cond,
            'mu_rho': mu_rho,
            'mu_rho_cond': mu_rho_cond,
            'sigma_rho': sigma_rho,
            'mu_E': mu_E,
            'sigma_E': sigma_E,
            'mu_post': mu_post,
            'pred_future_anchor38_delta': pred_future_delta,
            'pred_future_anchor38_delta_prior': pred_future_delta_prior,
            'pred_future_anchor38_delta_trend': pred_trend_delta,
            'pred_anchor38_state': self.state_head(mu_rho),
            'i_ego': i_ego_w,
            'i_exo': i_exo_w,
            'l_t': l_t,
            # 额外暴露patch特征，便于推理侧做简易视觉grounding
            'vision_ego_patches': patches_ego,
            'vision_exo_patches': patches_exo if exo_valid else None,
            'exo_valid': exo_valid,
            'view_weights': weights,
            'w_rho': w_rho,
            'w_E': w_E,
        }
    
    def _normalize_view_confidence(
        self,
        view_confidence: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        将视角置信度归一化到两路权重。
        若未提供则均分；若提供则按和归一化。
        """
        if view_confidence is None:
            weights = torch.full((batch_size, 2), 0.5, device=device, dtype=dtype)
        else:
            weights = torch.clamp(view_confidence, min=0)
            weights_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            weights = weights / weights_sum
        return weights
    
    def inference_sample(
        self,
        img_ego: torch.Tensor,
        img_exo: Optional[torch.Tensor],
        text_tokens: torch.Tensor,
        view_confidence: Optional[torch.Tensor] = None,
        text_attn_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """
        CVAE推理采样：仅使用先验分布p(z|VL) = N(μ_ρ, σ²_ρ)
        
        Args:
            img_ego: (B, 3, 224, 224)
            img_exo: (B, 3, 224, 224) or None
            text_tokens: (B, max_len)
            deterministic: 若True则返回μ_ρ，否则采样
        
        Returns:
            z_vl: (B, 256) - 采样的语义-运动latent向量
        """
        i_ego_w, i_exo_w, l_t, weights, exo_valid, patches_ego, patches_exo = self._encode_multimodal(
            img_ego,
            img_exo,
            text_tokens,
            view_confidence=view_confidence,
            text_attn_mask=text_attn_mask,
        )
        
        # 2. 融合模块（文本 + 双视角全局特征）
        text_tok = self.token_ln(l_t)
        ego_tok = self.token_ln(i_ego_w)
        exo_tok = self.token_ln(i_exo_w)
        tokens = torch.stack([text_tok, ego_tok, exo_tok], dim=1)
        tokens = tokens + self.fusion_modality_embed.unsqueeze(0)
        tokens = self.fusion_token_dropout(tokens)
        fused_tokens = self.fusion_transformer(tokens)
        fused = fused_tokens.mean(dim=1)
        
        # 3. 计算先验分布参数 p(z|VL) = N(μ_ρ, σ²_ρ)
        mid_feat = self.mid_proj(fused)
        mu_rho = self.mu_rho_head(mid_feat)
        logvar_rho = self.logvar_rho_head(mid_feat)
        sigma_rho = torch.exp(0.5 * logvar_rho).clamp(min=1e-3, max=self.sigma_rho_max)
        
        # 4. 从先验分布采样（CVAE推理模式）
        if deterministic:
            z_vl = mu_rho
        else:
            eps = torch.randn_like(mu_rho) * float(self.prior_sample_scale)
            z_vl = mu_rho + sigma_rho * eps
        
        return z_vl
    
    def unfreeze_top_layers(self, num_layers=3):
        """解冻编码器顶层（阶段2训练）"""
        def _get_layers(enc):
            """
            兼容不同 transformers 版本的 SigLiP 结构:
            - 旧版: enc.encoder.layers
            - 新版: enc.vision_model.encoder.layers / enc.text_model.encoder.layers
            """
            # 直接 encoder.layers
            if hasattr(enc, "encoder") and hasattr(enc.encoder, "layers"):
                return enc.encoder.layers, "encoder.layers"
            # vision/text 包装下的 encoder.layers
            for attr in ("vision_model", "text_model", "model"):
                sub = getattr(enc, attr, None)
                if sub is not None and hasattr(sub, "encoder") and hasattr(sub.encoder, "layers"):
                    return sub.encoder.layers, f"{attr}.encoder.layers"
            return None, None
        
        vision_layers, vision_path = _get_layers(self.vision_encoder)
        text_layers, text_path = _get_layers(self.text_encoder)
        
        if vision_layers is None or text_layers is None:
            missing = []
            if vision_layers is None:
                missing.append("vision_encoder")
            if text_layers is None:
                missing.append("text_encoder")
            raise AttributeError(f"未找到编码器层: {', '.join(missing)}")
        
        for layer in list(vision_layers)[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
        for layer in list(text_layers)[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
        
        logger.info(f"Unfroze top {num_layers} layers of SigLiP encoders ({vision_path}, {text_path})")
