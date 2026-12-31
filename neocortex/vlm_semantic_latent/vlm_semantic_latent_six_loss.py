
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# 手腕屏蔽索引（LeVERB顺序）与掩码构造
WRIST_LEVERB_IDX = (23, 24, 25, 26, 27, 28)

class GradReverse(torch.autograd.Function):
    """梯度反转层（GRL）"""

    @staticmethod
    def forward(ctx, x, lambd=1.0):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, lambd)


class ModalityDiscriminator(nn.Module):
    """模态判别器：判别z_vl来源模态（如视觉+语言 vs 纯语言）"""

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)  # (B,)


class LoRALinear(nn.Module):
    """LoRA 适配的线性层：冻结原始权重，仅训练低秩增量"""

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        import math  # ensure available during LoRA init
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        # 冻结原始权重
        self.base = base_linear
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        # LoRA 分支
        self.lora_A = nn.Parameter(torch.zeros(self.r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=2.23606797749979)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + self.scaling * lora_out


class VLMTrainingLoss(nn.Module):
    """VLM训练损失 - 未来H步 anchor38 重建 + KL + 对抗模态判别"""
    
    def __init__(
        self,
        latent_dim: int = 256,
        horizon: int = 10,
        # 标准 KL（带权重 warmup）
        kl_beta_start: float = 0.0,
        kl_beta_end: float = 0.15,
        kl_beta_warmup_epochs: int = 24,
        kl_beta_delay_epochs: int = 0,
        kl_free_bits_per_dim: float = 0.0,
        kl_detach_posterior: bool = False,
        disc_weight: float = 4e-3,
        disc_lambda: float = 1.0,
        disc_warmup_epochs: int = 10,
        pc_weight: float = 1.0,
        pc_weight_stage1: Optional[float] = None,
        pc_weight_stage2: Optional[float] = None,
        pc_warmup_epochs_stage2: int = 0,
        # 近场重建权重：前几帧额外加权，alpha 控制增幅
        recon_time_weight_alpha: float = 0.5,
        use_recon_time_weights: bool = False,
        recon_time_weights_stage1: Optional[List[float]] = None,
        recon_time_weights_stage2: Optional[List[float]] = None,
        # 主重建整体系数（用于调节主重建占比，默认1.0）；可选分阶段权重
        recon_weight: float = 1.0,
        recon_weight_stage1: Optional[float] = None,
        recon_weight_stage2: Optional[float] = None,
        # 先验重建辅助（稳定 prior recon，可选分阶段权重）
        prior_recon_weight: float = 0.0,
        prior_recon_weight_stage1: Optional[float] = None,
        prior_recon_weight_stage2: Optional[float] = None,
        # VL对齐对比学习权重
        vl_weight: float = 0.1,
        vl_temperature: float = 0.07,
        vl_weight_stage1: Optional[float] = None,
        vl_weight_stage2: Optional[float] = None,
        vl_weight_stage2_schedule: bool = False,
        vl_weight_stage2_warmup_epochs: int = 0,
        vl_weight_stage2_start: Optional[float] = None,
        vl_hard_negative: bool = False,
        vl_hard_margin: float = 0.1,
        vl_hard_weight: float = 0.2,
        vl_hard_weight_stage1: Optional[float] = None,
        vl_hard_weight_stage2: Optional[float] = None,
        vl_hard_warmup_epochs: int = 0,
        vl_hard_text_sim_threshold: float = 0.2,
        attr_hard_weight: float = 0.0,
        attr_hard_warmup_epochs: int = 0,
        attr_hard_weight_fallback: float = 0.5,
        attr_min_valid: int = 1,
        vl_text_sim_threshold_fallback: Optional[float] = None,
        # 额外：基于标签的跨指令/跨任务硬负样本
        vl_cross_inst_weight: float = 0.5,
        vl_cross_task_weight: float = 0.25,
        # 额外：同任务内跨指令硬负样本（更细粒度）
        vl_same_task_inst_weight: float = 0.0,
        vl_cross_topk: int = 1,
        # 文本-潜变量 MI 约束（正样本 vs 打乱文本）
        vl_mi_margin: float = 0.05,
        vl_mi_weight: float = 0.2,
        text_proj_dropout: float = 0.1,
        # 条件对齐（对 z_cond 或 mu_rho_cond）
        vl_cond_weight: float = 0.0,
        vl_cond_weight_stage1: Optional[float] = None,
        vl_cond_weight_stage2: Optional[float] = None,
        vl_cond_weight_stage2_schedule: bool = False,
        vl_cond_weight_stage2_warmup_epochs: int = 0,
        vl_cond_weight_stage2_start: Optional[float] = None,
        vl_cond_use_z: bool = True,
        vl_cond_mode: Optional[str] = None,
        vl_subtract_alpha_stage1: float = 1.0,
        vl_subtract_alpha_stage2: float = 1.0,
        vl_subtract_alpha_warmup_epochs_stage1: int = 0,
        vl_subtract_alpha_warmup_epochs_stage2: int = 0,
        # 指令判别辅助
        instruction_cls_weight: float = 0.0,
        instruction_cls_weight_stage1: Optional[float] = None,
        instruction_cls_weight_stage2: Optional[float] = None,
        instruction_cls_warmup_epochs_stage2: int = 0,
        num_instruction_classes: int = 0,
        # 先验一致性 / 方差正则
        z_consistency_weight: float = 0.0,
        sigma_rho_l2_weight: float = 0.0,
        # KL 目标区间（软约束）
        kl_target_stage1: Tuple[float, float] = (9.0, 11.0),
        kl_target_stage2: Tuple[float, float] = (15.0, 20.0),
        kl_target_penalty: float = 0.1,
        # 趋势/细化辅助头
        use_zonly_aux: bool = True,
        zonly_weight_stage1: float = 0.0,
        zonly_weight_stage1_max: Optional[float] = None,
        zonly_weight_stage2: float = 0.0,
        zonly_lowpass: str = "moving_avg",
        zonly_ma_window: int = 3,
        zonly_dct_keep: int = 2,
        zonly_horizon: Optional[int] = None,
        # 可选 z 使用度约束
        use_zuse_margin: bool = False,
        zuse_margin_start: float = 0.0,
        zuse_margin_end: float = 0.0,
        zuse_weight: float = 0.0,
        use_text_margin: bool = False,
        text_margin_start: float = 0.0,
        text_margin_end: float = 0.0,
        text_margin_weight: float = 0.0,
        text_margin_use_shuffle: bool = True,
        text_margin_use_zero: bool = True,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.horizon = horizon
        # β 调度参数（标准 KL）
        self.kl_beta_start = float(kl_beta_start)
        self.kl_beta_end = float(kl_beta_end)
        self.kl_beta_warmup_epochs = int(max(1, kl_beta_warmup_epochs))
        self.kl_beta_delay_epochs = int(max(0, kl_beta_delay_epochs))
        self.kl_beta = float(kl_beta_start)
        self.force_kl_beta: Optional[float] = None
        # 低值 free-bits 下界（防止 KL 贴 0，单位：nats/维；为 0 则不启用）
        self.kl_free_bits_per_dim = float(kl_free_bits_per_dim)
        self.kl_detach_posterior = bool(kl_detach_posterior)
        self.disc_weight = disc_weight
        self.disc_lambda = disc_lambda
        self.disc_warmup_epochs = int(disc_warmup_epochs)
        self.pc_weight = float(pc_weight)
        self.pc_weight_stage1 = pc_weight_stage1
        self.pc_weight_stage2 = pc_weight_stage2
        self.pc_warmup_epochs_stage2 = int(max(0, pc_warmup_epochs_stage2))
        # 手腕6维屏蔽掩码（23DoF对齐）
        mask29 = torch.ones(29)
        for idx in WRIST_LEVERB_IDX:
            mask29[idx] = 0.0
        self.register_buffer("joint_mask_29", mask29.view(1, 1, -1))
        self.force_pc_weight: Optional[float] = None
        self.current_epoch = 0
        self.discriminator = ModalityDiscriminator(latent_dim=latent_dim, hidden_dim=256)
        self.recon_time_weight_alpha = float(recon_time_weight_alpha)
        self.use_recon_time_weights = bool(use_recon_time_weights)
        self.recon_time_weights_stage1 = list(recon_time_weights_stage1) if recon_time_weights_stage1 is not None else None
        self.recon_time_weights_stage2 = list(recon_time_weights_stage2) if recon_time_weights_stage2 is not None else None
        self.recon_weight = float(recon_weight)
        self.recon_weight_stage1 = recon_weight_stage1
        self.recon_weight_stage2 = recon_weight_stage2
        self.prior_recon_weight = float(prior_recon_weight)
        self.prior_recon_weight_stage1 = prior_recon_weight_stage1
        self.prior_recon_weight_stage2 = prior_recon_weight_stage2
        # 趋势低通：FFT 自适应低通（更平滑的频率上限）+ 轻量 MA 去噪/修边
        self.zonly_fft_power_ratio = 0.75
        self.zonly_fft_keep_max = 6  # 小 horizon 场景下限制高频截断抖动
        self.zonly_ma_edge_window = 2
        # VL对齐参数
        self.vl_weight = float(vl_weight)
        self.vl_weight_stage1 = vl_weight_stage1
        self.vl_weight_stage2 = vl_weight_stage2
        self.vl_weight_stage2_schedule = bool(vl_weight_stage2_schedule)
        self.vl_weight_stage2_warmup_epochs = int(max(0, vl_weight_stage2_warmup_epochs))
        self.vl_weight_stage2_start = None if vl_weight_stage2_start is None else float(vl_weight_stage2_start)
        self.vl_temperature = float(vl_temperature)
        self.vl_hard_negative = bool(vl_hard_negative)
        self.vl_hard_margin = float(vl_hard_margin)
        self.vl_hard_weight = float(vl_hard_weight)
        self.vl_hard_text_sim_threshold = float(vl_hard_text_sim_threshold)
        self.attr_hard_weight = float(attr_hard_weight)
        self.attr_hard_warmup_epochs = int(attr_hard_warmup_epochs)
        self.attr_hard_weight_fallback = float(attr_hard_weight_fallback)
        self.attr_min_valid = int(attr_min_valid)
        self.vl_text_sim_threshold_fallback = (
            float(vl_text_sim_threshold_fallback)
            if vl_text_sim_threshold_fallback is not None
            else float(vl_hard_text_sim_threshold)
        )
        # 阶段感知的 hard-neg 权重（stage1 小、stage2 大）
        if vl_hard_weight_stage1 is None:
            self.vl_hard_weight_stage1 = float(vl_hard_weight)
        else:
            self.vl_hard_weight_stage1 = float(vl_hard_weight_stage1)
        if vl_hard_weight_stage2 is None:
            # 默认在阶段2更大（至少0.2）
            self.vl_hard_weight_stage2 = float(max(0.2, self.vl_hard_weight_stage1))
        else:
            self.vl_hard_weight_stage2 = float(vl_hard_weight_stage2)
        self.vl_hard_warmup_epochs = int(max(0, vl_hard_warmup_epochs))
        self.vl_cross_inst_weight = float(vl_cross_inst_weight)
        self.vl_same_task_inst_weight = float(vl_same_task_inst_weight)
        # 阶段区分的跨任务权重：阶段1用配置值，阶段2按比例提升
        self.vl_cross_task_weight_stage1 = float(vl_cross_task_weight)
        self.vl_cross_task_weight_stage2 = float(max(self.vl_cross_task_weight_stage1 * 2.0, self.vl_cross_task_weight_stage1))
        self.vl_cross_task_weight = float(self.vl_cross_task_weight_stage1)
        self.vl_cross_topk = int(vl_cross_topk)
        self.vl_mi_margin = float(vl_mi_margin)
        self.vl_mi_weight = float(vl_mi_weight)
        self.text_proj_dropout = float(text_proj_dropout)
        self.vl_cond_weight = float(vl_cond_weight)
        self.vl_cond_weight_stage1 = vl_cond_weight_stage1
        self.vl_cond_weight_stage2 = vl_cond_weight_stage2
        self.vl_cond_weight_stage2_schedule = bool(vl_cond_weight_stage2_schedule)
        self.vl_cond_weight_stage2_warmup_epochs = int(max(0, vl_cond_weight_stage2_warmup_epochs))
        self.vl_cond_weight_stage2_start = None if vl_cond_weight_stage2_start is None else float(vl_cond_weight_stage2_start)
        self.vl_cond_use_z = bool(vl_cond_use_z)
        if vl_cond_mode is None:
            mode = "z" if self.vl_cond_use_z else "mu"
        else:
            mode = str(vl_cond_mode).lower()
        if mode not in ("z", "mu", "both"):
            mode = "z" if self.vl_cond_use_z else "mu"
        self.vl_cond_mode = mode
        self.vl_cond_use_z = self.vl_cond_mode in ("z", "both")
        self.vl_subtract_alpha_stage1 = float(vl_subtract_alpha_stage1)
        self.vl_subtract_alpha_stage2 = float(vl_subtract_alpha_stage2)
        self.vl_subtract_alpha_warmup_epochs_stage1 = int(max(0, vl_subtract_alpha_warmup_epochs_stage1))
        self.vl_subtract_alpha_warmup_epochs_stage2 = int(max(0, vl_subtract_alpha_warmup_epochs_stage2))
        self.instruction_cls_weight = float(instruction_cls_weight)
        self.instruction_cls_weight_stage1 = instruction_cls_weight_stage1
        self.instruction_cls_weight_stage2 = instruction_cls_weight_stage2
        self.instruction_cls_warmup_epochs_stage2 = int(max(0, instruction_cls_warmup_epochs_stage2))
        self.num_instruction_classes = int(max(0, num_instruction_classes))
        self.current_stage = 1
        self.kl_target_stage1 = tuple(kl_target_stage1)
        self.kl_target_stage2 = tuple(kl_target_stage2)
        self.kl_target_penalty = float(kl_target_penalty)
        # 文本投影层 (768->256)，用于VL对齐
        # 使用多层MLP保留语义信息，避免直接降维导致的信息损失
        self.text_proj = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(self.text_proj_dropout),
            nn.Linear(512, latent_dim),
        )
        # Latent retrieval head: decouple retrieval alignment from recon path
        self.retrieval_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(self.text_proj_dropout),
            nn.Linear(latent_dim, latent_dim),
        )
        self.instruction_head = None
        if self.num_instruction_classes > 0:
            self.instruction_head = nn.Linear(latent_dim, self.num_instruction_classes)
        # 趋势/细化头配置
        self.use_zonly_aux = bool(use_zonly_aux)
        self.zonly_weight_stage1 = float(zonly_weight_stage1)
        self.zonly_weight_stage1_max = float(zonly_weight_stage1_max) if zonly_weight_stage1_max is not None else None
        self.zonly_weight_stage2 = float(zonly_weight_stage2)
        self.zonly_lowpass = str(zonly_lowpass)
        self.zonly_ma_window = int(max(1, zonly_ma_window))
        self.zonly_dct_keep = int(max(1, zonly_dct_keep))
        self.zonly_horizon = int(zonly_horizon) if zonly_horizon is not None else horizon
        # 可选 z 使用度约束
        self.use_zuse_margin = bool(use_zuse_margin)
        self.zuse_margin_start = float(zuse_margin_start)
        self.zuse_margin_end = float(zuse_margin_end)
        self.zuse_weight = float(zuse_weight)
        self.use_text_margin = bool(use_text_margin)
        self.text_margin_start = float(text_margin_start)
        self.text_margin_end = float(text_margin_end)
        self.text_margin_weight = float(text_margin_weight)
        self.text_margin_use_shuffle = bool(text_margin_use_shuffle)
        self.text_margin_use_zero = bool(text_margin_use_zero)
    
    def set_epoch(self, epoch: int):
        self.current_epoch = int(epoch)

    def set_stage(self, stage: int):
        self.current_stage = int(stage)
        # 按阶段切换跨任务硬负权重
        if self.current_stage <= 1:
            self.vl_cross_task_weight = float(self.vl_cross_task_weight_stage1)
        else:
            self.vl_cross_task_weight = float(self.vl_cross_task_weight_stage2)
    
    def _light_ma(self, x: torch.Tensor, window: int = 2) -> torch.Tensor:
        """轻量化 MA，用于 FFT 前/后的去噪与边缘修正；window<=1 时直接返回。"""
        if window is None or window <= 1:
            return x
        k = int(max(1, window))
        pad_left = k // 2
        pad_right = k - 1 - pad_left
        x_t = x.transpose(1, 2)  # [B,D,T]
        x_t = F.pad(x_t, (pad_left, pad_right), mode="replicate")
        channels = x_t.shape[1]
        kernel = torch.ones((channels, 1, k), device=x.device, dtype=x.dtype) / float(k)
        lp = F.conv1d(x_t, kernel, groups=channels)
        return lp.transpose(1, 2)

    def _adaptive_fft_lowpass(
        self,
        x: torch.Tensor,
        power_ratio: float = 0.8,
        keep_min: int = 2,
        keep_max: Optional[int] = None,
    ) -> torch.Tensor:
        """
        基于功率谱自适应保留低频：找到累计功率达到 power_ratio 的频率索引，并截断高频。
        仅用作趋势辅助的目标预处理，无梯度需求。
        """
        B, T, D = x.shape
        x_t = x.transpose(1, 2)  # [B,D,T]
        freq = torch.fft.rfft(x_t + 1e-8, dim=-1)  # [B,D,F]
        power = (freq.real.pow(2) + freq.imag.pow(2)) + 1e-8  # 数值稳定
        total_power = power.sum(dim=-1, keepdim=True)
        cum_power = power.cumsum(dim=-1) / total_power
        freq_len = freq.shape[-1]
        keep_idx = torch.argmax((cum_power >= float(power_ratio)).float(), dim=-1)  # [B,D]
        keep_upper = keep_max if keep_max is not None else freq_len
        keep_upper = max(keep_min, min(freq_len, keep_upper))
        keep = torch.clamp(keep_idx, min=int(max(1, keep_min)), max=int(keep_upper))
        idx = torch.arange(freq_len, device=x.device).view(1, 1, freq_len)
        mask = (idx < keep.unsqueeze(-1))  # [B,D,F]
        freq = freq * mask
        lp = torch.fft.irfft(freq, n=T, dim=-1)[:, :, :T]  # [B,D,T]
        return lp.transpose(1, 2)  # [B,T,D]

    def lowpass_time(self, x: torch.Tensor) -> torch.Tensor:
        """
        自适应 FFT 低通 + 轻量 MA（前后各一次）：
        1) 轻量 MA 去噪/修边
        2) FFT 基于功率谱截断高频（保留累计功率≥0.8 前的频率）
        3) 再次轻量 MA 修正边缘
        """
        edge_w = int(max(1, getattr(self, "zonly_ma_edge_window", 2)))
        x_denoise = self._light_ma(x, window=edge_w)
        x_fft = self._adaptive_fft_lowpass(
            x_denoise,
            power_ratio=float(getattr(self, "zonly_fft_power_ratio", 0.75)),
            keep_min=2,
            keep_max=int(getattr(self, "zonly_fft_keep_max", 6)),
        )
        return self._light_ma(x_fft, window=edge_w)

    def _zonly_weight(self) -> float:
        if not self.use_zonly_aux:
            return 0.0
        if self.current_stage <= 1:
            base = self.zonly_weight_stage1
            max_w = self.zonly_weight_stage1_max if self.zonly_weight_stage1_max is not None else base
            t = min(1.0, max(0.0, self.current_epoch / 5.0))
            return float(base + (max_w - base) * t)
        return float(self.zonly_weight_stage2)

    def _instruction_cls_weight(self) -> float:
        base = self.instruction_cls_weight
        if self.current_stage <= 1 and self.instruction_cls_weight_stage1 is not None:
            base = float(self.instruction_cls_weight_stage1)
        elif self.current_stage >= 2 and self.instruction_cls_weight_stage2 is not None:
            base = float(self.instruction_cls_weight_stage2)
        if self.current_stage >= 2 and self.instruction_cls_warmup_epochs_stage2 > 0:
            stage_epoch = max(0, self.current_epoch - getattr(self, "stage2_start_epoch", 0))
            t = min(1.0, stage_epoch / float(self.instruction_cls_warmup_epochs_stage2))
            base = float(base) * t
        return float(base)
    
    def kl_between_gaussians_perdim(
        self,
        mu_p: torch.Tensor,
        sigma_p: torch.Tensor,
        mu_q: torch.Tensor,
        sigma_q: torch.Tensor,
    ) -> torch.Tensor:
        var_p = sigma_p.pow(2)
        var_q = sigma_q.pow(2)
        term1 = (var_p / var_q)
        term2 = ((mu_q - mu_p).pow(2) / var_q)
        term3 = (var_q.log() - var_p.log())
        kli = 0.5 * (term1 + term2 - 1 + term3)  # (B, D)
        return kli

    def kl_between_gaussians(
        self,
        mu_p: torch.Tensor,
        sigma_p: torch.Tensor,
        mu_q: torch.Tensor,
        sigma_q: torch.Tensor,
    ) -> torch.Tensor:
        kli = self.kl_between_gaussians_perdim(mu_p, sigma_p, mu_q, sigma_q)
        # 返回未裁剪的 raw KL（按维求和、再对 batch 求均值）
        kl = kli.sum(dim=-1).mean()
        return kl

    def _current_kl_beta(self, epoch: int) -> float:
        """
        线性 warmup：0→kl_beta_end，warmup 结束后保持 kl_beta_end。
        """
        if self.force_kl_beta is not None:
            return float(self.force_kl_beta)
        e = max(0, int(epoch) - int(self.kl_beta_delay_epochs))
        if e >= self.kl_beta_warmup_epochs:
            return float(self.kl_beta_end)
        ratio = e / float(self.kl_beta_warmup_epochs)
        return float(self.kl_beta_start + (self.kl_beta_end - self.kl_beta_start) * ratio)
    
    def adversarial_loss(self, z_vl: torch.Tensor, modality_labels: torch.Tensor, lambd: Optional[float] = None) -> torch.Tensor:
        """
        对抗模态判别损失：使用GRL反转梯度，促使z_vl模态不可分。
        modality_labels: (B,) in {0,1}
        """
        if lambd is None:
            lambd = self.disc_lambda
        z_rev = grad_reverse(z_vl, float(lambd))
        logits = self.discriminator(z_rev)
        modality_labels = modality_labels.float()
        # 动态类别不平衡修正：按当前batch的正样本比例计算pos_weight
        with torch.no_grad():
            pos_ratio = modality_labels.mean().clamp(min=1e-4, max=1 - 1e-4)
            pos_w = (1.0 - pos_ratio) / pos_ratio
        return F.binary_cross_entropy_with_logits(logits, modality_labels, pos_weight=pos_w)
    
    def reconstruction_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        分组加权 + 近场加权 的 MSE：
        - 维度分组：根位置(0:3)=1.0，根姿态(3:9)=0.5，关节(9:)=1.0
        - 时间步权重：可选自定义权重序列，否则前5帧加权 (1+alpha)
        """
        # 对齐时间维度（允许阶段1 horizon<模型 horizon）
        if pred.shape[1] != target.shape[1]:
            H = min(pred.shape[1], target.shape[1])
            pred = pred[:, :H, :]
            target = target[:, :H, :]
        # 维度分组 MSE（对 dim 求均值，保留 [B,H]）
        diff = pred - target
        loss_root_pos = (diff[..., :3] ** 2).mean(dim=-1)  # [B,H]
        loss_root_rot = (diff[..., 3:9] ** 2).mean(dim=-1)  # [B,H]
        diff_joints = diff[..., 9:]
        if hasattr(self, "joint_mask_29"):
            diff_joints = diff_joints * self.joint_mask_29.to(diff.device)
        loss_joints = (diff_joints ** 2).mean(dim=-1)    # [B,H]
        w_root_pos = 1.0
        w_root_rot = 0.5
        w_joints = 1.0
        step_loss = w_root_pos * loss_root_pos + w_root_rot * loss_root_rot + w_joints * loss_joints  # [B,H]
        # 时间加权：优先使用自定义权重序列
        H = step_loss.shape[1]
        use_custom = self.use_recon_time_weights and (
            self.recon_time_weights_stage1 is not None or self.recon_time_weights_stage2 is not None
        )
        if use_custom:
            weights = self.recon_time_weights_stage1 if self.current_stage <= 1 else self.recon_time_weights_stage2
            if weights is not None and len(weights) > 0:
                w_t = torch.tensor(weights, device=step_loss.device, dtype=step_loss.dtype)
                if w_t.numel() < H:
                    pad = w_t[-1:].repeat(H - w_t.numel())
                    w_t = torch.cat([w_t, pad], dim=0)
                if w_t.numel() > H:
                    w_t = w_t[:H]
                step_loss = step_loss * w_t.unsqueeze(0)
        elif H > 1 and self.recon_time_weight_alpha is not None and self.recon_time_weight_alpha > 0:
            near = min(5, H)
            w_t = torch.ones(H, device=step_loss.device, dtype=step_loss.dtype)
            w_t[:near] = w_t[:near] + float(self.recon_time_weight_alpha)
            step_loss = step_loss * w_t.unsqueeze(0)
        # 对 B,H 取均值
        return step_loss.mean()
    
    def vl_alignment_loss(
        self,
        latent: torch.Tensor,
        l_t: torch.Tensor,
        instruction_ids: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        attr_verb_ids: Optional[torch.Tensor] = None,
        attr_object_ids: Optional[torch.Tensor] = None,
        attr_color_ids: Optional[torch.Tensor] = None,
        attr_shade_ids: Optional[torch.Tensor] = None,
        attr_material_ids: Optional[torch.Tensor] = None,
        attr_side_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        视觉-语言对齐的对比学习损失（InfoNCE with advanced hard negatives）
        
        改进点：
        1. 动态温度缩放：防止对比学习过度 sharp
        2. 双向对比 + 硬负样本：早期阶段关闭硬负以稳定学习
        3. 跨指令负样本优先级：强调不同指令间的区分
        4. 边界贴近（Margin-based）：确保正样本与负样本有明确距离
        
        Args:
            latent: (B, 256) - 对齐目标（z_vl 或 mu_rho）
            l_t: (B, 768) - 文本特征
            instruction_ids: (B,) - 指令 ID
            task_ids: (B,) - 任务 ID
        
        Returns:
            对齐损失
        """
        B = latent.shape[0]
        device = latent.device
        stage_epoch = int(self.current_epoch)
        if self.current_stage >= 2:
            stage_epoch = int(max(0, self.current_epoch - getattr(self, "stage2_start_epoch", 0)))
        
        # ========== 特征投影与归一化 ==========
        l_t_proj = self.text_proj(l_t)  # (B, 256)
        alpha = self.vl_subtract_alpha_stage1
        if self.current_stage <= 1 and self.vl_subtract_alpha_warmup_epochs_stage1 > 0:
            t = min(1.0, stage_epoch / float(self.vl_subtract_alpha_warmup_epochs_stage1))
            alpha = self.vl_subtract_alpha_stage1 * (1.0 - t)
        if self.current_stage >= 2:
            if self.vl_subtract_alpha_warmup_epochs_stage2 > 0:
                t = min(1.0, stage_epoch / float(self.vl_subtract_alpha_warmup_epochs_stage2))
                alpha = self.vl_subtract_alpha_stage1 + (
                    self.vl_subtract_alpha_stage2 - self.vl_subtract_alpha_stage1
                ) * t
            else:
                alpha = self.vl_subtract_alpha_stage2
        # 对齐分支防止显式泄漏：从 latent 中减去 stop-grad 的文本分量（阶段2逐步放松）
        latent_for_vl = latent - alpha * l_t_proj.detach()
        latent_for_vl = self.retrieval_proj(latent_for_vl)
        latent_normalized = F.normalize(latent_for_vl, dim=-1)  # (B, 256)
        l_t_normalized = F.normalize(l_t_proj, dim=-1)  # (B, 256)
        # MI 分支使用原始 latent，避免削弱文本写入
        latent_for_mi = F.normalize(latent, dim=-1)
        l_t_normalized_mi = l_t_normalized  # 同一投影
        
        # ========== 基础对比学习 ==========
        logits = torch.matmul(latent_normalized, l_t_normalized.T) / self.vl_temperature  # (B, B)
        labels = torch.arange(B, device=device)
        pos_diag = logits.diag()  # (B,) - 正样本相似度
        
        # 对称 InfoNCE
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.T, labels)
        loss_base = (loss_v2t + loss_t2v) / 2.0

        # ========== 困难负样本挖掘（阶段化启用） ==========
        loss_hard = torch.zeros((), device=device)
        
        # 仅在 warmup 后启用硬负样本
        if stage_epoch >= self.vl_hard_warmup_epochs:
            eff_hard_weight = self.vl_hard_weight_stage1 if self.current_stage <= 1 else self.vl_hard_weight_stage2
            
            if self.vl_hard_negative and eff_hard_weight > 0:
                # 1. 置乱文本硬负：随机置乱文本-特征配对
                perm = torch.randperm(B, device=device)
                l_t_perm = l_t_normalized[perm]
                logits_perm = torch.matmul(latent_normalized, l_t_perm.T) / self.vl_temperature
                neg_diag_shuffle = logits_perm.diag()
                
                # Margin-based：负样本应低于正样本 + margin
                margin_loss_shuffle = F.relu(
                    neg_diag_shuffle - pos_diag + float(self.vl_hard_margin)
                ).mean()
                loss_hard = loss_hard + eff_hard_weight * margin_loss_shuffle
                
                # 2. 分层属性 hard neg：优先同 verb+object，属性不同的最相似文本
                if instruction_ids is not None and instruction_ids.ndim == 1:
                    text_sim = torch.matmul(l_t_normalized, l_t_normalized.T)
                    mask_diff_instr = (instruction_ids.unsqueeze(1) != instruction_ids.unsqueeze(0))
                    mask_diff_instr.fill_diagonal_(False)

                    def _select_topk(mask):
                        if mask is None or not mask.any():
                            return None
                        masked_sim = text_sim.masked_fill(~mask, -1e9)
                        k = max(1, min(self.vl_cross_topk, B - 1))
                        _, topk_idx = torch.topk(masked_sim, k=k, dim=1)
                        return topk_idx

                    main_used = False
                    # 主：同 verb+object 内属性不同，且至少 attr_min_valid 个属性有效
                    mask_attr = mask_diff_instr
                    if attr_verb_ids is not None and attr_object_ids is not None:
                        same_vo = (attr_verb_ids.unsqueeze(1) == attr_verb_ids.unsqueeze(0)) & (
                            attr_object_ids.unsqueeze(1) == attr_object_ids.unsqueeze(0)
                        )
                        diff_attr = torch.zeros_like(same_vo, dtype=torch.bool)
                        valid_count = torch.zeros_like(same_vo, dtype=torch.int32)
                        for attr_ids in (attr_color_ids, attr_shade_ids, attr_material_ids, attr_side_ids):
                            if attr_ids is not None:
                                diff_attr = diff_attr | ((attr_ids.unsqueeze(1) != attr_ids.unsqueeze(0)))
                                valid = (attr_ids.unsqueeze(1) >= 0) & (attr_ids.unsqueeze(0) >= 0)
                                valid_count = valid_count + valid.int()
                        if self.attr_min_valid > 0:
                            mask_attr = mask_attr & same_vo & diff_attr & (valid_count >= self.attr_min_valid)
                        else:
                            mask_attr = mask_attr & same_vo & diff_attr

                    topk_idx = _select_topk(mask_attr)
                    if topk_idx is not None:
                        main_used = True

                    # 回退1：同 object 或同 verb，文本相似度高
                    if topk_idx is None:
                        mask_objverb = mask_diff_instr
                        if attr_object_ids is not None:
                            same_obj = (attr_object_ids.unsqueeze(1) == attr_object_ids.unsqueeze(0))
                            mask_objverb = mask_objverb & same_obj
                        elif attr_verb_ids is not None:
                            same_verb = (attr_verb_ids.unsqueeze(1) == attr_verb_ids.unsqueeze(0))
                            mask_objverb = mask_objverb & same_verb
                        mask_objverb = mask_objverb & (text_sim > self.vl_text_sim_threshold_fallback)
                        topk_idx = _select_topk(mask_objverb)

                    # 回退2：跨 task 文本高相似
                    fallback_used = False
                    if topk_idx is None:
                        mask_fallback = mask_diff_instr & (text_sim > self.vl_text_sim_threshold_fallback)
                        topk_idx = _select_topk(mask_fallback)
                        if topk_idx is not None:
                            fallback_used = True

                    if topk_idx is not None:
                        topk_logits = logits.gather(1, topk_idx)
                        margin_loss_instr = F.relu(
                            topk_logits.mean(dim=1) - pos_diag + float(self.vl_hard_margin)
                        ).mean()
                        # 主分支权重 = 1；回退层降低权重
                        instr_weight = float(self.vl_cross_inst_weight) * 2.0
                        if not main_used:
                            instr_weight = instr_weight * float(self.attr_hard_weight_fallback)
                            if fallback_used:
                                instr_weight = instr_weight * float(self.attr_hard_weight_fallback)
                        loss_hard = loss_hard + eff_hard_weight * instr_weight * margin_loss_instr

                # 3. 跨任务类别硬负（权重较低，保持区分不同 task）
                if (task_ids is not None and task_ids.ndim == 1 and 
                    self.vl_cross_task_weight > 0.0):
                    mask_diff_task = (task_ids.unsqueeze(1) != task_ids.unsqueeze(0))
                    mask_diff_task.fill_diagonal_(False)
                    
                    if mask_diff_task.any():
                        masked_logits_t = logits.masked_fill(~mask_diff_task, -1e9)
                        k = max(1, min(self.vl_cross_topk, B - 1))
                        topk_vals_t, _ = torch.topk(masked_logits_t, k=k, dim=1)
                        
                        margin_loss_task = F.relu(
                            topk_vals_t.mean(dim=1) - pos_diag + float(self.vl_hard_margin)
                        ).mean()
                        loss_hard = loss_hard + eff_hard_weight * float(self.vl_cross_task_weight) * margin_loss_task
       
        # ========== 文本-潜变量 MI（打乱文本负样本的 margin） ==========
        loss_mi = torch.zeros((), device=device)
        if self.vl_mi_weight > 0.0 and self.vl_mi_margin > 0.0:
            perm_mi = torch.randperm(B, device=device)
            shuf_sim = (latent_for_mi * l_t_normalized_mi[perm_mi]).sum(dim=-1)
            pos_sim = (latent_for_mi * l_t_normalized_mi).sum(dim=-1)
            gap = pos_sim - shuf_sim
            loss_mi = self.vl_mi_weight * F.relu(float(self.vl_mi_margin) - gap).mean()
        
        # ========== 总损失 ==========
        total_loss = loss_base + loss_hard + loss_mi
        return total_loss

    
    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        future_anchor38: torch.Tensor,
        modality_labels: Optional[torch.Tensor] = None,
        instruction_ids: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        attr_verb_ids: Optional[torch.Tensor] = None,
        attr_object_ids: Optional[torch.Tensor] = None,
        attr_color_ids: Optional[torch.Tensor] = None,
        attr_shade_ids: Optional[torch.Tensor] = None,
        attr_material_ids: Optional[torch.Tensor] = None,
        attr_side_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pred_future_delta = model_output.get('pred_future_anchor38_delta')
        if pred_future_delta is None:
            raise RuntimeError("pred_future_anchor38_delta 未在模型输出中找到，检查模型前向是否传入 future_anchor38")
        
        # 重建损失（10步 anchor38 残差，含时间加权）
        loss_recon = self.reconstruction_loss(pred_future_delta, future_anchor38)
        # 按阶段选择重建权重：优先使用阶段权重，其次全局 recon_weight
        eff_recon_w = float(getattr(self, "recon_weight", 1.0))
        if self.current_stage <= 1 and self.recon_weight_stage1 is not None:
            eff_recon_w = float(self.recon_weight_stage1)
        elif self.current_stage >= 2 and self.recon_weight_stage2 is not None:
            eff_recon_w = float(self.recon_weight_stage2)
        loss_recon = eff_recon_w * loss_recon
        # 先验均值重建辅助（用于稳定 recon(z=mu)，权重一般很小）
        loss_prior_recon = torch.zeros_like(loss_recon)
        pred_prior = model_output.get('pred_future_anchor38_delta_prior')
        if pred_prior is not None:
            loss_prior_recon = self.reconstruction_loss(pred_prior, future_anchor38)
        eff_prior_recon_w = float(self.prior_recon_weight)
        if self.current_stage <= 1 and self.prior_recon_weight_stage1 is not None:
            eff_prior_recon_w = float(self.prior_recon_weight_stage1)
        elif self.current_stage >= 2 and self.prior_recon_weight_stage2 is not None:
            eff_prior_recon_w = float(self.prior_recon_weight_stage2)
        loss_prior_recon = eff_prior_recon_w * loss_prior_recon
        
        # KL(q || p)，posterior: μ_post, σ_E；prior: μ_ρ, σ_ρ
        mu_post = model_output.get('mu_post', model_output['mu_rho'] + model_output['mu_E'])
        sigma_post = model_output['sigma_E']
        mu_post_kl = mu_post.detach() if self.kl_detach_posterior else mu_post
        sigma_post_kl = sigma_post.detach() if self.kl_detach_posterior else sigma_post
        # 原始 KL（未裁剪）
        loss_kl_cvae_raw = self.kl_between_gaussians(mu_post_kl, sigma_post_kl, model_output['mu_rho'], model_output['sigma_rho'])
        # 可选 free-bits 下界，防止 KL 贴 0（单位：nats/维），标准 KL 不再做容量 |C-KL|
        loss_kl_cvae_eff = loss_kl_cvae_raw
        if self.kl_free_bits_per_dim > 0.0:
            kli = self.kl_between_gaussians_perdim(mu_post_kl, sigma_post_kl, model_output['mu_rho'], model_output['sigma_rho'])
            kli = torch.clamp(kli, min=float(self.kl_free_bits_per_dim))
            loss_kl_cvae_eff = kli.sum(dim=-1).mean()
        # KL β 调度
        self.kl_beta = self._current_kl_beta(self.current_epoch)
        loss_kl = float(self.kl_beta) * loss_kl_cvae_eff
        # KL 目标软约束（按阶段）
        if self.current_stage <= 1:
            kl_min, kl_max = self.kl_target_stage1
        else:
            kl_min, kl_max = self.kl_target_stage2
        kl_penalty = F.relu(kl_min - loss_kl_cvae_eff) + F.relu(loss_kl_cvae_eff - kl_max)
        loss_kl = loss_kl + float(self.kl_target_penalty) * kl_penalty

        # 对抗模态判别损失（需要提供modality_labels）
        loss_disc = torch.zeros((), device=pred_future_delta.device)
        eff_lambda = 0.0
        e = int(self.current_epoch)
        # 对抗：仅通过 GRL 的有效 lambda 控制编码器的对抗梯度，判别器本身按全权重更新
        if modality_labels is not None:
            if self.disc_warmup_epochs > 0:
                warm_ratio = min(1.0, max(0.0, e / float(self.disc_warmup_epochs)))
            else:
                warm_ratio = 1.0
            eff_lambda = float(self.disc_lambda) * float(warm_ratio)
            disc_raw = self.adversarial_loss(model_output['z_vl'], modality_labels, lambd=eff_lambda)
            loss_disc = float(self.disc_weight) * disc_raw
        # 先验一致性蒸馏（teacher: posterior mean Δ̂_post_mu；student: prior 均值 Δ̂_prior）
        loss_pc = torch.zeros_like(loss_recon)
        pred_prior = model_output.get('pred_future_anchor38_delta_prior')
        teacher = model_output.get('pred_post_mu', pred_future_delta)
        if pred_prior is not None and teacher is not None:
            loss_pc = self.reconstruction_loss(pred_prior, teacher.detach())
        eff_pc_weight = float(self.pc_weight)
        if self.current_stage <= 1 and self.pc_weight_stage1 is not None:
            eff_pc_weight = float(self.pc_weight_stage1)
        elif self.current_stage >= 2 and self.pc_weight_stage2 is not None:
            eff_pc_weight = float(self.pc_weight_stage2)
        if self.current_stage >= 2 and self.pc_warmup_epochs_stage2 > 0:
            stage_epoch = max(0, self.current_epoch - getattr(self, "stage2_start_epoch", 0))
            warm_ratio = min(1.0, stage_epoch / float(self.pc_warmup_epochs_stage2))
            eff_pc_weight = eff_pc_weight * warm_ratio
        if self.force_pc_weight is not None:
            eff_pc_weight = float(self.force_pc_weight)
        loss_pc = eff_pc_weight * loss_pc
        
        # VL对齐损失（对比学习）
        loss_vl = torch.zeros_like(loss_recon)
        if 'mu_rho' in model_output and 'l_t' in model_output:
            # 使用稳定的先验均值 mu_rho 做VL对齐，避免采样噪声与latent dropout干扰
            latent_for_vl = model_output.get('mu_rho')
            l_t = model_output['l_t']
            if latent_for_vl is not None and l_t is not None:
                loss_vl = self.vl_alignment_loss(
                    latent_for_vl,
                    l_t,
                    instruction_ids=instruction_ids,
                    task_ids=task_ids,
                    attr_verb_ids=attr_verb_ids,
                    attr_object_ids=attr_object_ids,
                    attr_color_ids=attr_color_ids,
                    attr_shade_ids=attr_shade_ids,
                    attr_material_ids=attr_material_ids,
                    attr_side_ids=attr_side_ids,
                )
        # 按阶段切换 VL 权重（若提供）
        eff_vl_weight = self.vl_weight
        if self.current_stage <= 1 and self.vl_weight_stage1 is not None:
            eff_vl_weight = float(self.vl_weight_stage1)
        if self.current_stage >= 2 and self.vl_weight_stage2 is not None:
            eff_vl_weight = float(self.vl_weight_stage2)
            if self.vl_weight_stage2_schedule and self.vl_weight_stage2_warmup_epochs > 0:
                stage_epoch = max(0, self.current_epoch - getattr(self, "stage2_start_epoch", 0))
                start = self.vl_weight_stage2_start
                if start is None:
                    start = float(self.vl_weight_stage1) if self.vl_weight_stage1 is not None else 0.0
                t = min(1.0, stage_epoch / float(self.vl_weight_stage2_warmup_epochs))
                eff_vl_weight = float(start + (float(self.vl_weight_stage2) - start) * t)
        # 条件对齐损失（用于提升 retrieval@1(cond)）
        loss_vl_cond = torch.zeros_like(loss_recon)
        if self.vl_cond_weight > 0.0 and 'l_t' in model_output:
            l_t = model_output['l_t']
            latents: List[torch.Tensor] = []
            if self.vl_cond_mode in ("z", "both"):
                z_cond = model_output.get('z_cond')
                if z_cond is not None:
                    latents.append(z_cond)
            if self.vl_cond_mode in ("mu", "both"):
                mu_rho_cond = model_output.get('mu_rho_cond')
                if mu_rho_cond is not None:
                    latents.append(mu_rho_cond)
            if l_t is not None and latents:
                losses_cond = [
                    self.vl_alignment_loss(
                        latent,
                        l_t,
                        instruction_ids=instruction_ids,
                        task_ids=task_ids,
                        attr_verb_ids=attr_verb_ids,
                        attr_object_ids=attr_object_ids,
                        attr_color_ids=attr_color_ids,
                        attr_shade_ids=attr_shade_ids,
                        attr_material_ids=attr_material_ids,
                        attr_side_ids=attr_side_ids,
                    )
                    for latent in latents
                ]
                loss_vl_cond = sum(losses_cond) / float(len(losses_cond))
        eff_vl_cond_weight = self.vl_cond_weight
        if self.current_stage <= 1 and self.vl_cond_weight_stage1 is not None:
            eff_vl_cond_weight = float(self.vl_cond_weight_stage1)
        if self.current_stage >= 2 and self.vl_cond_weight_stage2 is not None:
            eff_vl_cond_weight = float(self.vl_cond_weight_stage2)
            if self.vl_cond_weight_stage2_schedule and self.vl_cond_weight_stage2_warmup_epochs > 0:
                stage_epoch = max(0, self.current_epoch - getattr(self, "stage2_start_epoch", 0))
                start = self.vl_cond_weight_stage2_start
                if start is None:
                    start = float(self.vl_cond_weight_stage1) if self.vl_cond_weight_stage1 is not None else 0.0
                t = min(1.0, stage_epoch / float(self.vl_cond_weight_stage2_warmup_epochs))
                eff_vl_cond_weight = float(start + (float(self.vl_cond_weight_stage2) - start) * t)
        # 指令判别辅助损失（基于 mu_rho）
        loss_instr_raw = torch.zeros_like(loss_recon)
        loss_instr = torch.zeros_like(loss_recon)
        instr_weight = self._instruction_cls_weight()
        if self.instruction_head is not None and instruction_ids is not None and instr_weight > 0.0:
            feats = model_output.get('z_cond')
            if feats is None:
                feats = model_output.get('mu_rho_cond')
            if feats is None:
                feats = model_output.get('mu_rho')
            if feats is None:
                feats = model_output.get('z_vl')
            if feats is not None:
                valid = instruction_ids >= 0
                if self.num_instruction_classes > 0:
                    valid = valid & (instruction_ids < self.num_instruction_classes)
                if valid.any():
                    logits = self.instruction_head(feats)
                    loss_instr_raw = F.cross_entropy(logits[valid], instruction_ids[valid])
                    loss_instr = loss_instr_raw * instr_weight
        # 趋势辅助损失
        loss_trend = torch.zeros_like(loss_recon)
        eff_zonly_weight = self._zonly_weight()
        pred_trend = model_output.get('pred_future_anchor38_delta_trend')
        if self.use_zonly_aux and pred_trend is not None:
            h_lp = min(pred_trend.shape[1], future_anchor38.shape[1], self.zonly_horizon)
            target_lp = self.lowpass_time(future_anchor38[:, :h_lp, :])
            pred_trend = pred_trend[:, :h_lp, :]
            loss_trend = F.mse_loss(pred_trend, target_lp)
        # 可选 z 使用度约束：recon(z=0) 应明显劣于 recon(z=mu)
        loss_zuse = torch.zeros_like(loss_recon)
        if self.use_zuse_margin and 'recon_zero' in model_output and 'recon_mu' in model_output:
            margin = float(self.zuse_margin_end) if self.current_stage >= 2 else float(self.zuse_margin_start)
            diff = model_output['recon_zero'] - model_output['recon_mu']
            loss_zuse = self.zuse_weight * F.relu(margin - diff)
        # 文本使用度约束：错/空文本的重建应明显变差
        loss_text_margin = torch.zeros_like(loss_recon)
        if self.use_text_margin:
            recon_true = model_output.get('recon_text_true')
            if recon_true is not None:
                margin = float(self.text_margin_end) if self.current_stage >= 2 else float(self.text_margin_start)
                terms = []
                if self.text_margin_use_shuffle and model_output.get('recon_text_shuf') is not None:
                    diff = model_output['recon_text_shuf'] - recon_true
                    terms.append(F.relu(margin - diff))
                if self.text_margin_use_zero and model_output.get('recon_text_zero') is not None:
                    diff = model_output['recon_text_zero'] - recon_true
                    terms.append(F.relu(margin - diff))
                if terms:
                    loss_text_margin = self.text_margin_weight * (sum(terms) / float(len(terms)))

        total_loss = (
            loss_recon
            + loss_prior_recon
            + loss_kl
            + loss_pc
            + loss_disc
            + eff_vl_weight * loss_vl
            + eff_vl_cond_weight * loss_vl_cond
            + loss_instr
            + eff_zonly_weight * loss_trend
            + loss_zuse
            + loss_text_margin
        )
        
        return {
            'total': total_loss,
            'recon': loss_recon,
            'prior_recon': loss_prior_recon,
            'kl_cvae': loss_kl_cvae_eff,   # 有效 KL（含可选 free-bits）
            'kl_cvae_raw': loss_kl_cvae_raw,
            'kl_beta': float(self.kl_beta),
            'disc': loss_disc,
            'pc': loss_pc,
            'w_pc': float(eff_pc_weight),
            'vl': loss_vl,
            'vl_cond': loss_vl_cond,
            'w_disc': float(self.disc_weight) * float(eff_lambda),
            'w_vl': float(eff_vl_weight),
            'w_vl_cond': float(eff_vl_cond_weight),
            'instr_cls': loss_instr_raw,
            'w_instr_cls': float(instr_weight),
            'kl_target_penalty': kl_penalty.detach() if isinstance(kl_penalty, torch.Tensor) else kl_penalty,
            'zonly': loss_trend,
            'zonly_weight': eff_zonly_weight,
            'zuse': loss_zuse,
            'text_use': loss_text_margin,
        }
