#!/usr/bin/env python3
"""
统一评估脚本（单文件包含所有指标与时间跨度敏感性）：
- 指标：recon_post、recon_prior、z_use_gap、posterior_gain、text_use_gap、retrieval@1/cond、kl_cvae_raw/kl_cvae。
- 支持指定 future_horizon / future_stride，并可额外评估一组 horizon/stride 做敏感性检查。
- 从给定 .pth 加载模型（SigLiP+LoRA），按配置数据路径构建 DataLoader，输出 JSON。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
try:
    import torchvision.transforms as T
except Exception:
    T = None

FLOWROOT = Path(__file__).resolve().parent
import sys

if str(FLOWROOT) not in sys.path:
    sys.path.append(str(FLOWROOT))

from common_config import VLMSemanticConfig  # type: ignore
from vlm_semantic_latent_six_data import LeverbFullVLMDataset, EpisodeBatchSampler
from vlm_semantic_latent_six_loss import VLMTrainingLoss
from vlm_semantic_latent_six_model import VLMSemanticLatentModel
from vlm_semantic_latent_six_utils import (
    apply_lora_to_siglip_text_top_layers,
    apply_lora_to_siglip_vision_top_layers,
    load_siglip_models,
)


def _merge_config(default_cfg: VLMSemanticConfig, ckpt_cfg: dict | None, cli_cfg: dict | None) -> dict:
    merged = dict(vars(default_cfg))
    if ckpt_cfg:
        merged.update(ckpt_cfg)
    if cli_cfg:
        merged.update({k: v for k, v in cli_cfg.items() if v is not None})
    return merged


def _model_kwargs_from_config(cfg: dict, horizon: int | None) -> dict:
    import inspect

    sig = inspect.signature(VLMSemanticLatentModel.__init__)
    kwargs = {}

    def _maybe(param_name: str, key: str, cast):
        if param_name in sig.parameters and key in cfg and cfg[key] is not None:
            kwargs[param_name] = cast(cfg[key])

    for name, cast in [
        ("fusion_layers", int),
        ("fusion_heads", int),
        ("latent_dim", int),
        ("anchor_dim", int),
        ("anchor_embed_dim", int),
        ("anchor_embed_dropout", float),
        ("state_head_hidden_dim", int),
        ("future_encoder_hidden_dim", int),
        ("future_encoder_layers", int),
        ("future_encoder_heads", int),
        ("motion_decoder_layers", int),
        ("sigma_rho_max", float),
        ("sigma_E_max", float),
        ("prior_sample_scale", float),
        ("post_sample_scale", float),
        ("mu_fusion_init", float),
    ]:
        _maybe(name, name, cast)
    if horizon is not None and "horizon" in sig.parameters:
        kwargs["horizon"] = int(horizon)
    anchor_scale = cfg.get("anchor_token_scale_end", cfg.get("anchor_token_scale_start"))
    if anchor_scale is not None and "anchor_token_scale" in sig.parameters:
        kwargs["anchor_token_scale"] = float(anchor_scale)
    return kwargs


def load_vlm_model(ckpt: Path, device: str, horizon: int | None, cfg_override: dict | None = None):
    state = torch.load(ckpt, map_location=device)
    ckpt_cfg = state.get("config", {}) if isinstance(state, dict) else {}
    merged_cfg = _merge_config(VLMSemanticConfig(), ckpt_cfg, cfg_override)
    if horizon is None:
        horizon = merged_cfg.get("future_horizon_stage2") or merged_cfg.get("future_horizon_stage1") or 10
    vision_model, text_model, tokenizer = load_siglip_models(model_path=str(merged_cfg.get("siglip_path")))
    vision_model = vision_model.to(device)
    text_model = text_model.to(device)
    if merged_cfg.get("lora_stage2"):
        apply_lora_to_siglip_vision_top_layers(
            vision_model,
            num_layers=int(merged_cfg.get("lora_num_layers", 3)),
            r=int(merged_cfg.get("lora_rank", 8)),
            alpha=int(merged_cfg.get("lora_alpha", 16)),
            target_mode=merged_cfg.get("lora_target_mode", "attn_mlp"),
        )
    if merged_cfg.get("text_lora_stage2"):
        apply_lora_to_siglip_text_top_layers(
            text_model,
            num_layers=int(merged_cfg.get("text_lora_num_layers", merged_cfg.get("lora_num_layers", 3))),
            r=int(merged_cfg.get("text_lora_rank", merged_cfg.get("lora_rank", 8))),
            alpha=int(merged_cfg.get("text_lora_alpha", merged_cfg.get("lora_alpha", 16))),
            target_mode=merged_cfg.get("text_lora_target_mode", merged_cfg.get("lora_target_mode", "attn_mlp")),
        )
    model_kwargs = _model_kwargs_from_config(merged_cfg, horizon)
    vlm_model = VLMSemanticLatentModel(vision_model, text_model, **model_kwargs).to(device)
    model_state = None
    if isinstance(state, dict):
        model_state = state.get("model_state_dict") or state.get("state_dict")
        if model_state is None and all(isinstance(k, str) for k in state.keys()):
            model_state = state
    else:
        model_state = state
    if model_state is None:
        raise KeyError("checkpoint missing model_state_dict/state_dict")
    vlm_model.load_state_dict(model_state, strict=False)
    if "anchor_token_scale_end" in merged_cfg and hasattr(vlm_model, "anchor_token_scale"):
        vlm_model.anchor_token_scale = float(merged_cfg["anchor_token_scale_end"])
    vlm_model.eval()
    for p in vlm_model.parameters():
        p.requires_grad = False
    return vlm_model, tokenizer, merged_cfg, state


def _apply_runtime_overrides(model: VLMSemanticLatentModel, cfg: dict) -> None:
    text_scale = cfg.get("text_cond_scale_end")
    if text_scale is None:
        text_scale = cfg.get("text_cond_scale_stage2_start")
    if text_scale is not None and hasattr(model, "text_cond_scale"):
        model.text_cond_scale = float(text_scale)
    w_rho = cfg.get("w_rho_stage2_target")
    if w_rho is None:
        w_rho = cfg.get("w_rho_stage2_start")
    if w_rho is not None and hasattr(model, "force_w_rho"):
        model.force_w_rho = float(w_rho)


def apply_text_condition(model: VLMSemanticLatentModel, z: torch.Tensor, l_t: torch.Tensor) -> torch.Tensor:
    cond = model.text_cond_mlp(l_t)
    scale, shift = cond.chunk(2, dim=-1)
    text_scale = float(getattr(model, "text_cond_scale", 1.0))
    scale = torch.tanh(scale) * (0.25 * text_scale)
    shift = shift * (0.1 * text_scale)
    return z * (1.0 + scale) + shift


def _cosine_sims(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return a @ b.T


def _retrieval_top1(
    mu_rho: torch.Tensor,
    l_t: torch.Tensor,
    text_proj,
    latent_proj=None,
    episode_id: Optional[torch.Tensor] = None,
    cross_episode_negatives: bool = False,
    shuffled_l_t: bool = False,
) -> float:
    B = mu_rho.shape[0]
    if B == 0:
        return float("nan")
    if shuffled_l_t:
        perm = torch.randperm(B, device=l_t.device)
        l_t = l_t[perm]
    if latent_proj is not None:
        mu_rho = latent_proj(mu_rho)
    l_proj = text_proj(l_t)
    sims = _cosine_sims(mu_rho, l_proj)
    if cross_episode_negatives and episode_id is not None and episode_id.ndim == 1 and episode_id.shape[0] == B:
        same_ep = episode_id[:, None] == episode_id[None, :]
        eye = torch.eye(B, device=sims.device, dtype=torch.bool)
        allowed = (~same_ep) | eye
        sims = sims.masked_fill(~allowed, float("-inf"))
    top1 = (sims.argmax(dim=1) == torch.arange(B, device=sims.device)).float().mean().item()
    return float(top1)


def _retrieval_top1_grouped(
    mu_rho: torch.Tensor,
    l_t: torch.Tensor,
    text_proj,
    group_id: Optional[torch.Tensor],
    latent_proj=None,
    shuffled_l_t: bool = False,
    min_group_size: int = 2,
) -> tuple[float, float]:
    B = mu_rho.shape[0]
    if B == 0 or group_id is None:
        return float("nan"), 0.0
    if group_id.ndim != 1 or group_id.shape[0] != B:
        return float("nan"), 0.0
    if shuffled_l_t:
        perm = torch.randperm(B, device=l_t.device)
        l_t = l_t[perm]
    if latent_proj is not None:
        mu_rho = latent_proj(mu_rho)
    l_proj = text_proj(l_t)
    sims = _cosine_sims(mu_rho, l_proj)
    same_group = group_id[:, None] == group_id[None, :]
    group_size = same_group.sum(dim=1)
    valid = group_size >= int(min_group_size)
    if valid.sum() == 0:
        return float("nan"), 0.0
    sims = sims.masked_fill(~same_group, float("-inf"))
    top1 = (sims.argmax(dim=1) == torch.arange(B, device=sims.device)).float()
    return float(top1[valid].mean().item()), float(valid.float().mean().item())


def _build_transform():
    if T is None:
        return None
    return T.Compose(
        [
            T.Resize((234, 234)),
            T.CenterCrop((224, 224)),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _build_loader(
    cfg: dict,
    tokenizer,
    batch_size: int,
    num_workers: int,
    sample_fps: int,
    future_horizon: int,
    future_stride: int,
    episodes_per_batch: Optional[int] = None,
    max_episodes_per_batch: Optional[int] = None,
):
    transform = _build_transform()
    dataset = LeverbFullVLMDataset(
        h5_path=Path(cfg["preprocessed_h5"]),
        data_root=Path(cfg["data_root"]),
        tokenizer=tokenizer,
        transform=transform,
        augment=False,
        use_preprocessed_frames=True,
        frames_root=Path(cfg["frames_root"]),
        video_fps=cfg.get("video_fps", 30),
        future_horizon=future_horizon,
        future_stride=future_stride,
        modality_dropout_prob=0.0,
        exo_dropout_prob=0.0,
        anchor_cache_size=0,
        strong_augment=False,
        sample_fps=sample_fps,
        anchor_h5_path=cfg.get("anchor_h5_path"),
    )
    if episodes_per_batch and episodes_per_batch > 0:
        max_ep = max_episodes_per_batch if max_episodes_per_batch is not None else episodes_per_batch
        sampler = EpisodeBatchSampler(
            dataset,
            batch_size=int(batch_size),
            episodes_per_batch=int(episodes_per_batch),
            drop_last=False,
            max_episodes_per_batch=int(max_ep),
        )
        return DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers, pin_memory=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)


def _maybe_zero_tensor(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return torch.zeros_like(t)


@torch.no_grad()
def run_eval(
    model: VLMSemanticLatentModel,
    criterion: VLMTrainingLoss,
    loader: DataLoader,
    device: torch.device,
    num_batches: int,
) -> Dict[str, float]:
    totals = {
        "recon_post": 0.0,
        "recon_prior": 0.0,
        "z_use_gap": 0.0,
        "posterior_gain": 0.0,
        "text_use_gap_shuffle": 0.0,
        "text_use_gap_zero": 0.0,
        "intent_shift_pred_l2": 0.0,
        "intent_shift_pred_ratio": 0.0,
        "intent_shift_z_mu_l2": 0.0,
        "intent_shift_z_mu_ratio": 0.0,
        "future_shuffle_gap": 0.0,
        "retrieval_top1": 0.0,
        "retrieval_top1_cond": 0.0,
        "retrieval_within": 0.0,
        "retrieval_within_shuf_l": 0.0,
        "retrieval_cross_episode": 0.0,
        "retrieval_cross_episode_shuf_l": 0.0,
        "retrieval_within_cond": 0.0,
        "retrieval_within_cond_shuf_l": 0.0,
        "retrieval_cross_episode_cond": 0.0,
        "retrieval_cross_episode_cond_shuf_l": 0.0,
        "retrieval_within_cond_mu": 0.0,
        "retrieval_within_cond_mu_shuf_l": 0.0,
        "retrieval_same_task": 0.0,
        "retrieval_same_task_shuf_l": 0.0,
        "retrieval_same_task_valid_ratio": 0.0,
        "retrieval_same_instr": 0.0,
        "retrieval_same_instr_shuf_l": 0.0,
        "retrieval_same_instr_valid_ratio": 0.0,
        "kl_cvae_raw": 0.0,
        "kl_cvae": 0.0,
    }
    counts = {k: 0 for k in totals}

    for idx, batch in enumerate(loader):
        if num_batches and idx >= num_batches:
            break
        img_ego = batch["img_ego"].to(device)
        img_exo = batch.get("img_exo")
        if img_exo is not None:
            img_exo = img_exo.to(device)
        text_tokens = batch["text_tokens"].to(device)
        text_attn = batch.get("text_attn_mask")
        if text_attn is not None:
            text_attn = text_attn.to(device)
        episode_id = batch.get("episode_id")
        if episode_id is not None:
            episode_id = episode_id.to(device)
        instruction_id = batch.get("instruction_id")
        if instruction_id is not None:
            instruction_id = instruction_id.to(device)
        task_category_id = batch.get("task_category_id")
        if task_category_id is not None:
            task_category_id = task_category_id.to(device)
        future_delta = batch["future_anchor38"].to(device)
        view_conf = batch.get("view_confidence")
        if view_conf is not None:
            view_conf = view_conf.to(device)

        # prior forward
        out_prior = model(
            img_ego,
            img_exo,
            text_tokens,
            future_anchor_delta=future_delta,
            view_confidence=view_conf,
            text_attn_mask=text_attn,
            use_posterior=False,
        )
        pred_prior = out_prior.get("pred_future_anchor38_delta_prior")
        pred_prior_sample = out_prior.get("pred_future_anchor38_delta")
        # 使用 z_cond 路径作为默认 prior 重建（若不可用再回退到 prior mean）
        if pred_prior_sample is not None:
            pred_prior = pred_prior_sample
        elif pred_prior is None:
            pred_prior = pred_prior_sample
        recon_prior_mu = None
        if pred_prior is not None:
            recon_prior = criterion.reconstruction_loss(pred_prior, future_delta)
            recon_prior_mu = recon_prior
            totals["recon_prior"] += recon_prior.item()
            counts["recon_prior"] += 1

        # posterior forward
        out_post = model(
            img_ego,
            img_exo,
            text_tokens,
            future_anchor_delta=future_delta,
            view_confidence=view_conf,
            text_attn_mask=text_attn,
            use_posterior=True,
        )
        pred_post = out_post.get("pred_future_anchor38_delta")
        z_cond_post = out_post.get("z_cond")
        if pred_post is None and z_cond_post is not None and hasattr(model, "motion_decoder"):
            pred_post = model.motion_decoder(z_cond_post)
        mu_post = out_post.get("mu_post")
        sigma_post = out_post.get("sigma_E")
        if sigma_post is None:
            sigma_post = out_post.get("sigma_post")
        sigma_rho = out_post.get("sigma_rho")
        if pred_post is not None:
            recon_post = criterion.reconstruction_loss(pred_post, future_delta)
            totals["recon_post"] += recon_post.item()
            counts["recon_post"] += 1

        # z_use/posterior_gain
        mu_rho = out_post.get("mu_rho")
        l_t = out_post.get("l_t")
        recon_zero = None
        recon_mu = None
        recon_post_mu = None
        if mu_rho is not None and l_t is not None and hasattr(model, "motion_decoder"):
            z_zero = torch.zeros_like(mu_rho)
            pred_zero = model.motion_decoder(apply_text_condition(model, z_zero, l_t))
            recon_zero = criterion.reconstruction_loss(pred_zero, future_delta)
            pred_mu = model.motion_decoder(apply_text_condition(model, mu_rho, l_t))
            recon_mu = criterion.reconstruction_loss(pred_mu, future_delta)
            totals["z_use_gap"] += (recon_zero - recon_mu).item()
            counts["z_use_gap"] += 1
        if mu_post is not None and l_t is not None and hasattr(model, "motion_decoder"):
            recon_post_mu = criterion.reconstruction_loss(model.motion_decoder(apply_text_condition(model, mu_post, l_t)), future_delta)
        if recon_post_mu is not None and recon_prior_mu is not None:
            totals["posterior_gain"] += (recon_prior_mu - recon_post_mu).item()
            counts["posterior_gain"] += 1

        # future_shuffle_gap：打乱未来，检查 posterior 是否真用未来
        out_future_shuf = None
        if future_delta is not None:
            with torch.no_grad():
                perm_fut = torch.randperm(future_delta.shape[0], device=device)
            future_delta_shuf = future_delta[perm_fut]
            out_future_shuf = model(
                img_ego,
                img_exo,
                text_tokens,
                future_anchor_delta=future_delta_shuf,
                view_confidence=view_conf,
                text_attn_mask=text_attn,
                use_posterior=True,
            )
            pred_shuf_future = out_future_shuf.get("pred_future_anchor38_delta")
            if pred_shuf_future is None and out_future_shuf.get("z_cond") is not None and hasattr(model, "motion_decoder"):
                pred_shuf_future = model.motion_decoder(out_future_shuf["z_cond"])
            if pred_shuf_future is not None and pred_post is not None:
                recon_shuf_future = criterion.reconstruction_loss(pred_shuf_future, future_delta)
                recon_true = criterion.reconstruction_loss(pred_post, future_delta)
                totals["future_shuffle_gap"] += (recon_shuf_future - recon_true).item()
                counts["future_shuffle_gap"] += 1

        # text_use_gap：shuffle
        if l_t is not None:
            with torch.no_grad():
                perm = torch.randperm(text_tokens.shape[0], device=device)
            text_shuf = text_tokens[perm]
            attn_shuf = text_attn[perm] if text_attn is not None else None
            out_shuf = model(
                img_ego,
                img_exo,
                text_shuf,
                future_anchor_delta=future_delta,
                view_confidence=view_conf,
                text_attn_mask=attn_shuf,
                use_posterior=False,
            )
            pred_shuf_prior = out_shuf.get("pred_future_anchor38_delta_prior")
            if pred_shuf_prior is None:
                pred_shuf_prior = out_shuf.get("pred_future_anchor38_delta")
            if pred_shuf_prior is None and out_shuf.get("z_cond") is not None and hasattr(model, "motion_decoder"):
                pred_shuf_prior = model.motion_decoder(out_shuf["z_cond"])
            if pred_shuf_prior is not None and pred_prior is not None:
                recon_shuf = criterion.reconstruction_loss(pred_shuf_prior, future_delta)
                recon_true = criterion.reconstruction_loss(pred_prior, future_delta)
                totals["text_use_gap_shuffle"] += (recon_shuf - recon_true).item()
                counts["text_use_gap_shuffle"] += 1
                diff_pred = pred_shuf_prior - pred_prior
                shift_pred_l2 = diff_pred.pow(2).mean(dim=(1, 2)).sqrt().mean()
                pred_norm = pred_prior.pow(2).mean(dim=(1, 2)).sqrt().mean()
                totals["intent_shift_pred_l2"] += shift_pred_l2.item()
                totals["intent_shift_pred_ratio"] += (shift_pred_l2 / (pred_norm + 1e-8)).item()
                counts["intent_shift_pred_l2"] += 1
                counts["intent_shift_pred_ratio"] += 1
            z_cond_true = out_prior.get("z_cond")
            z_cond_shuf = out_shuf.get("z_cond")
            if z_cond_true is not None and z_cond_shuf is not None:
                diff_z = z_cond_shuf - z_cond_true
                shift_z_l2 = diff_z.pow(2).mean(dim=1).sqrt().mean()
                z_norm = z_cond_true.pow(2).mean(dim=1).sqrt().mean()
                totals["intent_shift_z_mu_l2"] += shift_z_l2.item()
                totals["intent_shift_z_mu_ratio"] += (shift_z_l2 / (z_norm + 1e-8)).item()
                counts["intent_shift_z_mu_l2"] += 1
                counts["intent_shift_z_mu_ratio"] += 1
            # zero-text 对比
            text_zero = torch.zeros_like(text_tokens)
            attn_zero = torch.zeros_like(text_attn) if text_attn is not None else None
            out_zero = model(
                img_ego,
                img_exo,
                text_zero,
                future_anchor_delta=future_delta,
                view_confidence=view_conf,
                text_attn_mask=attn_zero,
                use_posterior=False,
            )
            pred_zero = out_zero.get("pred_future_anchor38_delta_prior")
            if pred_zero is None:
                pred_zero = out_zero.get("pred_future_anchor38_delta")
            if pred_zero is None and out_zero.get("z_cond") is not None and hasattr(model, "motion_decoder"):
                pred_zero = model.motion_decoder(out_zero["z_cond"])
            if pred_zero is not None and pred_prior is not None:
                recon_zero_txt = criterion.reconstruction_loss(pred_zero, future_delta)
                recon_true_txt = criterion.reconstruction_loss(pred_prior, future_delta)
                totals["text_use_gap_zero"] += (recon_zero_txt - recon_true_txt).item()
                counts["text_use_gap_zero"] += 1

        # retrieval@1 and V-L alignment variants
        mu_rho_retr = out_prior.get("mu_rho")
        l_t_retr = out_prior.get("l_t")
        z_cond_retr = out_prior.get("z_cond")
        mu_rho_cond_retr = out_prior.get("mu_rho_cond")
        retrieval_latent = z_cond_retr if z_cond_retr is not None else mu_rho_retr
        if retrieval_latent is not None and l_t_retr is not None:
            latent_proj = getattr(criterion, "retrieval_proj", None)
            text_proj = criterion.text_proj
            retrieval_within = _retrieval_top1(
                retrieval_latent,
                l_t_retr,
                text_proj,
                latent_proj=latent_proj,
                episode_id=episode_id,
                cross_episode_negatives=False,
            )
            retrieval_within_shuf = _retrieval_top1(
                retrieval_latent,
                l_t_retr,
                text_proj,
                latent_proj=latent_proj,
                episode_id=episode_id,
                cross_episode_negatives=False,
                shuffled_l_t=True,
            )
            retrieval_cross = _retrieval_top1(
                retrieval_latent,
                l_t_retr,
                text_proj,
                latent_proj=latent_proj,
                episode_id=episode_id,
                cross_episode_negatives=True,
            )
            retrieval_cross_shuf = _retrieval_top1(
                retrieval_latent,
                l_t_retr,
                text_proj,
                latent_proj=latent_proj,
                episode_id=episode_id,
                cross_episode_negatives=True,
                shuffled_l_t=True,
            )
            totals["retrieval_within"] += retrieval_within
            counts["retrieval_within"] += 1
            totals["retrieval_within_shuf_l"] += retrieval_within_shuf
            counts["retrieval_within_shuf_l"] += 1
            totals["retrieval_cross_episode"] += retrieval_cross
            counts["retrieval_cross_episode"] += 1
            totals["retrieval_cross_episode_shuf_l"] += retrieval_cross_shuf
            counts["retrieval_cross_episode_shuf_l"] += 1
            totals["retrieval_top1"] += retrieval_within
            counts["retrieval_top1"] += 1

            if retrieval_latent is not None:
                retrieval_within_cond = _retrieval_top1(
                    retrieval_latent,
                    l_t_retr,
                    text_proj,
                    latent_proj=latent_proj,
                    episode_id=episode_id,
                    cross_episode_negatives=False,
                )
                retrieval_within_cond_shuf = _retrieval_top1(
                    retrieval_latent,
                    l_t_retr,
                    text_proj,
                    latent_proj=latent_proj,
                    episode_id=episode_id,
                    cross_episode_negatives=False,
                    shuffled_l_t=True,
                )
                retrieval_cross_cond = _retrieval_top1(
                    retrieval_latent,
                    l_t_retr,
                    text_proj,
                    latent_proj=latent_proj,
                    episode_id=episode_id,
                    cross_episode_negatives=True,
                )
                retrieval_cross_cond_shuf = _retrieval_top1(
                    retrieval_latent,
                    l_t_retr,
                    text_proj,
                    latent_proj=latent_proj,
                    episode_id=episode_id,
                    cross_episode_negatives=True,
                    shuffled_l_t=True,
                )
                totals["retrieval_within_cond"] += retrieval_within_cond
                counts["retrieval_within_cond"] += 1
                totals["retrieval_within_cond_shuf_l"] += retrieval_within_cond_shuf
                counts["retrieval_within_cond_shuf_l"] += 1
                totals["retrieval_cross_episode_cond"] += retrieval_cross_cond
                counts["retrieval_cross_episode_cond"] += 1
                totals["retrieval_cross_episode_cond_shuf_l"] += retrieval_cross_cond_shuf
                counts["retrieval_cross_episode_cond_shuf_l"] += 1
                totals["retrieval_top1_cond"] += retrieval_within_cond
                counts["retrieval_top1_cond"] += 1
            if mu_rho_cond_retr is not None:
                retrieval_within_cond_mu = _retrieval_top1(
                    mu_rho_cond_retr,
                    l_t_retr,
                    text_proj,
                    latent_proj=latent_proj,
                    episode_id=episode_id,
                    cross_episode_negatives=False,
                )
                retrieval_within_cond_mu_shuf = _retrieval_top1(
                    mu_rho_cond_retr,
                    l_t_retr,
                    text_proj,
                    latent_proj=latent_proj,
                    episode_id=episode_id,
                    cross_episode_negatives=False,
                    shuffled_l_t=True,
                )
                totals["retrieval_within_cond_mu"] += retrieval_within_cond_mu
                counts["retrieval_within_cond_mu"] += 1
                totals["retrieval_within_cond_mu_shuf_l"] += retrieval_within_cond_mu_shuf
                counts["retrieval_within_cond_mu_shuf_l"] += 1

            retrieval_same_task, retrieval_same_task_valid = _retrieval_top1_grouped(
                retrieval_latent,
                l_t_retr,
                text_proj,
                group_id=task_category_id,
                latent_proj=latent_proj,
                shuffled_l_t=False,
            )
            retrieval_same_task_shuf, _ = _retrieval_top1_grouped(
                retrieval_latent,
                l_t_retr,
                text_proj,
                group_id=task_category_id,
                latent_proj=latent_proj,
                shuffled_l_t=True,
            )
            totals["retrieval_same_task"] += retrieval_same_task
            counts["retrieval_same_task"] += 1
            totals["retrieval_same_task_shuf_l"] += retrieval_same_task_shuf
            counts["retrieval_same_task_shuf_l"] += 1
            totals["retrieval_same_task_valid_ratio"] += retrieval_same_task_valid
            counts["retrieval_same_task_valid_ratio"] += 1

            retrieval_same_instr, retrieval_same_instr_valid = _retrieval_top1_grouped(
                retrieval_latent,
                l_t_retr,
                text_proj,
                group_id=instruction_id,
                latent_proj=latent_proj,
                shuffled_l_t=False,
            )
            retrieval_same_instr_shuf, _ = _retrieval_top1_grouped(
                retrieval_latent,
                l_t_retr,
                text_proj,
                group_id=instruction_id,
                latent_proj=latent_proj,
                shuffled_l_t=True,
            )
            totals["retrieval_same_instr"] += retrieval_same_instr
            counts["retrieval_same_instr"] += 1
            totals["retrieval_same_instr_shuf_l"] += retrieval_same_instr_shuf
            counts["retrieval_same_instr_shuf_l"] += 1
            totals["retrieval_same_instr_valid_ratio"] += retrieval_same_instr_valid
            counts["retrieval_same_instr_valid_ratio"] += 1

        # KL：优先用模型输出，否则用 criterion 计算
        if "kl_cvae_raw" in out_post:
            totals["kl_cvae_raw"] += out_post["kl_cvae_raw"].mean().item()
            counts["kl_cvae_raw"] += 1
        if "kl_cvae" in out_post:
            totals["kl_cvae"] += out_post["kl_cvae"].mean().item()
            counts["kl_cvae"] += 1
        if (counts["kl_cvae_raw"] == 0 or counts["kl_cvae"] == 0) and mu_post is not None and mu_rho is not None:
            if sigma_post is not None and sigma_rho is not None:
                kl_perdim = criterion.kl_between_gaussians_perdim(mu_post, sigma_post, mu_rho, sigma_rho)
                totals["kl_cvae_raw"] += kl_perdim.sum(dim=-1).mean().item()
                counts["kl_cvae_raw"] += 1
                fb = float(getattr(criterion, "kl_free_bits_per_dim", 0.0))
                kl_eff = torch.maximum(kl_perdim, torch.tensor(fb, device=kl_perdim.device, dtype=kl_perdim.dtype))
                totals["kl_cvae"] += kl_eff.sum(dim=-1).mean().item()
                counts["kl_cvae"] += 1

    return {k: (totals[k] / counts[k] if counts[k] else float("nan")) for k in totals}


def _parse_list(arg: str) -> List[int]:
    if not arg:
        return []
    out: List[int] = []
    for v in arg.split(","):
        v = v.strip()
        if v:
            try:
                out.append(int(v))
            except Exception:
                pass
    return out


def parse_args():
    ap = argparse.ArgumentParser(description="VLM 全量指标 + 时间跨度敏感性评估（单文件版）")
    ap.add_argument("--config", type=Path, required=True, help="训练配置 JSON（数据路径/默认超参）")
    ap.add_argument("--ckpt", type=Path, required=True, help="模型权重 .pth")
    ap.add_argument("--report-json", type=Path, required=True, help="输出指标 JSON")
    ap.add_argument("--num-batches", type=int, default=16, help="评估批次数（0=全量）")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--sample-fps", type=int, default=None)
    ap.add_argument("--future-stride", type=int, default=None, help="基础 stride")
    ap.add_argument("--future-horizon", type=int, default=None, help="基础 horizon")
    ap.add_argument("--eval-future-stride", type=str, default="", help="额外 stride 列表，逗号分隔")
    ap.add_argument("--eval-future-horizon", type=str, default="", help="额外 horizon 列表，逗号分隔")
    ap.add_argument("--episodes-per-batch", type=int, default=0, help=">0 启用 EpisodeBatchSampler，与训练采样一致")
    return ap.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = json.load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_override = {
        "preprocessed_h5": cfg.get("preprocessed_h5"),
        "data_root": cfg.get("data_root"),
        "frames_root": cfg.get("frames_root"),
        "anchor_h5_path": cfg.get("anchor_h5_path"),
        "siglip_path": cfg.get("siglip_model_path", cfg.get("siglip_path")),
    }
    model, tokenizer, merged_cfg, ckpt_state = load_vlm_model(
        args.ckpt,
        device=device,
        horizon=args.future_horizon,
        cfg_override=ckpt_override,
    )
    runtime_cfg = dict(merged_cfg)
    runtime_cfg.update(cfg)
    _apply_runtime_overrides(model, runtime_cfg)

    batch_size = args.batch_size or cfg.get("batch_size") or merged_cfg.get("batch_size", 8)
    num_workers = args.num_workers or cfg.get("num_workers") or merged_cfg.get("num_workers", 4)
    sample_fps = args.sample_fps or cfg.get("sample_fps") or merged_cfg.get("vlm_sample_fps", 10)
    future_stride = args.future_stride or cfg.get("future_stride") or merged_cfg.get("future_stride", 1)
    episodes_per_batch = args.episodes_per_batch or cfg.get("episodes_per_batch") or merged_cfg.get("episodes_per_batch", 0)
    max_episodes_per_batch = cfg.get("max_episodes_per_batch")
    if max_episodes_per_batch is None:
        max_episodes_per_batch = merged_cfg.get("max_episodes_per_batch", episodes_per_batch)
    future_horizon = args.future_horizon or cfg.get("future_horizon_stage2") or merged_cfg.get("future_horizon_stage2", 10)

    base_loader = _build_loader(
        merged_cfg,
        tokenizer,
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        sample_fps=int(sample_fps),
        future_horizon=int(future_horizon),
        future_stride=int(future_stride),
        episodes_per_batch=int(episodes_per_batch),
        max_episodes_per_batch=int(max_episodes_per_batch),
    )

    # 组装 loss 超参：从 ckpt/config 取所有 VLMTrainingLoss 接受的键
    import inspect

    loss_sig = inspect.signature(VLMTrainingLoss.__init__).parameters
    latent_dim_cfg = merged_cfg.get("latent_dim")
    latent_dim_val = latent_dim_cfg if latent_dim_cfg is not None else getattr(model, "latent_dim", 256)
    loss_kwargs = {
        "latent_dim": int(latent_dim_val),
        "horizon": int(future_horizon),
    }
    for k in loss_sig:
        if k in ("self", "latent_dim", "horizon"):
            continue
        if k in merged_cfg:
            loss_kwargs[k] = merged_cfg[k]
    criterion = VLMTrainingLoss(**loss_kwargs).to(device)
    criterion.eval()
    if hasattr(criterion, "set_stage"):
        criterion.set_stage(2)
    # 尝试加载 criterion 状态
    if isinstance(ckpt_state, dict):
        crit_state = ckpt_state.get("criterion_state_dict") or ckpt_state.get("criterion")
        if crit_state:
            try:
                criterion.load_state_dict(crit_state, strict=False)
            except RuntimeError as e:
                print(f"WARNING: failed to load criterion state: {e}")

    results: Dict[str, Any] = {
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "base": {
            "batch_size": int(batch_size),
            "sample_fps": int(sample_fps),
            "future_horizon": int(future_horizon),
            "future_stride": int(future_stride),
            "num_batches": int(args.num_batches),
        },
        "metrics": {},
    }

    # 基础评估
    results["metrics"]["base"] = run_eval(
        model,
        criterion,
        base_loader,
        device=device,
        num_batches=args.num_batches,
    )

    # stride/horizon 敏感性
    for s in _parse_list(args.eval_future_stride):
        loader = _build_loader(
            merged_cfg,
            tokenizer,
            batch_size=int(batch_size),
            num_workers=int(num_workers),
            sample_fps=int(sample_fps),
            future_horizon=int(future_horizon),
            future_stride=int(s),
            episodes_per_batch=int(episodes_per_batch),
            max_episodes_per_batch=int(max_episodes_per_batch),
        )
        results["metrics"][f"stride_{s}"] = run_eval(
            model,
            criterion,
            loader,
            device=device,
            num_batches=args.num_batches,
        )

    for h in _parse_list(args.eval_future_horizon):
        loader = _build_loader(
            merged_cfg,
            tokenizer,
            batch_size=int(batch_size),
            num_workers=int(num_workers),
            sample_fps=int(sample_fps),
            future_horizon=int(h),
            future_stride=int(future_stride),
            episodes_per_batch=int(episodes_per_batch),
            max_episodes_per_batch=int(max_episodes_per_batch),
        )
        results["metrics"][f"horizon_{h}"] = run_eval(
            model,
            criterion,
            loader,
            device=device,
            num_batches=args.num_batches,
        )

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"✅ full eval done -> {args.report_json}")


if __name__ == "__main__":
    main()
