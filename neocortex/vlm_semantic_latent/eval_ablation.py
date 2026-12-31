#!/usr/bin/env python3
"""
Unified ablation evaluation for VLMSemanticLatent (v2 training script).

This script runs the 4 targeted ablations discussed:
  1) Anchor ablation: correct vs shuffled/zero/noise/mean anchors (inference-style, prior mean z)
  2) Z ablation: z=0 / z=mu_rho / z~prior / z~posterior / z=mu_post (recon impact)
  3) Text/VL shortcut: shuffle text tokens and measure recon drop (does model use text?)
  4) VL alignment sanity: retrieval@1 within-batch, plus "cross-episode negatives" version,
     and a shuffled-l_t control (should collapse to ~1/B if alignment is real).

It produces a JSON report (optional) with per-batch and aggregate metrics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _load_vlm_module(variant: str) -> Any:
    here = Path(__file__).resolve().parent
    variant = (variant or "seven").strip().lower()
    if variant not in ("six", "seven"):
        raise ValueError(f"Unsupported model variant: {variant}")
    subdir = f"vlm_semantic_latent_{variant}"
    src = here / subdir / f"{subdir}.py"
    # night2 目录兼容：模型文件可能直接位于当前目录
    if not src.exists():
        alt = here / f"{subdir}.py"
        if alt.exists():
            src = alt
        else:
            raise FileNotFoundError(f"Missing v2 training file: {src}")
    spec = importlib.util.spec_from_file_location(f"vlm_semantic_latent_{variant}", src)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for: {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VLM = None
VLM_VARIANT = "seven"


def _build_transform() -> nn.Module:
    try:
        import torchvision.transforms as T
    except Exception:
        T = None
    if T is None:
        return nn.Identity()
    return T.Compose(
        [
            T.Resize((234, 234)),
            T.CenterCrop((224, 224)),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


@dataclass(frozen=True)
class EvalConfig:
    device: str = "cpu"
    ckpt: str = ""
    siglip_model_path: str = ""
    preprocessed_h5: str = "/data0/dataset/leverb_full/leverb_10hz_relrot_10hz.h5"
    data_root: str = "/data0/dataset/leverb_full"
    use_preprocessed_frames: bool = True
    frames_root: str = "/data0/dataset/leverb_full/images"
    anchor_h5_path: str = ""
    future_horizon: int = 10
    future_stride: int = 1
    sample_fps: int = 10
    num_workers: int = 0
    batch_size: int = 32
    episodes_per_batch: int = 8
    num_batches: int = 8
    augment: bool = False
    strong_augment: bool = False
    modality_dropout_prob: float = 0.0
    exo_dropout_prob: float = 0.0
    kl_free_bits_per_dim: float = 0.0
    report_json: str = ""
    post_sample_scale: Optional[float] = None
    posterior_deterministic: bool = False
    seed: int = 0


def _path_to_str(val: Any) -> Any:
    if isinstance(val, Path):
        return str(val)
    return val


def _load_ckpt_state_and_config(ckpt_path: str, device: str = "cpu") -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    if not ckpt_path:
        return None, {}
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    state = torch.load(p, map_location=device, weights_only=False)
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)}")
    cfg = state.get("config") or {}
    if not isinstance(cfg, dict):
        cfg = {}
    return state, cfg


def _merge_cfg_with_ckpt(cfg: EvalConfig, ckpt_config: Dict[str, Any], defaults: Dict[str, Any]) -> EvalConfig:
    if not ckpt_config:
        return cfg

    def _prefer_ckpt(field: str, ckpt_key: str) -> Any:
        cur = getattr(cfg, field)
        default = defaults.get(field, None)
        if cur != default:
            return cur
        val = ckpt_config.get(ckpt_key)
        return _path_to_str(val) if val is not None else cur

    # 数据/采样相关：仅当命令行未显式覆盖时才从 ckpt 取
    future_h = ckpt_config.get("future_horizon_stage2", ckpt_config.get("future_horizon"))
    if future_h is None:
        future_h = getattr(cfg, "future_horizon")
    data = dict(
        siglip_model_path=_prefer_ckpt("siglip_model_path", "siglip_path"),
        preprocessed_h5=_prefer_ckpt("preprocessed_h5", "preprocessed_h5"),
        data_root=_prefer_ckpt("data_root", "data_root"),
        frames_root=_prefer_ckpt("frames_root", "frames_root"),
        use_preprocessed_frames=_prefer_ckpt("use_preprocessed_frames", "use_preprocessed_frames"),
        anchor_h5_path=_prefer_ckpt("anchor_h5_path", "anchor_h5_path"),
        future_horizon=future_h if cfg.future_horizon == defaults.get("future_horizon") else cfg.future_horizon,
        future_stride=_prefer_ckpt("future_stride", "future_stride"),
        sample_fps=_prefer_ckpt("sample_fps", "vlm_sample_fps"),
        batch_size=_prefer_ckpt("batch_size", "batch_size"),
        episodes_per_batch=_prefer_ckpt("episodes_per_batch", "episodes_per_batch"),
        num_workers=_prefer_ckpt("num_workers", "num_workers"),
    )
    return replace(cfg, **data)


def _seed_all(seed: int) -> None:
    seed = int(seed)
    torch.manual_seed(seed)
    try:
        import random

        random.seed(seed)
    except Exception:
        pass
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass


def _load_checkpoint(
    model: nn.Module,
    criterion: Optional[nn.Module],
    ckpt_path: str,
    device: str,
    state: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not ckpt_path and state is None:
        return None
    if state is None:
        p = Path(ckpt_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        state = torch.load(p, map_location=device, weights_only=False)
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)}")

    # ---- model ----
    model_state = None
    for key in ("model_state_dict", "state_dict", "model"):
        if key in state and isinstance(state[key], dict):
            model_state = state[key]
            break
    if model_state is None and all(isinstance(k, str) for k in state.keys()):
        model_state = state  # model-only checkpoint
    if model_state is None:
        raise TypeError(f"Checkpoint missing model weights: {p}")
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing or unexpected:
        print(f"ℹ️ load_state_dict(strict=False) model missing={len(missing)} unexpected={len(unexpected)}")

    # ---- criterion (text_proj) ----
    if criterion is not None:
        crit_state = None
        for key in ("criterion_state_dict", "criterion"):
            if key in state and isinstance(state[key], dict):
                crit_state = state[key]
                break
        if crit_state:
            c_missing, c_unexp = criterion.load_state_dict(crit_state, strict=False)
            if c_missing or c_unexp:
                print(f"ℹ️ load_state_dict(strict=False) criterion missing={len(c_missing)} unexpected={len(c_unexp)}")
    return state


def _build_dataloader(cfg: EvalConfig) -> Tuple[DataLoader, Any, Any]:
    if cfg.siglip_model_path:
        # v2 loader reads env var; allow explicit override for reproducibility
        import os

        os.environ["SIGLIP_MODEL_PATH"] = cfg.siglip_model_path

    vision, text, tokenizer = VLM.load_siglip_models()
    import inspect

    ds_kwargs: Dict[str, Any] = dict(
        transform=_build_transform(),
        augment=bool(cfg.augment),
        use_preprocessed_frames=bool(cfg.use_preprocessed_frames),
        frames_root=cfg.frames_root,
        future_horizon=int(cfg.future_horizon),
        future_stride=int(cfg.future_stride),
        modality_dropout_prob=float(cfg.modality_dropout_prob),
        exo_dropout_prob=float(cfg.exo_dropout_prob),
        strong_augment=bool(cfg.strong_augment),
        sample_fps=int(cfg.sample_fps),
    )
    sig = inspect.signature(VLM.LeverbFullVLMDataset.__init__)
    if "anchor_h5_path" in sig.parameters and cfg.anchor_h5_path:
        ds_kwargs["anchor_h5_path"] = Path(cfg.anchor_h5_path)

    ds = VLM.LeverbFullVLMDataset(
        Path(cfg.preprocessed_h5),
        Path(cfg.data_root),
        tokenizer,
        **ds_kwargs,
    )
    sampler = VLM.EpisodeBatchSampler(
        ds,
        batch_size=int(cfg.batch_size),
        episodes_per_batch=int(cfg.episodes_per_batch),
        drop_last=False,
    )
    loader_kwargs: Dict[str, Any] = dict(num_workers=max(0, int(cfg.num_workers)), pin_memory=False)
    if cfg.num_workers > 0:
        loader_kwargs.update(dict(persistent_workers=False, prefetch_factor=2))
    dl = DataLoader(ds, batch_sampler=sampler, **loader_kwargs)
    return dl, vision, text


def _build_model_and_criterion(
    cfg: EvalConfig,
    vision: Any,
    text: Any,
    ckpt_state: Optional[Dict[str, Any]] = None,
    ckpt_config: Optional[Dict[str, Any]] = None,
) -> Tuple[nn.Module, nn.Module]:
    device = cfg.device
    if ckpt_state is None and cfg.ckpt:
        ckpt_state, ckpt_config = _load_ckpt_state_and_config(cfg.ckpt, device="cpu")
    if ckpt_config is None:
        ckpt_config = {}
    # Apply LoRA to SigLiP vision/text encoder if the checkpoint config indicates it was used
    if ckpt_config.get("lora_stage2", False):
        VLM.apply_lora_to_siglip_vision_top_layers(
            vision,
            num_layers=int(ckpt_config.get("lora_num_layers", 3)),
            r=int(ckpt_config.get("lora_rank", 8)),
            alpha=int(ckpt_config.get("lora_alpha", 16)),
            target_mode=str(ckpt_config.get("lora_target_mode", "attn_mlp")),
        )
    if ckpt_config.get("text_lora_stage2", False):
        VLM.apply_lora_to_siglip_text_top_layers(
            text,
            num_layers=int(ckpt_config.get("text_lora_num_layers", 3)),
            r=int(ckpt_config.get("text_lora_rank", 8)),
            alpha=int(ckpt_config.get("text_lora_alpha", 16)),
            target_mode=str(ckpt_config.get("text_lora_target_mode", "all")),
        )

    fusion_layers = int(ckpt_config.get("fusion_layers", 12))
    fusion_heads = int(ckpt_config.get("fusion_heads", 8))
    fusion_dim = int(ckpt_config.get("fusion_dim", 768))
    anchor_embed_dim = int(ckpt_config.get("anchor_embed_dim", 128))
    anchor_embed_dropout = float(ckpt_config.get("anchor_embed_dropout", 0.0))
    state_head_hidden_dim = int(ckpt_config.get("state_head_hidden_dim", 128))
    future_encoder_hidden_dim = int(ckpt_config.get("future_encoder_hidden_dim", 384))
    future_encoder_layers = int(ckpt_config.get("future_encoder_layers", 2))
    future_encoder_heads = int(ckpt_config.get("future_encoder_heads", 6))
    motion_decoder_layers = int(ckpt_config.get("motion_decoder_layers", 2))
    sigma_rho_max = float(ckpt_config.get("sigma_rho_max", 2.0))
    sigma_E_max = float(ckpt_config.get("sigma_E_max", 1.5))
    prior_sample_scale = float(ckpt_config.get("prior_sample_scale", 1.0))
    post_sample_scale = float(cfg.post_sample_scale) if cfg.post_sample_scale is not None else float(ckpt_config.get("post_sample_scale", 1.0))
    latent_dim = int(ckpt_config.get("latent_dim", 256))
    mu_fusion_init = float(ckpt_config.get("mu_fusion_init", 0.0))

    import inspect

    model_kwargs = dict(
        fusion_dim=fusion_dim,
        fusion_layers=fusion_layers,
        fusion_heads=fusion_heads,
        latent_dim=latent_dim,
        horizon=int(cfg.future_horizon),
        mu_fusion_init=mu_fusion_init,
        anchor_embed_dim=anchor_embed_dim,
        anchor_embed_dropout=anchor_embed_dropout,
        state_head_hidden_dim=state_head_hidden_dim,
        future_encoder_hidden_dim=future_encoder_hidden_dim,
        future_encoder_layers=future_encoder_layers,
        future_encoder_heads=future_encoder_heads,
        motion_decoder_layers=motion_decoder_layers,
        sigma_rho_max=sigma_rho_max,
        sigma_E_max=sigma_E_max,
        prior_sample_scale=prior_sample_scale,
        post_sample_scale=post_sample_scale,
    )
    sig_params = set(inspect.signature(VLM.VLMSemanticLatentModel.__init__).parameters)
    sig_params.discard("self")
    model_kwargs = {k: v for k, v in model_kwargs.items() if k in sig_params}

    model = VLM.VLMSemanticLatentModel(
        vision,
        text,
        **model_kwargs,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model, "text_cond_scale"):
        model.text_cond_scale = float(ckpt_config.get("text_cond_scale_end", 1.0))

    criterion = VLM.VLMTrainingLoss(
        latent_dim=latent_dim,
        horizon=int(cfg.future_horizon),
        kl_free_bits_per_dim=float(cfg.kl_free_bits_per_dim),
        text_proj_dropout=float(ckpt_config.get("text_proj_dropout", 0.1)),
    ).to(device)
    criterion.eval()
    for p in criterion.parameters():
        p.requires_grad = False
    _load_checkpoint(model, criterion, cfg.ckpt, device=device, state=ckpt_state)
    return model, criterion


def _to_device(batch: Dict[str, Any], device: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def _recon_mse(criterion: Any, pred_delta: torch.Tensor, target_delta: torch.Tensor) -> float:
    return float(criterion.reconstruction_loss(pred_delta, target_delta).item())


def _cosine_sims(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return a @ b.T


def _retrieval_top1(
    mu_rho: torch.Tensor,
    l_t: torch.Tensor,
    text_proj: nn.Module,
    latent_proj: Optional[nn.Module] = None,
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
    sims = _cosine_sims(mu_rho, l_proj)  # (B,B)
    if cross_episode_negatives and episode_id is not None and episode_id.ndim == 1 and episode_id.shape[0] == B:
        # Keep positive (i,i), but only allow negatives from different episodes.
        same_ep = episode_id[:, None] == episode_id[None, :]
        eye = torch.eye(B, device=sims.device, dtype=torch.bool)
        allowed = (~same_ep) | eye
        sims = sims.masked_fill(~allowed, float("-inf"))
    top1 = (sims.argmax(dim=1) == torch.arange(B, device=sims.device)).float().mean().item()
    return float(top1)


def _retrieval_top1_grouped(
    mu_rho: torch.Tensor,
    l_t: torch.Tensor,
    text_proj: nn.Module,
    group_id: Optional[torch.Tensor],
    latent_proj: Optional[nn.Module] = None,
    shuffled_l_t: bool = False,
    min_group_size: int = 2,
) -> Tuple[float, float]:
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
    sims = _cosine_sims(mu_rho, l_proj)  # (B,B)
    same_group = group_id[:, None] == group_id[None, :]
    group_size = same_group.sum(dim=1)
    valid = group_size >= int(min_group_size)
    if valid.sum() == 0:
        return float("nan"), 0.0
    sims = sims.masked_fill(~same_group, float("-inf"))
    top1 = (sims.argmax(dim=1) == torch.arange(B, device=sims.device)).float()
    return float(top1[valid].mean().item()), float(valid.float().mean().item())


@torch.no_grad()
def _eval_one_batch(model: Any, criterion: Any, batch: Dict[str, Any], device: str, posterior_deterministic: bool = False) -> Dict[str, Any]:
    b = _to_device(batch, device)
    img_ego = b["img_ego"]
    img_exo = b.get("img_exo")
    text_tokens = b["text_tokens"]
    text_attn_mask = b.get("text_attn_mask")
    future_delta = b["future_anchor38"]
    future_abs = b.get("future_anchor_abs")
    current_anchor = b.get("anchor38")
    if current_anchor is None:
        current_anchor = b.get("current_anchor38")
    import inspect

    use_anchor_model = "current_anchor38" in inspect.signature(model.forward).parameters
    if future_abs is None and current_anchor is not None:
        future_abs = future_delta + current_anchor.unsqueeze(1)
    if future_abs is None:
        future_abs = future_delta  # fallback: treat delta as abs if not provided
    if use_anchor_model and current_anchor is None:
        raise KeyError("anchor38 missing in batch for anchor-based model")
    view_conf = b.get("view_confidence")
    episode_id = b.get("episode_id")
    instruction_id = b.get("instruction_id")
    task_category_id = b.get("task_category_id")
    B = future_delta.shape[0]

    def _call_model(
        use_posterior: bool,
        text_tokens_override: Optional[torch.Tensor] = None,
        text_attn_mask_override: Optional[torch.Tensor] = None,
        future_delta_override: Optional[torch.Tensor] = None,
        future_abs_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        txt = text_tokens_override if text_tokens_override is not None else text_tokens
        attn = text_attn_mask_override if text_attn_mask_override is not None else text_attn_mask
        if use_anchor_model:
            fut_abs = future_abs_override if future_abs_override is not None else future_abs
            return model(
                img_ego,
                img_exo,
                txt,
                current_anchor,
                future_anchor_abs=fut_abs,
                posterior_anchor38=current_anchor,
                view_confidence=view_conf,
                text_attn_mask=attn,
                use_posterior=use_posterior,
            )
        fut_delta = future_delta_override if future_delta_override is not None else future_delta
        return model(
            img_ego,
            img_exo,
            txt,
            future_anchor_delta=fut_delta,
            view_confidence=view_conf,
            text_attn_mask=attn,
            use_posterior=use_posterior,
        )

    # ---- Z ablations (anchor correct) ----
    out_prior = _call_model(use_posterior=False)
    mu_rho = out_prior["mu_rho"]
    sigma_rho = out_prior["sigma_rho"]
    l_t = out_prior["l_t"]

    pred_prior_sample = out_prior["pred_future_anchor38_delta"]
    pred_prior_mu = out_prior["pred_future_anchor38_delta_prior"]

    z_zero = torch.zeros_like(mu_rho)
    pred_zero = model.motion_decoder(z_zero)
    pred_mu = model.motion_decoder(mu_rho)

    out_post = _call_model(use_posterior=True)
    mu_post = out_post["mu_post"]
    sigma_post = out_post["sigma_E"]
    pred_post_sample = out_post["pred_future_anchor38_delta"]
    pred_post_mu = model.motion_decoder(mu_post)
    if posterior_deterministic:
        pred_post_sample = pred_post_mu

    # Posterior sensitivity: shuffle future to see if posterior actually uses it.
    perm_fut = torch.randperm(B, device=future_delta.device)
    fut_delta_shuf = future_delta[perm_fut]
    fut_abs_shuf = future_abs[perm_fut] if future_abs is not None else None
    out_post_shuf = _call_model(
        use_posterior=True,
        future_delta_override=fut_delta_shuf,
        future_abs_override=fut_abs_shuf,
    )
    pred_post_shuf = out_post_shuf["pred_future_anchor38_delta"]
    if posterior_deterministic:
        mu_post_shuf = out_post_shuf.get("mu_post")
        if mu_post_shuf is not None:
            pred_post_shuf = model.motion_decoder(mu_post_shuf)

    # KL diagnostics (raw and free-bits below ratio)
    kli_perdim = criterion.kl_between_gaussians_perdim(mu_post, sigma_post, mu_rho, sigma_rho)  # (B,D)
    raw_kl = float(kli_perdim.sum(dim=-1).mean().item())
    below_ratio = float((kli_perdim < float(getattr(criterion, "kl_free_bits_per_dim", 0.0))).float().mean().item())

    # ---- Text shuffle (shortcut test): shuffle text tokens and measure recon change ----
    perm_txt = torch.randperm(B, device=text_tokens.device)
    out_txt_shuf = _call_model(
        use_posterior=False,
        text_tokens_override=text_tokens[perm_txt],
        text_attn_mask_override=(text_attn_mask[perm_txt] if text_attn_mask is not None else None),
    )
    recon_text_shuffled = _recon_mse(criterion, out_txt_shuf["pred_future_anchor38_delta_prior"], future_delta)

    # ---- Retrieval@1 (alignment checks) ----
    text_proj = criterion.text_proj
    latent_proj = getattr(criterion, "retrieval_proj", None)
    retrieval_within = _retrieval_top1(
        mu_rho, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=False
    )
    retrieval_within_shuf_l = _retrieval_top1(
        mu_rho, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=False, shuffled_l_t=True
    )
    retrieval_cross_ep = _retrieval_top1(
        mu_rho, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=True
    )
    retrieval_cross_ep_shuf_l = _retrieval_top1(
        mu_rho, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=True, shuffled_l_t=True
    )
    # Conditional retrieval@1 (z_cond / mu_rho_cond)
    z_cond = out_prior.get("z_cond")
    mu_rho_cond = out_prior.get("mu_rho_cond")
    retrieval_within_cond = float("nan")
    retrieval_within_cond_shuf_l = float("nan")
    retrieval_cross_episode_cond = float("nan")
    retrieval_cross_episode_cond_shuf_l = float("nan")
    retrieval_within_cond_mu = float("nan")
    retrieval_within_cond_mu_shuf_l = float("nan")
    retrieval_same_task = float("nan")
    retrieval_same_task_shuf_l = float("nan")
    retrieval_same_task_valid_ratio = 0.0
    retrieval_same_instr = float("nan")
    retrieval_same_instr_shuf_l = float("nan")
    retrieval_same_instr_valid_ratio = 0.0
    if z_cond is not None:
        retrieval_within_cond = _retrieval_top1(
            z_cond, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=False
        )
        retrieval_within_cond_shuf_l = _retrieval_top1(
            z_cond, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=False, shuffled_l_t=True
        )
        retrieval_cross_episode_cond = _retrieval_top1(
            z_cond, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=True
        )
        retrieval_cross_episode_cond_shuf_l = _retrieval_top1(
            z_cond, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=True, shuffled_l_t=True
        )
    if mu_rho_cond is not None:
        retrieval_within_cond_mu = _retrieval_top1(
            mu_rho_cond, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=False
        )
        retrieval_within_cond_mu_shuf_l = _retrieval_top1(
            mu_rho_cond, l_t, text_proj, latent_proj=latent_proj, episode_id=episode_id, cross_episode_negatives=False, shuffled_l_t=True
        )
    retrieval_same_task, retrieval_same_task_valid_ratio = _retrieval_top1_grouped(
        mu_rho, l_t, text_proj, group_id=task_category_id, latent_proj=latent_proj, shuffled_l_t=False
    )
    retrieval_same_task_shuf_l, _ = _retrieval_top1_grouped(
        mu_rho, l_t, text_proj, group_id=task_category_id, latent_proj=latent_proj, shuffled_l_t=True
    )
    retrieval_same_instr, retrieval_same_instr_valid_ratio = _retrieval_top1_grouped(
        mu_rho, l_t, text_proj, group_id=instruction_id, latent_proj=latent_proj, shuffled_l_t=False
    )
    retrieval_same_instr_shuf_l, _ = _retrieval_top1_grouped(
        mu_rho, l_t, text_proj, group_id=instruction_id, latent_proj=latent_proj, shuffled_l_t=True
    )

    return {
        "batch_size": int(B),
        # KL
        "raw_kl": raw_kl,
        "below_ratio": below_ratio,
        # Z ablations (recon vs target future_delta)
        "recon_zero_z": _recon_mse(criterion, pred_zero, future_delta),
        "recon_z_mu_rho": _recon_mse(criterion, pred_mu, future_delta),
        "recon_prior_mu_path": _recon_mse(criterion, pred_prior_mu, future_delta),
        "recon_prior_sample": _recon_mse(criterion, pred_prior_sample, future_delta),
        "recon_post_mu": _recon_mse(criterion, pred_post_mu, future_delta),
        "recon_post_sample": _recon_mse(criterion, pred_post_sample, future_delta),
        "recon_post_shuf_future": _recon_mse(criterion, pred_post_shuf, future_delta),
        "posterior_gain": _recon_mse(criterion, pred_prior_mu, future_delta) - _recon_mse(criterion, pred_post_sample, future_delta),
        "posterior_future_gap": _recon_mse(criterion, pred_post_shuf, future_delta) - _recon_mse(criterion, pred_post_sample, future_delta),
        # Text shortcut
        "recon_text_shuffled": recon_text_shuffled,
        # Retrieval
        "retrieval_within": retrieval_within,
        "retrieval_within_shuf_l": retrieval_within_shuf_l,
        "retrieval_cross_episode": retrieval_cross_ep,
        "retrieval_cross_episode_shuf_l": retrieval_cross_ep_shuf_l,
        "retrieval_within_cond": retrieval_within_cond,
        "retrieval_within_cond_shuf_l": retrieval_within_cond_shuf_l,
        "retrieval_cross_episode_cond": retrieval_cross_episode_cond,
        "retrieval_cross_episode_cond_shuf_l": retrieval_cross_episode_cond_shuf_l,
        "retrieval_within_cond_mu": retrieval_within_cond_mu,
        "retrieval_within_cond_mu_shuf_l": retrieval_within_cond_mu_shuf_l,
        "retrieval_same_task": retrieval_same_task,
        "retrieval_same_task_shuf_l": retrieval_same_task_shuf_l,
        "retrieval_same_task_valid_ratio": retrieval_same_task_valid_ratio,
        "retrieval_same_instr": retrieval_same_instr,
        "retrieval_same_instr_shuf_l": retrieval_same_instr_shuf_l,
        "retrieval_same_instr_valid_ratio": retrieval_same_instr_valid_ratio,
    }


def _aggregate(report_batches: list[Dict[str, Any]]) -> Dict[str, Any]:
    if not report_batches:
        return {}

    keys = [k for k in report_batches[0].keys() if k not in {"batch_size"}]

    def mean(key: str) -> float:
        vals = [b[key] for b in report_batches if isinstance(b.get(key), (int, float))]
        return float(sum(vals) / max(1, len(vals))) if vals else float("nan")

    agg = {k: mean(k) for k in keys}
    # A few convenient deltas
    agg["z_use_gap_zero_minus_mu"] = agg["recon_zero_z"] - agg["recon_z_mu_rho"]
    agg["text_shuffle_delta"] = agg["recon_text_shuffled"] - agg["recon_prior_mu_path"]
    return agg


def main() -> None:
    p = argparse.ArgumentParser(description="Unified ablation eval for VLMSemanticLatent (v2)")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--siglip-model-path", type=str, default="")
    p.add_argument("--preprocessed-h5", type=str, default="/workspace/data/leverb_processed_120hz.h5")
    p.add_argument("--data-root", type=str, default="/data0/dataset/leverb_full")
    p.add_argument("--use-preprocessed-frames", type=lambda x: str(x).lower() in ["1", "true", "yes"], default=True)
    p.add_argument("--frames-root", type=str, default="/data0/dataset/leverb_full/images")
    p.add_argument("--anchor-h5-path", type=str, default="")
    p.add_argument("--future-horizon", type=int, default=10)
    p.add_argument("--future-stride", type=int, default=1)
    p.add_argument("--sample-fps", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--episodes-per-batch", type=int, default=8)
    p.add_argument("--num-batches", type=int, default=8)
    p.add_argument("--augment", type=lambda x: str(x).lower() in ["1", "true", "yes"], default=False)
    p.add_argument("--strong-augment", type=lambda x: str(x).lower() in ["1", "true", "yes"], default=False)
    p.add_argument("--modality-dropout-prob", type=float, default=0.0)
    p.add_argument("--exo-dropout-prob", type=float, default=0.0)
    p.add_argument("--kl-free-bits-per-dim", type=float, default=0.0)
    p.add_argument("--report-json", type=str, default="")
    p.add_argument("--post-sample-scale", type=float, default=None)
    p.add_argument("--posterior-deterministic", type=lambda x: str(x).lower() in ["1", "true", "yes"], default=False)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-variant", type=str, default="seven", choices=["six", "seven"])
    args = p.parse_args()

    global VLM
    global VLM_VARIANT
    VLM_VARIANT = args.model_variant
    VLM = _load_vlm_module(VLM_VARIANT)

    cfg = EvalConfig(
        device=args.device,
        ckpt=args.ckpt,
        siglip_model_path=args.siglip_model_path,
        preprocessed_h5=args.preprocessed_h5,
        data_root=args.data_root,
        use_preprocessed_frames=bool(args.use_preprocessed_frames),
        frames_root=args.frames_root,
        anchor_h5_path=args.anchor_h5_path,
        future_horizon=int(args.future_horizon),
        future_stride=int(args.future_stride),
        sample_fps=int(args.sample_fps),
        num_workers=int(args.num_workers),
        batch_size=int(args.batch_size),
        episodes_per_batch=int(args.episodes_per_batch),
        num_batches=int(args.num_batches),
        augment=bool(args.augment),
        strong_augment=bool(args.strong_augment),
        modality_dropout_prob=float(args.modality_dropout_prob),
        exo_dropout_prob=float(args.exo_dropout_prob),
        kl_free_bits_per_dim=float(args.kl_free_bits_per_dim),
        report_json=args.report_json,
        post_sample_scale=args.post_sample_scale,
        posterior_deterministic=bool(args.posterior_deterministic),
        seed=int(args.seed),
    )

    _seed_all(cfg.seed)

    defaults = {a.dest: a.default for a in p._actions if a.dest and a.dest != "help"}
    ckpt_state = None
    ckpt_config: Dict[str, Any] = {}
    if cfg.ckpt:
        ckpt_state, ckpt_config = _load_ckpt_state_and_config(cfg.ckpt, device="cpu")
        cfg = _merge_cfg_with_ckpt(cfg, ckpt_config, defaults)

    dl, vision, text = _build_dataloader(cfg)
    model, criterion = _build_model_and_criterion(cfg, vision, text, ckpt_state=ckpt_state, ckpt_config=ckpt_config)

    report: Dict[str, Any] = {"config": asdict(cfg), "batches": [], "aggregate": {}}

    n = 0
    for batch in dl:
        metrics = _eval_one_batch(model, criterion, batch, device=cfg.device, posterior_deterministic=bool(cfg.posterior_deterministic))
        report["batches"].append(metrics)
        n += 1
        if n >= cfg.num_batches:
            break

    report["aggregate"] = _aggregate(report["batches"])

    print(json.dumps(report["aggregate"], indent=2, ensure_ascii=False))
    if cfg.report_json:
        outp = Path(cfg.report_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ wrote report: {outp}")


if __name__ == "__main__":
    main()
