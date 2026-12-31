
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from vlm_semantic_latent_six_loss import LoRALinear


def _init_logger() -> logging.Logger:
    logger = logging.getLogger("vlm_semantic_latent_six")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        handler.flush = lambda: sys.stdout.flush()
        logger.addHandler(handler)
    return logger


logger = _init_logger()


def init_torch_sharing_strategy() -> None:
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass


def validate_config(config: Dict[str, Any]) -> None:
    required = [
        "save_dir",
        "data_root",
        "preprocessed_h5",
        "batch_size",
        "num_workers",
        "num_epochs_stage1",
        "num_epochs_stage2",
        "lr_stage1",
        "lr_stage2",
        "future_horizon_stage1",
        "future_horizon_stage2",
        "future_stride",
        "vlm_sample_fps",
    ]
    missing = [k for k in required if k not in config or config[k] is None]
    if missing:
        raise ValueError(f"配置缺失必填字段: {missing}")
    if config.get("use_preprocessed_frames", False) and not config.get("frames_root"):
        raise ValueError("use_preprocessed_frames=True 时必须提供 frames_root")
    for k in ("batch_size", "num_workers", "num_epochs_stage1"):
        if int(config.get(k, 0)) <= 0:
            raise ValueError(f"{k} 必须为正数")
    num_epochs_stage2 = int(config.get("num_epochs_stage2", 0))
    if num_epochs_stage2 < 0:
        raise ValueError("num_epochs_stage2 必须为非负数")
    for k in ("future_horizon_stage1", "future_horizon_stage2", "future_stride", "vlm_sample_fps"):
        if int(config.get(k, 0)) <= 0:
            raise ValueError(f"{k} 必须为正数")
    if config.get("use_recon_time_weights", False):
        for k in ("recon_time_weights_stage1", "recon_time_weights_stage2"):
            weights = config.get(k)
            if not isinstance(weights, (list, tuple)) or len(weights) == 0:
                raise ValueError(f"{k} 不能为空列表")


def load_siglip_models(model_path=None):
    try:
        from transformers import SiglipVisionModel, SiglipTextModel, AutoTokenizer
    except Exception as e:
        raise RuntimeError(f"加载 SigLiP 模型需要 transformers>=4.37，错误：{e}")

    if model_path is None:
        model_path = os.environ.get("SIGLIP_MODEL_PATH")

    if model_path is None:
        default_path = "/workspace/models/siglip-base-patch16-224"
        if os.path.exists(default_path):
            model_path = default_path
        else:
            model_path = str(Path(__file__).resolve().parents[2] / "siglip-base-patch16-224")

    model_path = str(model_path)

    if os.path.exists(model_path):
        logger.info(f"正在从本地加载SigLiP模型: {model_path}")
        vision = SiglipVisionModel.from_pretrained(model_path, local_files_only=True)
        text = SiglipTextModel.from_pretrained(model_path, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        logger.info("✅ SigLiP模型从本地加载完成")
        return vision, text, tokenizer
    logger.warning(f"本地SigLiP路径不存在: {model_path}，尝试从远程仓库加载...")
    repo_id = "google/siglip-base-patch16-224"
    vision = SiglipVisionModel.from_pretrained(repo_id)
    text = SiglipTextModel.from_pretrained(repo_id)
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    logger.info("✅ SigLiP模型从远程仓库加载完成")
    return vision, text, tokenizer


def apply_lora_to_siglip_vision_top_layers(
    vision_encoder,
    num_layers: int = 3,
    r: int = 8,
    alpha: int = 16,
    target_mode: str = "attn_mlp",
):
    def _get_layers(enc):
        if hasattr(enc, "encoder") and hasattr(enc.encoder, "layers"):
            return enc.encoder.layers
        for attr in ("vision_model", "text_model", "model"):
            sub = getattr(enc, attr, None)
            if sub is not None and hasattr(sub, "encoder") and hasattr(sub.encoder, "layers"):
                return sub.encoder.layers
        return None

    layers = _get_layers(vision_encoder)
    if layers is None:
        logger.warning("未找到 SigLiP 视觉编码器层，LoRA 未应用")
        return 0
    target_layers = list(layers)[-int(num_layers):]

    replaced = 0
    target_names = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}

    def _convert(module: nn.Module):
        nonlocal replaced
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                if target_mode != "all" and name not in target_names:
                    continue
                lora = LoRALinear(child, r=r, alpha=alpha)
                setattr(module, name, lora)
                replaced += 1
            else:
                _convert(child)

    for lyr in target_layers:
        _convert(lyr)

    logger.info(
        f"已在 SigLiP 顶层应用 LoRA：层数={len(target_layers)}, 线性层替换数={replaced}, r={r}, alpha={alpha}, mode={target_mode}"
    )
    return replaced




def apply_lora_to_siglip_text_top_layers(
    text_encoder,
    num_layers: int = 3,
    r: int = 8,
    alpha: int = 16,
    target_mode: str = "attn_mlp",
):
    def _get_layers(enc):
        if hasattr(enc, "encoder") and hasattr(enc.encoder, "layers"):
            return enc.encoder.layers
        for attr in ("vision_model", "text_model", "model"):
            sub = getattr(enc, attr, None)
            if sub is not None and hasattr(sub, "encoder") and hasattr(sub.encoder, "layers"):
                return sub.encoder.layers
        return None

    layers = _get_layers(text_encoder)
    if layers is None:
        logger.warning("未找到 SigLiP 文本编码器层，LoRA 未应用")
        return 0
    target_layers = list(layers)[-int(num_layers):]

    replaced = 0
    target_names = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}

    def _convert(module: nn.Module):
        nonlocal replaced
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                if target_mode != "all" and name not in target_names:
                    continue
                lora = LoRALinear(child, r=r, alpha=alpha)
                setattr(module, name, lora)
                replaced += 1
            else:
                _convert(child)

    for lyr in target_layers:
        _convert(lyr)

    logger.info(
        f"已在 SigLiP 文本顶层应用 LoRA：层数={len(target_layers)}, 线性层替换数={replaced}, r={r}, alpha={alpha}, mode={target_mode}"
    )
    return replaced
