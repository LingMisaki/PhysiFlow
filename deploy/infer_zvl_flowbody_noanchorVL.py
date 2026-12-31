#!/usr/bin/env python3
"""
LeVERB/原始图像 z_vl 推理脚本（支持单双视角）
------------------------------------------------
- LeVERB：从 data_root/leverb_full_frames.h5 读取 fpv/tpv 预处理帧
- 原始图像：支持单张或序列目录输入
- 文本：指令文本或预处理 H5 中的 text_instruction
- SigLiP：/workspace/models/siglip-base-patch16-224

用法示例：
    python infer_zvl_flowbody_noanchorVL.py \\
        --ckpt /path/to/best_stage2.pth \\
        --batch-size 8 --max-batches 2

    # 原始图像（单张，单视角）
    python infer_zvl_flowbody_noanchorVL.py \\
        --image-ego /path/to/fpv.png --text "open the drawer" --view fpv

    # 原始图像（序列，10Hz 推理）
    python infer_zvl_flowbody_noanchorVL.py \\
        --image-ego-dir /path/to/fpv_frames \\
        --image-exo-dir /path/to/tpv_frames \\
        --text "open the drawer" --view both --input-fps 30 --infer-fps 10

导出 API：
    - load_vlm_model(...) -> (vlm_model, tokenizer)
    - build_leverb_loader(...) -> DataLoader
    - infer_zvl_batches(...) -> 生成器，逐批返回 z_vl 和元信息
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np

try:
    import torchvision.transforms as T
except Exception:  # pragma: no cover - 用户环境缺少 torchvision 时触发
    T = None
try:
    from PIL import Image
except Exception:  # pragma: no cover - 用户环境缺少 Pillow 时触发
    Image = None

# FLOWBODY_ROOT = Path(__file__).resolve().parent
# PROJECT_ROOT = FLOWBODY_ROOT.parent
# TRAINING_ROOT = PROJECT_ROOT / "multi_layer_control" / "offline_training"
# TEXT_ROOT = TRAINING_ROOT / "vlm_semantic_latent_seven_text"
# for p in (FLOWBODY_ROOT, PROJECT_ROOT, TRAINING_ROOT, TEXT_ROOT):
#     if str(p) not in sys.path:
#         sys.path.append(str(p))
sys.path.append("/home/lingmisaki/Workspace/unitree_sim_isaaclab/leverb_fast_slow/multi_layer_control/offline_training")
from vlm_semantic_latent_seven_text.vlm_semantic_latent_six_data import LeverbFullVLMDataset
from vlm_semantic_latent_seven_text.vlm_semantic_latent_six_model import VLMSemanticLatentModel
from vlm_semantic_latent_seven_text.vlm_semantic_latent_six_utils import (
    apply_lora_to_siglip_text_top_layers,
    apply_lora_to_siglip_vision_top_layers,
    load_siglip_models,
)
from vlm_semantic_latent_seven_text.common_config import VLMSemanticConfig


def build_leverb_transform(image_size: int = 224, resize_size: int = 234):
    """LeVERB 预处理：Resize → CenterCrop → Normalize(ImageNet)。"""
    if T is None:
        raise ImportError("需要安装 torchvision 才能进行图像预处理")
    return T.Compose(
        [
            T.Resize((resize_size, resize_size)),
            T.CenterCrop((image_size, image_size)),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_flowbody_transform(image_size: int = 224):
    """原始图像预处理：Resize → ToTensor → Normalize(ImageNet)。"""
    if T is None:
        raise ImportError("需要安装 torchvision 才能进行图像预处理")
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),  # PIL/ndarray -> float32, [0,1]
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class IndexedDataset(Dataset):
    """给样本补充 index 与 LeVERB 采样元信息，便于对齐 episode。"""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        sample = self.dataset[idx]
        if "sample_index" not in sample:
            sample["sample_index"] = torch.tensor(idx, dtype=torch.long)
        raw_samples = getattr(self.dataset, "samples", None)
        if raw_samples and "frame_index" not in sample:
            raw = raw_samples[idx]
            if len(raw) >= 6:
                sample["frame_index"] = torch.tensor(raw[2], dtype=torch.long)
                sample["step"] = torch.tensor(raw[5], dtype=torch.long)
        return sample


def _merge_config(default_cfg: VLMSemanticConfig, ckpt_cfg: dict | None) -> dict:
    merged = dict(vars(default_cfg))
    if ckpt_cfg:
        merged.update(ckpt_cfg)
    return merged


def _model_kwargs_from_config(cfg: dict, horizon: int | None) -> dict:
    sig = inspect.signature(VLMSemanticLatentModel.__init__)
    kwargs = {}

    def _maybe_add(param_name: str, key: str, cast):
        if param_name in sig.parameters and key in cfg and cfg[key] is not None:
            kwargs[param_name] = cast(cfg[key])

    _maybe_add("fusion_layers", "fusion_layers", int)
    _maybe_add("fusion_heads", "fusion_heads", int)
    _maybe_add("latent_dim", "latent_dim", int)
    _maybe_add("anchor_dim", "anchor_dim", int)
    _maybe_add("anchor_embed_dim", "anchor_embed_dim", int)
    _maybe_add("anchor_embed_dropout", "anchor_embed_dropout", float)
    _maybe_add("state_head_hidden_dim", "state_head_hidden_dim", int)
    _maybe_add("future_encoder_hidden_dim", "future_encoder_hidden_dim", int)
    _maybe_add("future_encoder_layers", "future_encoder_layers", int)
    _maybe_add("future_encoder_heads", "future_encoder_heads", int)
    _maybe_add("motion_decoder_layers", "motion_decoder_layers", int)
    _maybe_add("sigma_rho_max", "sigma_rho_max", float)
    _maybe_add("sigma_E_max", "sigma_E_max", float)
    _maybe_add("prior_sample_scale", "prior_sample_scale", float)
    _maybe_add("post_sample_scale", "post_sample_scale", float)
    _maybe_add("mu_fusion_init", "mu_fusion_init", float)
    if horizon is not None and "horizon" in sig.parameters:
        kwargs["horizon"] = int(horizon)
    anchor_scale = cfg.get("anchor_token_scale_end", cfg.get("anchor_token_scale_start"))
    if anchor_scale is not None and "anchor_token_scale" in sig.parameters:
        kwargs["anchor_token_scale"] = float(anchor_scale)
    return kwargs


def _tokenize_text(tokenizer, text: str, device: str | torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    token_out = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    text_tokens = token_out["input_ids"].to(device)
    text_attn_mask = token_out.get("attention_mask")
    if text_attn_mask is not None:
        text_attn_mask = text_attn_mask.to(device)
    return text_tokens, text_attn_mask


def _load_image(path: Path, transform) -> torch.Tensor:
    if Image is None:
        raise ImportError("需要安装 Pillow 才能读取原始图像")
    if not path.exists():
        raise FileNotFoundError(f"未找到图像: {path}")
    img = Image.open(path).convert("RGB")
    return transform(img)


def _collect_image_paths(root: Path) -> List[Path]:
    if not root.exists():
        raise FileNotFoundError(f"未找到目录: {root}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = [p for p in sorted(root.iterdir()) if p.suffix.lower() in exts]
    if not paths:
        raise FileNotFoundError(f"{root} 下未找到图像文件")
    return paths


def _select_indices(
    total: int,
    input_fps: float,
    infer_fps: float,
    max_frames: int = 0,
) -> List[int]:
    if total <= 0:
        return []
    stride = 1
    if infer_fps and infer_fps > 0:
        if input_fps <= 0:
            raise ValueError("input_fps 必须为正")
        stride = max(1, int(round(float(input_fps) / float(infer_fps))))
    indices = list(range(0, total, stride))
    if max_frames and max_frames > 0:
        indices = indices[: int(max_frames)]
    return indices


def _apply_view_selection(
    img_ego: torch.Tensor,
    img_exo: Optional[torch.Tensor],
    view_confidence: Optional[torch.Tensor],
    view: str,
    strict_both: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if view == "fpv":
        return img_ego, None, None
    if view == "tpv":
        if img_exo is not None:
            return img_exo, None, None
        return img_ego, None, None
    if img_exo is None and strict_both:
        raise ValueError("view=both 需要提供双视角图像")
    return img_ego, img_exo, view_confidence


def _init_raw_h5_writer(
    output_h5: Path,
    total_len: int,
    latent_dim: int,
    has_z_vl: bool,
    with_tag: bool = True,
) -> dict:
    h5f = h5py.File(output_h5, "w")
    h5_datasets = {
        "z_cond": h5f.create_dataset("z_cond", shape=(total_len, latent_dim), dtype="float32"),
    }
    if has_z_vl:
        h5_datasets["z_vl"] = h5f.create_dataset("z_vl", shape=(total_len, latent_dim), dtype="float32")
    if with_tag:
        str_dt = h5py.string_dtype(encoding="utf-8")
        h5_datasets["tag"] = h5f.create_dataset("tag", shape=(total_len,), dtype=str_dt)
    return {"h5f": h5f, "h5_datasets": h5_datasets, "cursor": 0}


def load_vlm_model(
    ckpt_path: Path,
    device: str | torch.device | None = None,
    horizon: int | None = None,
    siglip_path: str | Path | None = None,
    return_config: bool = False,
):
    """
    加载 SigLiP 编码器与 VLM 语义 latent 模型权重。

    Returns:
        vlm_model (eval模式, 参数冻结), tokenizer
    """
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到模型权重: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_cfg = state.get("config", {}) if isinstance(state, dict) else {}
    cfg = _merge_config(VLMSemanticConfig(), ckpt_cfg)
    if horizon is None:
        horizon = cfg.get("future_horizon_stage2") or cfg.get("future_horizon_stage1") or 10
    if horizon is not None:
        horizon = int(horizon)
    if siglip_path is None:
        siglip_path = cfg.get("siglip_path")
    import pdb
    pdb.set_trace()
    vision_model, text_model, tokenizer = load_siglip_models(
        model_path=str(siglip_path) if siglip_path else None
    )
    import pdb
    pdb.set_trace()
    from torchinfo import summary
    vision_model = vision_model.to(device)
    import pdb
    pdb.set_trace()
    text_model = text_model.to(device)
    # 按 ckpt 配置恢复 LoRA（与训练一致）
    if cfg.get("lora_stage2"):
        apply_lora_to_siglip_vision_top_layers(
            vision_model,
            num_layers=int(cfg.get("lora_num_layers", 3)),
            r=int(cfg.get("lora_rank", 8)),
            alpha=int(cfg.get("lora_alpha", 16)),
            target_mode=cfg.get("lora_target_mode", "attn_mlp"),
        )
    if cfg.get("text_lora_stage2"):
        apply_lora_to_siglip_text_top_layers(
            text_model,
            num_layers=int(cfg.get("text_lora_num_layers", cfg.get("lora_num_layers", 3))),
            r=int(cfg.get("text_lora_rank", cfg.get("lora_rank", 8))),
            alpha=int(cfg.get("text_lora_alpha", cfg.get("lora_alpha", 16))),
            target_mode=cfg.get("text_lora_target_mode", cfg.get("lora_target_mode", "attn_mlp")),
        )
    model_kwargs = _model_kwargs_from_config(cfg, horizon)
    import pdb
    pdb.set_trace()
    vlm_model = VLMSemanticLatentModel(vision_model, text_model, **model_kwargs).to(device)
    import pdb
    pdb.set_trace()
    model_state = None
    if isinstance(state, dict):
        model_state = state.get("model_state_dict") or state.get("state_dict")
        if model_state is None and all(isinstance(k, str) for k in state.keys()):
            model_state = state
    else:
        model_state = state
    if model_state is None:
        raise KeyError("checkpoint missing model_state_dict/state_dict")
    import pdb
    pdb.set_trace()
    vlm_model.load_state_dict(model_state, strict=False)
    import pdb
    pdb.set_trace()
    if "anchor_token_scale_end" in cfg and hasattr(vlm_model, "anchor_token_scale"):
        vlm_model.anchor_token_scale = float(cfg["anchor_token_scale_end"])
    vlm_model.eval()
    for p in vlm_model.parameters():
        p.requires_grad = False

    if return_config:
        return vlm_model, tokenizer, cfg
    return vlm_model, tokenizer


def build_leverb_loader(
    preprocessed_h5: Path,
    data_root: Path,
    tokenizer,
    batch_size: int = 8,
    num_workers: int = 4,
    frames_root: Path | None = None,
    sample_fps: int = 50,
    video_fps: float = 30.0,
    future_horizon: int = 10,
    future_stride: int = 1,
):
    """构建基于 LeverbFullVLMDataset 的 DataLoader（与训练一致，双视角帧来自 leverb_full_frames.h5）。"""
    transform = build_leverb_transform()
    dataset = LeverbFullVLMDataset(
        h5_path=preprocessed_h5,
        data_root=data_root,
        tokenizer=tokenizer,
        transform=transform,
        augment=False,
        use_preprocessed_frames=True,
        frames_root=frames_root,
        video_fps=video_fps,
        future_horizon=future_horizon,
        future_stride=future_stride,
        modality_dropout_prob=0.0,
        exo_dropout_prob=0.0,
        strong_augment=False,
        sample_fps=sample_fps,
    )
    dataset = IndexedDataset(dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


def _apply_text_condition(model: VLMSemanticLatentModel, z: torch.Tensor, l_t: torch.Tensor) -> torch.Tensor:
    """与训练一致的文本 FiLM 调制。"""
    cond = model.text_cond_mlp(l_t)
    scale, shift = cond.chunk(2, dim=-1)
    text_scale = float(getattr(model, "text_cond_scale", 1.0))
    scale = torch.tanh(scale) * (0.25 * text_scale)
    shift = shift * (0.1 * text_scale)
    return z * (1.0 + scale) + shift


def infer_zvl_batches(
    vlm_model: VLMSemanticLatentModel,
    loader: DataLoader,
    device: str | torch.device,
    deterministic: bool = True,
    view: str = "both",
) -> Iterator[Dict[str, torch.Tensor]]:
    """
    逐批次推理 z_cond（文本调制后的 latent），返回包含 z 以及必要元信息的字典生成器。
    """
    vlm_model.eval()
    with torch.no_grad():
        for batch in loader:
            img_ego = batch["img_ego"].to(device, non_blocking=True)
            img_exo = batch.get("img_exo")
            if img_exo is not None:
                img_exo = img_exo.to(device, non_blocking=True)
            text_tokens = batch["text_tokens"].to(device, non_blocking=True)
            text_mask = batch.get("text_attn_mask")
            if text_mask is not None:
                text_mask = text_mask.to(device, non_blocking=True)
            view_confidence = batch.get("view_confidence")
            if view_confidence is not None:
                view_confidence = view_confidence.to(device, non_blocking=True)

            img_ego, img_exo, view_confidence = _apply_view_selection(
                img_ego, img_exo, view_confidence, view
            )

            # 复制训练推理逻辑：prior 路径 + 文本调制（无 current_anchor 输入）
            outs = vlm_model(
                img_ego=img_ego,
                img_exo=img_exo,
                text_tokens=text_tokens,
                future_anchor_delta=None,
                view_confidence=view_confidence,
                text_attn_mask=text_mask,
                use_posterior=False,
            )
            if deterministic:
                z_cond = _apply_text_condition(vlm_model, outs["mu_rho"], outs["l_t"])
            else:
                z_cond = outs["z_cond"]

            out = {"z_cond": z_cond.detach().cpu()}
            if "z_vl" in outs:
                out["z_vl"] = outs["z_vl"].detach().cpu()
            for key in (
                "frame_index",
                "timestamp",
                "episode_id",
                "seq_name",
                "task_category",
                "step",
                "sample_index",
                "view_confidence",
            ):
                if key in batch:
                    out[key] = batch[key]
            yield out


def _parse_args():
    parser = argparse.ArgumentParser(description="LeVERB/原始图像 → z_vl 推理（支持单双视角）")
    parser.add_argument(
        "--preprocessed-h5",
        type=Path,
        default=Path("/data0/dataset/leverb_full/leverb_50hz_relrot.h5"),
        help="LeVERB 预处理 H5（包含 text_instruction / anchor38 等）",
    )
    parser.add_argument("--data-root", type=Path, default=Path("/data0/dataset/leverb_full"), help="LeVERB 数据根目录（包含 leverb_full_frames.h5）")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("/workspace/models/vlm_semantic_latent_v5_full_4_noanchor_50hz/base/vlm_semantic_latent_full.pth"),
        help="z_vl 模型权重路径",
    )
    parser.add_argument(
        "--siglip-path",
        type=Path,
        default=Path("/workspace/models/siglip-base-patch16-224"),
        help="SigLiP 模型路径（不填则用 ckpt/config 默认）",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--view", type=str, default="both", choices=["fpv", "tpv", "both"], help="视角选择")
    parser.add_argument("--text", type=str, default="", help="原始图像模式下的指令文本")
    parser.add_argument("--image-ego", type=Path, default=None, help="原始图像：第一视角图像路径")
    parser.add_argument("--image-exo", type=Path, default=None, help="原始图像：第三视角图像路径")
    parser.add_argument("--image-ego-dir", type=Path, default=None, help="原始图像序列：第一视角目录")
    parser.add_argument("--image-exo-dir", type=Path, default=None, help="原始图像序列：第三视角目录")
    parser.add_argument("--input-fps", type=float, default=30.0, help="原始图像序列帧率")
    parser.add_argument("--infer-fps", type=float, default=0.0, help="原始图像推理频率（0 表示不降采样）")
    parser.add_argument("--max-frames", type=int, default=0, help="原始图像序列最大帧数")
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--sample-fps", type=int, default=50)
    parser.add_argument("--future-horizon", type=int, default=10)
    parser.add_argument("--future-stride", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0, help="0 表示全量")
    parser.add_argument("--deterministic", action="store_true", help="使用 μ_ρ 作为 z_vl（不采样）")
    parser.add_argument(
        "--output-h5",
        type=Path,
        default=None,
        help="可选：将 z_vl 及元信息写入 H5（按 sample_index 对齐；无 sample_index 时按读取顺序写入）",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    default_cfg = VLMSemanticConfig()

    vlm_model, tokenizer, ckpt_cfg = load_vlm_model(
        args.ckpt, device=device, horizon=args.future_horizon, siglip_path=args.siglip_path, return_config=True
    )

    use_raw_images = args.image_ego is not None or args.image_ego_dir is not None
    if use_raw_images:
        if not args.text:
            raise ValueError("原始图像模式需要提供 --text 指令")
        if args.image_ego is not None and args.image_ego_dir is not None:
            raise ValueError("--image-ego 与 --image-ego-dir 不能同时使用")
        if args.image_exo_dir is not None and args.image_ego_dir is None:
            raise ValueError("--image-exo-dir 需要与 --image-ego-dir 一起使用")

        transform = build_flowbody_transform()
        text_tokens, text_mask = _tokenize_text(tokenizer, args.text, device)
        writer_state = None

        def _run_once(img_ego: torch.Tensor, img_exo: Optional[torch.Tensor], tag: str) -> None:
            nonlocal writer_state
            img_ego, img_exo, view_confidence = _apply_view_selection(
                img_ego, img_exo, None, args.view, strict_both=True
            )
            outs = vlm_model(
                img_ego=img_ego,
                img_exo=img_exo,
                text_tokens=text_tokens,
                future_anchor_delta=None,
                view_confidence=view_confidence,
                text_attn_mask=text_mask,
                use_posterior=False,
            )
            if args.deterministic:
                z_cond = _apply_text_condition(vlm_model, outs["mu_rho"], outs["l_t"])
            else:
                z_cond = outs["z_cond"]
            z_cond_np = z_cond.detach().cpu().numpy().astype(np.float32)
            print(f"[{tag}] z_cond {tuple(z_cond_np.shape)} {z_cond_np[0].tolist()}")

            if args.output_h5:
                if writer_state is None:
                    latent_dim = int(z_cond_np.shape[-1])
                    has_z_vl = "z_vl" in outs
                    writer_state = _init_raw_h5_writer(
                        args.output_h5, raw_total, latent_dim, has_z_vl, with_tag=True
                    )
                h5_datasets = writer_state["h5_datasets"]
                pos = int(writer_state["cursor"])
                h5_datasets["z_cond"][pos] = z_cond_np[0]
                if "z_vl" in outs and "z_vl" in h5_datasets:
                    z_vl_np = outs["z_vl"].detach().cpu().numpy().astype(np.float32)
                    h5_datasets["z_vl"][pos] = z_vl_np[0]
                if "tag" in h5_datasets:
                    h5_datasets["tag"][pos] = tag
                writer_state["cursor"] = pos + 1

        if args.image_ego_dir is not None:
            ego_paths = _collect_image_paths(args.image_ego_dir)
            exo_paths = _collect_image_paths(args.image_exo_dir) if args.image_exo_dir else None
            if exo_paths is not None and len(exo_paths) != len(ego_paths):
                raise ValueError("image-ego-dir 与 image-exo-dir 图片数量不一致")
            indices = _select_indices(
                total=len(ego_paths),
                input_fps=float(args.input_fps),
                infer_fps=float(args.infer_fps),
                max_frames=int(args.max_frames),
            )
            raw_total = len(indices)
            for i in indices:
                img_ego = _load_image(ego_paths[i], transform).unsqueeze(0).to(device)
                img_exo = None
                tag = f"{i}:{ego_paths[i].name}"
                if exo_paths is not None:
                    img_exo = _load_image(exo_paths[i], transform).unsqueeze(0).to(device)
                    tag = f"{i}:{ego_paths[i].name}|{exo_paths[i].name}"
                _run_once(img_ego, img_exo, tag)
        else:
            raw_total = 1
            img_ego = _load_image(args.image_ego, transform).unsqueeze(0).to(device)
            img_exo = None
            if args.image_exo is not None:
                img_exo = _load_image(args.image_exo, transform).unsqueeze(0).to(device)
            _run_once(img_ego, img_exo, "single")
        if writer_state is not None:
            writer_state["h5f"].close()
            print(f"✅ z_vl 已写入 {args.output_h5}")
        return
    model_horizon = getattr(getattr(vlm_model, "motion_decoder", None), "horizon", None)
    future_horizon = (
        args.future_horizon
        or model_horizon
        or ckpt_cfg.get("future_horizon_stage2")
        or ckpt_cfg.get("future_horizon_stage1")
        or default_cfg.future_horizon_stage2
        or 10
    )
    video_fps = args.video_fps or ckpt_cfg.get("video_fps") or default_cfg.video_fps or 30.0
    sample_fps = args.sample_fps or ckpt_cfg.get("vlm_sample_fps") or default_cfg.vlm_sample_fps or 10
    future_stride = args.future_stride or ckpt_cfg.get("future_stride") or default_cfg.future_stride or 1
    data_root = Path(args.data_root or ckpt_cfg.get("data_root") or default_cfg.data_root)
    preprocessed_h5 = Path(args.preprocessed_h5 or ckpt_cfg.get("preprocessed_h5") or default_cfg.preprocessed_h5)

    loader = build_leverb_loader(
        preprocessed_h5=preprocessed_h5,
        data_root=data_root,
        frames_root=None,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sample_fps=sample_fps,
        video_fps=video_fps,
        future_horizon=future_horizon,
        future_stride=future_stride,
    )

    def _first(val):
        if isinstance(val, (list, tuple)):
            return val[0] if val else None
        if torch.is_tensor(val):
            return val[0].item() if val.numel() > 0 else None
        return val

    for idx, out in enumerate(
        infer_zvl_batches(
            vlm_model,
            loader,
            device=device,
            deterministic=args.deterministic,
            view=args.view,
        )
    ):
        z = out["z_cond"]
        seq = _first(out.get("seq_name"))
        ep = _first(out.get("episode_id"))
        step = _first(out.get("step"))
        frame = _first(out.get("frame_index"))
        print(
            f"[{idx}] z_cond {tuple(z.shape)} | seq={seq} ep={ep} step={step} frame={frame}"
        )
        if args.output_h5:
            if idx == 0:
                total_len = len(loader.dataset)
                latent_dim = z.shape[-1]
                h5f = h5py.File(args.output_h5, "w")
                h5_datasets = {
                    "z_cond": h5f.create_dataset("z_cond", shape=(total_len, latent_dim), dtype="float32"),
                }
                str_dt = h5py.string_dtype(encoding="utf-8")
                if "seq_name" in out:
                    h5_datasets["seq_name"] = h5f.create_dataset("seq_name", shape=(total_len,), dtype=str_dt)
                if "task_category" in out:
                    h5_datasets["task_category"] = h5f.create_dataset("task_category", shape=(total_len,), dtype=str_dt)
                for key, dtype in [
                    ("episode_id", "int64"),
                    ("frame_index", "int64"),
                    ("step", "int64"),
                    ("timestamp", "float32"),
                ]:
                    if key in out:
                        h5_datasets[key] = h5f.create_dataset(key, shape=(total_len,), dtype=dtype)
                writer_state = {"h5f": h5f, "h5_datasets": h5_datasets, "cursor": 0}

            h5f = writer_state["h5f"]
            h5_datasets = writer_state["h5_datasets"]
            positions = out.get("sample_index")
            if positions is not None:
                pos = positions.cpu().numpy().astype(np.int64)
            else:
                start = writer_state["cursor"]
                pos = np.arange(start, start + z.shape[0], dtype=np.int64)
                writer_state["cursor"] = int(pos[-1]) + 1
            h5_datasets["z_cond"][pos] = z.cpu().numpy().astype(np.float32)
            if "seq_name" in h5_datasets and "seq_name" in out:
                h5_datasets["seq_name"][pos] = np.array(out["seq_name"])
            if "task_category" in h5_datasets and "task_category" in out:
                h5_datasets["task_category"][pos] = np.array(out["task_category"])
            for key in ("episode_id", "frame_index", "step", "timestamp"):
                if key in h5_datasets and key in out:
                    h5_datasets[key][pos] = np.array(out[key])

        if args.max_batches and idx + 1 >= args.max_batches:
            break

    if args.output_h5 and "writer_state" in locals():
        writer_state["h5f"].close()
        print(f"✅ z_vl 已写入 {args.output_h5}")


if __name__ == "__main__":
    main()
