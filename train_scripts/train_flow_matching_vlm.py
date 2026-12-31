#!/usr/bin/env python3
"""
FlowBody 流匹配训练脚本
----------------------
10Hz 视觉+文本 → 冻结 VLM 得到 z_vl → 条件流匹配网络生成 5 帧 (50Hz) action 序列。

数据：
    - 使用 flowbody_action_frame_dataset.FlowBodyActionFrameDataset 读取 50Hz 动作与对齐视频帧
    - 通过 stride=5 将 50Hz 切分为 10Hz 的时间步，每步目标是未来 5 帧的动作

模型：
    - VLM 语义 latent 来自预训练权重 (冻结)，路径由 --vlm-ckpt 指定
    - Flow matching 网络输入 (x_t, t, z_vl)，输出向量场 v 以拟合 x1-x0

日志：
    - 使用 TensorBoard 记录 step loss / epoch loss
    - 每隔 --save-every 轮保存一次 flow 匹配模型权重
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from dataset.flowbody_action_frame_dataset import FlowBodyActionFrameDataset
from config.dataset_path import FLOWBODY_H5, FLOWBODY_FRAMES_H5, DEFAULT_FRAME_FPS

logger = logging.getLogger(__name__)


# =============================
# VLM 加载与预处理
# =============================


def _load_vlm_module():
    """
    动态加载离线 VLM 定义，兼容文件名有/无空格的版本。
    """
    base = Path(__file__).resolve().parent / "leverb_fast_slow" / "multi_layer_control" / "offline_training"
    candidates = ["vlm_semantic_latent_three.py", "vlm_semantic_latent three.py"]
    for name in candidates:
        src = base / name
        if src.exists():
            spec = importlib.util.spec_from_file_location("vlm_semantic_latent_three", src)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[attr-defined]
            return mod
    raise FileNotFoundError(f"未找到 VLM 定义文件，尝试路径: {candidates}")


def _normalize_hw(value, fallback: Tuple[int, int]) -> Tuple[int, int]:
    if value is None:
        return fallback
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    size = int(value)
    return size, size


@dataclass
class FrozenVLM:
    latent_dim: int
    runner: Any
    model: Optional[torch.nn.Module] = None
    tokenizer: Optional[Any] = None
    image_transform: Optional[T.Compose] = None
    max_context_length: int = 0


def load_frozen_vlm(ckpt_path: str, device: torch.device, use_runner: bool = True) -> FrozenVLM:
    """
    加载预训练好的 VLM 语义 latent 模型，冻结参数并返回 tokenizer 与图像预处理。
    """
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg: Dict = state.get("config", {}) or {}

    latent_dim = int(cfg.get("latent_dim", 256))
    horizon = int(cfg.get("future_horizon", cfg.get("future_horizon_stage2", 10)))

    if use_runner:
        from leverb_fast_slow.multi_layer_control.vlm_slow_brain.vlm_slow_brain_easy import (
            VLMSlowBrainEasy,
            VLMRunConfig,
        )

        runner_cfg = VLMRunConfig(vlm_model_path=ckpt_path, tokenizer_path="/data/FlowBody/models/siglip-base-patch16-224", device=str(device))
        runner = VLMSlowBrainEasy(runner_cfg)
        logger.info(
            f"✅ VLMSlowBrainEasy 已加载 ({ckpt_path}), latent_dim={latent_dim}, horizon={horizon}"
        )
        return FrozenVLM(latent_dim=latent_dim, runner=runner)

    # 兼容路径：直接加载 VLMSemanticLatentModel 以支持批量 inference_sample
    vlm_mod = _load_vlm_module()
    VLMSemanticLatentModel = vlm_mod.VLMSemanticLatentModel
    load_siglip_models = vlm_mod.load_siglip_models

    siglip_path = "/data/FlowBody/models/siglip-base-patch16-224"
    vision, text, tokenizer = load_siglip_models(model_path=siglip_path)

    model = VLMSemanticLatentModel(vision, text, horizon=horizon, latent_dim=latent_dim)
    model_state = state.get("model_state_dict", state)
    model.load_state_dict(model_state, strict=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    resize = cfg.get("image_resize", cfg.get("img_resize", 234))
    crop = cfg.get("image_crop", cfg.get("img_crop", 224))
    mean = cfg.get("img_mean", cfg.get("image_mean", [0.485, 0.456, 0.406]))
    std = cfg.get("img_std", cfg.get("image_std", [0.229, 0.224, 0.225]))
    image_transform = T.Compose(
        [
            T.Resize(_normalize_hw(resize, (234, 234))),
            T.CenterCrop(_normalize_hw(crop, (224, 224))),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=mean, std=std),
        ]
    )

    max_context_length = int(
        cfg.get(
            "max_context_length",
            cfg.get("tokenizer_max_length", 64),
        )
    )

    logger.info(
        f"✅ 冻结 VLM 已加载 ({ckpt_path}), latent_dim={latent_dim}, horizon={horizon}, resize={resize}, crop={crop}"
    )
    return FrozenVLM(
        model=model,
        tokenizer=tokenizer,
        image_transform=image_transform,
        max_context_length=max_context_length,
        latent_dim=latent_dim,
        runner=None,
    )


def _prepare_anchor38(anchor_tensor: Optional[torch.Tensor]) -> np.ndarray:
    """
    将输入动作/姿态张量映射为 anchor38；若无法确定则返回零向量。
    """
    if anchor_tensor is None:
        return np.zeros(38, dtype=np.float32)
    arr = anchor_tensor.detach().cpu().reshape(-1).float()
    if arr.numel() >= 38:
        return arr[:38].numpy()
    out = torch.zeros(38, dtype=torch.float32)
    out[: arr.numel()] = arr
    return out.numpy()


def _split_views(frame: torch.Tensor, view: str) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    根据 view 设置将输入帧拆分为 ego/exo 两路；view='both' 时按宽度对半切分。
    """
    if view == "both":
        _, _, w = frame.shape
        mid = w // 2
        return frame[:, :, :mid], frame[:, :, mid:]
    if view == "tpv":
        return None, frame
    return frame, None


@torch.no_grad()
def compute_zvl_batch(
    vlm: FrozenVLM,
    frames: torch.Tensor,
    texts: List[str],
    device: torch.device,
    anchors: Optional[torch.Tensor] = None,
    view: str = "fpv",
    deterministic: bool = True,
) -> torch.Tensor:
    """
    将一批 CHW 格式的帧与文本指令转换为 z_vl；优先使用 slow_brain 的 run。
    """
    batch_start = time.time()
    # 优先使用 VLMSlowBrainEasy.run（与 slow brain 推理保持一致）
    if vlm.runner is not None:
        z_list: List[torch.Tensor] = []
        for idx in range(frames.shape[0]):
            anchor_np = _prepare_anchor38(anchors[idx] if anchors is not None else None)
            ego_img, exo_img = _split_views(frames[idx], view)
            vision: Dict[str, torch.Tensor] = {}
            if ego_img is not None:
                vision["ego_image"] = ego_img
            if exo_img is not None:
                vision["exo_image"] = exo_img
            run_start = time.time()
            out = vlm.runner.run(
                text=texts[idx],
                vision=vision,
                context={"anchor38": anchor_np},
            )
            logger.info("vlm.runner.run idx=%d耗时=%.3fs", idx, time.time() - run_start)
            z = torch.as_tensor(out["z_vl"], dtype=torch.float32, device=device)
            z_list.append(z)
        result = torch.stack(z_list, dim=0)
        logger.info("compute_zvl_batch (runner) B=%d 总耗时=%.3fs", frames.shape[0], time.time() - batch_start)
        return result

    # 图像预处理（根据视角拆分）
    if view == "fpv":
        ego_frames = frames
        exo_frames = None
        view_conf = torch.tensor([[1.0, 0.0]] * frames.shape[0], device=device, dtype=frames.dtype)
    elif view == "tpv":
        ego_frames = torch.zeros_like(frames)
        exo_frames = frames
        view_conf = torch.tensor([[0.0, 1.0]] * frames.shape[0], device=device, dtype=frames.dtype)
    else:
        ego_list: List[torch.Tensor] = []
        exo_list: List[torch.Tensor] = []
        for f in frames:
            ego_img, exo_img = _split_views(f, view)
            if ego_img is None or exo_img is None:
                ego_img = ego_img if ego_img is not None else torch.zeros_like(f)
                exo_img = exo_img if exo_img is not None else torch.zeros_like(f)
            ego_list.append(ego_img)
            exo_list.append(exo_img)
        ego_frames = torch.stack(ego_list, dim=0)
        exo_frames = torch.stack(exo_list, dim=0)
        view_conf = torch.tensor([[1.0, 1.0]] * frames.shape[0], device=device, dtype=frames.dtype)

    frames_proc = torch.stack([vlm.image_transform(f) for f in ego_frames]).to(device, non_blocking=True)
    exo_proc = None
    if exo_frames is not None:
        exo_proc = torch.stack([vlm.image_transform(f) for f in exo_frames]).to(device, non_blocking=True)

    tokens = vlm.tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=vlm.max_context_length,
        return_tensors="pt",
    )
    text_tokens = tokens["input_ids"].to(device, non_blocking=True)
    text_mask = tokens.get("attention_mask")
    text_mask = text_mask.to(device, non_blocking=True) if text_mask is not None else None

    model = vlm.model

    # 优先使用原生接口；若因返回值差异报错则回退到手动路径（对齐 slow_brain run 的多模态编码逻辑）
    try:
        result = model.inference_sample(
            frames_proc,
            img_exo=exo_proc,
            text_tokens=text_tokens,
            view_confidence=view_conf,
            text_attn_mask=text_mask,
            deterministic=deterministic,
        )
        logger.info("compute_zvl_batch (inference_sample) B=%d 总耗时=%.3fs", frames.shape[0], time.time() - batch_start)
        return result
    except ValueError as e:
        logger.warning("inference_sample fallback to manual path: %s", e)

    enc_out = model._encode_multimodal(
        frames_proc,
        None,
        text_tokens,
        view_confidence=None,
        text_attn_mask=text_mask,
    )
    if len(enc_out) < 4:
        raise RuntimeError(f"_encode_multimodal unexpected outputs: {len(enc_out)} items")
    i_ego_w, i_exo_w, l_t, _weights = enc_out[:4]

    multimodal_feat = torch.cat([l_t, i_ego_w, i_exo_w], dim=-1)
    fused = model.input_proj(multimodal_feat).unsqueeze(1)
    fused = model.fusion_transformer(fused).squeeze(1)

    mid_feat = model.mid_proj(fused)
    mu_rho = model.mu_rho_head(mid_feat)
    logvar_rho = model.logvar_rho_head(mid_feat)
    sigma_rho = torch.exp(0.5 * logvar_rho).clamp(min=1e-3, max=2.0)

    if deterministic:
        result = mu_rho
    else:
        eps = torch.randn_like(mu_rho)
        result = mu_rho + sigma_rho * eps
    logger.info("compute_zvl_batch (manual) B=%d 总耗时=%.3fs", frames.shape[0], time.time() - batch_start)
    return result


# =============================
# 数据集：10Hz 切分 (每步 5 帧动作)
# =============================


class FlowBodyChunkedDataset(Dataset):
    """
    将 50Hz 动作序列按 stride=5 切成 10Hz 时间步，每个样本包含 5 帧动作块。
    """

    def __init__(
        self,
        base: FlowBodyActionFrameDataset,
        chunk_size: int = 5,
        stride: int = 5,
        precompute_zvl: bool = False,
        vlm: Optional[FrozenVLM] = None,
        device: Optional[torch.device] = None,
        view: Optional[str] = None,
        precompute_batch_size: int = 32,
        deterministic_zvl: bool = True,
        zvl_cache_path: Optional[str | os.PathLike] = None,
    ):
        self.base = base
        self.chunk_size = chunk_size
        self.stride = stride
        self.view = view or getattr(self.base, "view", "fpv")
        self.zvl_cache_path = Path(zvl_cache_path) if zvl_cache_path else None

        # (seq_name, step) -> base idx
        self._lookup: Dict[Tuple[str, int], int] = {
            (seq, step): idx for idx, (seq, step) in enumerate(self.base.samples)
        }
        self._seq_lens: Dict[str, int] = {
            seq: len(self.base._frame_indices_cache[seq]) for seq in self.base.seq_meta.keys()
        }
        self.chunk_starts: List[Tuple[str, int]] = []
        for seq, length in self._seq_lens.items():
            for start in range(0, length - chunk_size + 1, stride):
                self.chunk_starts.append((seq, start))

        self._zvl_cache: Optional[torch.Tensor] = None
        if not self.chunk_starts:
            raise RuntimeError("未找到可用的 10Hz 样本，请检查 H5 数据长度")
        if self.zvl_cache_path and self.zvl_cache_path.exists():
            self._load_zvl_cache(self.zvl_cache_path)
        elif precompute_zvl:
            if vlm is None or device is None:
                raise ValueError("precompute_zvl=True 时需要提供 vlm 和 device")
            self._precompute_zvl_cache(
                vlm=vlm,
                device=torch.device(device),
                batch_size=precompute_batch_size,
                deterministic=deterministic_zvl,
            )
            if self.zvl_cache_path:
                self._save_zvl_cache(self.zvl_cache_path)

    def __len__(self) -> int:
        return len(self.chunk_starts)

    def __getitem__(self, index: int):
        seq_name, start_step = self.chunk_starts[index]
        base_idx = self._lookup[(seq_name, start_step)]
        first_sample = self.base[base_idx]

        # 拉取 5 帧动作块（50Hz）
        self.base._lazy_open()
        seq_grp = self.base._motion_file["sequences"][seq_name]
        action_field = self.base.seq_meta[seq_name]["action_field"]
        actions = seq_grp[action_field][start_step : start_step + self.chunk_size]
        actions = torch.from_numpy(np.asarray(actions, dtype=np.float32))

        root_position_field = self.base.seq_meta[seq_name].get("root_position_field")
        root_orientation_field = self.base.seq_meta[seq_name].get("root_orientation_field")
        if root_position_field is None or root_orientation_field is None:
            raise KeyError(f"序列 {seq_name} 缺少 root_position/root_orientation 字段，无法构建 chunk")
        root_positions = seq_grp[root_position_field][start_step : start_step + self.chunk_size]
        root_orientations = seq_grp[root_orientation_field][start_step : start_step + self.chunk_size]
        root_positions = torch.from_numpy(np.asarray(root_positions, dtype=np.float32))
        root_orientations = torch.from_numpy(np.asarray(root_orientations, dtype=np.float32))

        sample = dict(first_sample)
        sample["action_chunk"] = actions  # [5, action_dim]
        sample["root_position_chunk"] = root_positions  # [5, 3]
        sample["root_orientation_chunk"] = root_orientations  # [5, 4]
        sample["start_step"] = start_step
        sample["chunk_size"] = self.chunk_size
        if self._zvl_cache is not None:
            sample["zvl"] = self._zvl_cache[index]
        return sample

    def _load_zvl_cache(self, cache_path: Path):
        start = time.time()
        data = torch.load(cache_path, map_location="cpu")
        if isinstance(data, dict) and "zvl" in data:
            tensor = data["zvl"]
            meta = data.get("meta", {})
        else:
            tensor = data
            meta = {}
        if tensor.shape[0] != len(self.chunk_starts):
            raise ValueError(
                f"缓存样本数 {tensor.shape[0]} 与当前数据集 {len(self.chunk_starts)} 不一致，无法加载"
            )
        self._zvl_cache = tensor.contiguous()
        logger.info(
            "已加载 z_vl 缓存: %s, shape=%s, meta=%s, 用时=%.1fs",
            cache_path,
            tuple(self._zvl_cache.shape),
            meta,
            time.time() - start,
        )

    def _save_zvl_cache(self, cache_path: Path):
        if self._zvl_cache is None:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        meta = {
            "num_samples": len(self.chunk_starts),
            "chunk_size": self.chunk_size,
            "stride": self.stride,
            "view": self.view,
        }
        torch.save({"zvl": self._zvl_cache.cpu(), "meta": meta}, cache_path)
        logger.info("z_vl 缓存已保存到 %s (用时 %.1fs)", cache_path, time.time() - start)

    def _precompute_zvl_cache(
        self,
        vlm: FrozenVLM,
        device: torch.device,
        batch_size: int = 32,
        deterministic: bool = True,
    ):
        """
        预计算每个 chunk 起始帧的 z_vl，缓存到 CPU，训练时直接取用。
        """
        start_time = time.time()
        total = len(self.chunk_starts)
        logger.info("开始预计算 z_vl：samples=%d, batch_size=%d", total, batch_size)
        cache: List[Optional[torch.Tensor]] = [None] * total
        batch_frames: List[torch.Tensor] = []
        batch_texts: List[str] = []
        batch_anchors: List[torch.Tensor] = []
        batch_indices: List[int] = []

        def _flush():
            if not batch_frames:
                return
            frames = torch.stack(batch_frames, dim=0)
            anchors = torch.stack(batch_anchors, dim=0) if batch_anchors else None
            with torch.no_grad():
                z_batch = (
                    compute_zvl_batch(
                        vlm,
                        frames,
                        batch_texts,
                        device,
                        anchors=anchors,
                        view=self.view,
                        deterministic=deterministic,
                    )
                    .detach()
                    .cpu()
                )
            for local_idx, global_idx in enumerate(batch_indices):
                cache[global_idx] = z_batch[local_idx]
            batch_frames.clear()
            batch_texts.clear()
            batch_anchors.clear()
            batch_indices.clear()

        for global_idx, (seq_name, start_step) in enumerate(self.chunk_starts):
            base_idx = self._lookup[(seq_name, start_step)]
            first_sample = self.base[base_idx]
            batch_frames.append(first_sample["frame"])
            batch_texts.append(first_sample.get("text_instruction", ""))
            batch_anchors.append(first_sample.get("action"))
            batch_indices.append(global_idx)
            if len(batch_frames) >= batch_size:
                _flush()
        _flush()

        missing = sum(1 for x in cache if x is None)
        if missing > 0:
            raise RuntimeError(f"预计算 z_vl 失败：仍缺少 {missing} 个样本")

        self._zvl_cache = torch.stack([t for t in cache if t is not None], dim=0)
        if hasattr(self.base, "reset_file_handles"):
            self.base.reset_file_handles()
        logger.info(
            "z_vl 缓存完成，shape=%s，总耗时=%.1fs",
            tuple(self._zvl_cache.shape),
            time.time() - start_time,
        )


# =============================
# Flow Matching 网络
# =============================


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
    条件流匹配：x_t (B, L, D_state) + t + z_vl → v (B, L, D_state)
    """

    def __init__(
        self,
        state_dim: int,
        cond_dim: int = 256,
        chunk_size: int = 5,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
    ):
        super().__init__()
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, state_dim))
        self.chunk_size = chunk_size

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, z_vl: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_t: (B, L, D_state) 噪声-数据插值
            t: (B,) 时间 [0,1]
            z_vl: (B, cond_dim) 语义 latent
        """
        h = self.state_proj(x_t)
        h = h + self.cond_proj(z_vl).unsqueeze(1)
        h = h + self.time_mlp(t).unsqueeze(1)
        h = self.transformer(h)
        return self.out(h)


# =============================
# 训练循环
# =============================


def train(args: argparse.Namespace):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.logdir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    # 数据
    base_ds = FlowBodyActionFrameDataset(
        motion_h5=args.motion_h5,
        frames_h5=args.frames_h5,
        view=args.view,
        frame_fps=args.frame_fps,
        transform=None,
    )

    # 冻结 VLM
    vlm = load_frozen_vlm(args.vlm_ckpt, device)

    chunk_ds = FlowBodyChunkedDataset(
        base_ds,
        chunk_size=args.chunk_size,
        stride=args.stride,
        precompute_zvl=args.cache_zvl,
        vlm=vlm,
        device=device,
        view=args.view,
        precompute_batch_size=args.zvl_cache_batch_size,
        zvl_cache_path=args.zvl_cache_path,
    )
    loader = DataLoader(
        chunk_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    logger.info(
        "DataLoader ready: total_chunks=%d, batches_per_epoch=%d, batch_size=%d, num_workers=%d (cache_zvl=%s)",
        len(chunk_ds),
        len(loader),
        args.batch_size,
        args.num_workers,
        args.cache_zvl,
    )

    # 行为维度
    first_sample = chunk_ds[0]
    action_dim = int(first_sample["action_chunk"].shape[-1])
    root_position_dim = int(first_sample["root_position_chunk"].shape[-1])
    root_orientation_dim = int(first_sample["root_orientation_chunk"].shape[-1])
    state_dim = action_dim + root_position_dim + root_orientation_dim
    flow_model = FlowMatchingModel(
        state_dim=state_dim,
        cond_dim=vlm.latent_dim,
        chunk_size=args.chunk_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.transformer_layers,
        num_heads=args.transformer_heads,
    ).to(device)
    logger.info(
        "Flow model params: %.2fM (state_dim=%d, action_dim=%d, root_pos_dim=%d, root_ori_dim=%d)",
        sum(p.numel() for p in flow_model.parameters()) / 1e6,
        state_dim,
        action_dim,
        root_position_dim,
        root_orientation_dim,
    )

    optimizer = torch.optim.AdamW(flow_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    writer = SummaryWriter(log_dir=str(run_dir))

    global_step = 0
    for epoch in range(args.epochs):
        flow_model.train()
        epoch_loss = {
            "total": 0.0,
            "action": 0.0,
            "root_pos": 0.0,
            "root_ori": 0.0,
        }
        total_batches = len(loader)
        epoch_start = time.time()

        for batch_idx, batch in enumerate(loader, start=1):
            batch_start = time.time()
            frames = batch["frame"]  # (B, 3, H, W), float32 [0,1]
            texts = batch["text_instruction"]
            anchors = batch.get("action")
            target_actions = batch["action_chunk"].to(device, non_blocking=True)  # (B, L, D)
            target_root_pos = batch["root_position_chunk"].to(device, non_blocking=True)  # (B, L, 3)
            target_root_ori = batch["root_orientation_chunk"].to(device, non_blocking=True)  # (B, L, 4)
            target_state = torch.cat([target_actions, target_root_pos, target_root_ori], dim=-1)

            z_vl = batch.get("zvl")
            if z_vl is not None:
                z_vl = z_vl.to(device, non_blocking=True)
                # print("yesssssss")
            else:
                print("nononono")
                with torch.no_grad():
                    z_vl = compute_zvl_batch(vlm, frames, texts, device, anchors=anchors, view=args.view)

            B = target_actions.shape[0]
            t = torch.rand(B, device=device)
            noise = torch.randn_like(target_state)
            t_expand = t.view(B, 1, 1)
            x_t = t_expand * target_state + (1.0 - t_expand) * noise
            v_target = target_state - noise

            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                v_pred = flow_model(x_t, t, z_vl)
                loss_action = F.mse_loss(v_pred[..., :action_dim], v_target[..., :action_dim])
                pos_start = action_dim
                pos_end = pos_start + root_position_dim
                ori_start = pos_end
                loss_root_pos = F.mse_loss(v_pred[..., pos_start:pos_end], v_target[..., pos_start:pos_end])
                loss_root_ori = F.mse_loss(
                    v_pred[..., ori_start : ori_start + root_orientation_dim],
                    v_target[..., ori_start : ori_start + root_orientation_dim],
                )
                total_loss = loss_action + loss_root_pos + loss_root_ori

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(total_loss).backward()
            if args.grad_clip is not None and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(flow_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss["total"] += total_loss.item()
            epoch_loss["action"] += loss_action.item()
            epoch_loss["root_pos"] += loss_root_pos.item()
            epoch_loss["root_ori"] += loss_root_ori.item()
            writer.add_scalar("train/loss_total", total_loss.item(), global_step)
            writer.add_scalar("train/loss_action", loss_action.item(), global_step)
            writer.add_scalar("train/loss_root_position", loss_root_pos.item(), global_step)
            writer.add_scalar("train/loss_root_orientation", loss_root_ori.item(), global_step)
            global_step += 1

            if (
                batch_idx == 1
                or batch_idx % args.log_interval == 0
                or batch_idx == total_batches
            ):
                logger.info(
                    "Epoch %d/%d batch %d/%d loss_total=%.6f (action=%.6f, root_pos=%.6f, root_ori=%.6f) z_vl=%s state=%s dt=%.3fs",
                    epoch + 1,
                    args.epochs,
                    batch_idx,
                    total_batches,
                    total_loss.item(),
                    loss_action.item(),
                    loss_root_pos.item(),
                    loss_root_ori.item(),
                    tuple(z_vl.shape),
                    tuple(target_state.shape),
                    time.time() - batch_start,
                )

        denom = max(1, len(loader))
        avg_total = epoch_loss["total"] / denom
        avg_action = epoch_loss["action"] / denom
        avg_root_pos = epoch_loss["root_pos"] / denom
        avg_root_ori = epoch_loss["root_ori"] / denom
        writer.add_scalar("train/epoch_loss_total", avg_total, epoch)
        writer.add_scalar("train/epoch_loss_action", avg_action, epoch)
        writer.add_scalar("train/epoch_loss_root_position", avg_root_pos, epoch)
        writer.add_scalar("train/epoch_loss_root_orientation", avg_root_ori, epoch)
        logger.info(
            "Epoch %d/%d - avg_total=%.6f (action=%.6f, root_pos=%.6f, root_ori=%.6f, elapsed %.1fs)",
            epoch + 1,
            args.epochs,
            avg_total,
            avg_action,
            avg_root_pos,
            avg_root_ori,
            time.time() - epoch_start,
        )

        if (epoch + 1) % args.save_every == 0:
            ckpt_path = run_dir / f"flow_matching_epoch_{epoch+1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": flow_model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": vars(args),
                },
                ckpt_path,
            )
            logger.info(f"💾 已保存: {ckpt_path}")

    writer.close()


# =============================
# CLI
# =============================


def build_parser():
    parser = argparse.ArgumentParser(description="FlowBody 10Hz z_vl -> 50Hz action 流匹配训练")
    parser.add_argument("--motion-h5", type=str, default=str(FLOWBODY_H5), help="FlowBody 50Hz 动作 H5 路径")
    parser.add_argument("--frames-h5", type=str, default=str(FLOWBODY_FRAMES_H5), help="对齐帧 H5 路径 (含 fpv/tpv)")
    parser.add_argument("--vlm-ckpt", type=str, default="models/vlm_semantic_latent_full.pth", help="预训练 VLM 权重路径")
    parser.add_argument("--view", type=str, default="both", choices=["fpv", "tpv", "both"], help="使用的视频视角")
    parser.add_argument("--frame-fps", type=float, default=DEFAULT_FRAME_FPS, help="帧文件 fps，用于对齐")
    parser.add_argument("--no-cache-zvl", dest="cache_zvl", action="store_false", help="禁用数据集阶段预计算 z_vl")
    parser.set_defaults(cache_zvl=True)
    parser.add_argument("--zvl-cache-batch-size", type=int, default=4096, help="预计算 z_vl 的 batch 大小")
    parser.add_argument(
        "--zvl-cache-path",
        type=str,
        default="/data/FlowBody/models/flow_matching_zvl_cache.pt",
        help="z_vl 缓存文件路径 (.pt)。存在则直接加载；不存在且 cache_zvl=True 时预计算并保存。",
    )

    parser.add_argument("--chunk-size", type=int, default=5, help="每个 10Hz 时间步要预测的帧数 (50Hz)")
    parser.add_argument("--stride", type=int, default=5, help="50Hz -> 10Hz 采样步长")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--transformer-layers", type=int, default=6)
    parser.add_argument("--transformer-heads", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪阈值，<=0 禁用")
    parser.add_argument("--amp", action="store_true", help="启用混合精度训练 (需 CUDA)")
    parser.add_argument("--logdir", type=str, default="runs/flow_matching")
    parser.add_argument("--save-every", type=int, default=5, help="每 N 个 epoch 保存一次权重")
    parser.add_argument("--log-interval", type=int, default=100, help="每 N 个 batch 打印一次训练日志")
    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args()
    train(args)
