#!/usr/bin/env python3
"""
FlowBody 流匹配训练脚本（aligned_flowbody_dataset 版本）
------------------------------------------------------
参考 train_flow_matching_vlm _wsc.py，使用 FlowBodyAlignedDataset + FlowMatchingModel
实现从 H5 中加载的 z_vl 到未来动作序列的流匹配训练（不再在线推理 VLM）。
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
import time

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from config.dataset_path import (
    DEFAULT_FRAME_FPS,
    FLOWBODY_FRAMES_H5,
    FLOWBODY_H5,
    PLAY_TRACES_50HZ_H5,
    ZVL_H5,
)
from dataset.aligned_flowbody_dataset import FlowBodyAlignedDataset
from model.FM.FM_model import FlowMatchingModel

logger = logging.getLogger(__name__)


# =============================
# 训练循环
# =============================


def _sample_time(batch_size: int, device: torch.device, alpha: float, beta: float) -> torch.Tensor:
    if alpha > 0 and beta > 0:
        dist = torch.distributions.Beta(alpha, beta)
        t = dist.sample((batch_size,)).to(device)
    else:
        t = torch.rand(batch_size, device=device)
    return t.clamp(1e-3, 1.0 - 1e-3)


def train(args: argparse.Namespace):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.logdir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.zvl_h5 is None:
        raise ValueError("必须提供 --zvl-h5 以从 H5 读取 z_vl")

    # 数据
    base_ds = FlowBodyAlignedDataset(
        flowbody_h5=args.flowbody_h5,
        frames_h5=args.frames_h5,
        play_traces_h5=args.play_traces_h5,
        zvl_h5=args.zvl_h5,
        view=args.view,
        frame_fps=args.frame_fps,
        transform=None,
        seq_len=args.seq_len,
        stribe=args.stride,
        max_seq_len=args.max_seq_len,
        drop_missing=not args.keep_missing,
        include_play_traces=False,
    )
    loader = DataLoader(
        base_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    logger.info(
        "DataLoader ready: steps=%d, batches_per_epoch=%d, batch_size=%d, num_workers=%d",
        len(base_ds),
        len(loader),
        args.batch_size,
        args.num_workers,
    )

    first_sample = base_ds[0]
    if "seqref" not in first_sample:
        raise KeyError("数据集中未返回 'seqref' 字段，请确认数据完整性")
    seqref_dim = int(first_sample["seqref"].shape[-1])
    if "sreal" in first_sample:
        state_dim = int(first_sample["sreal"].shape[-1])
    else:
        raise KeyError("数据集中未返回 'sreal' 字段，请确认数据完整性")
    chunk_size = int(first_sample["seqref"].shape[0])
    if "zvl" not in first_sample:
        raise KeyError("数据集中未返回 'zvl' 字段，请确认 --zvl-h5 正确且包含 zvl")
    cond_dim = int(first_sample["zvl"].shape[-1])
    base_ds.reset_fetcher()

    flow_model = FlowMatchingModel(
        action_dim=seqref_dim,
        cond_dim=cond_dim,
        chunk_size=chunk_size,
        state_dim=state_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.transformer_layers,
        num_heads=args.transformer_heads,
    ).to(device)
    logger.info("Flow model params: %.2fM", sum(p.numel() for p in flow_model.parameters()) / 1e6)

    optimizer = torch.optim.AdamW(flow_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    writer = SummaryWriter(log_dir=str(run_dir))

    global_step = 0
    for epoch in range(args.epochs):
        flow_model.train()
        epoch_loss = 0.0
        total_batches = len(loader)
        epoch_start = time.time()

        for batch_idx, batch in enumerate(loader, start=1):
            anchor_seq = batch.get("sreal", None)

            target_seqref = batch["seqref"].to(device, non_blocking=True)
            mask = torch.ones(
                (target_seqref.shape[0], target_seqref.shape[1]),
                device=device,
                dtype=target_seqref.dtype,
            )

            if "zvl" not in batch:
                raise KeyError("batch 中缺少 'zvl' 字段，无法进行训练")
            z_vl = batch["zvl"].to(device, non_blocking=True)

            B = target_seqref.shape[0]
            t = _sample_time(B, device, args.t_alpha, args.t_beta)
            noise = torch.randn_like(target_seqref)
            t_expand = t.view(B, 1, 1)
            x_t = t_expand * noise + (1.0 - t_expand) * target_seqref
            v_target = noise - target_seqref
            current_anchor = anchor_seq
            if current_anchor is not None and current_anchor.dim() == 3:
                current_anchor = current_anchor[:, 0]
            if current_anchor is not None:
                current_anchor = current_anchor.to(device, non_blocking=True)

            with autocast(enabled=args.amp and device.type == "cuda"):
                v_pred = flow_model(x_t, t, z_vl, current_anchor=current_anchor, padding_mask=mask)
                flow_err = (v_pred - v_target).pow(2).mean(dim=-1)
                loss = (flow_err * mask).sum() / mask.sum().clamp(min=1.0)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip is not None and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(flow_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/t_mean", t.mean().item(), global_step)
            global_step += 1

            if batch_idx == 1 or batch_idx % args.log_interval == 0 or batch_idx == total_batches:
                logger.info(
                    "Epoch %d/%d batch %d/%d loss=%.6f z_vl=%s seqref=%s",
                    epoch + 1,
                    args.epochs,
                    batch_idx,
                    total_batches,
                    loss.item(),
                    tuple(z_vl.shape),
                    tuple(target_seqref.shape),
                )

        avg_loss = epoch_loss / max(1, len(loader))
        writer.add_scalar("train/epoch_loss", avg_loss, epoch)
        logger.info(
            "Epoch %d/%d - avg_loss=%.6f (elapsed %.1fs)",
            epoch + 1,
            args.epochs,
            avg_loss,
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
            logger.info("💾 已保存: %s", ckpt_path)

    writer.close()


# =============================
# CLI
# =============================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FlowBody z_vl -> seqref 流匹配训练 (aligned_flowbody_dataset)")
    parser.add_argument("--flowbody-h5", type=str, default=str(FLOWBODY_H5), help="FlowBody 50Hz 动作 H5 路径")
    parser.add_argument("--frames-h5", type=str, default=str(FLOWBODY_FRAMES_H5), help="对齐帧 H5 路径 (含 fpv/tpv)")
    parser.add_argument(
        "--play-traces-h5",
        type=str,
        default=str(PLAY_TRACES_50HZ_H5),
        help="play_traces_preprocessed_50hz.h5 路径（用于 anchor/actions 对齐）",
    )
    parser.add_argument(
        "--zvl-h5", 
        type=str, 
        default=str(ZVL_H5),
        help="预计算 z_vl 的 H5 路径（必须包含 zvl 字段）"
    )
    parser.add_argument("--view", type=str, default="fpv", choices=["fpv", "tpv", "both"], help="使用的视频视角")
    parser.add_argument("--frame-fps", type=float, default=DEFAULT_FRAME_FPS, help="帧文件 fps，用于对齐")

    parser.add_argument("--seq-len", type=int, default=10, help="每个样本的动作序列长度（对应 chunk_size）")
    parser.add_argument("--stride", type=int, default=2, help="样本滑窗步长（FlowBodyAlignedDataset.stribe）")
    parser.add_argument("--max-seq-len", type=int, default=None, help="截断最大序列长度（可选）")
    parser.add_argument("--keep-missing", action="store_true", help="允许缺失帧/字段时继续（默认丢弃）")

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:2")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--transformer-layers", type=int, default=6)
    parser.add_argument("--transformer-heads", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪阈值，<=0 禁用")
    parser.add_argument("--amp", action="store_true", help="启用混合精度训练 (需 CUDA)")
    parser.add_argument("--t-alpha", type=float, default=1.5, help="t 采样 Beta 分布 alpha")
    parser.add_argument("--t-beta", type=float, default=1.0, help="t 采样 Beta 分布 beta")
    parser.add_argument("--logdir", type=str, default="runs/flow_matching", help="TensorBoard 日志目录")
    parser.add_argument("--save-every", type=int, default=1, help="每 N 个 epoch 保存一次权重")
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
