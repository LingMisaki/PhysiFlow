#!/usr/bin/env python3
"""
FlowBody PI0 单流训练脚本
------------------------
基于 aligned_flowbody_dataset，将 train.py 中的 FlowMatchingModel 更换为 PI0SingleStreamPytorch。
输入: z_vl + state(anchor38) + seqref 动作序列，最小均方误差训练。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pympler import muppy, summary, tracker
# 限制最大线程数以避免占用过多资源
torch.set_num_threads(4)
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.dataset_path import (  # noqa: E402
    DEFAULT_FRAME_FPS,
    FLOWBODY_FRAMES_H5,
    FLOWBODY_H5,
    PLAY_TRACES_50HZ_H5,
    ZVL_H5,
)
from dataset.aligned_flowbody_dataset import FlowBodyAlignedDataset,AlignedH5Query  # noqa: E402
from model.FM.pi0_FM_model import PI0SingleStreamPytorch, SingleStreamConfig  # noqa: E402

logger = logging.getLogger(__name__)


def _sample_time(batch_size: int, device: torch.device, alpha: float, beta: float) -> torch.Tensor:
    """Sample t in (0,1) using Beta(alpha, beta); fall back to Uniform if <=0."""
    if alpha > 0 and beta > 0:
        dist = torch.distributions.Beta(alpha, beta)
        t = dist.sample((batch_size,)).to(device)
    else:
        t = torch.rand(batch_size, device=device)
    return t.clamp(1e-3, 1.0 - 1e-3)


def train(args: argparse.Namespace):
    tr = tracker.SummaryTracker()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.logdir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.zvl_h5 is None:
        raise ValueError("必须提供 --zvl-h5 以从 H5 读取 z_vl")

    # 数据
    # fetcher_kwargs = dict(
    #     flowbody_h5=args.flowbody_h5,
    #     frames_h5=args.frames_h5,
    #     play_traces_h5=args.play_traces_h5,
    #     frame_fps=args.frame_fps,
    #     view=args.view,
    # )
    fetcher = AlignedH5Query(
        flowbody_h5=args.flowbody_h5,
        frames_h5=args.frames_h5,
        play_traces_h5=args.play_traces_h5,
        frame_fps=args.frame_fps,
        zvl_h5=args.zvl_h5,
        view=args.view,
        )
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
        fetcher=fetcher,
    )
    loader = DataLoader(
        base_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        # pin_memory=True,
        # persistent_workers=True,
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

    if "sreal" not in first_sample:
        raise KeyError("数据集中未返回 'sreal' 字段，请确认数据完整性")
    state_dim = int(first_sample["sreal"].shape[-1])

    if "zvl" not in first_sample:
        raise KeyError("数据集中未返回 'zvl' 字段，请确认 --zvl-h5 正确且包含 zvl")
    cond_dim = int(first_sample["zvl"].shape[-1])

    chunk_size = int(first_sample["seqref"].shape[0])
    # base_ds.reset_fetcher()

    model_config = SingleStreamConfig(
        dtype=args.precision,
        action_expert_variant=args.action_expert_variant,
        action_dim=seqref_dim,
        state_dim=state_dim,
        z_vl_dim=cond_dim,
        action_horizon=chunk_size,
        pi05=not args.no_pi05,
    )
    pi0_model = PI0SingleStreamPytorch(model_config).to(device)
    if args.grad_checkpoint:
        pi0_model.gradient_checkpointing_enable()
    logger.info("PI0 model params: %.2fM", sum(p.numel() for p in pi0_model.parameters()) / 1e6)

    optimizer = torch.optim.AdamW(pi0_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    writer = SummaryWriter(log_dir=str(run_dir))

    global_step = 0
    for epoch in range(args.epochs):
        pi0_model.train()
        epoch_loss = 0.0
        total_batches = len(loader)
        epoch_start = time.time()

        for batch_idx, batch in enumerate(loader, start=1):
            actions = batch["seqref"].to(device, non_blocking=True)
            state_seq = batch.get("sreal")
            if args.sreal_dropout > 0:
                dropout_mask = (torch.rand_like(state_seq) > args.sreal_dropout).to(state_seq.dtype)
                state_seq = state_seq * dropout_mask
            if args.sreal_noise_scale > 0:
                # Relative Gaussian noise using per-sample feature scale to avoid blowing up small values
                feature_scale = state_seq.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-3)
                state_seq = state_seq + torch.randn_like(state_seq) * (args.sreal_noise_scale * feature_scale)
            

            if state_seq is None:
                raise KeyError("batch 中缺少 'sreal' 字段，无法进行训练")
            if state_seq.dim() == 3:
                state_seq = state_seq[:, 0]
            state = state_seq.to(device, non_blocking=True)

            z_vl = batch["zvl"]
            if args.zvl_noise_scale > 0:
                # Relative Gaussian noise for z_vl using per-sample feature scale
                zvl_feature_scale = z_vl.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-3)
                z_vl = z_vl + torch.randn_like(z_vl) * (args.zvl_noise_scale * zvl_feature_scale)
            z_vl = z_vl.to(device, non_blocking=True)

            B = actions.shape[0]
            t = _sample_time(B, device, args.t_alpha, args.t_beta)
            noise = torch.randn_like(actions)

            with autocast(enabled=args.amp and device.type == "cuda"):
                loss_tensor = pi0_model(z_vl=z_vl, state=state, actions=actions, noise=noise, time=t)
                loss = loss_tensor.mean()

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip is not None and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(pi0_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/t_mean", t.mean().item(), global_step)
            global_step += 1

            if batch_idx == 1 or batch_idx % args.log_interval == 0 or batch_idx == total_batches:
                tr.print_diff()
                # all_objects = muppy.get_objects()
                # summ = summary.summarize(all_objects)
                # summary.print_(summ)
                # import pdb
                # pdb.set_trace()
                logger.info(
                    "Epoch %d/%d batch %d/%d loss=%.6f z_vl=%s seqref=%s",
                    epoch + 1,
                    args.epochs,
                    batch_idx,
                    total_batches,
                    loss.item(),
                    tuple(z_vl.shape),
                    tuple(actions.shape),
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
            ckpt_path = run_dir / f"pi0_epoch_{epoch+1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": pi0_model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": asdict(model_config),
                },
                ckpt_path,
            )
            logger.info("💾 已保存: %s", ckpt_path)

    writer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FlowBody z_vl -> seqref PI0 单流训练 (aligned_flowbody_dataset)")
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
        help="预计算 z_vl 的 H5 路径（必须包含 zvl 字段）",
    )
    parser.add_argument("--view", type=str, default="fpv", choices=["fpv", "tpv", "both"], help="使用的视频视角")
    parser.add_argument("--frame-fps", type=float, default=DEFAULT_FRAME_FPS, help="帧文件 fps，用于对齐")

    parser.add_argument("--seq-len", type=int, default=10, help="每个样本的动作序列长度（对应 chunk_size）")
    parser.add_argument("--stride", type=int, default=2, help="样本滑窗步长（FlowBodyAlignedDataset.stribe）")
    parser.add_argument("--max-seq-len", type=int, default=None, help="截断最大序列长度（可选）")
    parser.add_argument("--keep-missing", action="store_true", help="允许缺失帧/字段时继续（默认丢弃）")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪阈值，<=0 禁用")
    parser.add_argument("--amp", action="store_true", help="启用混合精度训练 (需 CUDA)")

    parser.add_argument("--t-alpha", type=float, default=1.5, help="t 采样 Beta 分布 alpha")
    parser.add_argument("--t-beta", type=float, default=1.0, help="t 采样 Beta 分布 beta")

    parser.add_argument("--action-expert-variant", type=str, default="gemma_20m", help="PI0 行动专家模型规格")
    parser.add_argument("--precision", type=str, default="float32", choices=["float32", "bfloat16"], help="PI0 模型计算精度")
    parser.add_argument("--no-pi05", action="store_true", help="关闭 pi0.5 adARMS 条件（默认为开启）")
    parser.add_argument("--grad-checkpoint", action="store_true", help="启用梯度检查点以节省显存")

    parser.add_argument("--logdir", type=str, default="runs/pi0_flow_matching", help="TensorBoard 日志目录")
    parser.add_argument("--save-every", type=int, default=1, help="每 N 个 epoch 保存一次权重")
    parser.add_argument("--log-interval", type=int, default=100, help="每 N 个 batch 打印一次训练日志")
    parser.add_argument(
        "--sreal-noise-scale",
        type=float,
        default=0.05,
        help="对 sreal state token 施加相对高斯噪声的比例系数（乘以特征幅度），<=0 关闭",
    )
    parser.add_argument(
        "--zvl-noise-scale",
        type=float,
        default=0.05,
        help="对 z_vl 条件 token 施加相对高斯噪声的比例系数（乘以特征幅度），<=0 关闭",
    )
    parser.add_argument(
        "--sreal-dropout",
        type=float,
        default=0.05,
        help="对 sreal state token 分量的 dropout 概率，<=0 关闭",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args()
    train(args)
