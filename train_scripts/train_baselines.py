#!/usr/bin/env python3
"""
Baseline training script for FlowBody.

Supports:
  - Deterministic MLP policy (regression)
  - Standard diffusion policy (UNet1D, DDPM training)
  - Standard VLA decoder (GPT-2 style, discrete action tokens)
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pympler import tracker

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
from dataset.aligned_flowbody_dataset import FlowBodyAlignedDataset, AlignedH5Query  # noqa: E402
from model.baselines.mlp_policy import MLPPolicy, MLPPolicyConfig  # noqa: E402
from model.baselines.diffusion_policy import (  # noqa: E402
    DiffusionSchedule,
    DiffusionUNet1D,
    DiffusionUNetConfig,
)
from model.baselines.vla_decoder import (  # noqa: E402
    ActionTokenizer,
    VLAActionDecoder,
    VLADecoderConfig,
)

logger = logging.getLogger(__name__)


def _parse_int_list(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def _compute_action_range(dataset: FlowBodyAlignedDataset, num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    total = len(dataset)
    if num_samples <= 0 or num_samples >= total:
        indices = range(total)
        logger.info("Using full dataset to compute action range (%d samples).", total)
    else:
        logger.info("Sampling %d/%d samples to compute action range.", num_samples, total)
        indices = random.sample(range(total), k=num_samples)

    action_min = None
    action_max = None
    for idx in indices:
        sample = dataset[idx]
        actions = sample["seqref"]
        min_vals = actions.min(dim=0).values
        max_vals = actions.max(dim=0).values
        if action_min is None:
            action_min = min_vals
            action_max = max_vals
        else:
            action_min = torch.minimum(action_min, min_vals)
            action_max = torch.maximum(action_max, max_vals)
    if action_min is None or action_max is None:
        raise RuntimeError("Failed to compute action range from dataset.")
    return action_min, action_max


def train(args: argparse.Namespace):
    tr = tracker.SummaryTracker()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.logdir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.zvl_h5 is None:
        raise ValueError("必须提供 --zvl-h5 以从 H5 读取 z_vl")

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

    model = None
    schedule = None
    model_config = None
    tokenizer = None
    tokenizer_info = None

    if args.model == "mlp":
        model_config = MLPPolicyConfig(
            z_vl_dim=cond_dim,
            state_dim=state_dim,
            action_dim=seqref_dim,
            action_horizon=chunk_size,
            width=args.mlp_width,
            depth=args.mlp_depth,
            dropout=args.mlp_dropout,
        )
        model = MLPPolicy(model_config).to(device)
    elif args.model == "ddpm":
        model_config = DiffusionUNetConfig(
            z_vl_dim=cond_dim,
            state_dim=state_dim,
            action_dim=seqref_dim,
            action_horizon=chunk_size,
            base_channels=args.unet_base_channels,
            channel_mults=_parse_int_list(args.unet_channel_mults),
            num_res_blocks=args.unet_num_res_blocks,
            dropout=args.unet_dropout,
            emb_dim=args.unet_emb_dim,
        )
        model = DiffusionUNet1D(model_config).to(device)
        schedule = DiffusionSchedule(args.diffusion_steps, args.beta_schedule).to(device)
    elif args.model == "vla":
        action_min, action_max = _compute_action_range(base_ds, args.action_range_samples)
        tokenizer = ActionTokenizer(action_min, action_max, args.action_bins).to(device)
        vocab_size = args.action_bins + 1
        model_config = VLADecoderConfig(
            z_vl_dim=cond_dim,
            state_dim=state_dim,
            action_dim=seqref_dim,
            action_horizon=chunk_size,
            vocab_size=vocab_size,
            d_model=args.vla_d_model,
            n_layers=args.vla_layers,
            n_heads=args.vla_heads,
            dropout=args.vla_dropout,
            ff_mult=args.vla_ff_mult,
        )
        model = VLAActionDecoder(model_config, bos_token_id=args.action_bins).to(device)
        tokenizer_info = {
            "action_bins": args.action_bins,
            "action_min": action_min,
            "action_max": action_max,
        }
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    logger.info("Baseline model=%s params: %.2fM", args.model, sum(p.numel() for p in model.parameters()) / 1e6)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    writer = SummaryWriter(log_dir=str(run_dir))

    global_step = 0
    for epoch in range(args.epochs):
        model.train()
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
                feature_scale = state_seq.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-3)
                state_seq = state_seq + torch.randn_like(state_seq) * (args.sreal_noise_scale * feature_scale)

            if state_seq is None:
                raise KeyError("batch 中缺少 'sreal' 字段，无法进行训练")
            if state_seq.dim() == 3:
                state_seq = state_seq[:, 0]
            state = state_seq.to(device, non_blocking=True)

            z_vl = batch["zvl"]
            if args.zvl_noise_scale > 0:
                zvl_feature_scale = z_vl.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-3)
                z_vl = z_vl + torch.randn_like(z_vl) * (args.zvl_noise_scale * zvl_feature_scale)
            z_vl = z_vl.to(device, non_blocking=True)

            with autocast(enabled=args.amp and device.type == "cuda"):
                if args.model == "mlp":
                    pred = model(z_vl=z_vl, state=state)
                    loss = F.mse_loss(pred, actions)
                elif args.model == "ddpm":
                    bsize = actions.shape[0]
                    t_int = torch.randint(0, schedule.steps, (bsize,), device=device)
                    noise = torch.randn_like(actions)
                    x_t = schedule.q_sample(actions, t_int, noise)
                    t_norm = t_int.float() / max(schedule.steps - 1, 1)
                    pred_eps = model(x_t, t_norm, z_vl, state)
                    if args.pred_type != "eps":
                        raise ValueError("Only pred_type='eps' is supported right now")
                    loss = F.mse_loss(pred_eps, noise)
                else:
                    tokens = tokenizer.encode(actions)
                    tokens = tokens.view(tokens.shape[0], -1)
                    logits = model(z_vl=z_vl, state=state, action_tokens=tokens)
                    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), tokens.view(-1))

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip is not None and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            writer.add_scalar("train/loss", loss.item(), global_step)
            global_step += 1

            if batch_idx == 1 or batch_idx % args.log_interval == 0 or batch_idx == total_batches:
                tr.print_diff()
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
            ckpt_path = run_dir / f"baseline_{args.model}_epoch_{epoch+1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": asdict(model_config) if model_config is not None else None,
                    "model_type": args.model,
                    "tokenizer": tokenizer_info,
                },
                ckpt_path,
            )
            logger.info("💾 已保存: %s", ckpt_path)

    writer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FlowBody baseline训练脚本 (MLP / Diffusion-UNet)")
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

    parser.add_argument("--model", type=str, default="mlp", choices=["mlp", "ddpm", "vla"])

    parser.add_argument("--mlp-width", type=int, default=2048)
    parser.add_argument("--mlp-depth", type=int, default=6)
    parser.add_argument("--mlp-dropout", type=float, default=0.0)

    parser.add_argument("--unet-base-channels", type=int, default=128)
    parser.add_argument("--unet-channel-mults", type=str, default="1,2,4")
    parser.add_argument("--unet-num-res-blocks", type=int, default=2)
    parser.add_argument("--unet-dropout", type=float, default=0.1)
    parser.add_argument("--unet-emb-dim", type=int, default=512)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--beta-schedule", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--pred-type", type=str, default="eps", choices=["eps"])

    parser.add_argument("--action-bins", type=int, default=256)
    parser.add_argument("--action-range-samples", type=int, default=0, help="用于估计动作范围的样本数，<=0 使用全量")
    parser.add_argument("--vla-d-model", type=int, default=512)
    parser.add_argument("--vla-layers", type=int, default=8)
    parser.add_argument("--vla-heads", type=int, default=8)
    parser.add_argument("--vla-dropout", type=float, default=0.1)
    parser.add_argument("--vla-ff-mult", type=int, default=4)

    parser.add_argument("--logdir", type=str, default="runs/baselines", help="TensorBoard 日志目录")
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
