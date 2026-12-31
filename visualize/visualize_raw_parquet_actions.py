#!/usr/bin/env python3
"""
直接读取原始 30Hz parquet（未插值）可视化关节角与 action 的关系。
用于验证预处理插值前后是否存在时间漂移。

依赖：
    pip install pandas pyarrow h5py numpy matplotlib

示例：
    python visualize_raw_parquet_actions.py --data_root /path/to/LeVERB-Bench-Dataset --episode 0 --save raw_ep0.png
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 与预处理保持一致的列名兼容
JOINT_COL_CANDIDATES = ("observation.joint_pos", "observation.qpos")
ACTION_COL = "action"
TIMESTAMP_COL = "timestamp"
DEFAULT_FPS = 30.0


def load_raw_episode(data_root: Path, episode_id: int) -> Tuple[Dict[str, np.ndarray], Path]:
    """读取单个 episode 的 parquet，返回 joint_angles / actions / timestamps。"""
    data_dir = data_root / "data"
    parquet_files = sorted(data_dir.glob(f"chunk-*/episode_{episode_id:06d}.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"未找到 episode_{episode_id:06d}.parquet（root={data_root}）")
    parquet_file = parquet_files[0]

    df = pd.read_parquet(parquet_file)

    joint_col = None
    for c in JOINT_COL_CANDIDATES:
        if c in df.columns:
            joint_col = c
            break
    if joint_col is None:
        raise KeyError(f"未找到关节角列，期望之一: {JOINT_COL_CANDIDATES}")

    joint_angles = np.asarray(df[joint_col].tolist(), dtype=np.float64)  # [T,29]
    if joint_angles.ndim != 2:
        raise ValueError(f"joint_angles 形状异常: {joint_angles.shape}")

    actions = None
    if ACTION_COL in df.columns:
        actions = np.asarray(df[ACTION_COL].tolist(), dtype=np.float64)
        if actions.shape != joint_angles.shape:
            raise ValueError(f"actions 形状异常: {actions.shape}, 期望 {joint_angles.shape}")

    timestamps = None
    if TIMESTAMP_COL in df.columns:
        timestamps = np.asarray(df[TIMESTAMP_COL].tolist(), dtype=np.float64)

    return {"joint_angles": joint_angles, "actions": actions, "timestamps": timestamps}, parquet_file


def build_time_axis(timestamps: Optional[np.ndarray], length: int, fps: float) -> Tuple[np.ndarray, str]:
    if timestamps is not None and len(timestamps) == length:
        return timestamps, "time (s)"
    return np.arange(length, dtype=float) / fps, f"time (s) @ {fps:.1f}Hz"


def plot_angles_and_actions(
    joint_angles: np.ndarray,
    actions: np.ndarray,
    time_axis: np.ndarray,
    title: str,
    save_path: Optional[Path],
    cols: int = 3,
):
    """绘制真实关节角、首帧累积角、上一帧+action 预测，以及 action 本身。"""
    cols = max(1, cols)
    num_joints = joint_angles.shape[1]
    rows = int(np.ceil(num_joints / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 2.5), sharex=True, squeeze=False)
    axes_flat = axes.flatten()

    # 积分与一步预测
    angle_from_action = joint_angles[0:1] + np.cumsum(actions, axis=0)
    angle_prev_plus_action = joint_angles.copy()
    angle_prev_plus_action[1:] = joint_angles[:-1] + actions[:-1]

    for i in range(num_joints):
        ax = axes_flat[i]
        ax.plot(time_axis, joint_angles[:, i], label="joint_angle", color="C0", lw=1.2)
        # ax.plot(time_axis, angle_from_action[:, i], label="angle_from_action", color="C2", ls="--", lw=1.0)
        ax.plot(time_axis, angle_prev_plus_action[:, i], label="angle_prev+action", color="C3", ls="--", lw=1.0)
        ax2 = ax.twinx()
        ax2.plot(time_axis, actions[:, i], label="action_delta", color="C1", alpha=0.6, lw=0.8)
        ax.set_title(f"joint_{i}", fontsize=9)
        if i % cols == 0:
            ax.set_ylabel("angle (rad)")
        if i // cols == rows - 1:
            ax.set_xlabel("time (s)")
        ax2.set_ylabel("action Δrad")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right", framealpha=0.8)

    for j in range(num_joints, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"✅ 已保存: {save_path}")
    else:
        plt.show()
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="直接从原始 30Hz parquet 可视化关节角与 action")
    parser.add_argument(
        "--data_root",
        type=Path,
        default="/home/lingmisaki/Workspace/motion_dataset/leverb-hf/LeVERB-Bench-Dataset/",
        help="LeVERB 数据集根目录（包含 data/chunk-*/episode_xxxxxx.parquet）",
    )
    parser.add_argument("--episode", type=int, default=0, help="episode id（整数）")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="源数据帧率（默认 30Hz）")
    parser.add_argument("--cols", type=int, default=3, help="子图每行列数")
    parser.add_argument("--save", type=Path, default=None, help="可选：保存图片路径")
    return parser.parse_args()


def main():
    args = parse_args()
    sample, parquet_file = load_raw_episode(args.data_root, args.episode)
    if sample["actions"] is None:
        raise KeyError(f"{parquet_file} 中缺少 action 列，无法绘制")

    time_axis, _ = build_time_axis(sample.get("timestamps"), length=sample["joint_angles"].shape[0], fps=args.fps)

    # 简单误差指标，便于命令行快速判断
    def _rmse(pred: np.ndarray, gt: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred - gt) ** 2)))

    angle_from_action = sample["joint_angles"][0:1] + np.cumsum(sample["actions"], axis=0)
    angle_prev_plus_action = sample["joint_angles"].copy()
    angle_prev_plus_action[1:] = sample["joint_angles"][:-1] + sample["actions"][:-1]
    print(
        f"Loaded {parquet_file.name} | frames={sample['joint_angles'].shape[0]} | joints={sample['joint_angles'].shape[1]}"
    )
    print(
        f"RMSE (cum from t0): {_rmse(angle_from_action, sample['joint_angles']):.4f} rad | "
        f"RMSE (prev+action): {_rmse(angle_prev_plus_action, sample['joint_angles']):.4f} rad"
    )

    title = f"{parquet_file.name} (episode {args.episode}) - raw 30Hz"
    plot_angles_and_actions(
        joint_angles=sample["joint_angles"],
        actions=sample["actions"],
        time_axis=time_axis,
        title=title,
        save_path=args.save,
        cols=args.cols,
    )


if __name__ == "__main__":
    main()
