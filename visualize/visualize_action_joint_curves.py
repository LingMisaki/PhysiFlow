#!/usr/bin/env python3
"""
对 FlowBody H5 中的 29 维关节角和动作（action 增量）做曲线可视化，便于观察二者关系。

依赖：
    pip install h5py numpy matplotlib

示例：
    python visualize_action_joint_curves.py --h5 leverb_FlowBody.h5 --seq 0 --save action_vs_angle.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np

from config.dataset_path import FLOWBODY_H5, DEFAULT_MOTION_FPS

# 让脚本在仓库根目录运行即可找到关节名称
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(REPO_ROOT / "leverb_fast_slow") not in sys.path:
    sys.path.append(str(REPO_ROOT / "leverb_fast_slow"))

try:
    from leverb_fast_slow.multi_layer_control.offline_training.joint_mapping import (
        LEVERB_29_JOINTS,
    )
except Exception:
    LEVERB_29_JOINTS = [f"joint_{i}" for i in range(29)]


def load_sequence(
    h5_path: Path, seq_idx: int, start: Optional[int], end: Optional[int]
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """从 H5 中读取指定序列及时间切片。"""
    with h5py.File(h5_path, "r") as f:
        if "sequences" not in f:
            raise KeyError(f"{h5_path} 缺少 'sequences' 组")
        seq_names = sorted(f["sequences"].keys())
        if seq_idx < 0:
            raise IndexError("序列索引需为非负整数")
        if seq_idx >= len(seq_names):
            raise IndexError(f"序列索引越界: {seq_idx} / {len(seq_names)}")
        seq = f["sequences"][seq_names[seq_idx]]

        def fetch(key: str):
            if key not in seq:
                return None
            return seq[key][start:end] if start is not None or end is not None else seq[key][:]

        sample = {
            "timestamps": fetch("timestamps"),
            "joint_angles": fetch("joint_angles"),
            "actions": fetch("actions"),
        }
        meta = {
            "text_instruction": seq.attrs.get("text_instruction", ""),
            "task_category": seq.attrs.get("task_category", ""),
            "episode_id": seq.attrs.get("episode_id", -1),
            "fps": float(f.attrs.get("target_fps", 0.0)) or None,
            "seq_name": seq_names[seq_idx],
        }

    if sample["joint_angles"] is None:
        raise KeyError("未找到 joint_angles 字段，无法绘制")
    if sample["actions"] is None:
        raise KeyError("未找到 actions 字段，无法绘制")
    if sample["joint_angles"].shape[1] != len(LEVERB_29_JOINTS):
        raise ValueError(
            f"joint_angles 维度异常: {sample['joint_angles'].shape}, 期望 {len(LEVERB_29_JOINTS)}"
        )
    if sample["actions"].shape[1] != sample["joint_angles"].shape[1]:
        raise ValueError("actions 与 joint_angles 维度不一致")

    return sample, meta


def build_time_axis(
    timestamps: Optional[np.ndarray], length: int, fps: Optional[float]
) -> Tuple[np.ndarray, str]:
    """生成时间轴和标签。"""
    if timestamps is not None:
        return timestamps, "time (s)"
    if fps is not None and fps > 0:
        return np.arange(length, dtype=float) / float(fps), f"time (s) @ {fps:.1f}Hz"
    return np.arange(length, dtype=float), "step"


def plot_action_vs_angle(
    joint_angles: np.ndarray,
    actions: np.ndarray,
    time_axis: np.ndarray,
    joint_names: Tuple[str, ...],
    title: str,
    save_path: Optional[Path],
    cols: int,
    show: bool,
    x_label: str,
):
    """绘制 29 维关节角、action 增量与基于 action 的角度预测。"""
    cols = max(1, cols)
    rows = int(np.ceil(len(joint_names) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(cols * 5, rows * 2.5), sharex=True, squeeze=False
    )
    axes_flat = axes.flatten()

    # 以首帧关节角为起点累积 action，便于观察 action 与真实角度的偏差
    angle_from_action = joint_angles[0:1] + np.cumsum(actions, axis=0)
    # 以上一帧真实角度 + 当前 action 做一步外推（不累积误差）
    angle_prev_plus_action = joint_angles.copy()
    angle_prev_plus_action[1:] = joint_angles[:-1] + actions[1:]

    for i, name in enumerate(joint_names):
        ax = axes_flat[i]
        ax.plot(time_axis, joint_angles[:, i], label="joint_angle", color="C0", lw=1.0)
        # ax.plot(
        #     time_axis,
        #     angle_from_action[:, i],
        #     label="angle_from_action",
        #     color="C2",
        #     ls="--",
        #     lw=1.0,
        # )
        ax.plot(
            time_axis,
            angle_prev_plus_action[:, i],
            label="angle_prev+action",
            color="C3",
            # ls=":",
            lw=1.0,
        )
        ax2 = ax.twinx()
        ax2.plot(
            time_axis,
            actions[:, i],
            label="action_delta",
            color="C1",
            alpha=0.6,
            lw=0.8,
        )
        ax.set_title(name, fontsize=9)
        if i % cols == 0:
            ax.set_ylabel("angle (rad)")
        if i // cols == rows - 1:
            ax.set_xlabel(x_label)
        ax2.set_ylabel("action Δrad")
        handles, labels = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(
            handles + h2,
            labels + l2,
            fontsize=7,
            loc="upper right",
            framealpha=0.8,
        )

    for j in range(len(joint_names), len(axes_flat)):
        fig.delaxes(axes_flat[j])

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"✅ 图像已保存到: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="可视化 FlowBody H5 中的 29 维关节角与 action"
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=FLOWBODY_H5,
        help="leverb_local_preprocessor_flowbody.py 生成的 H5 路径",
    )
    parser.add_argument("--seq", type=int, default=0, help="序列索引（0-based）")
    parser.add_argument("--start", type=int, default=None, help="起始帧索引（含）")
    parser.add_argument("--end", type=int, default=None, help="结束帧索引（不含）")
    parser.add_argument(
        "--cols", type=int, default=3, help="子图每行列数（默认3列，约10行）"
    )
    parser.add_argument("--save", type=Path, default=None, help="可选：保存的图片路径")
    parser.add_argument(
        "--no-show", action="store_true", help="仅保存文件，不在屏幕上展示"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    sample, meta = load_sequence(args.h5, args.seq, args.start, args.end)
    time_axis, x_label = build_time_axis(
        sample.get("timestamps"),
        length=sample["joint_angles"].shape[0],
        fps=meta.get("fps") or DEFAULT_MOTION_FPS,
    )
    # 基于 action 的两种角度估计，用于快速评估误差
    angle_from_action = sample["joint_angles"][0:1] + np.cumsum(sample["actions"], axis=0)
    angle_prev_plus_action = sample["joint_angles"].copy()
    angle_prev_plus_action[1:] = sample["joint_angles"][:-1] + sample["actions"][1:]
    def _rmse(pred: np.ndarray, gt: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred - gt) ** 2)))
    print(
        f"RMSE (cum from t0): {_rmse(angle_from_action, sample['joint_angles']):.4f} rad | "
        f"RMSE (prev+action): {_rmse(angle_prev_plus_action, sample['joint_angles']):.4f} rad"
    )
    joint_names = tuple(LEVERB_29_JOINTS)
    title = (
        f"{meta.get('seq_name')} | episode {meta.get('episode_id')} "
        f"| task: {meta.get('task_category')}"
    )
    plot_action_vs_angle(
        joint_angles=sample["joint_angles"],
        actions=sample["actions"],
        time_axis=time_axis,
        joint_names=joint_names,
        title=title,
        save_path=args.save,
        cols=args.cols,
        show=not args.no_show,
        x_label=x_label,
    )


if __name__ == "__main__":
    main()
