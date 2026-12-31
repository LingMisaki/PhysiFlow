#!/usr/bin/env python3
"""
可视化 leverb_local_preprocessor_flowbody.py 生成的 HDF5：
- 读取 sequences/seq_xxx 下的 root/joint 数据
- 基本数据完整性检查
- 使用 MuJoCo 加载 Unitree G1 模型进行逐帧播放

依赖：
    pip install mujoco h5py numpy

示例：
    python visualize_leverb_h5_mujoco.py --h5 path/to/leverb_FlowBody.h5 --seq 0
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import h5py
import mujoco
import numpy as np

from config.dataset_path import FLOWBODY_H5, DEFAULT_MOTION_FPS

try:
    from mujoco import viewer as mj_viewer  # 新版官方viewer模块需要显式导入
except Exception as e:  # pragma: no cover - 仅在缺少viewer时触发
    mj_viewer = None
    _viewer_import_error = e

# 让脚本在仓库根目录运行即可找到 joint_mapping
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(REPO_ROOT / "leverb_fast_slow") not in sys.path:
    sys.path.append(str(REPO_ROOT / "leverb_fast_slow"))

from leverb_fast_slow.multi_layer_control.offline_training.joint_mapping import (
    leverb_to_urdf,
    LEVERB_29_JOINTS,
    URDF_29_JOINTS,
)


def load_sequence(h5_path: Path, seq_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """读取指定序列并做基本字段校验。"""
    with h5py.File(h5_path, "r") as f:
        if "sequences" not in f:
            raise KeyError("H5 中未找到 'sequences' 组")
        seq_names = sorted(f["sequences"].keys())
        if seq_idx >= len(seq_names):
            raise IndexError(f"序列索引越界: {seq_idx} / {len(seq_names)}")
        seq = f["sequences"][seq_names[seq_idx]]

        def fetch(key: str):
            return seq[key][:] if key in seq else None

        sample = {
            "timestamps": fetch("timestamps"),
            "root_position": fetch("root_position"),
            "root_orientation": fetch("root_orientation"),  # [x,y,z,w]
            "joint_angles": fetch("joint_angles"),
        }
        optional = {
            "joint_angle_vel": fetch("joint_angle_vel"),
            "actions": fetch("actions"),
            "root_orientation_euler": fetch("root_orientation_euler"),
            "root_linear_velocity": fetch("root_linear_velocity"),
            "root_angular_velocity": fetch("root_angular_velocity"),
            "joint_position": fetch("joint_position"),
            "joint_orientation": fetch("joint_orientation"),
            "joint_position_vel": fetch("joint_position_vel"),
        }
        meta = {
            "text_instruction": seq.attrs.get("text_instruction", ""),
            "task_category": seq.attrs.get("task_category", ""),
            "episode_id": seq.attrs.get("episode_id", -1),
        }

        # 基础检查
        for k, v in sample.items():
            if v is None:
                raise KeyError(f"序列缺少必要字段: {k}")
        T = sample["root_position"].shape[0]
        for k, v in sample.items():
            if v.shape[0] != T:
                raise ValueError(f"{k} 时间长度不一致: {v.shape[0]} vs {T}")
        if sample["root_position"].shape[1] != 3:
            raise ValueError(f"root_position 形状异常: {sample['root_position'].shape}")
        if sample["root_orientation"].shape[1] != 4:
            raise ValueError(f"root_orientation 形状异常: {sample['root_orientation'].shape}")
        if sample["joint_angles"].shape[1] != len(LEVERB_29_JOINTS):
            raise ValueError(f"joint_angles 维度异常: {sample['joint_angles'].shape}")
        if not np.all(np.isfinite(sample["joint_angles"])):
            raise ValueError("joint_angles 含非有限值")
        quat_norm = np.linalg.norm(sample["root_orientation"], axis=1)
        if not np.allclose(quat_norm, 1.0, atol=1e-2):
            print(f"⚠️  root_orientation 四元数未严格归一化，平均范数 {quat_norm.mean():.3f}")

        # 推断 fps
        file_fps = f.attrs.get("target_fps", None)
        ts = sample["timestamps"]
        inferred_fps = None
        if ts is not None and ts.shape[0] > 1:
            dt = np.diff(ts).mean()
            if dt > 0:
                inferred_fps = 1.0 / dt
        meta["fps"] = file_fps if file_fps is not None else inferred_fps

        # 把必要字段转出文件作用域
        sample_out = {**sample, **optional, **meta}

    return sample_out, meta


def build_qpos_traj(
    sample: Dict[str, Any],
    model_nq: int,
    root_z_offset: float = 0.0,
) -> np.ndarray:
    """将 root + 关节角转换为 MuJoCo qpos 轨迹。
    
    Args:
        sample: 读取的运动学样本
        model_nq: 模型自由度数
        root_z_offset: 额外的 z 偏移（可用于微调避免穿地）
    """
    root_pos = sample["root_position"].copy()  # [T,3]
    if root_z_offset != 0.0:
        root_pos[:, 2] += root_z_offset

    root_quat_xyzw = sample["root_orientation"]  # [T,4], xyzw
    # MuJoCo free joint使用 [w,x,y,z]
    root_quat_wxyz = root_quat_xyzw[:, [3, 0, 1, 2]]

    joint_leverb = sample["joint_angles"]
    joint_urdf = leverb_to_urdf(joint_leverb)

    qpos = np.concatenate([root_pos, root_quat_wxyz, joint_urdf], axis=1)
    if qpos.shape[1] != model_nq:
        raise ValueError(f"qpos 维度 {qpos.shape[1]} 与模型 nq {model_nq} 不一致")
    return qpos


def visualize(model_path: Path, qpos_traj: np.ndarray, fps: float):
    """在 MuJoCo viewer 中播放轨迹。"""
    if mj_viewer is None:
        raise ImportError(
            "未找到 mujoco.viewer 模块。请使用 mujoco>=2.3.7 或安装带GUI的发行版，"
            f"当前错误: {_viewer_import_error}"
        )
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    dt = 1.0 / fps if fps and fps > 0 else model.opt.timestep

    print(f"✅ 模型加载完成: {model_path.name}, nq={model.nq}, playback dt={dt:.4f}s")

    with mj_viewer.launch_passive(model, data) as viewer:
        try:
            for i, q in enumerate(qpos_traj):
                data.qpos[:] = q
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(dt)
        except KeyboardInterrupt:
            print("⏹️  中断可视化")


def parse_args():
    parser = argparse.ArgumentParser(description="可视化 LeVERB H5 轨迹 (MuJoCo)")
    parser.add_argument("--h5", type=Path, default=FLOWBODY_H5, help="预处理生成的 H5 路径")
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "leverb_fast_slow" / "assets" / "g1_description" / "g1_29dof_rev_1_0.xml",
        help="MuJoCo 模型文件（默认使用 Unitree G1 29DoF）",
    )
    parser.add_argument("--seq", type=int, default=0, help="要可视化的序列索引")
    parser.add_argument("--start", type=int, default=0, help="起始帧索引")
    parser.add_argument("--end", type=int, default=None, help="结束帧索引（不包含）")
    parser.add_argument("--fps", type=float, default=None, help="播放帧率，缺省用 H5 的 target_fps")
    parser.add_argument("--root_z_offset", type=float, default=0.5, help="额外根 z 偏移（可微调避免穿地）")
    return parser.parse_args()


def main():
    args = parse_args()
    if mj_viewer is None:
        raise ImportError(
            "当前环境的 mujoco 未暴露 viewer。请升级到官方 mujoco>=2.3.7 并确保带GUI支持，"
            "或安装 `pip install mujoco==3.1.1`。"
        )
    sample, meta = load_sequence(args.h5, args.seq)
    fps = args.fps or meta.get("fps") or 50.0

    print(f"🎬 序列 {args.seq} | episode_id={sample.get('episode_id')} | task={sample.get('task_category')}")
    print(f"时间步: {sample['root_position'].shape[0]}, 目标fps: {fps:.2f}")
    print(f"关节顺序(LeVERB→URDF): {len(LEVERB_29_JOINTS)} 维 → {len(URDF_29_JOINTS)} 维")

    model = mujoco.MjModel.from_xml_path(str(args.model))
    qpos_traj = build_qpos_traj(
        sample,
        model_nq=model.nq,
        root_z_offset=args.root_z_offset,
    )

    start = max(0, args.start)
    end = min(len(qpos_traj), args.end) if args.end is not None else len(qpos_traj)
    qpos_slice = qpos_traj[start:end]
    if qpos_slice.size == 0:
        raise ValueError("切片后轨迹为空，请检查 start/end")

    # 重用已加载模型以避免重复解析
    data = mujoco.MjData(model)
    dt = 1.0 / fps if fps and fps > 0 else model.opt.timestep
    print(f"播放区间: [{start}, {end})，dt={dt:.4f}s")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        try:
            for i, q in enumerate(qpos_slice, start=start):
                data.qpos[:] = q
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(dt)
        except KeyboardInterrupt:
            print("⏹️  中断可视化")


if __name__ == "__main__":
    main()
