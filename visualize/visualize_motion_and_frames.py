#!/usr/bin/env python3
"""
同时可视化运动学H5 (FlowBody) 与帧H5 (jpeg_to_hdf5/preprocess_videos_to_frames)。

依赖：
    pip install mujoco matplotlib h5py numpy

示例：
    python visualize_motion_and_frames.py \
        --motion_h5 /path/to/leverb_FlowBody.h5 \
        --frames_h5 /path/to/leverb_full_frames.h5 \
        --seq 0 --view both
"""

import argparse
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from config.dataset_path import FLOWBODY_H5, FLOWBODY_FRAMES_H5, DEFAULT_FRAME_FPS
from visualize_motion_h5 import (
    load_sequence as load_motion_seq,
    build_qpos_traj,
    mj_viewer,
    mujoco,
)
from visualize_frames_h5 import load_frames


def main():
    parser = argparse.ArgumentParser(description="同时可视化运动学与帧H5")
    parser.add_argument("--motion_h5", default=FLOWBODY_H5, type=Path, help="FlowBody运动学H5路径")
    parser.add_argument("--frames_h5", default=FLOWBODY_FRAMES_H5, type=Path, help="帧H5路径（fpv/tpv）")
    parser.add_argument("--model", type=Path, default=Path("leverb_fast_slow/assets/g1_description/g1_29dof_rev_1_0.xml"),
                        help="MuJoCo模型文件")
    parser.add_argument("--seq", type=int, default=0, help="运动学H5中的序列索引")
    parser.add_argument("--episode_frames", type=int, default=None, help="帧H5的episode id，缺省使用运动学episode")
    parser.add_argument("--view", type=str, choices=["fpv", "tpv", "both"], default="both", help="帧视角")
    parser.add_argument("--start", type=int, default=0, help="起始步（对运动学序列）")
    parser.add_argument("--end", type=int, default=None, help="结束步（不含，对运动学序列）")
    parser.add_argument("--frame_fps", type=float, default=DEFAULT_FRAME_FPS, help="视频帧率（用于推算帧时间戳）")
    parser.add_argument("--root_z_offset", type=float, default=0.5, help="根关节高度微调（默认0）")
    args = parser.parse_args()

    if mj_viewer is None:
        raise ImportError("当前环境未提供 mujoco.viewer，请安装带GUI的 mujoco >= 2.3.7")

    motion_sample, _ = load_motion_seq(args.motion_h5, args.seq)

    model = mujoco.MjModel.from_xml_path(str(args.model))
    full_qpos = build_qpos_traj(
        motion_sample,
        model_nq=model.nq,
        root_z_offset=args.root_z_offset,
    )

    start = max(0, args.start)
    end = min(len(full_qpos), args.end) if args.end is not None else len(full_qpos)
    qpos_traj = full_qpos[start:end]

    ep_frames_id = args.episode_frames if args.episode_frames is not None else motion_sample.get("episode_id")
    frames, frames_ep_id = load_frames(args.frames_h5, ep_frames_id, args.view)

    # 基于时间戳对齐：动作为主（50Hz），每个动作时间点选最近的视频帧
    motion_ts = motion_sample.get("timestamps")
    if motion_ts is None:
        raise KeyError("motion_h5 缺少 timestamps，无法对齐时间")
    motion_ts = motion_ts[start:end]
    frame_times = np.arange(len(frames)) / float(args.frame_fps)
    frame_indices = []
    for t in motion_ts:
        idx = np.searchsorted(frame_times, t, side="left")
        if idx >= len(frame_times):
            idx = len(frame_times) - 1
        elif idx > 0:
            # 选择离动作时间最近的帧
            prev_idx = idx - 1
            if (t - frame_times[prev_idx]) <= (frame_times[idx] - t):
                idx = prev_idx
        frame_indices.append(idx)

    if not frame_indices:
        raise ValueError("对齐后无有效帧，请检查时间范围或frame_fps设置")

    qpos_traj = qpos_traj[: len(frame_indices)]
    frame_idx = np.array(frame_indices, dtype=int)

    print(f"🎬 序列 {args.seq} (episode {motion_sample.get('episode_id')}) | 帧 episode {frames_ep_id}")
    print(f"对齐长度: {len(frame_idx)}, 动作步 [{start}:{start+len(frame_idx)}], 帧索引范围 [{frame_idx.min()}:{frame_idx.max()+1}]")

    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(frames[frame_idx[0]])
    ax.axis("off")

    dt = 1.0 / 50.0  # 按动作50Hz播放

    data = mujoco.MjData(model)
    with mj_viewer.launch_passive(model, data) as viewer:
        try:
            for idx_iter, (q, fi) in enumerate(zip(qpos_traj, frame_idx)):
                step = start + idx_iter
                data.qpos[:] = q
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                viewer.sync()

                im.set_data(frames[fi])
                ax.set_title(f"step {step} | frame {fi} | t≈{motion_ts[idx_iter]:.3f}s")
                plt.pause(0.001)

                time.sleep(dt)
        except KeyboardInterrupt:
            print("⏹️  中断可视化")

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
