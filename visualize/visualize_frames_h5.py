#!/usr/bin/env python3
"""
可视化 jpeg_to_hdf5.py / preprocess_videos_to_frames.py 生成的帧H5。

功能：
- 读取 episode_xxxxxx 组，播放 fpv/tpv 或左右并排。
- 基本维度检查。

依赖：
    pip install h5py matplotlib pillow numpy

示例：
    python visualize_frames_h5.py --h5 /path/to/leverb_full_frames.h5 --episode 12 --view both --fps 30
"""

import argparse
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

from config.dataset_path import FLOWBODY_FRAMES_H5, DEFAULT_FRAME_FPS


def load_frames(h5_path: Path, episode: int | None, view: str):
    """
    返回 frames: np.ndarray [T,H,W,3]，以及实际使用的episode id。
    若 episode 未指定，则取文件中的第一个 episode 组。
    """
    with h5py.File(h5_path, "r") as f:
        ep_name = None
        if episode is not None:
            candidate = f"episode_{episode:06d}"
            if candidate not in f:
                raise KeyError(f"H5 未找到 {candidate}")
            ep_name = candidate
        else:
            # 取第一个 episode 组
            for k in f.keys():
                if k.startswith("episode_"):
                    ep_name = k
                    break
            if ep_name is None:
                raise KeyError("H5 中未找到 episode_* 组")
        grp = f[ep_name]
        ep_id_attr = grp.attrs.get("episode_id", None)

        def get_view(v):
            if v not in grp:
                return None
            arr = grp[v][:]
            if arr.ndim != 4 or arr.shape[-1] not in (1, 3):
                raise ValueError(f"{v} 形状异常: {arr.shape}")
            return arr

        fpv = get_view("fpv")
        tpv = get_view("tpv")

        if view == "fpv":
            frames = fpv
        elif view == "tpv":
            frames = tpv
        elif view == "both":
            if fpv is None or tpv is None:
                raise KeyError("请求both但 fpv/tpv 有缺失")
            T = min(len(fpv), len(tpv))
            frames = np.concatenate([fpv[:T], tpv[:T]], axis=2)  # 横向拼接
        else:
            raise ValueError(f"未知 view: {view}")

        if frames is None:
            raise KeyError(f"{view} 数据缺失")

        return frames, ep_id_attr if ep_id_attr is not None else int(ep_name.split("_")[1])


def play_frames(frames: np.ndarray, fps: float, start: int = 0, end: int | None = None):
    plt.ion()
    end_idx = min(len(frames), end) if end is not None else len(frames)
    subset = frames[start:end_idx]
    if subset.size == 0:
        raise ValueError("选定的播放区间为空")

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(subset[0])
    ax.axis("off")
    plt.title(f"Frames {start} - {end_idx}")
    dt = 1.0 / fps if fps and fps > 0 else 0.033
    try:
        for idx, frame in enumerate(subset, start=start):
            im.set_data(frame)
            ax.set_title(f"Frame {idx}")
            plt.pause(dt)
    except KeyboardInterrupt:
        pass
    plt.ioff()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="可视化帧H5 (fpv/tpv)")
    parser.add_argument("--h5", type=Path, default=FLOWBODY_FRAMES_H5, help="frames h5 路径")
    parser.add_argument("--episode", type=int, default=None, help="episode id，缺省取第一个")
    parser.add_argument("--view", type=str, default="both", choices=["fpv", "tpv", "both"], help="视角选择")
    parser.add_argument("--start", type=int, default=0, help="起始帧")
    parser.add_argument("--end", type=int, default=None, help="结束帧（不含）")
    parser.add_argument("--fps", type=float, default=DEFAULT_FRAME_FPS, help="播放帧率")
    args = parser.parse_args()

    frames, ep_id = load_frames(args.h5, args.episode, args.view)
    print(f"加载 episode {ep_id}, 总帧数 {len(frames)}, 视角 {args.view}")
    play_frames(frames, fps=args.fps, start=args.start, end=args.end)


if __name__ == "__main__":
    main()
