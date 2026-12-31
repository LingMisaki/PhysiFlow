#!/usr/bin/env python3
"""
集中管理本项目使用的 H5 路径。

优先级：
1. 环境变量（便于在不同机器/挂载下覆盖）
2. config 默认值（相对项目根目录）
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path_from_env(env_key: str, default: Path) -> Path:
    """读取环境变量覆盖路径，未设置则回退到默认值。"""
    val = os.environ.get(env_key, "")
    return Path(val).expanduser() if val else Path(default)


# 数据根目录，可用 FLOWBODY_DATA_ROOT 覆盖
DATA_ROOT = _path_from_env("FLOWBODY_DATA_ROOT", "/dataset/leverb_full")

# FlowBody/LeVERB 相关
FLOWBODY_H5 = _path_from_env("FLOWBODY_H5", DATA_ROOT / "leverb_50hz_relrot_subset_zfix_fk.h5")
FLOWBODY_FRAMES_H5 = _path_from_env("FLOWBODY_FRAMES_H5", DATA_ROOT / "leverb_full_frames.h5")

# Play traces
PLAY_TRACES_50HZ_H5 = _path_from_env("PLAY_TRACES_50HZ_H5", DATA_ROOT / "play_traces_50hz_subset_zfix_fk.h5")
PLAY_TRACES_10HZ_H5 = _path_from_env("PLAY_TRACES_10HZ_H5", DATA_ROOT / "play_traces_preprocessed_10hz.h5")

#zvl
ZVL_H5 = _path_from_env("ZVL_H5", DATA_ROOT / "z_vl_merged5_epoch270.h5")
ZVL_NOANCHOR_H5 = _path_from_env("ZVL_noanchor_H5", DATA_ROOT / "z_vl_merged5_epoch270.h5")

# 常用帧率
DEFAULT_MOTION_FPS = float(os.environ.get("FLOWBODY_MOTION_FPS", 50.0))
DEFAULT_FRAME_FPS = float(os.environ.get("FLOWBODY_FRAME_FPS", 30.0))


__all__ = [
    "DATA_ROOT",
    "FLOWBODY_H5",
    "FLOWBODY_FRAMES_H5",
    "PLAY_TRACES_50HZ_H5",
    "PLAY_TRACES_10HZ_H5",
    "ZVL_H5",
    "ZVL_noanchor_H5",
    "DEFAULT_MOTION_FPS",
    "DEFAULT_FRAME_FPS",
]

