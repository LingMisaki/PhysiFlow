#!/usr/bin/env python3
"""
FlowBody 50Hz 动作-图像数据集 (PyTorch)
------------------------------------
基于 `visualize_motion_and_frames.py` 的时间对齐逻辑，为每个 50Hz 动作提供对应视频帧与任务指令。

示例用法：
    from flowbody_action_frame_dataset import (
        FlowBodyActionFrameDataset,
        build_action_frame_dataloader,
    )

    ds = FlowBodyActionFrameDataset(
        motion_h5="leverb_FlowBody.h5",
        frames_h5="leverb_full_frames.h5",
        view="fpv",
        frame_fps=30.0,
    )
    loader = build_action_frame_dataloader(ds, batch_size=32, num_workers=4)
    for batch in loader:
        # batch["action"]: [B, A]
        # batch["frame"]:  [B, 3, H, W]
        # batch["text_instruction"]: list[str]
        pass
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:  # 图像变换依赖 Pillow；若未安装则仍可返回原始 numpy 数组
    from PIL import Image
except Exception:  # pragma: no cover - 仅在缺少 Pillow 时触发
    Image = None

logger = logging.getLogger(__name__)


def align_frames_to_actions(
    timestamps: np.ndarray,
    num_frames: int,
    frame_fps: float,
) -> np.ndarray:
    """
    将 50Hz 动作时间戳对齐到视频帧索引（近邻对齐，动作为主）。
    与 visualize_motion_and_frames.py 保持一致：动作时间点选择最近的帧。
    """
    if timestamps is None:
        raise ValueError("timestamps 为空，无法对齐帧")
    if num_frames <= 0:
        raise ValueError("num_frames 必须为正")
    if frame_fps <= 0:
        raise ValueError("frame_fps 必须为正")

    ts = np.asarray(timestamps, dtype=float).reshape(-1)
    frame_times = np.arange(num_frames, dtype=float) / float(frame_fps)
    idx = np.searchsorted(frame_times, ts, side="left")

    aligned = []
    for t, i in zip(ts, idx):
        if i >= num_frames:
            i = num_frames - 1
        elif i > 0:
            prev = i - 1
            # 选择距离动作时间最近的帧
            if (t - frame_times[prev]) <= (frame_times[i] - t):
                i = prev
        aligned.append(i)

    return np.asarray(aligned, dtype=np.int64)


class FlowBodyActionFrameDataset(Dataset):
    """
    从 FlowBody 运动学 H5（50Hz 动作）与帧 H5（30fps 视频）构建样本。

    返回字段：
        - action: torch.Tensor [A]            动作/姿态向量（默认读取 `actions`，可回退 anchor38/joint_angles）
        - frame: torch.Tensor [3,H,W]         对齐的视频帧，默认归一化到 [0,1]
        - text_instruction: str               任务文本
        - task_category: str                  任务类别（可为空）
        - timestamp: float                    动作时间戳（秒）
        - frame_index: int                    对齐的视频帧索引
        - episode_id: int
        - seq_name: str
        - step: int                           动作在序列中的索引
        - root_position: torch.Tensor [3]     根位置（相对起点）
        - root_orientation: torch.Tensor [4]  根姿态四元数 [x,y,z,w]
    """

    def __init__(
        self,
        motion_h5: str | Path,
        frames_h5: str | Path,
        view: str = "fpv",
        frame_fps: float = 30.0,
        transform=None,
        action_fields: Tuple[str, ...] = ("actions", "anchor38", "joint_angles"),
        max_seq_len: Optional[int] = None,
        drop_missing: bool = True,
    ):
        """
        Args:
            motion_h5: FlowBody 运动学 H5 路径（含 sequences/*、timestamps、actions 等）
            frames_h5: 帧 H5 路径（episode_xxxxxx/{fpv,tpv}）
            view: 选择 "fpv" / "tpv" / "both"（both 会左右拼接 fpv+tpv）
            frame_fps: 帧文件的 fps（默认 30.0）
            transform: 可选 torchvision/PIL 变换，若提供则输入 PIL.Image
            action_fields: 按优先级尝试的动作/姿态字段名
            max_seq_len: 限制每个序列的最大时间步（调试用）
            drop_missing: 若必要字段缺失则跳过该序列
        """
        super().__init__()
        self.motion_h5 = Path(motion_h5)
        self.frames_h5 = Path(frames_h5)
        self.view = view
        self.frame_fps = frame_fps
        self.transform = transform
        self.action_fields = action_fields
        self.max_seq_len = max_seq_len
        self.drop_missing = drop_missing

        self._motion_file: Optional[h5py.File] = None
        self._frames_file: Optional[h5py.File] = None
        self._frame_indices_cache: Dict[str, np.ndarray] = {}
        self._timestamp_cache: Dict[str, np.ndarray] = {}
        self._episode_to_group: Dict[int, str] = {}
        self._episode_view_lens: Dict[int, Dict[str, int]] = {}
        self.seq_meta: Dict[str, Dict] = {}
        self.samples: List[Tuple[str, int]] = []  # (seq_name, step)

        self._scan_frame_file()
        self._build_index()

    def _scan_frame_file(self):
        """收集 frame H5 中可用的 episode -> group 映射与各视角长度。"""
        with h5py.File(self.frames_h5, "r") as f:
            for k, grp in f.items():
                if not k.startswith("episode_"):
                    continue
                ep_attr = grp.attrs.get("episode_id", None)
                ep_id = int(ep_attr) if ep_attr is not None else int(k.split("_")[1])
                view_len: Dict[str, int] = {}
                for v in ("fpv", "tpv"):
                    if v in grp:
                        view_len[v] = grp[v].shape[0]
                if not view_len:
                    continue
                self._episode_to_group[ep_id] = k
                self._episode_view_lens[ep_id] = view_len

    def _available_frames(self, ep_id: int) -> Optional[int]:
        """返回指定视角在 episode 中的帧数，不可用时返回 None。"""
        view_len = self._episode_view_lens.get(ep_id)
        if view_len is None:
            return None
        if self.view == "both":
            if "fpv" in view_len and "tpv" in view_len:
                return min(view_len["fpv"], view_len["tpv"])
            return None
        return view_len.get(self.view, None)

    def _pick_action_field(self, seq: h5py.Group) -> Optional[str]:
        for k in self.action_fields:
            if k in seq:
                return k
        return None

    def _build_index(self):
        """遍历 motion_h5，构建 (seq_name, step) 索引并预对齐帧索引。"""
        with h5py.File(self.motion_h5, "r") as f:
            if "sequences" not in f:
                raise KeyError(f"{self.motion_h5} 缺少 'sequences' 组")

            for seq_name, seq in f["sequences"].items():
                action_field = self._pick_action_field(seq)
                if action_field is None:
                    msg = f"序列 {seq_name} 缺少动作字段 {self.action_fields}"
                    if self.drop_missing:
                        logger.warning(msg + "，已跳过")
                        continue
                    raise KeyError(msg)

                root_position_field = "root_position" if "root_position" in seq else None
                root_orientation_field = "root_orientation" if "root_orientation" in seq else None
                if root_position_field is None or root_orientation_field is None:
                    msg = f"序列 {seq_name} 缺少 root_position/root_orientation"
                    if self.drop_missing:
                        logger.warning(msg + "，已跳过")
                        continue
                    raise KeyError(msg)

                if "timestamps" not in seq:
                    msg = f"序列 {seq_name} 缺少 timestamps"
                    if self.drop_missing:
                        logger.warning(msg + "，已跳过")
                        continue
                    raise KeyError(msg)

                ep_id = int(seq.attrs.get("episode_id", -1))
                frame_len = self._available_frames(ep_id)
                if frame_len is None:
                    msg = f"episode {ep_id} 无 {self.view} 视角视频"
                    if self.drop_missing:
                        logger.warning(msg + f"，跳过序列 {seq_name}")
                        continue
                    raise KeyError(msg)

                actions_ds = seq[action_field]
                timestamps = seq["timestamps"][:]
                seq_len = min(
                    len(actions_ds),
                    len(timestamps),
                    len(seq[root_position_field]),
                    len(seq[root_orientation_field]),
                )
                if self.max_seq_len is not None:
                    seq_len = min(seq_len, self.max_seq_len)
                if seq_len <= 1:
                    logger.warning(f"序列 {seq_name} 时间步过短（{seq_len}），已跳过")
                    continue

                frame_idx = align_frames_to_actions(
                    timestamps[:seq_len],
                    num_frames=frame_len,
                    frame_fps=self.frame_fps,
                )
                self._frame_indices_cache[seq_name] = frame_idx
                self._timestamp_cache[seq_name] = timestamps[:seq_len]

                meta = {
                    "episode_id": ep_id,
                    "text_instruction": str(seq.attrs.get("text_instruction", "")),
                    "task_category": str(seq.attrs.get("task_category", "")),
                    "action_field": action_field,
                    "root_position_field": root_position_field,
                    "root_orientation_field": root_orientation_field,
                }
                self.seq_meta[seq_name] = meta

                self.samples.extend((seq_name, int(i)) for i in range(seq_len))

        if not self.samples:
            raise RuntimeError("未找到可用样本，请检查 H5 路径或字段名")

        logger.info(f"✅ 数据集构建完成：{len(self.samples)} 个时间步，{len(self.seq_meta)} 个序列")

    def __len__(self) -> int:
        return len(self.samples)

    def _lazy_open(self):
        if self._motion_file is None:
            self._motion_file = h5py.File(self.motion_h5, "r")
        if self._frames_file is None:
            self._frames_file = h5py.File(self.frames_h5, "r")

    def reset_file_handles(self):
        """关闭已打开的 H5 句柄，便于多进程 DataLoader 重新在子进程中打开。"""
        if self._motion_file is not None:
            self._motion_file.close()
            self._motion_file = None
        if self._frames_file is not None:
            self._frames_file.close()
            self._frames_file = None

    def _fetch_frame(self, ep_id: int, frame_index: int) -> np.ndarray:
        """读取单帧并按视角组合（不提前加载整段视频）。"""
        self._lazy_open()
        if ep_id not in self._episode_to_group:
            raise KeyError(f"frames H5 未找到 episode {ep_id}")
        grp_name = self._episode_to_group[ep_id]
        grp = self._frames_file[grp_name]

        if self.view == "both":
            fpv = grp["fpv"][frame_index]
            tpv = grp["tpv"][frame_index]
            frame = np.concatenate([fpv, tpv], axis=1)
        else:
            frame = grp[self.view][frame_index]

        return frame

    def __getitem__(self, index: int):
        seq_name, step = self.samples[index]
        meta = self.seq_meta[seq_name]
        ep_id = meta["episode_id"]
        frame_idx = int(self._frame_indices_cache[seq_name][step])
        timestamp = float(self._timestamp_cache[seq_name][step])

        self._lazy_open()
        seq = self._motion_file["sequences"][seq_name]
        action = np.asarray(seq[meta["action_field"]][step], dtype=np.float32)
        root_position = np.asarray(seq[meta["root_position_field"]][step], dtype=np.float32)
        root_orientation = np.asarray(seq[meta["root_orientation_field"]][step], dtype=np.float32)

        frame = self._fetch_frame(ep_id, frame_idx)
        if self.transform is not None:
            if Image is None:
                raise ImportError("需要安装 Pillow 以使用 transform")
            frame_out = self.transform(Image.fromarray(frame))
        else:
            frame_out = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0

        sample = {
            "action": torch.from_numpy(action).float(),
            "root_position": torch.from_numpy(root_position).float(),
            "root_orientation": torch.from_numpy(root_orientation).float(),
            "frame": frame_out,
            "text_instruction": meta.get("text_instruction", ""),
            "task_category": meta.get("task_category", ""),
            "timestamp": timestamp,
            "frame_index": frame_idx,
            "episode_id": ep_id,
            "seq_name": seq_name,
            "step": step,
        }
        return sample


def build_action_frame_dataloader(
    dataset: FlowBodyActionFrameDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """便捷构造 DataLoader，保持默认的字符串列表/张量拼接。"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


__all__ = [
    "FlowBodyActionFrameDataset",
    "build_action_frame_dataloader",
    "align_frames_to_actions",
]
