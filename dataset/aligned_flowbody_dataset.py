#!/usr/bin/env python3
"""
基于 AlignedH5Query 的 FlowBody 对齐数据集
----------------------------------------
使用 `dataset.h5_io_interface.AlignedH5Query` 同时对齐 FlowBody 动作、视频帧及 play traces，
为流匹配训练提供 PyTorch Dataset。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:  # 图像变换依赖 Pillow；若未安装则仍可返回原始 numpy 数组
    from PIL import Image
except Exception:  # pragma: no cover - 仅在缺少 Pillow 时触发
    Image = None

from config.dataset_path import (
    FLOWBODY_H5,
    FLOWBODY_FRAMES_H5,
    PLAY_TRACES_50HZ_H5,
    DEFAULT_FRAME_FPS,
)
from dataset.h5_io_interface import AlignedH5Query

logger = logging.getLogger(__name__)


def _available_frames(view: str, frames_index: Dict[int, Tuple[str, Dict[str, int]]], episode_id: int) -> Optional[int]:
    """返回指定 episode 在目标视角的帧数，不可用时返回 None。"""
    info = frames_index.get(episode_id)
    if info is None:
        return None
    _, view_len = info
    if view == "both":
        if "fpv" in view_len and "tpv" in view_len:
            return min(view_len["fpv"], view_len["tpv"])
        return None
    return view_len.get(view, None)


class FlowBodyAlignedDataset(Dataset):
    """
    以滑动窗口输出多帧动作/姿态序列，帧/文本等元信息只取起始帧。

    返回字段：
        - frame: torch.Tensor [3,H,W] 或 transform 输出（起始帧，对应 view，默认 both）
        - text_instruction: str
        - task_category: str
        - timestamp: float                    起始帧的时间戳
        - frame_index: int                   对齐的视频帧索引
        - episode_id: int
        - seq_name: str
        - start_step: int                    窗口起始的 50Hz 步
        - window_size: int
        - action: torch.Tensor [L, A]        play_traces 的 actions 序列
        - sreal: torch.Tensor [L, 38]        play_traces 的 anchor38 序列
        - seqref: torch.Tensor [L, 38]       FlowBody (50Hz) 的 anchor38 序列
        - play_traces: dict (include_play_traces=True 时返回起始帧的 query 结果)
        - zvl: torch.Tensor [D_zvl]          (可选) 预计算 z_vl 向量，来自 zvl_h5
    """

    def __init__(
        self,
        *,
        flowbody_h5: str | Path = FLOWBODY_H5,
        frames_h5: str | Path = FLOWBODY_FRAMES_H5,
        play_traces_h5: str | Path = PLAY_TRACES_50HZ_H5,
        zvl_h5: str | Path | None = None,
        view: str = "both",
        frame_fps: float = DEFAULT_FRAME_FPS,
        transform=None,
        # action_fields: Tuple[str, ...] = ("actions", "anchor38", "joint_angles"),
        seq_len: int = 10,
        stribe: int = 2,
        max_seq_len: Optional[int] = None,
        drop_missing: bool = True,
        include_play_traces: bool = False,
        fetcher
    ):
        super().__init__()
        self.view = view
        self.frame_fps = frame_fps
        self.transform = transform
        # self.action_fields = action_fields
        self.seq_len = int(seq_len)
        self.stribe = int(stribe)
        self.max_seq_len = max_seq_len
        self.drop_missing = drop_missing
        self.include_play_traces = include_play_traces
        self.use_zvl = zvl_h5 is not None
        # self.fetcher_kwargs = dict(
        #     flowbody_h5=Path(flowbody_h5),
        #     frames_h5=Path(frames_h5),
        #     play_traces_h5=Path(play_traces_h5),
        #     frame_fps=frame_fps,
        #     view=view,
        # )
        # if zvl_h5 is not None:
        #     self.fetcher_kwargs["zvl_h5"] = Path(zvl_h5)
        if self.seq_len <= 0:
            raise ValueError("seq_len 必须为正整数")
        if self.stribe <= 0:
            raise ValueError("stribe 必须为正整数")

        self._fetcher: Optional[AlignedH5Query] = fetcher
        self.samples: List[Tuple[str, int]] = []
        self.seq_meta: Dict[str, Dict] = {}
        self._lookup: Dict[Tuple[str, int], int] = {}

        self._build_index()

    # def _pick_action_field(self, seq_grp) -> Optional[str]:
    #     for k in self.action_fields:
    #         if k in seq_grp:
    #             return k
    #     return None

    def _build_index(self) -> None:
        fetcher = self._get_fetcher()
        try:
            flow_seq_grp = fetcher._flowbody_file["sequences"]
            play_seq_grp = fetcher._play_file["sequences"]

            for ep_id, info in fetcher.flowbody_index.items():
                seq_name = info.seq_name
                seq = flow_seq_grp[seq_name]
                play_info = fetcher.play_index.get(ep_id)
                if play_info is None:
                    msg = f"episode {ep_id} 缺少 play traces 数据"
                    if self.drop_missing:
                        logger.warning(msg + "，已跳过")
                        continue
                    raise KeyError(msg)
                play_seq = play_seq_grp[play_info.seq_name]
                zvl_info = None
                if self.use_zvl:
                    zvl_info = fetcher.zvl_index.get(ep_id)
                    if zvl_info is None:
                        msg = f"episode {ep_id} 缺少预计算 z_vl 数据"
                        if self.drop_missing:
                            logger.warning(msg + "，已跳过")
                            continue
                        raise KeyError(msg)

                # action_field = self._pick_action_field(seq)
                # if action_field is None:
                #     msg = f"序列 {seq_name} 缺少动作字段 {self.action_fields}"
                #     if self.drop_missing:
                #         logger.warning(msg + "，已跳过")
                #         continue
                #     raise KeyError(msg)

                timestamps = np.asarray(info.timestamps, dtype=float)
                seq_len = len(timestamps)

                anchor_field = "anchor38" if "anchor38" in seq else None
                if anchor_field is None:
                    msg = f"序列 {seq_name} 缺少 anchor38"
                    if self.drop_missing:
                        logger.warning(msg + "，已跳过")
                        continue
                    raise KeyError(msg)
                
                #计算实际可用的序列长度
                seq_len = min(
                    seq_len,
                    seq[anchor_field].shape[0],
                    play_seq["actions"].shape[0],
                    play_seq["anchor38"].shape[0],
                )
                if self.use_zvl and zvl_info is not None:
                    seq_len = min(seq_len, len(zvl_info.timestamps))
                if self.max_seq_len is not None:
                    seq_len = min(seq_len, self.max_seq_len)
                if seq_len < self.seq_len:
                    logger.warning("序列 %s 时间步过短（%d），需要至少 %d 帧，已跳过", seq_name, seq_len, self.seq_len)
                    continue

                # frame_len = _available_frames(self.view, fetcher.frames_index, ep_id)
                # if frame_len is None or frame_len <= 0:
                #     msg = f"episode {ep_id} 无 {self.view} 视角视频"
                #     if self.drop_missing:
                #         logger.warning(msg + f"，跳过序列 {seq_name}")
                #         continue
                #     raise KeyError(msg)

                timestamps = timestamps[:seq_len]
                meta = {
                    "episode_id": ep_id,
                    "text_instruction": info.text_instruction,
                    "task_category": info.task_category,
                    "anchor_field": anchor_field,
                    "play_seq_name": play_info.seq_name,
                    "zvl_seq_name": zvl_info.seq_name if zvl_info is not None else None,
                    "timestamps": timestamps,
                    # "frame_len": frame_len,
                }
                self.seq_meta[seq_name] = meta

                #
                max_start = seq_len - self.seq_len + 1
                for start in range(0, max_start, self.stribe):
                    self.samples.append((seq_name, int(start)))
        finally:
            print("完成样本索引构建")
            # fetcher.close()
        # self._fetcher = None
        self._lookup = {(seq, step): idx for idx, (seq, step) in enumerate(self.samples)}
        if not self.samples:
            raise RuntimeError("未找到可用样本，请检查 H5 路径或字段名")

        logger.info("✅ 对齐数据集索引完成：%d 个时间步，%d 个序列", len(self.samples), len(self.seq_meta))

    def _get_fetcher(self) -> AlignedH5Query:
        # if self._fetcher is None:
        #     self._fetcher = AlignedH5Query(**self.fetcher_kwargs)
        return self._fetcher

    # def reset_fetcher(self) -> None:
    #     """关闭已打开的 H5 句柄，便于 DataLoader 在子进程重新打开。"""
    #     if self._fetcher is not None:
    #         self._fetcher.close()
    #         self._fetcher = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        seq_name, start_step = self.samples[index]
        meta = self.seq_meta[seq_name]
        timestamp = float(meta["timestamps"][start_step])

        fetcher = self._get_fetcher()
        query_out = fetcher.query(meta["episode_id"], timestamp)

        # frame_info = query_out.get("frame")
        # if frame_info is None:
        #     msg = f"缺少帧数据：episode={meta['episode_id']}, ts={timestamp:.4f}"
        #     if self.drop_missing:
        #         raise KeyError(msg)
        #     logger.warning(msg)
        # frame_out = None
        # if frame_info is not None:
        #     frame_np = frame_info["frame"]
        #     if self.transform is not None:
        #         if Image is None:
        #             raise ImportError("需要安装 Pillow 以使用 transform")
        #         frame_out = self.transform(Image.fromarray(frame_np))
        #     else:
        #         #FIXME 这里需要处理吗？
        #         frame_out = torch.from_numpy(frame_np).permute(2, 0, 1).float() / 255.0

        flow_seq = fetcher._flowbody_file["sequences"][seq_name]
        play_seq = fetcher._play_file["sequences"][meta["play_seq_name"]]
        end_step = start_step + self.seq_len
        actions_np = np.asarray(play_seq["actions"][start_step:end_step], dtype=np.float32)
        sreal_np = np.asarray(play_seq["anchor38"][start_step:end_step], dtype=np.float32)
        seqref_np = np.asarray(flow_seq[meta["anchor_field"]][start_step:end_step], dtype=np.float32)
        zvl_tensor: Optional[torch.Tensor] = None
        zvl_info = query_out.get("zvl")
        if zvl_info is not None and "zvl" in zvl_info:
            zvl_tensor = torch.from_numpy(np.asarray(zvl_info["zvl"], dtype=np.float32))
        if self.use_zvl and zvl_tensor is None:
            msg = f"缺少 z_vl 数据：episode={meta['episode_id']}, ts={timestamp:.4f}"
            if self.drop_missing:
                raise KeyError(msg)
            logger.warning(msg)

        if (
            actions_np.shape[0] != self.seq_len
            or sreal_np.shape[0] != self.seq_len
            or seqref_np.shape[0] != self.seq_len
        ):
            msg = f"窗口长度不足：seq={seq_name}, start={start_step}, 期望 {self.seq_len}"
            if self.drop_missing:
                raise KeyError(msg)
            logger.warning(msg)

        sample = {
            "action": torch.from_numpy(actions_np).float(),
            "sreal": torch.from_numpy(sreal_np).float(),
            "seqref": torch.from_numpy(seqref_np).float(),
            # "frame": frame_out,
            "text_instruction": meta["text_instruction"],
            "task_category": meta["task_category"],
            "timestamp": timestamp,
            # "frame_index": int(frame_info["frame_index"]) if frame_info is not None else -1,
            "episode_id": meta["episode_id"],
            "seq_name": seq_name,
            "start_step": int(start_step),
            "window_size": self.seq_len,
            "step": int(start_step),
        }
        if zvl_tensor is not None:
            sample["zvl"] = zvl_tensor
        if self.include_play_traces:
            sample["play_traces"] = query_out.get("play_traces")
        return sample

__all__ = [
    "FlowBodyAlignedDataset",
]
