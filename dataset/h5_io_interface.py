#!/usr/bin/env python3
"""
三路/四路H5对齐查询工具
----------------------
同时打开:
- FlowBody运动学(50Hz) H5: 由 leverb_local_preprocessor_flowbody.py 生成，含动作/状态/文本
- 预处理帧 H5: 由 preprocess_videos_to_frames.py + jpeg_to_hdf5.py 生成，含 fpv/tpv 图像
- play traces 50Hz H5: 由 convert_play_traces_to_h5.py 生成，含动作/anchor 等
 - (可选) 预计算 z_vl H5: 支持 FlowBody 风格的 sequences/*/{z_vl|zvl} 或扁平 episode_id/step/{z_vl|zvl} (50Hz)

提供 query(episode_id, timestamp) 接口，返回最接近该时间戳的三路信息：
  * FlowBody: 文本指令、动作、关节/根状态等
  * play traces: anchor/actions/joint_angles/done_mask 等
  * 图像帧: 依据 frame_fps 取最近帧（fpv/tpv/拼接both）

示例:
    python aligned_h5_interface.py \\
        --flowbody leverb_FlowBody_relrot.h5 \\
        --frames leverb_full_frames.h5 \\
        --play-traces play_traces_preprocessed_50hz.h5 \\
        --episode 12 --timestamp 3.4
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from pathlib import Path

import h5py
import numpy as np
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from config.dataset_path import (
    FLOWBODY_H5,
    FLOWBODY_FRAMES_H5,
    PLAY_TRACES_50HZ_H5,
    ZVL_H5,
    DEFAULT_FRAME_FPS,
)

logger = logging.getLogger(__name__)
ZVL_DEFAULT_HZ = 50.0
ZVL_DATASET_KEYS = ("zvl", "z_vl","z_cond")


def _first_available_key(container: Any, candidates: Tuple[str, ...]) -> Optional[str]:
    """Return the first existing key from candidates that is present in container."""
    for key in candidates:
        if key in container:
            return key
    return None


def _nearest_index(timestamps: np.ndarray, target: float) -> Tuple[int, float]:
    """
    在已排序的 timestamps 中找到最接近 target 的索引与时间。
    """
    ts = np.asarray(timestamps, dtype=float).reshape(-1)
    if ts.size == 0:
        raise ValueError("timestamp 列为空，无法对齐")

    idx = int(np.searchsorted(ts, target, side="left"))
    if idx == 0:
        return 0, float(ts[0])
    if idx >= ts.size:
        last = ts.size - 1
        return last, float(ts[last])

    prev = idx - 1
    if abs(target - ts[prev]) <= abs(ts[idx] - target):
        return prev, float(ts[prev])
    return idx, float(ts[idx])


def _nearest_frame_index(timestamp: float, num_frames: int, frame_fps: float) -> Tuple[int, float]:
    """
    依据帧率找到与 timestamp 最近的帧索引及该帧时间。
    """
    if num_frames <= 0:
        raise ValueError("num_frames 必须大于0")
    if frame_fps <= 0:
        raise ValueError("frame_fps 必须大于0")

    frame_times = np.arange(num_frames, dtype=float) / float(frame_fps)
    return _nearest_index(frame_times, timestamp)


@dataclass
class _SeqInfo:
    seq_name: str
    timestamps: np.ndarray
    text_instruction: str
    task_category: str
    indices: Optional[np.ndarray] = None
    zvl_key: Optional[str] = None


class AlignedH5Query:
    """
    统一查询接口：按 episode + timestamp 读取 FlowBody、帧、play traces 数据。
    """

    def __init__(
        self,
        flowbody_h5: Path,
        frames_h5: Path,
        play_traces_h5: Path,
        zvl_h5: Path | None = None,
        frame_fps: float = 30.0,
        view: str = "fpv",
    ):
        self.flowbody_path = Path(flowbody_h5)
        self.frames_path = Path(frames_h5)
        self.play_traces_path = Path(play_traces_h5)
        self.zvl_path = Path(zvl_h5) if zvl_h5 is not None else None
        self.frame_fps = frame_fps
        self.view = view

        self._flowbody_file: Optional[h5py.File] = None
        self._frames_file: Optional[h5py.File] = None
        self._play_file: Optional[h5py.File] = None
        self._zvl_file: Optional[h5py.File] = None

        self._zvl_flat_format: bool = False
        self.flowbody_index: Dict[int, _SeqInfo] = {}
        self.play_index: Dict[int, _SeqInfo] = {}
        self.frames_index: Dict[int, Tuple[str, Dict[str, int]]] = {}
        self.zvl_index: Dict[int, _SeqInfo] = {}

        self._open_files()
        self._build_indexes()

    def _open_files(self) -> None:
        self._flowbody_file = h5py.File(self.flowbody_path, "r")
        self._frames_file = h5py.File(self.frames_path, "r")
        self._play_file = h5py.File(self.play_traces_path, "r")
        if self.zvl_path is not None:
            self._zvl_file = h5py.File(self.zvl_path, "r")

    def _build_indexes(self) -> None:
        self._index_flowbody()
        self._index_play_traces()
        self._index_zvl()
        self._index_frames()

    def _index_flowbody(self) -> None:
        f = self._flowbody_file
        if "sequences" not in f:
            raise KeyError(f"{self.flowbody_path} 缺少 'sequences' 组")
        for seq_name, grp in f["sequences"].items():
            ep_id = int(grp.attrs.get("episode_id", -1))
            if ep_id < 0:
                continue
            if ep_id in self.flowbody_index:
                logger.warning("episode %s 在 FlowBody 中出现多次，使用序列 %s 覆盖之前的 %s", ep_id, seq_name, self.flowbody_index[ep_id].seq_name)
            timestamps = grp["timestamps"][:]
            self.flowbody_index[ep_id] = _SeqInfo(
                seq_name=seq_name,
                timestamps=timestamps,
                text_instruction=str(grp.attrs.get("text_instruction", "")),
                task_category=str(grp.attrs.get("task_category", "")),
            )
        logger.info("FlowBody 索引完成：%d episodes", len(self.flowbody_index))

    def _index_play_traces(self) -> None:
        f = self._play_file
        if "sequences" not in f:
            raise KeyError(f"{self.play_traces_path} 缺少 'sequences' 组")
        for seq_name, grp in f["sequences"].items():
            ep_id = int(grp.attrs.get("episode_id", -1))
            if ep_id < 0:
                continue
            if ep_id in self.play_index:
                logger.warning("episode %s 在 play traces 中出现多次，使用序列 %s 覆盖之前的 %s", ep_id, seq_name, self.play_index[ep_id].seq_name)
            timestamps = grp["timestamps"][:]
            self.play_index[ep_id] = _SeqInfo(
                seq_name=seq_name,
                timestamps=timestamps,
                text_instruction=str(grp.attrs.get("text_instruction", "")),
                task_category=str(grp.attrs.get("task_category", "")),
            )
        logger.info("play traces 索引完成：%d episodes", len(self.play_index))

    def _index_zvl(self) -> None:
        if self._zvl_file is None:
            return
        f = self._zvl_file
        if "sequences" in f:
            self._index_zvl_sequences(f)
        else:
            zvl_key = _first_available_key(f, ZVL_DATASET_KEYS)
            if "episode_id" in f and "step" in f and zvl_key is not None:
                self._index_zvl_flat(f, zvl_key)
            else:
                raise KeyError(
                    f"{self.zvl_path} 缺少 'sequences' 组，且未找到 episode_id/step/{' 或 '.join(ZVL_DATASET_KEYS)} 数据集"
                )
        logger.info("z_vl 索引完成：%d episodes", len(self.zvl_index))

    def _index_zvl_sequences(self, f: h5py.File) -> None:
        self._zvl_flat_format = False
        for seq_name, grp in f["sequences"].items():
            ep_id = int(grp.attrs.get("episode_id", -1))
            if ep_id < 0:
                continue
            zvl_key = _first_available_key(grp, ZVL_DATASET_KEYS)
            if zvl_key is None:
                raise KeyError(f"{self.zvl_path} 序列 {seq_name} 缺少 {ZVL_DATASET_KEYS} 数据集")
            if ep_id in self.zvl_index:
                logger.warning(
                    "episode %s 在 zvl H5 中出现多次，使用序列 %s 覆盖之前的 %s",
                    ep_id,
                    seq_name,
                    self.zvl_index[ep_id].seq_name,
                )
            if "timestamps" in grp:
                timestamps = grp["timestamps"][:]
            elif ep_id in self.flowbody_index:
                timestamps = self.flowbody_index[ep_id].timestamps
            else:
                raise KeyError(f"{self.zvl_path} 序列 {seq_name} 缺少 timestamps，且无法从 FlowBody 对齐")
            self.zvl_index[ep_id] = _SeqInfo(
                seq_name=seq_name,
                timestamps=timestamps,
                text_instruction=str(grp.attrs.get("text_instruction", "")),
                task_category=str(grp.attrs.get("task_category", "")),
                zvl_key=zvl_key,
            )

    def _index_zvl_flat(self, f: h5py.File, zvl_key: str) -> None:
        self._zvl_flat_format = True
        ep_ids = np.asarray(f["episode_id"][:], dtype=int)
        steps = np.asarray(f["step"][:], dtype=int)
        zvl_ds = f[zvl_key]
        if ep_ids.shape[0] != steps.shape[0] or zvl_ds.shape[0] != ep_ids.shape[0]:
            raise ValueError(f"{self.zvl_path} 的 episode_id/step/{zvl_key} 长度不一致")

        ts_arr: Optional[np.ndarray] = None
        if "timestamps" in f:
            ts_arr = np.asarray(f["timestamps"][:], dtype=float)
            if ts_arr.shape[0] != ep_ids.shape[0]:
                raise ValueError(f"{self.zvl_path} 的 timestamps 与 episode_id 长度不一致")

        for ep_id in np.unique(ep_ids):
            mask = ep_ids == ep_id
            if not np.any(mask):
                continue
            indices = np.nonzero(mask)[0]
            ep_steps = steps[indices]
            order = np.argsort(ep_steps)
            sorted_indices = indices[order]
            sorted_steps = ep_steps[order]
            if ts_arr is not None:
                ep_timestamps = ts_arr[sorted_indices]
            else:
                ep_timestamps = sorted_steps.astype(float) / ZVL_DEFAULT_HZ

            self.zvl_index[ep_id] = _SeqInfo(
                seq_name=f"episode_{ep_id}",
                timestamps=ep_timestamps,
                text_instruction="",
                task_category="",
                indices=sorted_indices,
                zvl_key=zvl_key,
            )

    def _index_frames(self) -> None:
        f = self._frames_file
        for grp_name, grp in f.items():
            if not grp_name.startswith("episode_"):
                continue
            ep_attr = grp.attrs.get("episode_id", None)
            ep_id = int(ep_attr) if ep_attr is not None else int(grp_name.split("_")[1])
            view_len: Dict[str, int] = {}
            for v in ("fpv", "tpv"):
                if v in grp:
                    view_len[v] = grp[v].shape[0]
            if not view_len:
                continue
            self.frames_index[ep_id] = (grp_name, view_len)
        logger.info("帧索引完成：%d episodes", len(self.frames_index))

    def close(self) -> None:
        for h5f in (self._flowbody_file, self._frames_file, self._play_file, self._zvl_file):
            if h5f is not None:
                h5f.close()

    def _pick_flowbody_step(self, ep_id: int, timestamp: float) -> Optional[Dict[str, Any]]:
        info = self.flowbody_index.get(ep_id)
        if info is None:
            return None
        seq = self._flowbody_file["sequences"][info.seq_name]
        idx, ts = _nearest_index(info.timestamps, timestamp)

        # FlowBody H5 新格式：直接存储 anchor38，不再包含 root_position/root_orientation/joint_angles
        fields = [
            "anchor38",
            # "actions",
            # "joint_angles",  # 向后兼容旧文件，若不存在会跳过
            # "done_mask",
            # "mc_return",
            # "ar_keyframes_38d",
            # "anchor_t0",
            # "anchor_t1",
            # "z_proj",
            # "score",
        ]
        #存在多个field长度不同的情况，为了避免bug加的，现在只有anchor38，就不需要了
        # valid_lens = [len(seq[k]) for k in fields if k in seq]
        # print(valid_lens)
        # if valid_lens:
        #     max_valid = min(valid_lens)
        #     if idx >= max_valid:
        #         idx = max_valid - 1
        #         ts = float(info.timestamps[idx])
        data: Dict[str, Any] = {}
        for k in fields:
            if k in seq:
                data[k] = seq[k][idx]

        return {
            "seq_name": info.seq_name,
            "step_index": int(idx),
            "aligned_timestamp": ts,
            "text_instruction": info.text_instruction,
            "task_category": info.task_category,
            "data": data,
        }

    def _pick_play_step(self, ep_id: int, timestamp: float) -> Optional[Dict[str, Any]]:
        info = self.play_index.get(ep_id)
        if info is None:
            return None
        seq = self._play_file["sequences"][info.seq_name]
        idx, ts = _nearest_index(info.timestamps, timestamp)
        fields = ["anchor38", 
                #   "actions", "joint_angles", "done_mask"
                  ]
        #存在多个field长度不同的情况，为了避免bug加的，现在只有anchor38，就不需要了
        # valid_lens = [len(seq[k]) for k in fields if k in seq]
        # if valid_lens:
        #     max_valid = min(valid_lens)
        #     if idx >= max_valid:
        #         idx = max_valid - 1
        #         ts = float(info.timestamps[idx])
        data: Dict[str, Any] = {}
        for k in fields:
            if k in seq:
                data[k] = seq[k][idx]
        return {
            "seq_name": info.seq_name,
            "step_index": int(idx),
            "aligned_timestamp": ts,
            "text_instruction": info.text_instruction,
            "task_category": info.task_category,
            "data": data,
        }

    def _pick_zvl_step(self, ep_id: int, timestamp: float) -> Optional[Dict[str, Any]]:
        if self._zvl_file is None:
            return None
        info = self.zvl_index.get(ep_id)
        if info is None:
            return None
        idx, ts = _nearest_index(info.timestamps, timestamp)
        if self._zvl_flat_format:
            if info.indices is None:
                raise RuntimeError(f"{self.zvl_path} 缺少 episode {ep_id} 的索引信息")
            global_idx = int(info.indices[idx])
            zvl_key = info.zvl_key or _first_available_key(self._zvl_file, ZVL_DATASET_KEYS)
            if zvl_key is None:
                raise KeyError(f"{self.zvl_path} 缺少 {ZVL_DATASET_KEYS} 数据集")
            zvl_value = self._zvl_file[zvl_key][global_idx]
        else:
            seq = self._zvl_file["sequences"][info.seq_name]
            zvl_key = info.zvl_key or _first_available_key(seq, ZVL_DATASET_KEYS)
            if zvl_key is None:
                raise KeyError(f"{self.zvl_path} 序列 {info.seq_name} 缺少 {ZVL_DATASET_KEYS} 数据集")
            zvl_value = seq[zvl_key][idx]
        return {
            "seq_name": info.seq_name,
            "step_index": int(idx),
            "aligned_timestamp": ts,
            "text_instruction": info.text_instruction,
            "task_category": info.task_category,
            "zvl": zvl_value,
        }

    def _pick_frame(self, ep_id: int, timestamp: float) -> Optional[Dict[str, Any]]:
        frame_info = self.frames_index.get(ep_id)
        if frame_info is None:
            return None
        grp_name, view_len = frame_info
        if self.view == "both":
            if "fpv" not in view_len or "tpv" not in view_len:
                return None
            num_frames = min(view_len["fpv"], view_len["tpv"])
        else:
            num_frames = view_len.get(self.view, 0)
        if num_frames <= 0:
            return None

        frame_idx, frame_time = _nearest_frame_index(timestamp, num_frames=num_frames, frame_fps=self.frame_fps)
        grp = self._frames_file[grp_name]
        if self.view == "both":
            frame = np.concatenate([grp["fpv"][frame_idx], grp["tpv"][frame_idx]], axis=1)
        else:
            frame = grp[self.view][frame_idx]
        return {
            "frame": frame,
            "frame_index": int(frame_idx),
            "frame_timestamp": frame_idx / self.frame_fps,
            "view": self.view,
        }

    def query(self, episode_id: int, timestamp: float) -> Dict[str, Any]:
        """
        返回指定 episode + timestamp 的对齐信息。
        """
        flow = self._pick_flowbody_step(episode_id, timestamp)
        play = self._pick_play_step(episode_id, timestamp)
        zvl = self._pick_zvl_step(episode_id, timestamp)
        frame = self._pick_frame(episode_id, timestamp)

        if flow is None and play is None and frame is None and zvl is None:
            raise KeyError(f"episode {episode_id} 在已打开的 H5 中均未找到")

        return {
            "episode_id": int(episode_id),
            "query_timestamp": float(timestamp),
            "flowbody": flow,
            "play_traces": play,
            "zvl": zvl,
            "frame": frame,
        }

    def pick_first_available(self) -> Tuple[int, float]:
        """
        便捷找到一个可查询的episode及其中点时间戳（用于demo）。
        优先 FlowBody，然后 play traces。
        """
        if self.flowbody_index:
            ep_id, info = next(iter(self.flowbody_index.items()))
            mid = float(info.timestamps[len(info.timestamps) // 2])
            return ep_id, mid
        if self.play_index:
            ep_id, info = next(iter(self.play_index.items()))
            mid = float(info.timestamps[len(info.timestamps) // 2])
            return ep_id, mid
        raise RuntimeError("没有可用的 episode 索引")


def _summary(sample: Dict[str, Any]) -> str:
    parts = [f"episode={sample['episode_id']}, query_ts={sample['query_timestamp']:.4f}"]
    if sample.get("flowbody"):
        flow = sample["flowbody"]
        parts.append(
            f"FlowBody[{flow['seq_name']}]: step={flow['step_index']}, ts={flow['aligned_timestamp']:.4f}, "
            f"text={flow['text_instruction']!r}"
        )
        parts.append(f"  fields: {list(flow['data'].keys())}")
    if sample.get("play_traces"):
        play = sample["play_traces"]
        parts.append(
            f"play_traces[{play['seq_name']}]: step={play['step_index']}, ts={play['aligned_timestamp']:.4f}, "
            f"text={play['text_instruction']!r}"
        )
        parts.append(f"  fields: {list(play['data'].keys())}")
    if sample.get("zvl"):
        zvl = sample["zvl"]
        shape = np.shape(zvl.get("zvl"))
        parts.append(
            f"zvl[{zvl['seq_name']}]: step={zvl['step_index']}, ts={zvl['aligned_timestamp']:.4f}, "
            f"shape={shape}"
        )
    if sample.get("frame"):
        frame = sample["frame"]
        parts.append(
            f"frame[{frame['view']}]: idx={frame['frame_index']}, ts={frame['frame_timestamp']:.4f}, "
            f"shape={frame['frame'].shape}"
        )
    return "\n".join(parts)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="对齐 FlowBody / 帧 / play traces H5 的查询脚本")
    parser.add_argument("--flowbody", type=Path, default=FLOWBODY_H5, help="FlowBody 50Hz H5 路径 (含 sequences/*)")
    parser.add_argument("--frames", type=Path, default=FLOWBODY_FRAMES_H5, help="leverb_full_frames.h5 路径")
    parser.add_argument("--play-traces", type=Path, default=PLAY_TRACES_50HZ_H5, help="play_traces_preprocessed_50hz.h5 路径")
    parser.add_argument(
        "--zvl",
        type=Path,
        default=ZVL_H5,
        help="预计算 z_vl H5 路径 (支持 sequences/*/{z_vl|zvl} 或扁平 episode_id/step/{z_vl|zvl})",
    )
    parser.add_argument("--frame-fps", type=float, default=DEFAULT_FRAME_FPS, help="帧H5对应的视频fps，默认30")
    parser.add_argument("--view", type=str, default="both", choices=["fpv", "tpv", "both"], help="选择读取哪路图像")
    parser.add_argument("--episode", type=int, help="需要查询的episode id")
    parser.add_argument("--timestamp", type=float, help="需要查询的时间戳（秒）")

    args = parser.parse_args()

    fetcher = AlignedH5Query(
        flowbody_h5=args.flowbody,
        frames_h5=args.frames,
        play_traces_h5=args.play_traces,
        zvl_h5=args.zvl,
        frame_fps=args.frame_fps,
        view=args.view,
    )

    if args.episode is None or args.timestamp is None:
        ep, ts = fetcher.pick_first_available()
        logger.info("未指定 episode/timestamp，使用示例: episode=%s, timestamp=%.4f", ep, ts)
    else:
        ep, ts = args.episode, args.timestamp

    sample = fetcher.query(ep, ts)
    print(_summary(sample))


if __name__ == "__main__":
    main()
