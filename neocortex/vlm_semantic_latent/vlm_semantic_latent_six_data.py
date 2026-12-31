
import math
import os
import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import BatchSampler, Dataset

from vlm_semantic_latent_six_utils import logger

# 关节顺序与 23-DoF 映射（与 convert_leverb_to_twist.py 保持一致）
LEVERB_29_JOINTS = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]

URDF_29_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# 保留的 URDF29 关节下标（23DoF）；缺失的即为手腕6维
URDF_29_TO_23_IDX = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    22,
    23,
    24,
    25,
)


def _build_wrist_masks() -> tuple:
    """返回 (mask29, mask38)，手腕6维为0，其余为1。"""
    name_to_leverb = {n: i for i, n in enumerate(LEVERB_29_JOINTS)}
    keep = set(URDF_29_TO_23_IDX)
    mask29 = np.ones(29, dtype=np.float32)
    for urdf_idx, name in enumerate(URDF_29_JOINTS):
        leverb_idx = name_to_leverb[name]
        if urdf_idx not in keep:
            mask29[leverb_idx] = 0.0
    mask38 = np.ones(38, dtype=np.float32)
    mask38[9:9 + 29] = mask29
    return mask29, mask38




class DualH5Handle:
    """管理主H5（监督）与可选anchor H5（仅current anchor输入）。"""
    def __init__(self, target_path: Path, anchor_path: Optional[Path] = None):
        self.target_path = Path(target_path)
        self.anchor_path = Path(anchor_path) if anchor_path else None

    def open_target(self):
        return h5py.File(self.target_path, "r")

    def open_anchor(self):
        if self.anchor_path is None:
            return None
        try:
            return h5py.File(self.anchor_path, "r")
        except FileNotFoundError:
            logger.warning(f"anchor_h5_path 不存在，回退到 target_h5: {self.anchor_path}")
            return None
        except Exception as e:
            logger.warning(f"打开 anchor_h5_path 失败，回退到 target_h5: {e}")
            return None

class LeverbFullVLMDataset(Dataset):
    """
    从预处理 HDF5 直接读取 anchor38/text/timestamps 并解码对应视频帧。
    需要预处理文件的 sequences 组包含 episode_id、text_instruction、timestamps、anchor38；

    """

    def __init__(
        self,
        h5_path: Path,
        data_root: Path,
        tokenizer,
        transform=None,
        augment: bool = True,
        use_preprocessed_frames=False,
        frames_root=None,
        future_horizon: int = 10,
        future_stride: int = 1,
        modality_dropout_prob: float = 0.1,
        exo_dropout_prob: float = 0.1,
        anchor_cache_size: int = 128,
        strong_augment: bool = False,
        sample_fps: int = 10,
        video_fps: int = 30,
        anchor_h5_path: Optional[Path] = None,
        text_only_enable: bool = False,
        text_only_ratio: float = 0.0,
        text_only_noise_mode: str = "white",
        text_only_noise_size: Optional[tuple] = None,
        anchor_noise_scale: float = 1.0,
    ):
        super().__init__()
        self.target_h5_path = Path(h5_path)
        self.anchor_h5_path = Path(anchor_h5_path) if anchor_h5_path else None
        self._h5_handle = DualH5Handle(self.target_h5_path, self.anchor_h5_path)
        self.data_root = Path(data_root)
        self.tokenizer = tokenizer
        self.transform = transform
        self.augment = augment
        self.use_preprocessed_frames = use_preprocessed_frames
        if not self.use_preprocessed_frames:
            raise ValueError("use_preprocessed_frames=False 已移除；请使用预处理HDF5帧。")
        self.frames_root = Path(frames_root) if frames_root else self.data_root.parent / f"{self.data_root.name}_frames"
        self.future_horizon = int(future_horizon)
        self.future_stride = int(future_stride)
        self.sample_fps = int(sample_fps)
        self.video_fps = float(video_fps)
        self.h5_fps: Optional[float] = None
        self.sample_stride: int = 1
        self.modality_dropout_prob = float(modality_dropout_prob)
        self.exo_dropout_prob = float(exo_dropout_prob)
        self.anchor_cache_size = max(0, int(anchor_cache_size))
        self.strong_augment = bool(strong_augment)
        self.anchor_noise_scale = float(anchor_noise_scale)
        self.text_only_enable = bool(text_only_enable)
        self.text_only_ratio = float(text_only_ratio)
        self.text_only_noise_mode = str(text_only_noise_mode or "white")
        if text_only_noise_size and len(text_only_noise_size) >= 2:
            self.text_only_noise_size = (int(text_only_noise_size[0]), int(text_only_noise_size[1]))
        else:
            self.text_only_noise_size = (224, 224)
        self.samples = []  # (seq_name, episode_id, frame_idx, text, anchor38, seq_idx)
        # 损坏视频黑名单：记录无法解码的episode_id（必须在_load_h5前初始化）
        self._corrupted_episodes = set()
        # HDF5帧文件路径与句柄（在worker内按需惰性打开，避免跨进程共享句柄导致阻塞）
        self._frames_h5_path = (self.data_root / "leverb_full_frames.h5") if use_preprocessed_frames else None
        self._frames_h5 = None
        # 记录有图像的episode_id，便于识别纯文本样本
        self._episodes_with_frames = self._scan_frames_index() if self.text_only_enable else set()
        self._text_only_episodes: set[int] = set()
        # 有界anchor缓存（LRU），防止无限增长
        self._anchor_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        # 指令/任务类别映射与索引缓存
        self.text2id: Dict[str, int] = {}
        self.task2id: Dict[str, int] = {}
        self.seq_task_category: Dict[str, str] = {}
        self._missing_task_category = 0
        # 统一屏蔽手腕6维（TWIST仅23DoF），加载阶段置零
        self._joint_mask_29, self._anchor_mask_38 = _build_wrist_masks()
        self._load_h5()
        if self.text_only_enable and self._episodes_with_frames:
            self._text_only_episodes = set(self.episode_to_indices.keys()) - self._episodes_with_frames
            if self._text_only_episodes:
                logger.info(f"发现纯文本episode: {len(self._text_only_episodes)}")
        elif self.text_only_enable and not self._episodes_with_frames:
            logger.warning("未能读取帧索引，纯文本episode识别已关闭")
    
    def _load_h5(self):
        logger.info("正在加载HDF5...")
        with self._h5_handle.open_target() as f_target:
            if "sequences" not in f_target:
                raise ValueError("预处理H5缺少 sequences 组")
            seqs_target = f_target["sequences"]

            anchor_f = self._h5_handle.open_anchor()
            anchor_seqs = None
            anchor_names: List[str] = []
            try:
                if anchor_f is not None:
                    if "sequences" not in anchor_f:
                        logger.warning("anchor_h5_path 缺少 sequences 组，回退到 target_h5 anchors")
                    else:
                        anchor_seqs = anchor_f["sequences"]
                        anchor_names = sorted(list(anchor_seqs.keys()))
                        if len(anchor_names) == 0:
                            anchor_seqs = None
                            anchor_names = []

                # 解析H5的实际帧率（优先target_fps），用于抽样与未来步长对齐
                h5_fps = None
                if "target_fps" in f_target.attrs:
                    try:
                        h5_fps = float(f_target.attrs["target_fps"])
                    except Exception:
                        h5_fps = None
                if h5_fps is None:
                    try:
                        first_name = next(iter(seqs_target.keys()))
                        seq0 = seqs_target[first_name]
                        if "timestamps" in seq0:
                            ts = seq0["timestamps"][:5]
                            if len(ts) >= 2:
                                dt = float(np.median(np.diff(ts)))
                                if dt > 0:
                                    h5_fps = 1.0 / dt
                    except Exception:
                        h5_fps = None
                if h5_fps is None:
                    raise ValueError("无法从H5获取帧率，请检查 target_fps 或 timestamps")

                self.h5_fps = h5_fps
                if self.sample_fps <= 0:
                    self.sample_fps = 10
                if h5_fps < self.sample_fps:
                    logger.warning(
                        f"H5帧率({h5_fps:.2f}Hz)低于采样帧率({self.sample_fps}Hz)，使用原始帧率采样"
                    )
                    self.sample_stride = 1
                else:
                    self.sample_stride = max(1, int(round(h5_fps / float(self.sample_fps))))
                    # 若非整除，仍会取最接近的stride并提示
                    if abs(self.sample_stride * self.sample_fps - h5_fps) > 1e-3:
                        logger.warning(
                            f"H5帧率({h5_fps:.2f}Hz)与采样帧率({self.sample_fps}Hz)非整除，"
                            f"使用stride={self.sample_stride}"
                        )
                logger.info(
                    f"H5帧率={h5_fps:.2f}Hz, 采样帧率={self.sample_fps}Hz, stride={self.sample_stride}, video_fps={self.video_fps:.2f}Hz"
                )
                if self.video_fps < self.sample_fps:
                    logger.warning(
                        f"video_fps ({self.video_fps:.2f}) < sample_fps ({self.sample_fps}), 取最近邻帧将产生重复图像"
                    )

                target_names = sorted(list(seqs_target.keys()))
                pairs = []  # (target_seq, anchor_seq or None)
                if anchor_seqs is not None:
                    # 仅按 episode_id 对齐；无匹配则不回退，避免跨任务错配
                    tgt_by_ep = {}
                    for name in target_names:
                        ep = int(seqs_target[name].attrs.get("episode_id", -1))
                        tgt_by_ep.setdefault(ep, []).append(name)
                    anchor_by_ep = {}
                    for name in anchor_names:
                        ep = int(anchor_seqs[name].attrs.get("episode_id", -1))
                        anchor_by_ep.setdefault(ep, []).append(name)
                    common_ep = sorted([e for e in tgt_by_ep.keys() if e in anchor_by_ep and e >= 0])
                    for ep in common_ep:
                        t_names = sorted(tgt_by_ep[ep])
                        a_names = sorted(anchor_by_ep[ep])
                        use_len = min(len(t_names), len(a_names))
                        for i in range(use_len):
                            pairs.append((t_names[i], a_names[i]))
                    if not pairs:
                        logger.warning("未找到 episode_id 对齐的anchor，数据将为空；请检查输入H5")
                if anchor_seqs is None:
                    pairs = [(n, None) for n in target_names]

                if not pairs:
                    logger.warning("未构建到有效的序列配对，数据集为空")

                for tgt_name, anchor_name in pairs:
                    seq = seqs_target[tgt_name]
                    if "timestamps" not in seq or "anchor38" not in seq:
                        continue
                    timestamps = seq["timestamps"][:]
                    anchor_target = seq["anchor38"][:]
                    anchor_input_seq = None
                    if anchor_seqs is not None and anchor_name in anchor_seqs:
                        anchor_input_seq = anchor_seqs[anchor_name].get("anchor38")
                        if anchor_input_seq is not None:
                            anchor_input_seq = anchor_input_seq[:]
                    if anchor_input_seq is None:
                        anchor_input_seq = anchor_target

                    max_len = min(len(timestamps), len(anchor_target), len(anchor_input_seq))
                    if max_len == 0:
                        continue

                    anchor_target = anchor_target[:max_len] * self._anchor_mask_38
                    anchor_input_seq = (anchor_input_seq[:max_len] * self._anchor_mask_38).astype(np.float32)
                    text = seq.attrs.get("text_instruction", "")
                    task_category = seq.attrs.get("task_category", "")
                    ep_id = int(seq.attrs.get("episode_id", -1))
                    if ep_id < 0:
                        continue
                    # 记录该序列的任务类别，并构建指令/任务类别到ID的映射
                    text_s = str(text)
                    task_s = str(task_category)
                    if task_s == "":
                        self._missing_task_category += 1
                    self.seq_task_category[tgt_name] = task_s
                    if text_s not in self.text2id:
                        self.text2id[text_s] = len(self.text2id)
                    if task_s not in self.task2id:
                        self.task2id[task_s] = len(self.task2id)
                    # 按采样帧率下采样（stride由H5帧率与sample_fps计算）
                    for i in range(0, max_len, self.sample_stride):
                        frame_idx = int(round(float(timestamps[i]) * self.video_fps))
                        if frame_idx < 0:
                            frame_idx = 0
                        self.samples.append((tgt_name, ep_id, frame_idx, text, anchor_input_seq[i], i))
            finally:
                if anchor_f is not None:
                    anchor_f.close()

        # 构建 episode -> 样本索引 的映射，并按帧索引排序，便于连续读取
        self.episode_to_indices = {}
        for idx, (_, ep_id, fidx, _, _, _) in enumerate(self.samples):
            self.episode_to_indices.setdefault(ep_id, []).append((fidx, idx))
        for ep, arr in self.episode_to_indices.items():
            arr.sort(key=lambda t: t[0])
            self.episode_to_indices[ep] = [i for _, i in arr]

        logger.info(f"加载完成：{len(self.samples)}个样本，{len(self.episode_to_indices)} 个episodes")
        if self._missing_task_category > 0:
            logger.warning(f"{self._missing_task_category} 个序列缺少 task_category，跨任务硬负样本将部分失效")
        if not self.samples:
            raise RuntimeError("未从H5中加载到有效样本")

    def __len__(self):
        return len(self.samples)
    
    
    def _ensure_frames_h5(self):
        """在各自worker进程内惰性打开HDF5文件，避免父进程打开的句柄被多进程共享造成HDF5全局锁序列化。"""
        if self._frames_h5 is None and self._frames_h5_path is not None and Path(self._frames_h5_path).exists():
            try:
                # 只读方式打开；每个worker单独一个句柄
                self._frames_h5 = h5py.File(self._frames_h5_path, 'r')
                logger.info(f"✅ [pid={os.getpid()}] 打开预处理帧HDF5: {self._frames_h5_path}")
            except Exception as e:
                logger.error(f"打开HDF5失败: {self._frames_h5_path}, 错误: {e}")

    def _scan_frames_index(self) -> set[int]:
        """扫描帧HDF5中的episode键，用于识别无图像的纯文本样本。"""
        frames_path = self._frames_h5_path
        if frames_path is None or not Path(frames_path).exists():
            return set()
        try:
            with h5py.File(frames_path, "r") as f:
                ids = set()
                for name in f.keys():
                    digits = "".join(ch for ch in name if ch.isdigit())
                    if digits:
                        ids.add(int(digits))
                return ids
        except Exception as e:
            logger.warning(f"扫描帧HDF5失败: {frames_path}, 错误: {e}")
            return set()

    def _is_text_only_episode(self, episode_id: int) -> bool:
        if not self.text_only_enable:
            return False
        if self._text_only_episodes:
            return int(episode_id) in self._text_only_episodes
        return False

    def _make_noise_images(self) -> tuple[torch.Tensor, torch.Tensor]:
        """为纯文本样本构造噪声图像（C,H,W，浮点0-1）。"""
        h, w = self.text_only_noise_size
        mode = self.text_only_noise_mode.lower()
        if mode == "zero":
            img = torch.zeros(3, h, w, dtype=torch.float32)
        elif mode == "normal":
            img = torch.randn(3, h, w, dtype=torch.float32) * 0.5 + 0.5
            img = img.clamp(0.0, 1.0)
        else:
            img = torch.rand(3, h, w, dtype=torch.float32)
        return img.clone(), img.clone()

    def __getstate__(self):
        """避免将h5句柄在fork时一同pickle到worker，降低锁竞争。"""
        state = self.__dict__.copy()
        state['_frames_h5'] = None
        state['_anchor_cache'] = OrderedDict()
        return state

    def __del__(self):
        try:
            if getattr(self, '_frames_h5', None) is not None:
                self._frames_h5.close()
        except Exception:
            pass

    def _get_anchor_seq(self, seq_name: str) -> np.ndarray:
        """带LRU的 anchor38 序列获取，避免缓存无界增长。"""
        if seq_name in self._anchor_cache:
            self._anchor_cache.move_to_end(seq_name)
            return self._anchor_cache[seq_name]
        with h5py.File(self.target_h5_path, "r") as f:
            anchor_seq = (f["sequences"][seq_name]["anchor38"][:] * self._anchor_mask_38).astype(np.float32)
        if self.anchor_cache_size > 0:
            while len(self._anchor_cache) >= self.anchor_cache_size:
                self._anchor_cache.popitem(last=False)
            self._anchor_cache[seq_name] = anchor_seq
        return anchor_seq

    def _load_frame_from_hdf5(self, episode_id: int, frame_idx: int, camera: str):
        """从打包的HDF5文件加载帧"""
        if self._frames_h5 is None:
            return None
        
        try:
            episode_key = f"episode_{episode_id:06d}"
            if episode_key not in self._frames_h5:
                return None
            
            episode_group = self._frames_h5[episode_key]
            if camera not in episode_group:
                return None
            
            frames = episode_group[camera]  # [N, H, W, C]
            if len(frames) == 0:
                return None
            if frame_idx >= len(frames):
                frame_idx = len(frames) - 1
            if frame_idx < 0:
                frame_idx = 0
            if frame_idx >= len(frames):
                return None
            
            return frames[frame_idx]  # [H, W, C] uint8
        except Exception as e:
            logger.error(f"从HDF5加载失败 episode_{episode_id:06d}/{camera}/frame_{frame_idx}: {e}")
            return None
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # 防止无限循环：最多重试50次，使用随机跳跃避免连续损坏视频
        max_retries = 50
        is_text_only = False
        for retry in range(max_retries):
            # 使用大步长随机跳跃
            if retry == 0:
                current_idx = idx
            else:
                # 随机大跳跃，避免连续采样损坏区域
                jump = random.randint(100, 1000)
                current_idx = (idx + retry * jump) % len(self.samples)
            
            seq_name, epi_idx, frame_idx, task_text, anchor, seq_idx = self.samples[current_idx]
            is_text_only = self._is_text_only_episode(epi_idx)
            if not is_text_only and self.text_only_ratio > 0.0 and random.random() < self.text_only_ratio:
                is_text_only = True

            # 跳过已知损坏的episode（仅对视觉样本）
            if not is_text_only and epi_idx in self._corrupted_episodes:
                continue

            if self.use_preprocessed_frames and not is_text_only:
                self._ensure_frames_h5()
                if self._frames_h5 is None:
                    raise RuntimeError("预处理帧HDF5不可用；请检查 leverb_full_frames.h5 是否存在且可读。")
                fpv = self._load_frame_from_hdf5(epi_idx, frame_idx, 'fpv')
                tpv = self._load_frame_from_hdf5(epi_idx, frame_idx, 'tpv')
            else:
                fpv, tpv = self._make_noise_images()

            # 如果视频解码失败，标记并继续尝试下一个
            if not is_text_only and (fpv is None or tpv is None):
                self._corrupted_episodes.add(epi_idx)
                continue
            
            # 解码成功，继续处理
            break
        else:
            # 重试超限，使用第一个有效样本（极少发生）
            logger.error(f"Failed to load valid sample after {max_retries} retries, using fallback")
            # 返回索引0的样本
            return self.__getitem__(0) if idx != 0 else self._get_dummy_sample()

        # 先转换格式 [H,W,C] -> [C,H,W] 并归一化到[0,1]
        fpv, tpv = self._ensure_chw(fpv), self._ensure_chw(tpv)

        # 在归一化/随机增强前先估计视角置信度，避免标准化后阈值失效
        if is_text_only:
            view_confidence = torch.tensor([0.5, 0.5], dtype=fpv.dtype)
        else:
            view_confidence = self._compute_view_confidence(fpv, tpv)

        # 然后应用transform
        if self.transform:
            fpv = self.transform(fpv)
            tpv = self.transform(tpv)

        # 模态dropout：仅作为视觉增强，不影响域标签
        modality_label = 0 if is_text_only else 1
        if not is_text_only:
            if random.random() < self.modality_dropout_prob:
                # 全视觉置零，模拟缺视角
                fpv = torch.zeros_like(fpv)
                tpv = torch.zeros_like(tpv)
                view_confidence = torch.tensor([0.0, 0.0], dtype=fpv.dtype)
            elif random.random() < self.exo_dropout_prob:
                # 仅drop第三视角
                tpv = torch.zeros_like(tpv)
                view_confidence = torch.tensor([1.0, 0.0], dtype=fpv.dtype)
        
        anchor38 = anchor.astype(np.float32) * self._anchor_mask_38

        # 可选增强：仅对关节/根姿态添加微噪声
        if self.augment:
            # 保守的 anchor 抖动，降低噪声以避免模型学会忽略 anchor
            noise_scale = (1.5 if self.strong_augment else 1.0) * self.anchor_noise_scale
            joint_pos_noise = np.random.normal(0, np.deg2rad(0.25 * noise_scale), size=anchor38[9:].shape).astype(np.float32)
            root_rot_noise = np.random.normal(0, np.deg2rad(0.15 * noise_scale), size=anchor38[3:9].shape).astype(np.float32)
            root_pos_noise = np.random.normal(0, 0.0025 * noise_scale, size=anchor38[:3].shape).astype(np.float32)
            anchor38 = anchor38.copy()
            anchor38[9:] += joint_pos_noise
            anchor38[3:9] += root_rot_noise
            anchor38[:3] += root_pos_noise
        anchor38 = anchor38 * self._anchor_mask_38

        # 指令/任务类别ID（先用规范化指令获取 ID，再做增强）
        task_category = self.seq_task_category.get(seq_name, "")
        task_text = self._normalize_text(task_text)
        attrs = self._parse_attrs(task_text)
        if task_category == "":
            task_category = self._build_task_category(attrs)
            self.seq_task_category[seq_name] = task_category
            if task_category not in self.task2id:
                self.task2id[task_category] = len(self.task2id)
        instruction_id = self.text2id.get(str(task_text), -1)
        task_category_id = self.task2id.get(task_category, -1)

        # 文本 token（增强后用于编码）
        if self.augment:
            task_text = self._augment_text(task_text)
            task_text = self._synonym_augment(task_text)
        task_text = self._normalize_text(task_text)
        token_out = self.tokenizer(
            task_text,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        text_tokens = token_out["input_ids"].squeeze(0)
        text_attn_mask = token_out.get("attention_mask", torch.ones_like(text_tokens))

        sample = {
            "img_ego": fpv,
            "img_exo": tpv,
            "text_tokens": text_tokens,
            "text_attn_mask": text_attn_mask,
            "anchor38": torch.from_numpy(anchor38),
            "view_confidence": view_confidence,
            "modality_label": torch.tensor(modality_label, dtype=torch.long),
            "instruction_id": torch.tensor(instruction_id, dtype=torch.long),
            "task_category_id": torch.tensor(task_category_id, dtype=torch.long),
            "attr_verb_id": torch.tensor(attrs.get("verb_id", -1), dtype=torch.long),
            "attr_object_id": torch.tensor(attrs.get("object_id", -1), dtype=torch.long),
            "attr_color_id": torch.tensor(attrs.get("color_id", -1), dtype=torch.long),
            "attr_shade_id": torch.tensor(attrs.get("shade_id", -1), dtype=torch.long),
            "attr_material_id": torch.tensor(attrs.get("material_id", -1), dtype=torch.long),
            "attr_side_id": torch.tensor(attrs.get("side_id", -1), dtype=torch.long),
            "episode_id": torch.tensor(int(epi_idx), dtype=torch.long),
            "seq_name": str(seq_name),
        }
        anchor_seq = self._get_anchor_seq(seq_name)
        # 未来H步锚点序列：以采样帧率为基准换算到H5索引，不足重复最后一帧
        # 可选时间warp/jitter：仅强增强时启用
        time_scale = 1.0
        if self.strong_augment:
            time_scale = random.uniform(0.9, 1.1)
        future_indices = []
        base_stride = max(1, int(round(self.future_stride * self.sample_stride)))
        for k in range(1, self.future_horizon + 1):
            stride_eff = max(1, int(round(base_stride * time_scale)))
            idx_k = seq_idx + k * stride_eff
            idx_k = min(idx_k, len(anchor_seq) - 1)
            future_indices.append(idx_k)
        future_anchors = [anchor_seq[i].astype(np.float32) for i in future_indices]
        future_anchors = np.stack(future_anchors, axis=0)  # [H,38]
        # 以当前锚点为基准的残差目标
        future_delta = future_anchors - anchor38
        if self.strong_augment:
            # 轻量姿态 jitter
            future_delta += np.random.normal(0, np.deg2rad(0.5), size=future_delta.shape).astype(np.float32)
        sample["future_anchor38"] = torch.from_numpy(future_delta)  # [H,38], H=future_horizon
        return sample

    def _ensure_chw(self, img):
        """确保图像为 [C,H,W] 格式，处理torchvision的[H,W,C]输出"""
        if isinstance(img, torch.Tensor):
            if img.ndim == 3:
                # 如果最后一个维度是颜色通道（小于第一个维度），转换为[C,H,W]
                if img.shape[2] < img.shape[0]:  # [H,W,C] -> [C,H,W]
                    return img.permute(2, 0, 1).float() / 255.0  # normalize to [0,1]
                # 已是 [C,H,W]，若为整数类型则归一化到[0,1]
                if not img.dtype.is_floating_point:
                    return img.float() / 255.0
            return img
        elif isinstance(img, np.ndarray):
            if img.ndim == 3 and img.shape[-1] in [1, 3, 4]:  # [H,W,C]
                return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            return torch.from_numpy(img)
        return img

    def _compute_view_confidence(self, fpv: torch.Tensor, tpv: torch.Tensor) -> torch.Tensor:
        """
        简易遮挡置信度：按亮度标准差与极端曝光判定，归一化为两视角权重。
        """
        def score(img: torch.Tensor):
            std = img.std()
            mean = img.mean()
            if mean < 0.05 or mean > 0.95 or std < 0.02:
                return 0.1
            return float(std.clamp(min=0.02, max=0.4) / 0.4)
        s_fpv = score(fpv)
        s_tpv = score(tpv)
        total = s_fpv + s_tpv + 1e-6
        return torch.tensor([s_fpv / total, s_tpv / total], dtype=torch.float32)
    
    def _augment_text(self, text: str) -> str:
        """文本增强：dropout；强增强时增加mask/交换。"""
        words = text.split()
        if len(words) <= 3:
            return text
        if len(words) <= 3:
            return text
        kept = [w for w in words if random.random() > 0.1]
        if len(kept) == 0:
            kept = [words[0]]
        if self.strong_augment and len(kept) > 3:
            tokens = kept[:]
            # 随机mask/替换
            for i in range(len(tokens)):
                r = random.random()
                if r < 0.1:
                    pad_token = getattr(self.tokenizer, "pad_token", None)
                    tokens[i] = pad_token if pad_token else "the"
                elif r < 0.2 and i + 1 < len(tokens):
                    tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
            kept = tokens
        return " ".join(kept)

    def _synonym_augment(self, text: str) -> str:
        """轻量同义改写：替换少量常见词，保持语义一致。"""
        synonyms = {
            "left": ["left", "lhs", "l"],
            "right": ["right", "rhs", "r"],
            "front": ["front", "forward"],
            "back": ["back", "backward"],
            "grab": ["grab", "pick"],
            "pick": ["pick", "grab"],
            "place": ["place", "put"],
            "color": ["color", "colour"],
        }
        words = text.split()
        if len(words) <= 3:
            return text
        for i, w in enumerate(words):
            key = w.lower()
            if key in synonyms and random.random() < 0.15:
                words[i] = random.choice(synonyms[key])
        return " ".join(words)

    @staticmethod
    def _parse_attrs(text: str) -> Dict[str, int]:
        """
        解析 verb/object/颜色/材质/方位等属性，返回离散 id（未命中为 -1）。
        verb_id: 常见动词
        object_id: 常见物体/家具
        color_id: 基础颜色
        shade_id: 明暗修饰（dark/light）
        material_id: 皮/木/塑/金属/布
        side_id: left/right/front/back/center/middle
        """
        t = text.lower()
        verb_vocab = [
            "stand", "get", "rise", "head", "go", "walk", "approach",
            "reach", "stretch", "extend", "sit", "step", "move",
        ]
        object_vocab = [
            "chair", "officechair", "office chair", "stool", "sofa", "couch", "bed", "table", "desk",
        ]
        colors = ["red", "blue", "green", "yellow", "black", "white", "orange", "pink", "purple", "brown", "gray", "grey", "cyan"]
        shades = ["dark", "light"]
        materials = ["leather", "wood", "wooden", "plastic", "metal", "fabric", "cloth"]
        sides = ["left", "right", "front", "back", "center", "middle"]

        def find_id(lst):
            for i, w in enumerate(lst):
                if re.search(rf"\\b{re.escape(w)}\\b", t):
                    return i
            return -1

        verb_id = find_id(verb_vocab)
        object_id = find_id(object_vocab)
        color_id = find_id(colors)
        shade_id = find_id(shades)
        material_id = find_id(materials)
        side_id = find_id(sides)

        return {
            "verb_id": verb_id,
            "object_id": object_id,
            "color_id": color_id,
            "shade_id": shade_id,
            "material_id": material_id,
            "side_id": side_id,
        }

    @staticmethod
    def _build_task_category(attrs: Dict[str, int]) -> str:
        """基于解析属性生成 fallback 任务类别，增强跨任务硬负样本。"""
        verb_id = attrs.get("verb_id", -1)
        object_id = attrs.get("object_id", -1)
        side_id = attrs.get("side_id", -1)
        color_id = attrs.get("color_id", -1)
        shade_id = attrs.get("shade_id", -1)
        material_id = attrs.get("material_id", -1)
        return f"v{verb_id}_o{object_id}_s{side_id}_c{color_id}_sh{shade_id}_m{material_id}"

    @staticmethod
    def _normalize_text(text: str) -> str:
        """轻量归一化：去特殊符号、小写、压缩空格。"""
        try:
            text = str(text).replace('</s>', '')
        except Exception:
            text = str(text)
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
    
    def _get_dummy_sample(self):
        """返回dummy样本（极少使用，仅作为fallback）"""
        dummy_img = torch.zeros(3, 224, 224)
        tok = self.tokenizer("dummy", padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        dummy_text = tok["input_ids"].squeeze(0)
        dummy_mask = tok.get("attention_mask", torch.ones_like(dummy_text))
        dummy_anchor = torch.zeros(38)
        dummy_future = torch.zeros(self.future_horizon, 38)
        return {
            "img_ego": dummy_img,
            "img_exo": dummy_img,
            "text_tokens": dummy_text,
            "text_attn_mask": dummy_mask,
            "anchor38": dummy_anchor,
            "view_confidence": torch.tensor([0.5, 0.5]),
            "future_anchor38": dummy_future,
            "modality_label": torch.tensor(1, dtype=torch.long),
        }
class EpisodeBatchSampler(BatchSampler):
    """
    按episode成组、每个episode取连续帧的批采样器，减少HDF5随机跳转。

    改进：为了增加 VL 对齐的负样本多样性，增加了参数来控制 batch 内的 episode 多样性。
    - 当 episodes_per_batch 较小（如 4-8）时，同一 batch 中有更多不同的 episode，
      从而导致更多不同的文本指令，改善 VL 对齐的负样本区分度。
    """
    def __init__(self, dataset: 'LeverbFullVLMDataset', batch_size: int,
                 episodes_per_batch: int = 16, drop_last: bool = False,
                 increase_diversity: bool = True,
                 max_episodes_per_batch: int = 16):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.episodes_per_batch = max(1, int(episodes_per_batch))
        self.drop_last = drop_last
        self.episode_ids = list(getattr(dataset, 'episode_to_indices', {}).keys())
        # 新增参数：如果启用多样性增强，则在保持 batch_size 不变的前提下，
        # 尝试增加 episodes_per_batch 以获得更多不同的文本
        self.increase_diversity = bool(increase_diversity)
        self.max_episodes_per_batch = max(1, int(max_episodes_per_batch))

    def __iter__(self):
        ep_ids = self.episode_ids[:]
        random.shuffle(ep_ids)
        i = 0
        n = len(ep_ids)
        while i < n:
            # 当启用多样性增强时，适度增加采样的 episode 数（上限 max_episodes_per_batch），
            # 但保持 batch_size 不变（每个 episode 采样更少的样本）
            effective_eps_per_batch = self.episodes_per_batch
            if self.increase_diversity and self.episodes_per_batch < 16:
                effective_eps_per_batch = min(self.max_episodes_per_batch, self.episodes_per_batch + 4)
            elif self.increase_diversity:
                effective_eps_per_batch = min(self.max_episodes_per_batch, self.episodes_per_batch + 2)

            cur_eps = ep_ids[i:i + effective_eps_per_batch]
            batch_indices: List[int] = []
            # 将batch容量均分给每个episode
            per_ep = max(1, self.batch_size // max(1, len(cur_eps)))
            for ep in cur_eps:
                idxs = self.dataset.episode_to_indices.get(ep, [])
                if not idxs:
                    continue
                if len(idxs) <= per_ep:
                    start = 0
                else:
                    start = random.randint(0, len(idxs) - per_ep)
                batch_indices.extend(idxs[start:start + per_ep])
                if len(batch_indices) >= self.batch_size:
                    break
            # 不足则补齐（不丢弃）
            if len(batch_indices) < self.batch_size and not self.drop_last and len(batch_indices) > 0:
                while len(batch_indices) < self.batch_size:
                    ep = random.choice(cur_eps)
                    idxs = self.dataset.episode_to_indices.get(ep, [])
                    if not idxs:
                        break
                    batch_indices.append(random.choice(idxs))
            if len(batch_indices) == self.batch_size or (not self.drop_last and len(batch_indices) > 0):
                yield batch_indices[:self.batch_size]
            i += effective_eps_per_batch

    def __len__(self) -> int:
        # 实际每个epoch产生的批次数等于“episode组”的数量：每组产出1个batch
        # 因此应按 episodes 的分组数计算，而不是按样本数/批大小
        return math.ceil(len(self.episode_ids) / max(1, self.episodes_per_batch))
