#!/usr/bin/env python3
"""
LeVERB本地数据预处理器（适配已下载的parquet数据集）
从/data0/dataset/leverb_full/直接读取数据，无需HuggingFace在线下载

数据结构：
- data/chunk-*/episode_*.parquet: 运动学数据（23个关节，30个body positions）
- meta/episodes.jsonl: episode元数据（任务描述）
- videos/chunk-*/episode_*.mp4: 视频数据（fpv_cam, tpv_cam）
"""

import numpy as np
import h5py
import json
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm
import logging
from dataclasses import dataclass
import glob

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LeVERBConfig:
    """LeVERB预处理配置"""
    # 数据路径
    data_root: str = "/data0/dataset/leverb_full"
    
    # 采样配置
    source_fps: int = 30              # LeVERB原始帧率
    target_fps: int = 120             # 目标帧率（r=4 插值 30Hz→120Hz）
    
    # 关节配置（35维 = 根6DoF + LeVERB 29关节）
    leverb_joint_dim: int = 29        # LeVERB的29个关节（不含根位姿）
    root_6dof_dim: int = 6            # 根位姿6DoF (position xyz + orientation rpy)
    full_state_dim: int = 35          # 完整状态 = 6 + 29
    
    # 数据过滤
    min_trajectory_length: float = 1.0  # 最短轨迹长度（秒）
    max_trajectory_length: float = 10.0 # 最长轨迹长度（秒）
    
    # 是否处理视频（视频很大，可选）
    process_videos: bool = False
    image_resize: Tuple[int, int] = (640, 480)
    
    # 输出配置
    output_format: str = "hdf5"


def quaternion_to_euler(quat: np.ndarray) -> np.ndarray:
    """将四元数转换为欧拉角 (roll, pitch, yaw)
    
    Args:
        quat: [T, 4] 四元数数组，格式为 [x, y, z, w]
    
    Returns:
        euler: [T, 3] 欧拉角数组 (roll, pitch, yaw) 单位：弧度
    """
    if quat.ndim == 1:
        quat = quat.reshape(1, -1)
    
    # scipy使用[x,y,z,w]格式
    rotations = Rotation.from_quat(quat)
    euler = rotations.as_euler('xyz', degrees=False)
    
    return euler


class LeVERBLocalPreprocessor:
    """LeVERB本地数据预处理器"""
    
    def __init__(self, config: LeVERBConfig = None, logger=None):
        self.config = config or LeVERBConfig()
        
        # 加载元数据
        self.logger = logger or logging.getLogger(__name__)
        self.episodes_meta = self._load_episodes_meta()
        
        self.logger.info(f"初始化LeVERB本地预处理器")
        self.logger.info(f"数据根目录: {self.config.data_root}")
        self.logger.info(f"Episode数量: {len(self.episodes_meta)}")
    
    def _load_episodes_meta(self) -> Dict[int, Dict]:
        """加载episodes.jsonl元数据"""
        meta_file = Path(self.config.data_root) / "meta" / "episodes.jsonl"
        
        if not meta_file.exists():
            logger.warning(f"元数据文件不存在: {meta_file}")
            return {}
        
        episodes = {}
        with open(meta_file, 'r') as f:
            for line in f:
                ep = json.loads(line)
                episodes[ep['episode_index']] = ep
        
        logger.info(f"✅ 加载了 {len(episodes)} 条episode元数据")
        return episodes
    
    def _load_parquet_episode(self, episode_id: int) -> Optional[Dict]:
        """加载单个parquet episode文件
        
        需要安装pyarrow: pip3 install pyarrow
        """
        try:
            import pandas as pd
        except ImportError:
            logger.error("需要安装pandas: pip3 install pandas pyarrow")
            return None
        
        # 查找episode文件（在chunk-*目录下）
        data_dir = Path(self.config.data_root) / "data"
        parquet_files = list(data_dir.glob(f"chunk-*/episode_{episode_id:06d}.parquet"))
        
        if not parquet_files:
            logger.warning(f"未找到episode {episode_id}的parquet文件")
            return None
        
        parquet_file = parquet_files[0]
        
        try:
            df = pd.read_parquet(parquet_file)
            
            # 列名兼容处理：不同版本字段名可能不同
            # 关节角：优先使用 observation.joint_pos（LeVERB实际字段），否则回退到 observation.qpos
            joint_col = None
            if 'observation.joint_pos' in df.columns:
                joint_col = 'observation.joint_pos'
            elif 'observation.qpos' in df.columns:
                joint_col = 'observation.qpos'
            else:
                raise KeyError("未找到关节角列：期待'observation.joint_pos'或'observation.qpos'")
            
            # body位置：可能不存在
            body_col = 'observation.body_pos' if 'observation.body_pos' in df.columns else None
            # body姿态（四元数）：用于提取根姿态
            body_quat_col = 'observation.body_quat' if 'observation.body_quat' in df.columns else None
            # 可选：body 线速度/角速度
            body_vel_col = None
            for candidate in ['observation.body_vel', 'observation.body_linvel']:
                if candidate in df.columns:
                    body_vel_col = candidate
                    break
            body_angvel_col = None
            for candidate in ['observation.body_ang_vel', 'observation.body_angvel']:
                if candidate in df.columns:
                    body_angvel_col = candidate
                    break
            
            # 提取数据
            joint_positions = np.array(df[joint_col].tolist())  # [T, 29] LeVERB的29个关节
            
            # 提取action数据（关节角度增量）
            actions = None
            if 'action' in df.columns:
                actions = np.array(df['action'].tolist())  # [T, 29] 关节角度增量
            
            # 正确读取body_positions: parquet中每个cell是ndarray，需要nested stack
            if body_col and body_col in df.columns:
                body_positions = np.stack([np.stack(row) for row in df[body_col].values])  # [T, 30, 3]
            else:
                body_positions = None
            
            # 正确读取body_quaternions
            if body_quat_col and body_quat_col in df.columns:
                body_quaternions = np.stack([np.stack(row) for row in df[body_quat_col].values])  # [T, 30, 4]
            else:
                body_quaternions = None

            body_velocities = None
            if body_vel_col and body_vel_col in df.columns:
                body_velocities = np.stack([np.stack(row) for row in df[body_vel_col].values])  # [T,30,3]
            body_ang_velocities = None
            if body_angvel_col and body_angvel_col in df.columns:
                body_ang_velocities = np.stack([np.stack(row) for row in df[body_angvel_col].values])  # [T,30,3]
            
            # 验证形状
            if body_positions is not None:
                expected_shape = (len(df), 30, 3)
                if body_positions.shape != expected_shape:
                    logger.warning(f"episode {episode_id}: body_positions形状异常 {body_positions.shape}，期望 {expected_shape}")
                    body_positions = None
            
            if body_quaternions is not None:
                expected_shape = (len(df), 30, 4)
                if body_quaternions.shape != expected_shape:
                    logger.warning(f"episode {episode_id}: body_quaternions形状异常 {body_quaternions.shape}，期望 {expected_shape}")
                    body_quaternions = None
                else:
                    # LeVERB元数据标注为[w, x, y, z]，SciPy/本工程统一使用[x, y, z, w]
                    body_quaternions = body_quaternions[..., [1, 2, 3, 0]]
            
            data = {
                'joint_positions': joint_positions,                      # [T, 29] LeVERB的29个关节
                'actions': actions,                                      # [T, 29] 关节角度增量
                'body_positions': body_positions,                        # [T, 30, 3] 或 None
                'body_quaternions': body_quaternions,                    # [T, 30, 4] 或 None
                'timestamps': np.array(df['timestamp'].tolist()) if 'timestamp' in df.columns else None,
                'task_name': df['info.task_name'].iloc[0] if 'info.task_name' in df.columns else 'unknown',
                'task_category': df['info.objective_category'].iloc[0] if 'info.objective_category' in df.columns else 'unknown',
                'body_velocities': body_velocities,
                'body_ang_velocities': body_ang_velocities,
            }
            
            return data
            
        except Exception as e:
            logger.warning(f"加载episode {episode_id}失败: {e}")
            return None
    
    def process_single_episode(self, episode_id: int) -> Optional[Dict[str, Any]]:
        """处理单个episode"""
        try:
            # 1. 加载parquet数据
            data = self._load_parquet_episode(episode_id)
            if data is None:
                return None
            
            # 2. 读取原始30Hz数据
            joint_positions = data['joint_positions']  # [T, 29] LeVERB的29个关节（弧度）
            actions = data['actions']                  # [T, 29] 关节角度增量
            body_positions = data['body_positions']    # [T, 30, 3]
            body_quaternions = data['body_quaternions'] # [T, 30, 4]
            body_velocities = data.get('body_velocities')  # [T,30,3] 可选
            body_ang_velocities = data.get('body_ang_velocities')  # [T,30,3] 可选
            
            # 3. 过滤时长
            duration = len(joint_positions) / self.config.source_fps
            if duration < self.config.min_trajectory_length or \
               duration > self.config.max_trajectory_length:
                logger.debug(f"跳过episode {episode_id}：时长{duration:.2f}s")
                return None
            
            T = len(joint_positions)
            
            # 4. 提取根位置、根姿态与其他关节的原始序列（30Hz）
            if body_positions is not None:
                root_position_world = body_positions[:, 0, :]  # pelvis的xyz [T, 3]
                root_position_relative = root_position_world - root_position_world[0:1, :]
                joint_positions_world = body_positions[:, 1:, :]  # 其他body的全局位置 [T, 29, 3]
            else:
                logger.warning(f"episode {episode_id}: 缺少body_positions，根/关节位置设为0")
                root_position_relative = np.zeros((T, 3), dtype=np.float32)
                joint_positions_world = None
            
            root_quat = None
            joint_quaternions = None
            if body_quaternions is not None:
                if body_quaternions.ndim == 3 and body_quaternions.shape[1] >= 1 and body_quaternions.shape[2] == 4:
                    root_quat = body_quaternions[:, 0, :]  # [T, 4]
                    joint_quaternions = body_quaternions[:, 1:, :]  # [T, 29, 4]
                elif body_quaternions.ndim == 2 and body_quaternions.shape[1] == 4:
                    root_quat = body_quaternions
                    joint_quaternions = None
                else:
                    logger.warning(f"episode {episode_id}: body_quaternions维度异常 {body_quaternions.shape}，根姿态/关节姿态设为0")
                    root_quat = None
                    joint_quaternions = None
            else:
                logger.warning(f"episode {episode_id}: 缺少body_quaternions，根姿态/关节姿态设为0")
            
            # 5. 按目标帧率进行时间重采样（缺省120Hz）。当target_fps==source_fps时等价于直通。
            src_fps = self.config.source_fps
            tgt_fps = self.config.target_fps
            t_src = np.arange(T, dtype=np.float64) / float(src_fps)
            src_end_time = t_src[-1] if T > 0 else 0.0
            if tgt_fps != src_fps:
                # 保证目标时间戳严格落在源时间范围内，避免Slerp越界
                T_tgt = max(1, int(np.round(src_end_time * tgt_fps)) + 1)
                t_tgt = np.linspace(t_src[0], src_end_time, T_tgt, dtype=np.float64)
            else:
                T_tgt = T
                t_tgt = t_src
            
            def _interp_array(y: np.ndarray) -> np.ndarray:
                """对二维数组按时间轴插值，优先三次样条，长度不足4时退化为线性。"""
                if y is None:
                    return None
                if y.ndim == 1:
                    y = y[:, None]
                if len(t_src) >= 4:
                    cs = CubicSpline(t_src, y, axis=0)
                    return cs(t_tgt)
                else:
                    # 线性插值逐维处理
                    out = np.zeros((len(t_tgt), y.shape[1]), dtype=np.float64)
                    for d in range(y.shape[1]):
                        out[:, d] = np.interp(t_tgt, t_src, y[:, d])
                    return out
            
            # 6.1 关节角：角度展开→插值→重新包装到[-pi, pi]
            joints_unwrapped = np.unwrap(joint_positions.astype(np.float64), axis=0)
            if tgt_fps != src_fps:
                joints_unwrapped_tgt = _interp_array(joints_unwrapped)
            else:
                joints_unwrapped_tgt = joints_unwrapped
            joint_angles_tgt = ((joints_unwrapped_tgt + np.pi) % (2 * np.pi)) - np.pi
            
            # 6.2 根位置：插值
            root_pos_tgt = _interp_array(root_position_relative) if tgt_fps != src_fps else root_position_relative
            
            # 6.3 根姿态：优先四元数Slerp，再转Euler；无四元数时对Euler展开后插值
            target_time = t_tgt if tgt_fps != src_fps else t_src
            if len(t_src) > 0:
                target_time = np.clip(target_time, t_src[0], t_src[-1])
            target_len = len(target_time)
            if root_quat is not None and len(t_src) >= 2:
                try:
                    rot = Rotation.from_quat(root_quat)
                    slerp = Slerp(t_src, rot)
                    rot_tgt = slerp(target_time)
                    root_orientation_quat = rot_tgt.as_quat()
                    root_orientation_euler = rot_tgt.as_euler('xyz', degrees=False)
                except Exception as e:
                    logger.warning(f"episode {episode_id}: 根姿态Slerp失败({e})，回退到Euler插值")
                    root_euler_src = quaternion_to_euler(root_quat)
                    root_euler_unwrap = np.unwrap(root_euler_src, axis=0)
                    root_orientation_euler = _interp_array(root_euler_unwrap) if tgt_fps != src_fps else root_euler_unwrap
                    root_orientation_quat = Rotation.from_euler('xyz', root_orientation_euler).as_quat()
            else:
                # 无姿态信息，填充为单位旋转
                root_orientation_quat = np.tile(np.array([0, 0, 0, 1], dtype=np.float64), (target_len, 1))
                root_orientation_euler = np.zeros((target_len, 3), dtype=np.float64)
            
            # 6.4 关节空间位置/姿态插值（如果可用）
            joint_position_tgt = None
            if joint_positions_world is not None:
                joint_position_tgt = np.zeros((target_len, joint_positions_world.shape[1], 3), dtype=np.float64)
                for j in range(joint_positions_world.shape[1]):
                    joint_position_tgt[:, j, :] = _interp_array(joint_positions_world[:, j, :]) if tgt_fps != src_fps else joint_positions_world[:, j, :]
            
            joint_orientation_tgt = None
            if joint_quaternions is not None and len(t_src) >= 1:
                orient_list = []
                for j in range(joint_quaternions.shape[1]):
                    try:
                        rot = Rotation.from_quat(joint_quaternions[:, j, :])
                        if len(t_src) >= 2:
                            rot_interp = Slerp(t_src, rot)(target_time) if tgt_fps != src_fps else rot
                        else:
                            rot_interp = rot
                        orient_list.append(rot_interp.as_quat())
                    except Exception as e:
                        if j == 0:
                            logger.warning(f"episode {episode_id}: 关节姿态插值失败({e})，使用零填充")
                        orient_list.append(np.tile(np.array([0, 0, 0, 1], dtype=np.float64), (target_len, 1)))
                joint_orientation_tgt = np.stack(orient_list, axis=1)  # [T_tgt, 29, 4]
            
            # 6.5 actions重建/插值：优先使用数据集提供的action（30Hz），缺失时才用角度差分
            def angle_diff_min(a1: np.ndarray, a0: np.ndarray) -> np.ndarray:
                return ((a1 - a0 + np.pi) % (2 * np.pi)) - np.pi

            if actions is not None:
                # 数据集action定义为“每帧的关节角增量”（源帧率），上采样时先转角速度再插值，最后还原为目标帧率下的增量
                actions_unwrapped = np.unwrap(actions.astype(np.float64), axis=0)
                if tgt_fps != src_fps:
                    joint_vel_src = actions_unwrapped * src_fps            # rad/s
                    joint_vel_tgt = _interp_array(joint_vel_src)           # 插值到目标时间戳
                    actions_tgt = joint_vel_tgt / tgt_fps                  # 每帧增量 (目标fps)
                else:
                    actions_tgt = actions_unwrapped
                # 将增量限制到[-pi, pi]
                actions_tgt = ((actions_tgt + np.pi) % (2 * np.pi)) - np.pi
            else:
                # 无action时用关节角差分作为近似
                actions_tgt = np.zeros((joint_angles_tgt.shape[0], joint_positions.shape[1]), dtype=np.float64)
                actions_tgt[1:, :] = angle_diff_min(joint_angles_tgt[1:, :], joint_angles_tgt[:-1, :])

            joint_angle_vel = actions_tgt * self.config.target_fps  # rad/s
            
            # 6.6 根线速度与角速度（优先使用数据集提供的测量值）
            if body_velocities is not None:
                root_lin_vel_src = body_velocities[:, 0, :]
                root_linear_velocity = _interp_array(root_lin_vel_src) if tgt_fps != src_fps else root_lin_vel_src
            else:
                root_linear_velocity = np.zeros((target_len, 3), dtype=np.float64)
                root_linear_velocity[1:, :] = (root_pos_tgt[1:, :] - root_pos_tgt[:-1, :]) * self.config.target_fps

            if body_ang_velocities is not None:
                root_ang_vel_src = body_ang_velocities[:, 0, :]
                root_angular_velocity = _interp_array(root_ang_vel_src) if tgt_fps != src_fps else root_ang_vel_src
            else:
                # 近似为Euler展开后的差分
                root_orientation_unwrap = np.unwrap(root_orientation_euler, axis=0)
                root_angular_velocity = np.zeros_like(root_orientation_euler)
                root_angular_velocity[1:, :] = (root_orientation_unwrap[1:, :] - root_orientation_unwrap[:-1, :]) * self.config.target_fps

            # 6.7 关节位置速度（可选）
            joint_position_vel = None
            if body_velocities is not None:
                joint_vel_src = body_velocities[:, 1:, :]
                joint_position_vel = np.zeros((target_len, joint_vel_src.shape[1], 3), dtype=np.float64)
                for j in range(joint_vel_src.shape[1]):
                    joint_position_vel[:, j, :] = _interp_array(joint_vel_src[:, j, :]) if tgt_fps != src_fps else joint_vel_src[:, j, :]
            elif joint_position_tgt is not None:
                joint_position_vel = np.zeros_like(joint_position_tgt)
                joint_position_vel[1:, :, :] = (joint_position_tgt[1:, :, :] - joint_position_tgt[:-1, :, :]) * self.config.target_fps
            
            # 7. 获取任务描述
            meta = self.episodes_meta.get(episode_id, {})
            tasks = meta.get('tasks', ['unknown'])
            text_instruction = tasks[0] if tasks else 'unknown'
            task_category = data['task_category']
            
            return {
                'timestamps': np.arange(target_len) / float(self.config.target_fps),
                'root_position': root_pos_tgt.astype(np.float32),
                'root_orientation': root_orientation_quat.astype(np.float32),  # 四元数 [x,y,z,w]
                'root_orientation_euler': root_orientation_euler.astype(np.float32),  # 便于阅读的欧拉角
                'root_linear_velocity': root_linear_velocity.astype(np.float32),
                'root_angular_velocity': root_angular_velocity.astype(np.float32),
                'joint_angles': joint_angles_tgt.astype(np.float32),
                'joint_angle_vel': joint_angle_vel.astype(np.float32),
                'actions': actions_tgt.astype(np.float32),
                'joint_position': None if joint_position_tgt is None else joint_position_tgt.astype(np.float32),
                'joint_orientation': None if joint_orientation_tgt is None else joint_orientation_tgt.astype(np.float32),
                'joint_position_vel': None if joint_position_vel is None else joint_position_vel.astype(np.float32),
                'text_instruction': text_instruction,
                'task_category': task_category,
                'original_duration': duration,
                'episode_id': episode_id,
                'constraints': [],
            }
            
        except Exception as e:
            logger.warning(f"处理episode {episode_id}失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def save_to_hdf5(self, processed_samples: List[Dict], output_path: str):
        """保存处理后的数据为HDF5格式"""
        logger.info(f"正在保存到HDF5: {output_path}")
        
        with h5py.File(output_path, 'w') as f:
            sequences_group = f.create_group('sequences')
            
            for i, sample in enumerate(tqdm(processed_samples, desc="保存HDF5")):
                seq_name = f"seq_{i:05d}"
                seq_group = sequences_group.create_group(seq_name)
                
                # 保存核心数据
                seq_group.create_dataset('timestamps', data=sample['timestamps'])
                if sample.get('root_position') is not None:
                    seq_group.create_dataset('root_position', data=sample['root_position'])
                if sample.get('root_orientation') is not None:
                    seq_group.create_dataset('root_orientation', data=sample['root_orientation'])
                if sample.get('root_orientation_euler') is not None:
                    seq_group.create_dataset('root_orientation_euler', data=sample['root_orientation_euler'])
                if sample.get('root_linear_velocity') is not None:
                    seq_group.create_dataset('root_linear_velocity', data=sample['root_linear_velocity'])
                if sample.get('root_angular_velocity') is not None:
                    seq_group.create_dataset('root_angular_velocity', data=sample['root_angular_velocity'])
                if sample.get('joint_angles') is not None:
                    seq_group.create_dataset('joint_angles', data=sample['joint_angles'])
                if sample.get('joint_angle_vel') is not None:
                    seq_group.create_dataset('joint_angle_vel', data=sample['joint_angle_vel'])
                if sample.get('actions') is not None:
                    seq_group.create_dataset('actions', data=sample['actions'])
                if sample.get('joint_position') is not None:
                    seq_group.create_dataset('joint_position', data=sample['joint_position'])
                if sample.get('joint_orientation') is not None:
                    seq_group.create_dataset('joint_orientation', data=sample['joint_orientation'])
                if sample.get('joint_position_vel') is not None:
                    seq_group.create_dataset('joint_position_vel', data=sample['joint_position_vel'])
                if 'mc_return' in sample:
                    seq_group.create_dataset('mc_return', data=sample['mc_return'])
                if 'done_mask' in sample:
                    seq_group.create_dataset('done_mask', data=sample['done_mask'])
                if sample.get('ar_keyframes_38d') is not None:
                    seq_group.create_dataset('ar_keyframes_38d', data=sample['ar_keyframes_38d'])
                if sample.get('anchor_t0') is not None and sample.get('anchor_t1') is not None:
                    seq_group.create_dataset('anchor_t0', data=sample['anchor_t0'])
                    seq_group.create_dataset('anchor_t1', data=sample['anchor_t1'])
                if sample.get('z_proj') is not None:
                    seq_group.create_dataset('z_proj', data=sample['z_proj'])
                if sample.get('score') is not None:
                    seq_group.create_dataset('score', data=sample['score'])
                if sample.get('fm_candidates') is not None:
                    seq_group.create_dataset('fm_candidates', data=sample['fm_candidates'])
                if sample.get('fm_seeds') is not None:
                    seq_group.create_dataset('fm_seeds', data=sample['fm_seeds'])
                if sample.get('fm_phys') is not None:
                    seq_group.create_dataset('fm_phys', data=sample['fm_phys'])
                if sample.get('fm_vel') is not None:
                    seq_group.create_dataset('fm_vel', data=sample['fm_vel'])
                if sample.get('fm_labels') is not None:
                    lbl_group = seq_group.create_group('labels')
                    labels = sample['fm_labels']
                    for k, v in labels.items():
                        lbl_group.create_dataset(k, data=v)
                
                # 保存元数据
                seq_group.attrs['text_instruction'] = sample['text_instruction']
                seq_group.attrs['task_category'] = sample['task_category']
                seq_group.attrs['original_duration'] = sample['original_duration']
                seq_group.attrs['episode_id'] = sample['episode_id']
                
                # 保存约束（为每个时间步保存独立的JSON字符串）
                constraints_json_list = [json.dumps(c).encode() for c in sample.get('constraints', [])]
                seq_group.create_dataset('constraints', 
                                        data=np.array(constraints_json_list, dtype='S'))
            
            # 保存全局元数据
            f.attrs['total_sequences'] = len(processed_samples)
            f.attrs['source_fps'] = self.config.source_fps
            f.attrs['target_fps'] = self.config.target_fps
            f.attrs['joint_angle_dim'] = self.config.leverb_joint_dim
            f.attrs['root_position_dim'] = 3
            f.attrs['root_orientation_dim'] = 4  # 四元数
            f.attrs['dataset_source'] = 'LeVERB-Bench-Local'
            f.attrs['data_root'] = self.config.data_root
        
        logger.info(f"✅ 保存完成: {len(processed_samples)} 条序列")
    
    def process_all_episodes(self, output_path: str, max_episodes: int = None):
        """处理所有episodes"""
        # 获取所有episode IDs
        episode_ids = sorted(self.episodes_meta.keys())
        
        if max_episodes:
            episode_ids = episode_ids[:max_episodes]
        
        logger.info(f"开始处理 {len(episode_ids)} 个episodes...")
        
        processed_samples = []
        for ep_id in tqdm(episode_ids, desc="预处理LeVERB"):
            processed = self.process_single_episode(ep_id)
            
            if processed is not None:
                processed_samples.append(processed)
        
        logger.info(f"✅ 成功处理 {len(processed_samples)}/{len(episode_ids)} 个episodes")
        
        # 保存为HDF5
        self.save_to_hdf5(processed_samples, output_path)
        
        # 统计信息
        self._print_statistics(processed_samples)
        
        return output_path
    
    def _print_statistics(self, samples: List[Dict]):
        """打印统计信息"""
        logger.info("\n" + "="*60)
        logger.info("LeVERB预处理统计")
        logger.info("="*60)
        
        task_counts = {}
        total_duration = 0
        if len(samples) == 0:
            logger.info("总样本数: 0")
            logger.info("总时长: 0.0s (0.00h)")
            logger.info("平均时长: 0.00s")
            logger.info("\n任务类别分布: (无)")
            logger.info("="*60 + "\n")
            return
        for sample in samples:
            task = sample['task_category']
            task_counts[task] = task_counts.get(task, 0) + 1
            total_duration += sample['original_duration']
        
        logger.info(f"总样本数: {len(samples)}")
        logger.info(f"总时长: {total_duration:.1f}s ({total_duration/3600:.2f}h)")
        logger.info(f"平均时长: {total_duration/len(samples):.2f}s")
        logger.info("\n任务类别分布:")
        for task, count in sorted(task_counts.items()):
            logger.info(f"  {task}: {count} ({100*count/len(samples):.1f}%)")
        
        logger.info("="*60 + "\n")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='LeVERB本地数据预处理')
    parser.add_argument('--data_root', type=str, 
                       default='/home/lingmisaki/Workspace/motion_dataset/leverb-hf/LeVERB-Bench-Dataset/',
                       help='LeVERB数据集根目录')
    parser.add_argument('--output', type=str, 
                       default='/home/lingmisaki/Workspace/motion_dataset/leverb-hf/leverb_FlowBody.h5',
                       help='输出HDF5文件路径（35维：根6DoF + 29关节）')
    parser.add_argument('--max_episodes', type=int, default=None,
                       help='最大处理episode数（调试用）')
    parser.add_argument('--target_fps', type=int, default=50,
                        help='输出目标帧率（例如 30 用于AR，120用于FM；不填则使用配置默认值）')
    # parser.add_argument('--export_both', action='store_true', default=False,
    #                     help='一次性导出两份数据：30Hz（AR）和120Hz（FM）。输出文件名在指定路径基础上追加 _30hz/_120hz 后缀')
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 单份或双份导出
    try:
        # 初始化预处理器
        config = LeVERBConfig(data_root=args.data_root, target_fps=args.target_fps)
        preprocessor = LeVERBLocalPreprocessor(config, logger=logger)
        
        # 处理数据集
        output_file = preprocessor.process_all_episodes(
            output_path=str(output_path),
            max_episodes=args.max_episodes
        )
        
        logger.info(f"\n🎉 预处理完成！输出文件: {output_file}")
        logger.info(f"📈 输出帧率 target_fps={config.target_fps} Hz")
        logger.info(f"💡 可用于训练: python train_offline_models.py --data_source leverb --data_path {output_file}")
            
    except Exception as e:
        logger.error(f"\n❌ 预处理失败: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
