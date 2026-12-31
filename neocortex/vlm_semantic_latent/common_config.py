"""
统一的配置和常量定义
避免在多个文件中重复定义相同的参数
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch

# ============= G1机器人硬件常量 =============
class G1Constants:
    """G1机器人的硬件常量
    
    训练范式：当前离线训练使用 Anchor38 表示（root_pos3 + rot6d6 + joints29）
    """
    
    # ==================== 维度配置 ====================
    # 当前训练唯一表征：Anchor38 (root_pos3 + rot6d6 + joints29)
    
    ANCHOR_DIM = 38           # root_pos(3) + rot6d(6) + joints(29)
    ROOT_POS_DIM = 3          # 根位置
    ROOT_ROT6D_DIM = 6        # 根姿态（6D连续表示）
    LEVERB_JOINT_DIM = 29     # LeVERB 29个关节（保持原始顺序）
    JOINT_DIM = 29            # 等同于 LEVERB_JOINT_DIM
    
    # LeVERB关节名称顺序（与info.json一致）
    LEVERB_JOINT_NAMES = [
        'left_hip_pitch_joint',      # 0
        'right_hip_pitch_joint',     # 1
        'waist_yaw_joint',           # 2
        'left_hip_roll_joint',       # 3
        'right_hip_roll_joint',      # 4
        'waist_roll_joint',          # 5
        'left_hip_yaw_joint',        # 6
        'right_hip_yaw_joint',       # 7
        'waist_pitch_joint',         # 8
        'left_knee_joint',           # 9
        'right_knee_joint',          # 10 ← 关键位置
        'left_shoulder_pitch_joint', # 11
        'right_shoulder_pitch_joint',# 12
        'left_ankle_pitch_joint',    # 13
        'right_ankle_pitch_joint',   # 14
        'left_shoulder_roll_joint',  # 15
        'right_shoulder_roll_joint', # 16
        'left_ankle_roll_joint',     # 17
        'right_ankle_roll_joint',    # 18
        'left_shoulder_yaw_joint',   # 19
        'right_shoulder_yaw_joint',  # 20
        'left_elbow_joint',          # 21
        'right_elbow_joint',         # 22
        'left_wrist_roll_joint',     # 23
        'right_wrist_roll_joint',    # 24
        'left_wrist_pitch_joint',    # 25
        'right_wrist_pitch_joint',   # 26
        'left_wrist_yaw_joint',      # 27
        'right_wrist_yaw_joint',     # 28
    ]
    
    # 机器人物理参数（用于动力学计算和稳定性分析）
    MASS = 47.0  # 机器人总质量（kg）
    COM_HEIGHT = 0.85  # 质心高度（m），站立时距地面的高度
    
    # 关节限制（弧度）- 硬件安全范围
    # 这些限制确保机器人不会超出物理可达范围，避免损坏
    JOINT_LIMITS = {
        'hip_yaw': (-0.802, 0.802),
        'hip_roll': (-0.802, 0.802), 
        'hip_pitch': (-1.047, 4.188),
        'knee_pitch': (-0.087, 2.618),
        'ankle_pitch': (-0.698, 0.524),
        'ankle_roll': (-0.349, 0.349)
    }
    

    
# ============= 训练配置 =============
@dataclass
class BaseTrainingConfig:
    """基础训练配置，其他配置继承此类
    
    这是所有训练配置的基类，包含通用的训练超参数。
    子类可以覆盖这些默认值以适应特定模型的需求。
    """
    batch_size: int = 256           # 批次大小，每次训练使用的样本数
    learning_rate: float = 1e-4    # 学习率，控制参数更新的步长
    num_epochs: int = 100          # 训练轮数，完整遍历数据集的次数
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"  # 自动选择GPU或CPU
    
    # 通用路径和日志配置
    checkpoint_interval: int = 10  # 每10个epoch保存一次模型检查点
    log_interval: int = 100        # 每100个batch打印一次训练日志
    


@dataclass
class RLConfig(BaseTrainingConfig):
    """强化学习（RL）训练的统一配置
    
    用于在线强化学习训练，通过与环境交互来优化策略。
    采用PPO（Proximal Policy Optimization）算法。
    """
    learning_rate: float = 3e-4    # RL通常使用较大的学习率
    gamma: float = 0.99            # 折扣因子，未来奖励的权重
    gae_lambda: float = 0.95       # GAE（广义优势估计）的lambda参数
    clip_epsilon: float = 0.2      # PPO的裁剪参数，限制策略更新幅度
    num_envs: int = 16             # 并行环境数量，加速数据收集
    num_steps: int = 2048          # 每次更新前收集的步数

@dataclass
class ValidationConfig:
    """验证和测试配置
    
    定义模型验证时的参数和安全阈值，确保生成的动作安全可执行。
    """
    num_test_samples: int = 500  # 测试样本数量（减少以加快验证速度）
    batch_size: int = 16         # 验证时的批次大小（较小以节省内存）
    
    # 安全阈值 - 用于检测异常输出
    max_joint_velocity: float = 3.0      # 最大关节速度（rad/s），超过则认为不安全
    max_inference_time: float = 0.01     # 最大推理时间（s），确保实时性
    max_position_error: float = 0.005    # 最大位置误差（m），Ghost Point精度要求


# ============= VLM 语义 latent 训练配置 =============
@dataclass
class VLMSemanticConfig:
    """VLM 语义 latent 模型的默认训练配置"""
    # 路径与设备
    save_dir: str = "/workspace/models/vlm_semantic_latent_v5_full_4/base"
    data_root: str = "/data0/dataset/leverb_full"
    preprocessed_h5: str = "/workspace/data/leverb_processed_true_10hz.h5"
    anchor_h5_path: Optional[str] = None
    frames_root: str = "/data0/dataset/leverb_full/images"
    use_preprocessed_frames: bool = True
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    siglip_path: str = "/workspace/models/siglip-base-patch16-224"

    # 训练基本参数
    batch_size: int = 48
    num_workers: int = 8
    num_epochs_stage1: int = 80
    num_epochs_stage2: int = 80
    lr_stage1: float = 5e-5
    lr_stage2: float = 3e-5
    grad_clip: float = 0.8
    grad_accum_steps: int = 8

    # 保存与评估
    save_interval_epoch: int = 10
    save_every_epoch: bool = True
    save_best: bool = True
    best_metric: str = "recon"
    prior_best_metric: Optional[str] = "prior_recon"
    prior_select_recon_threshold: Optional[float] = 0.4
    prior_eval_interval: int = 1
    prior_eval_stage2_only: bool = True
    prior_eval_max_batches: int = 0

    # 阶段控制与恢复
    force_stage1_from_scratch: bool = False
    resume_stage1_ckpt: Optional[str] = None
    resume_stage2_ckpt: Optional[str] = None

    # 数据采样与多样性
    vlm_sample_fps: int = 10
    video_fps: int = 30
    future_horizon_stage1: int = 10
    future_horizon_stage2: int = 10
    future_stride: int = 1
    episodes_per_batch: int = 16
    max_episodes_per_batch: int = 32

    # 模型结构
    fusion_layers: int = 12
    latent_dim: int = 256
    state_head_hidden_dim: int = 128
    state_head_weight_stage1: float = 0.0
    state_head_weight_stage2: float = 0.0
    state_head_warmup_epochs: int = 0
    state_head_use_mu_post: bool = False
    future_encoder_hidden_dim: int = 384
    future_encoder_layers: int = 2
    future_encoder_heads: int = 6
    motion_decoder_layers: int = 2
    sigma_rho_max: float = 2.0
    sigma_E_max: float = 1.5
    prior_sample_scale: float = 1.0
    post_sample_scale: float = 1.0
    mu_fusion_init: float = 0.0
    force_mu_fusion_stage2: bool = False
    mu_fusion_init_stage2: Optional[float] = None
    latent_drop_prob_stage1: float = 0.05
    latent_drop_prob_stage2: float = 0.05

    # Anchor 增强与模态扰动
    modality_dropout_prob: float = 0.1
    exo_dropout_prob: float = 0.1
    use_strong_aug_stage2: bool = True
    strong_aug_start_epoch_stage2: int = 0
    anchor_noise_scale_stage1: float = 1.0
    anchor_noise_scale_stage2: float = 1.0
    text_only_enable: bool = False
    text_only_ratio: float = 0.0
    text_only_noise_mode: str = "white"
    text_only_noise_size: Tuple[int, int] = (224, 224)

    # Posterior 调度
    posterior_only_epochs_stage1: int = 0
    posterior_transition_epochs_stage1: int = 0
    posterior_only_force_w_rho: float = 0.0
    posterior_only_kl_beta: float = 0.0
    posterior_only_pc_weight: float = 0.0
    posterior_adv_weight_stage1: float = 0.0
    posterior_adv_weight_stage2: float = 0.0
    posterior_future_weight_stage1: float = 0.0
    posterior_future_weight_stage2: float = 0.0
    posterior_deterministic_stage2_epochs: int = 5
    posterior_freeze_stage2_epoch: int = 5
    w_rho_stage1_start: float = 0.0
    w_rho_stage1_target: float = 0.0
    w_rho_stage1_warmup_start: int = 0
    w_rho_stage1_warmup_epochs: int = 0
    w_rho_stage2_start: float = 0.0
    w_rho_stage2_target: float = 0.0
    w_rho_stage2_warmup_start: int = 0
    w_rho_stage2_warmup_epochs: int = 0

    # KL 与先验对齐
    kl_beta_start: float = 0.0
    kl_beta_end: float = 0.18
    kl_beta_warmup_epochs: int = 22
    kl_beta_end_stage1: float = 0.18
    kl_beta_end_stage2: float = 0.18
    kl_beta_warmup_epochs_stage1: int = 22
    kl_beta_warmup_epochs_stage2: int = 22
    kl_beta_delay_extra_stage1: int = 0
    kl_beta_delay_epochs_stage1: Optional[int] = None
    kl_beta_delay_epochs_stage2: int = 0
    kl_detach_posterior: bool = False
    kl_detach_posterior_stage1: bool = False
    kl_detach_posterior_stage2: bool = False
    kl_free_bits_per_dim: float = 0.0
    kl_free_bits_stage2: float = 0.001
    kl_target_stage1: Tuple[float, float] = (1.0, 4.0)
    kl_target_stage2: Tuple[float, float] = (1.2, 4.5)
    kl_target_penalty: float = 0.1

    # PC 与重建辅助
    pc_weight: float = 1.0
    pc_weight_stage1: float = 0.0
    pc_weight_stage2: float = 0.03
    pc_weight_stage2_start: Optional[float] = None
    pc_weight_stage2_warmup_epochs: int = 0
    pc_warmup_epochs_stage1: int = 0
    pc_warmup_epochs_stage2: int = 5
    pc_freeze_epochs_stage2: int = 0
    recon_weight: float = 1.0
    recon_weight_stage1: Optional[float] = None
    recon_weight_stage2: Optional[float] = None
    prior_recon_weight: float = 0.0
    prior_recon_weight_stage1: float = 0.0
    prior_recon_weight_stage2: float = 0.0
    prior_recon_warmup_epochs_stage1: int = 0
    prior_recon_warmup_epochs_stage2: int = 0
    use_recon_time_weights: bool = True
    recon_time_weight_alpha: float = 0.5
    recon_time_weights_stage1: List[float] = field(default_factory=lambda: [2.0, 1.8, 1.5, 1.2, 1.0, 0.8, 0.7, 0.6, 0.5, 0.5])
    recon_time_weights_stage2: List[float] = field(default_factory=lambda: [2.0, 1.8, 1.5, 1.2, 1.0, 0.8, 0.7, 0.6, 0.5, 0.5])

    # 趋势/使用度约束
    use_zonly_aux: bool = True
    zonly_weight_stage1: float = 0.01
    zonly_weight_stage1_max: float = 0.03
    zonly_weight_stage2: float = 0.02
    zonly_lowpass: str = "moving_avg"
    zonly_ma_window: int = 3
    zonly_dct_keep: int = 2
    use_zuse_margin: bool = True
    zuse_margin_start: float = 0.15
    zuse_margin_end: float = 0.20
    zuse_weight: float = 0.04
    # 先验一致性正则
    z_consistency_weight: float = 0.0
    sigma_rho_l2_weight: float = 0.0

    # 判别器
    disc_weight: float = 5e-4
    disc_lambda: float = 1.0
    disc_warmup_epochs: int = 10

    # 文本与VL对齐
    text_proj_dropout: float = 0.1
    text_shuffle_weight: float = 1.2
    text_shuffle_margin: float = 0.06
    text_shuffle_warmup_epochs: int = 6
    text_shuffle_weight_stage2_start: Optional[float] = None
    text_shuffle_weight_stage2_warmup_epochs: int = 0
    use_text_margin: bool = False
    text_margin_start: float = 0.0
    text_margin_end: float = 0.0
    text_margin_weight: float = 0.0
    text_margin_use_shuffle: bool = True
    text_margin_use_zero: bool = True
    use_text_margin_prior_stage2: bool = False
    text_margin_weight_prior_stage2: float = 0.0
    text_margin_prior_warmup_epochs_stage2: int = 0
    text_cond_warmup_epochs: int = 6
    text_cond_scale_end: float = 1.0
    text_cond_scale_stage2_start: Optional[float] = None
    text_cond_scale_stage2_warmup_epochs: int = 0
    vl_weight: float = 0.1
    vl_weight_stage1: float = 0.0
    vl_weight_stage2: float = 0.0
    vl_weight_stage2_schedule: bool = False
    vl_weight_stage2_warmup_epochs: int = 0
    vl_weight_stage2_start: Optional[float] = None
    vl_temperature: float = 0.08
    vl_temperature_stage2_schedule: bool = False
    vl_temperature_stage2_start: float = 0.08
    vl_temperature_stage2_mid: Optional[float] = None
    vl_temperature_stage2_end: float = 0.08
    vl_temperature_stage2_mid_epoch: Optional[int] = None
    vl_temperature_stage2_end_epoch: Optional[int] = None
    vl_temperature_stage2_warmup_epochs: int = 0
    vl_hard_negative: bool = True
    vl_hard_margin: float = 0.1
    vl_hard_weight: float = 0.03
    vl_hard_weight_stage1: Optional[float] = None
    vl_hard_weight_stage2: float = 0.2
    vl_hard_weight_stage2_start: Optional[float] = None
    vl_hard_weight_stage2_delay_epochs: int = 0
    vl_hard_weight_stage2_warmup_epochs: int = 0
    vl_hard_warmup_epochs: int = 6
    vl_hard_warmup_epochs_stage1: int = 6
    vl_hard_warmup_epochs_stage2: int = 2
    vl_hard_text_sim_threshold: float = 0.2
    attr_hard_weight: float = 0.0
    attr_hard_warmup_epochs: int = 0
    attr_hard_weight_fallback: float = 0.5
    attr_min_valid: int = 1
    vl_text_sim_threshold_fallback: float = 0.2
    vl_cross_topk: int = 2
    stage2_resume_skip_warmup: bool = False
    vl_cross_inst_weight: float = 0.2
    vl_cross_task_weight: float = 0.0
    vl_cross_task_weight_stage2: float = 0.05
    vl_same_task_inst_weight: float = 0.0
    vl_mi_weight: float = 0.3
    vl_mi_margin: float = 0.05
    vl_cond_weight: float = 0.0
    vl_cond_weight_stage1: float = 0.0
    vl_cond_weight_stage2: float = 0.2
    vl_cond_weight_stage2_schedule: bool = False
    vl_cond_weight_stage2_warmup_epochs: int = 0
    vl_cond_weight_stage2_start: Optional[float] = None
    vl_cond_use_z: bool = True
    vl_cond_mode: Optional[str] = None
    vl_subtract_alpha_stage1: float = 0.2
    vl_subtract_alpha_stage2: float = 0.0
    vl_subtract_alpha_warmup_epochs_stage1: int = 0
    vl_subtract_alpha_warmup_epochs_stage2: int = 0
    vl_warmup_epochs_stage1: int = 8
    vl_cond_warmup_epochs_stage1: int = 6

    # 指令判别辅助
    instruction_cls_weight: float = 0.0
    instruction_cls_weight_stage1: Optional[float] = None
    instruction_cls_weight_stage2: Optional[float] = None
    instruction_cls_warmup_epochs_stage1: int = 0
    instruction_cls_warmup_epochs_stage2: int = 5
    instruction_lr: Optional[float] = None

    # Stage2 可选解冻 / LoRA
    unfreeze_stage2: bool = False
    lora_stage2: bool = True
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_num_layers: int = 3
    lora_target_mode: str = "attn_mlp"

    # 文本侧 LoRA
    text_lora_stage2: bool = False
    text_lora_rank: int = 8
    text_lora_alpha: int = 16
    text_lora_num_layers: int = 3
    text_lora_target_mode: str = "attn_mlp"

# ============= 路径配置 =============
class PathConfig:
    """统一的路径配置
    
    集中管理所有模型和数据的文件路径，避免硬编码路径散落在各处。
    使用静态方法便于在不实例化的情况下调用。
    """
    
    @staticmethod
    def get_model_paths(base_dir: str) -> Dict[str, str]:
        """获取所有离线训练模型的标准路径
        
        Args:
            base_dir: 项目根目录
            
        Returns:
            包含所有模型路径的字典
        """
        return {
            'ghost_ar': f"{base_dir}/models/g1_ghost_ar.pth",
            'ghost_fm': f"{base_dir}/models/g1_ghost_fm.pth",
            'anyadapter': f"{base_dir}/models/g1_anyadapter.pth",
            'vlm_adapter': f"{base_dir}/models/vlm_scene_adapter"
        }
    
    @staticmethod
    def get_data_paths(base_dir: str) -> Dict[str, str]:
        """获取数据相关路径
        
        Args:
            base_dir: 项目根目录
            
        Returns:
            包含训练数据、检查点、日志等路径的字典
        """
        return {
            'training_data': f"{base_dir}/training_data",
            'checkpoints': f"{base_dir}/checkpoints",
            'logs': f"{base_dir}/logs"
        }
