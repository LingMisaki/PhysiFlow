"""
VLM语义Latent训练脚本 - 基于LeVERB-Bench + G1实测数据

- 输出：256 维 z_vl（语义 latent）
- 架构：SigLiP(冻结) + 双路 Attention Pooling + 融合 Transformer + 运动学编码器
- 损失：未来10步anchor38重建 + KL + 对抗模态判别（可选），推理用先验采样
- 训练：阶段1冻结编码器 → 阶段2视觉顶层插入 LoRA 轻量适配（默认）
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

def _configure_torch_threads() -> None:
    env_threads = os.environ.get("OMP_NUM_THREADS") or os.environ.get("OMP_NUM_THREAD")
    if env_threads:
        try:
            torch.set_num_threads(int(env_threads))
        except Exception:
            pass
    else:
        torch.set_num_threads(4)


_configure_torch_threads()
from torch.utils.data import DataLoader

try:
    import torchvision.transforms as T
except ImportError:
    T = None

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from vlm_semantic_latent_six_data import LeverbFullVLMDataset, EpisodeBatchSampler
from vlm_semantic_latent_six_loss import VLMTrainingLoss
from vlm_semantic_latent_six_model import VLMSemanticLatentModel
from vlm_semantic_latent_six_train import train_one_epoch, evaluate_prior
from vlm_semantic_latent_six_utils import (
    apply_lora_to_siglip_vision_top_layers,
    apply_lora_to_siglip_text_top_layers,
    init_torch_sharing_strategy,
    load_siglip_models,
    logger,
    validate_config,
)

init_torch_sharing_strategy()


def _safe_load_state_dict(model: torch.nn.Module, state: dict, *, verbose: bool = True):
    """Load state_dict skipping shape-mismatched keys (compat for no-anchor)."""
    def _reshape_tensor(src: torch.Tensor, target: torch.Tensor) -> Optional[torch.Tensor]:
        try:
            new_t = target.clone().zero_()
            slices = tuple(slice(0, min(sa, ta)) for sa, ta in zip(src.shape, target.shape))
            new_t[slices] = src.to(device=target.device, dtype=target.dtype)[slices]
            return new_t
        except Exception:
            return None

    if not isinstance(state, dict):
        logger.warning("state_dict is not a dict; skip load")
        return
    model_state = model.state_dict()
    filtered = {}
    dropped = []
    for k, v in state.items():
        if k in model_state:
            target = model_state[k]
            if getattr(target, "shape", None) == getattr(v, "shape", None):
                filtered[k] = v
            else:
                # 兼容去掉 anchor token / current_anchor 的权重，或 LoRA/头部形状变更：截取/填零到目标形状
                new_v = None
                if k.endswith("fusion_modality_embed") and getattr(v, "shape", [0])[0] >= target.shape[0]:
                    new_v = v[: target.shape[0]]
                elif k.endswith("future_encoder.step_proj.weight") and getattr(v, "shape", [0, 0])[1] >= target.shape[1]:
                    new_v = v[:, : target.shape[1]]
                else:
                    new_v = _reshape_tensor(v, target)
                if new_v is not None and getattr(new_v, "shape", None) == target.shape:
                    filtered[k] = new_v
                else:
                    dropped.append((k, tuple(v.shape), tuple(target.shape)))
    if filtered:
        model.load_state_dict(filtered, strict=False)
    else:
        logger.warning("no matching params to load; checkpoint/model mismatch")
    if verbose and dropped:
        msg = "; ".join([f"{k}: ckpt{cs} -> model{ms}" for k, cs, ms in dropped])
        logger.warning(f"skip shape-mismatched params: {msg}")

def main():
    """主训练流程 - 需要先提供SigLiP编码器和数据根目录"""
    # 直接导入common_config模块，避免触发包级__init__.py
    import sys
    from pathlib import Path
    import importlib.util
    
    # 加载 common_config 模块
    config_path = Path(__file__).parent / "common_config.py"
    spec = importlib.util.spec_from_file_location("common_config", config_path)
    common_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common_config)
    VLMSemanticConfig = common_config.VLMSemanticConfig
    
    from dataclasses import asdict

    
    # ========== 新增：支持 JSON 配置文件加载 ==========
    import json
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', type=str, default=None, help='JSON 配置文件')
    args, _ = parser.parse_known_args()
    
    json_overrides = {}
    if args.config:
        try:
            with open(args.config, 'r', encoding='utf-8') as f:
                json_overrides = json.load(f)
            logger.info(f"✅ 从 JSON 加载配置覆盖: {args.config}")
        except Exception as e:
            logger.warning(f"⚠️ 无法加载 JSON 配置 {args.config}: {e}")
    # ========== 配置加载代码结束 ==========
    
    cfg = VLMSemanticConfig()
    config = asdict(cfg)
    if json_overrides:
        unknown = set(json_overrides) - set(config)
        if unknown:
            raise ValueError(f"JSON 配置包含未知字段: {sorted(unknown)}")
    config.update(json_overrides)  # 应用 JSON 配置覆盖
    validate_config(config)
    force_stage1_from_scratch = bool(config['force_stage1_from_scratch'])
    config['force_stage1_from_scratch'] = force_stage1_from_scratch
    # 路径转 Path，resume 可按需覆盖
    config['save_dir'] = Path(config['save_dir'])
    config['data_root'] = Path(config['data_root'])
    config['preprocessed_h5'] = Path(config['preprocessed_h5'])
    config['frames_root'] = Path(config['frames_root']) if config.get('frames_root') else None
    resume_stage1_ckpt = config.get('resume_stage1_ckpt')
    resume_stage2_ckpt = config.get('resume_stage2_ckpt')
    if force_stage1_from_scratch:
        resume_stage1_ckpt = None
        resume_stage2_ckpt = None
    config['resume_stage1_ckpt'] = resume_stage1_ckpt
    config['resume_stage2_ckpt'] = resume_stage2_ckpt
    config['save_dir'].mkdir(parents=True, exist_ok=True)
    # 若已存在阶段1最优权重，则默认直接从阶段2恢复，避免重复跑阶段1（除非强制 stage1）
    if (not force_stage1_from_scratch) and (not config['resume_stage2_ckpt']) and (not config.get('resume_stage1_ckpt')):
        try:
            _best_stage1 = config['save_dir'] / 'best.pth'
            if _best_stage1.exists():
                config['resume_stage2_ckpt'] = str(_best_stage1)
        except Exception:
            pass
    
    logger.info("VLM Semantic Latent training script initialized")
    logger.info(f"Config: {config}")
    
    # 设置设备为GPU 0
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    # 保持配置中的 device 与实际选择一致，避免criterion等模块落在不同设备
    try:
        config['device'] = str(device)
    except Exception:
        pass
    if torch.cuda.is_available():
        logger.info(f'GPU Name: {torch.cuda.get_device_name(0)}')
        logger.info(f'CUDA Version: {torch.version.cuda}')
        logger.info(f'PyTorch Version: {torch.__version__}')
    
    # 加载预训练的SigLiP编码器（需要 transformers>=4.37）
    siglip_path = config.get('siglip_path', '/workspace/models/siglip-base-patch16-224')
    logger.info(f'Loading SigLIP model from: {siglip_path}')
    siglip_vision_model, siglip_text_model, tokenizer = load_siglip_models(model_path=siglip_path)
    # 将模型移到指定设备
    siglip_vision_model = siglip_vision_model.to(device)
    siglip_text_model = siglip_text_model.to(device)
    
    # 数据集与预处理
    if T is not None:
        base_transform = T.Compose([
            T.Resize((234, 234)),
            T.RandomCrop((224, 224)),
            T.RandomHorizontalFlip(p=0.5),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        base_transform = nn.Identity()
    # 是否使用预处理帧（大幅提速）
    use_frames = config.get('use_preprocessed_frames', False)
    frames_root = config.get('frames_root', '/data0/dataset/leverb_full/images')
    def build_dataset(
        horizon: int,
        strong_aug: bool,
        transform,
        augment: bool = True,
        modality_dropout_prob: Optional[float] = None,
        exo_dropout_prob: Optional[float] = None,
        anchor_noise_scale: Optional[float] = None,
        text_only_enable: Optional[bool] = None,
        text_only_ratio: Optional[float] = None,
        text_only_noise_mode: Optional[str] = None,
        text_only_noise_size: Optional[tuple] = None,
    ):
        mod_drop = config.get('modality_dropout_prob', 0.1) if modality_dropout_prob is None else modality_dropout_prob
        exo_drop = config.get('exo_dropout_prob', 0.1) if exo_dropout_prob is None else exo_dropout_prob
        anchor_noise = config.get('anchor_noise_scale_stage1', 1.0) if anchor_noise_scale is None else anchor_noise_scale
        text_only_en = config.get('text_only_enable', False) if text_only_enable is None else text_only_enable
        text_only_r = config.get('text_only_ratio', 0.0) if text_only_ratio is None else text_only_ratio
        text_only_mode = config.get('text_only_noise_mode', 'white') if text_only_noise_mode is None else text_only_noise_mode
        text_only_size = config.get('text_only_noise_size') if text_only_noise_size is None else text_only_noise_size
        return LeverbFullVLMDataset(
            config['preprocessed_h5'],
            config['data_root'],
            tokenizer,
            transform=transform,
            augment=augment,
            use_preprocessed_frames=use_frames,
            frames_root=frames_root,
            future_horizon=horizon,
            future_stride=config.get('future_stride', 1),
            sample_fps=config.get('vlm_sample_fps', 10),
            video_fps=config.get('video_fps', 30),
            modality_dropout_prob=mod_drop,
            exo_dropout_prob=exo_drop,
            strong_augment=strong_aug,
            anchor_h5_path=config.get('anchor_h5_path'),
            anchor_noise_scale=anchor_noise,
            text_only_enable=text_only_en,
            text_only_ratio=text_only_r,
            text_only_noise_mode=text_only_mode,
            text_only_noise_size=text_only_size,
        )

    horizon_stage1 = config.get('future_horizon_stage1', 10)
    # 默认与阶段1保持一致，除非显式指定 future_horizon_stage2
    horizon_stage2 = config.get('future_horizon_stage2', horizon_stage1)
    train_ds = build_dataset(
        horizon_stage1,
        strong_aug=False,
        transform=base_transform,
        anchor_noise_scale=config.get('anchor_noise_scale_stage1', 1.0),
    )
    num_instruction_classes = len(getattr(train_ds, "text2id", {}))
    def build_dataloader(ds: Dataset, increase_diversity: bool = True):
        # 启用多样性增强：增加 batch 内的 episode 数量以提升 VL 对齐的负样本多样性
        eps_per_batch = int(config.get('episodes_per_batch', 16))
        max_eps_per_batch = int(config.get('max_episodes_per_batch', 32))
        sampler_local = EpisodeBatchSampler(
            ds,
            batch_size=config['batch_size'],
            episodes_per_batch=eps_per_batch,
            drop_last=False,
            increase_diversity=increase_diversity,
            max_episodes_per_batch=max_eps_per_batch,
        )
        loader_kwargs = dict(num_workers=config['num_workers'], pin_memory=True)
        if config['num_workers'] > 0:
            loader_kwargs.update(dict(persistent_workers=True, prefetch_factor=2))
        return DataLoader(ds, batch_sampler=sampler_local, **loader_kwargs)

    train_loader = build_dataloader(train_ds)
    prior_eval_ds = build_dataset(
        horizon_stage1,
        strong_aug=False,
        transform=base_transform,
        augment=False,
        modality_dropout_prob=0.0,
        exo_dropout_prob=0.0,
        anchor_noise_scale=config.get('anchor_noise_scale_stage1', 1.0),
        text_only_enable=False,
        text_only_ratio=0.0,
    )
    prior_eval_loader = build_dataloader(prior_eval_ds, increase_diversity=False)
    
    # 模型与损失（阶段1使用 horizon_stage1 的模型）
    model = VLMSemanticLatentModel(
        siglip_vision_model,
        siglip_text_model,
        horizon=horizon_stage1,
        latent_dim=int(config.get('latent_dim', 256)),
        fusion_layers=int(config.get('fusion_layers', 12)),
        mu_fusion_init=config.get('mu_fusion_init', 0.0),
        state_head_hidden_dim=config.get('state_head_hidden_dim', 128),
        future_encoder_hidden_dim=int(config.get('future_encoder_hidden_dim', 384)),
        future_encoder_layers=int(config.get('future_encoder_layers', 2)),
        future_encoder_heads=int(config.get('future_encoder_heads', 6)),
        motion_decoder_layers=int(config.get('motion_decoder_layers', 2)),
        sigma_rho_max=float(config.get('sigma_rho_max', 2.0)),
        sigma_E_max=float(config.get('sigma_E_max', 1.5)),
        prior_sample_scale=float(config.get('prior_sample_scale', 1.0)),
        post_sample_scale=float(config.get('post_sample_scale', 1.0)),
    )
    # 确保模型在正确的设备上
    model = model.to(device)
    logger.info(f'Model moved to {next(model.parameters()).device}')
    criterion = VLMTrainingLoss(
        latent_dim=int(config.get('latent_dim', 256)),
        kl_beta_start=config.get('kl_beta_start', 0.0),
        kl_beta_end=config.get('kl_beta_end', 0.18),
        kl_beta_warmup_epochs=config.get('kl_beta_warmup_epochs', 22),
        kl_free_bits_per_dim=config.get('kl_free_bits_per_dim', 0.0),
        disc_weight=config.get('disc_weight', 2e-3),
        disc_lambda=config.get('disc_lambda', 1.0),
        disc_warmup_epochs=config.get('disc_warmup_epochs', 10),
        pc_weight=config.get('pc_weight', 1.0),
        pc_weight_stage1=config.get('pc_weight_stage1'),
        pc_weight_stage2=config.get('pc_weight_stage2'),
        pc_warmup_epochs_stage2=config.get('pc_warmup_epochs_stage2', 0),
        recon_time_weight_alpha=config.get('recon_time_weight_alpha', 0.5),
        use_recon_time_weights=config.get('use_recon_time_weights', False),
        recon_time_weights_stage1=config.get('recon_time_weights_stage1'),
        recon_time_weights_stage2=config.get('recon_time_weights_stage2'),
        recon_weight=config.get('recon_weight', 1.0),
        prior_recon_weight=config.get('prior_recon_weight', 0.0),
        prior_recon_weight_stage1=config.get('prior_recon_weight_stage1'),
        prior_recon_weight_stage2=config.get('prior_recon_weight_stage2'),
        vl_weight=config.get('vl_weight', 0.1),
        vl_temperature=config.get('vl_temperature', 0.07),
        vl_weight_stage1=config.get('vl_weight_stage1'),
        vl_weight_stage2=config.get('vl_weight_stage2'),
        vl_weight_stage2_schedule=config.get('vl_weight_stage2_schedule', False),
        vl_weight_stage2_warmup_epochs=config.get('vl_weight_stage2_warmup_epochs', 0),
        vl_weight_stage2_start=config.get('vl_weight_stage2_start'),
        vl_hard_negative=config.get('vl_hard_negative', False),
        vl_hard_margin=config.get('vl_hard_margin', 0.1),
        vl_hard_weight=config.get('vl_hard_weight', 0.2),
        vl_hard_weight_stage1=config.get('vl_hard_weight_stage1'),
        vl_hard_weight_stage2=config.get('vl_hard_weight_stage2'),
        vl_hard_warmup_epochs=config.get('vl_hard_warmup_epochs', 0),
        vl_cross_inst_weight=config.get('vl_cross_inst_weight', 0.5),
        vl_cross_task_weight=config.get('vl_cross_task_weight', 0.25),
        vl_same_task_inst_weight=config.get('vl_same_task_inst_weight', 0.0),
        vl_cross_topk=config.get('vl_cross_topk', 2),
        vl_mi_margin=config.get('vl_mi_margin', 0.05),
        vl_mi_weight=config.get('vl_mi_weight', 0.2),
        text_proj_dropout=config.get('text_proj_dropout', 0.1),
        vl_cond_weight=config.get('vl_cond_weight', 0.0),
        vl_cond_weight_stage1=config.get('vl_cond_weight_stage1'),
        vl_cond_weight_stage2=config.get('vl_cond_weight_stage2'),
        vl_cond_weight_stage2_schedule=config.get('vl_cond_weight_stage2_schedule', False),
        vl_cond_weight_stage2_warmup_epochs=config.get('vl_cond_weight_stage2_warmup_epochs', 0),
        vl_cond_weight_stage2_start=config.get('vl_cond_weight_stage2_start'),
        vl_cond_use_z=config.get('vl_cond_use_z', True),
        vl_cond_mode=config.get('vl_cond_mode'),
        vl_subtract_alpha_stage1=config.get('vl_subtract_alpha_stage1', 1.0),
        vl_subtract_alpha_stage2=config.get('vl_subtract_alpha_stage2', 1.0),
        vl_subtract_alpha_warmup_epochs_stage1=config.get('vl_subtract_alpha_warmup_epochs_stage1', 0),
        vl_subtract_alpha_warmup_epochs_stage2=config.get('vl_subtract_alpha_warmup_epochs_stage2', 0),
        instruction_cls_weight=config.get('instruction_cls_weight', 0.0),
        instruction_cls_weight_stage1=config.get('instruction_cls_weight_stage1'),
        instruction_cls_weight_stage2=config.get('instruction_cls_weight_stage2'),
        instruction_cls_warmup_epochs_stage2=config.get('instruction_cls_warmup_epochs_stage2', 0),
        num_instruction_classes=num_instruction_classes,
        kl_target_stage1=tuple(config.get('kl_target_stage1', (1.0, 4.0))),
        kl_target_stage2=tuple(config.get('kl_target_stage2', (1.2, 4.5))),
        kl_target_penalty=config.get('kl_target_penalty', 0.1),
        use_zonly_aux=config.get('use_zonly_aux', True),
        zonly_weight_stage1=config.get('zonly_weight_stage1', 0.0),
        zonly_weight_stage1_max=config.get('zonly_weight_stage1_max'),
        zonly_weight_stage2=config.get('zonly_weight_stage2', 0.0),
        zonly_lowpass=config.get('zonly_lowpass', 'moving_avg'),
        zonly_ma_window=config.get('zonly_ma_window', 3),
        zonly_dct_keep=config.get('zonly_dct_keep', 2),
        zonly_horizon=horizon_stage1,
        use_zuse_margin=config.get('use_zuse_margin', False),
        zuse_margin_start=config.get('zuse_margin_start', 0.0),
        zuse_margin_end=config.get('zuse_margin_end', 0.0),
        zuse_weight=config.get('zuse_weight', 0.0),
        use_text_margin=config.get('use_text_margin', False),
        text_margin_start=config.get('text_margin_start', 0.0),
        text_margin_end=config.get('text_margin_end', 0.0),
        text_margin_weight=config.get('text_margin_weight', 0.0),
        text_margin_use_shuffle=config.get('text_margin_use_shuffle', True),
        text_margin_use_zero=config.get('text_margin_use_zero', True),
    ).to(config['device'])
    
    # 强制从阶段1开始训练，不加载任何检查点（可通过 force_stage1_from_scratch 控制）
    start_stage = 1
    start_epoch_stage1 = 0
    resume_state_stage1 = None
    resume_state_stage2 = None
    init_state_stage2 = None
    resume_stage1_ckpt = None if force_stage1_from_scratch else config.get('resume_stage1_ckpt')
    if force_stage1_from_scratch:
        logger.info("🚀 强制从阶段1开始训练，不加载任何检查点")
    elif resume_stage1_ckpt:
        logger.info(f"🔄 即将从阶段1 checkpoint 恢复: {resume_stage1_ckpt}")
        resume_path = Path(resume_stage1_ckpt)
        if resume_path.exists():
            any_state = torch.load(resume_path, map_location=config['device'])
            ckpt_stage = int(any_state.get('stage', 2))
            if ckpt_stage == 1:
                resume_state_stage1 = any_state
                start_epoch_stage1 = int(any_state.get('epoch', -1)) + 1
                logger.info(f"🔄 阶段1从检查点恢复，自 {resume_path}，起始epoch={start_epoch_stage1}")
            else:
                logger.warning(f"resume_stage1_ckpt 不是阶段1检查点: {resume_path} (stage={ckpt_stage})")
        else:
            logger.warning(f"指定的 resume_stage1_ckpt 未找到: {resume_path}，将按默认流程")
    start_epoch_stage2 = config['num_epochs_stage1']
    resume_ckpt = None if force_stage1_from_scratch or resume_stage1_ckpt else config.get('resume_stage2_ckpt')
    if resume_ckpt:
        logger.info(f"🔄 即将从阶段2 checkpoint 恢复: {resume_ckpt}")
        resume_path = Path(resume_ckpt)
        if resume_path.exists():
            any_state = torch.load(resume_path, map_location=config['device'])
            ckpt_stage = int(any_state.get('stage', 2))
            if ckpt_stage <= 1:
                init_state_stage2 = any_state
                # 从阶段1权重启动阶段2，起始epoch设为阶段1的下一轮
                start_epoch_stage2 = int(any_state.get('epoch', config['num_epochs_stage1'] - 1)) + 1
                start_stage = 2
                logger.info(f"🔄 阶段2从阶段1权重初始化，自 {resume_path}")
            else:
                resume_state_stage2 = any_state
                start_epoch_stage2 = int(any_state.get('epoch', config['num_epochs_stage1']))
                start_stage = 2
                logger.info(f"🔄 恢复阶段2训练，自 {resume_path}")
        else:
            logger.warning(f"指定的 resume_stage2_ckpt 未找到: {resume_path}，将按默认流程")
    
    # 阶段1 - 确保使用阶段1的超参数
    best_val = float('inf')
    best_path = config['save_dir'] / 'best.pth'
    if start_stage == 1:
        trainable_params = list(filter(lambda p: p.requires_grad, model.parameters())) \
            + list(filter(lambda p: p.requires_grad, criterion.parameters()))
        optimizer = torch.optim.AdamW(trainable_params, lr=config['lr_stage1'], weight_decay=0.01)
        if resume_state_stage1 is not None:
            if 'model_state_dict' in resume_state_stage1:
                _safe_load_state_dict(model, resume_state_stage1['model_state_dict'])
                logger.info("阶段1已加载模型权重（resume_stage1_ckpt）")
            if 'criterion_state_dict' in resume_state_stage1:
                try:
                    _safe_load_state_dict(criterion, resume_state_stage1['criterion_state_dict'])
                    logger.info("阶段1已加载损失状态（resume_stage1_ckpt）")
                except Exception as e:
                    logger.warning(f"阶段1损失状态加载失败: {e}")
            if 'optimizer_state_dict' in resume_state_stage1:
                try:
                    optimizer.load_state_dict(resume_state_stage1['optimizer_state_dict'])
                    logger.info("阶段1已加载优化器状态（resume_stage1_ckpt）")
                except Exception as e:
                    logger.warning(f"阶段1优化器状态加载失败: {e}")
        criterion.kl_beta_end = float(config.get('kl_beta_end_stage1', config.get('kl_beta_end', 0.18)))
        criterion.kl_beta_warmup_epochs = int(
            config.get('kl_beta_warmup_epochs_stage1', config.get('kl_beta_warmup_epochs', 22))
        )
        # 阶段1使用 horizon_stage1
        for epoch in range(start_epoch_stage1, config['num_epochs_stage1']):
            # 前期降低 latent dropout，便于收敛；阶段2再恢复
            if hasattr(model, "latent_drop_prob"):
                stage1_drop = float(config.get('latent_drop_prob_stage1', 0.05))
                model.latent_drop_prob = 0.0 if epoch < 5 else stage1_drop
            # Stage1a：posterior-only（冻结 w_rho/KL/PC）
            posterior_only_epochs = int(config.get('posterior_only_epochs_stage1', 0))
            posterior_transition_epochs = int(config.get('posterior_transition_epochs_stage1', 0))
            posterior_only = epoch < posterior_only_epochs
            transition = (not posterior_only) and (epoch < posterior_only_epochs + posterior_transition_epochs)
            post_epoch = max(0, epoch - posterior_only_epochs)
            post_transition_epoch = max(0, epoch - posterior_only_epochs - posterior_transition_epochs)
            kl_delay = config.get('kl_beta_delay_epochs_stage1', None)
            if kl_delay is None:
                kl_delay = posterior_only_epochs + posterior_transition_epochs + int(config.get('kl_beta_delay_extra_stage1', 0))
            criterion.kl_beta_delay_epochs = int(max(0, kl_delay))
            criterion.kl_detach_posterior = bool(
                config.get('kl_detach_posterior_stage1', config.get('kl_detach_posterior', False))
            )
            if posterior_only:
                model.force_w_rho = float(config.get('posterior_only_force_w_rho', 0.0))
                model.force_deterministic_post = True
                criterion.force_kl_beta = float(config.get('posterior_only_kl_beta', 0.0))
                criterion.force_pc_weight = float(config.get('posterior_only_pc_weight', 0.0))
            elif transition:
                model.force_w_rho = 0.0
                model.force_deterministic_post = True
                criterion.force_kl_beta = 0.0
                criterion.force_pc_weight = None
            else:
                # w_rho 混入调度（Stage1）
                w_rho_target = config.get('w_rho_stage1_target', None)
                if w_rho_target is not None:
                    w_start = float(config.get('w_rho_stage1_start', 0.0))
                    w_target = float(w_rho_target)
                    warmup_start = int(config.get('w_rho_stage1_warmup_start', 0))
                    warmup_start = max(warmup_start, posterior_only_epochs + posterior_transition_epochs)
                    warmup_epochs = int(config.get('w_rho_stage1_warmup_epochs', 0))
                    if epoch < warmup_start:
                        model.force_w_rho = w_start
                    elif warmup_epochs > 0:
                        t = (epoch - warmup_start) / float(warmup_epochs)
                        t = min(1.0, max(0.0, t))
                        model.force_w_rho = w_start + (w_target - w_start) * t
                    else:
                        model.force_w_rho = w_target
                else:
                    model.force_w_rho = None
                model.force_deterministic_post = False
                criterion.force_kl_beta = None
                criterion.force_pc_weight = None
            # text cond 预热：posterior-only 期间禁用，之后线性恢复
            if hasattr(model, "text_cond_scale"):
                text_cond_warmup = int(config.get('text_cond_warmup_epochs', 6))
                text_cond_scale_end = float(config.get('text_cond_scale_end', 1.0))
                if posterior_only or transition:
                    model.text_cond_scale = 0.0
                elif text_cond_warmup > 0:
                    t_txt = min(1.0, post_transition_epoch / float(text_cond_warmup))
                    model.text_cond_scale = text_cond_scale_end * t_txt
                else:
                    model.text_cond_scale = text_cond_scale_end
            # 阶段1：硬负 warmup 相对 post_epoch；跨任务权重按 warmup 缓慢引入
            base_hard_warmup = int(
                config.get('vl_hard_warmup_epochs_stage1', config.get('vl_hard_warmup_epochs', 6))
            )
            criterion.vl_hard_warmup_epochs = base_hard_warmup + posterior_only_epochs + posterior_transition_epochs
            criterion.vl_temperature = 0.12
            vl_warmup = int(config.get('vl_warmup_epochs_stage1', 8))
            base_vl = float(config.get('vl_weight_stage1', config.get('vl_weight', 0.0)))
            base_vl_cross_inst = float(config.get('vl_cross_inst_weight', 0.0))
            base_vl_cross_task = float(config.get('vl_cross_task_weight', 0.0))
            base_vl_same_task_inst = float(config.get('vl_same_task_inst_weight', 0.0))
            base_vl_cond = float(config.get('vl_cond_weight_stage1', 0.0))
            if posterior_only or transition:
                criterion.vl_weight_stage1 = 0.0
                criterion.vl_cross_inst_weight = 0.0
                criterion.vl_cross_task_weight = 0.0
                criterion.vl_same_task_inst_weight = 0.0
                criterion.vl_cond_weight_stage1 = 0.0
            else:
                t_vl = 1.0 if vl_warmup <= 0 else min(1.0, post_transition_epoch / float(vl_warmup))
                criterion.vl_weight_stage1 = base_vl * t_vl
                criterion.vl_cross_inst_weight = base_vl_cross_inst * t_vl
                criterion.vl_cross_task_weight = base_vl_cross_task * t_vl
                criterion.vl_same_task_inst_weight = base_vl_same_task_inst * t_vl
                vlc_warmup = int(config.get('vl_cond_warmup_epochs_stage1', 6))
                t_vlc = 1.0 if vlc_warmup <= 0 else min(1.0, post_transition_epoch / float(vlc_warmup))
                criterion.vl_cond_weight_stage1 = base_vl_cond * t_vlc
            instr_base = float(config.get('instruction_cls_weight_stage1', config.get('instruction_cls_weight', 0.0)))
            instr_warmup = int(config.get('instruction_cls_warmup_epochs_stage1', vl_warmup))
            if posterior_only or transition:
                criterion.instruction_cls_weight_stage1 = 0.0
            else:
                t_instr = 1.0 if instr_warmup <= 0 else min(1.0, post_transition_epoch / float(instr_warmup))
                criterion.instruction_cls_weight_stage1 = instr_base * t_instr
            # KL 调度：posterior-only 期彻底关闭，之后先放宽再收紧
            kl_active = (not posterior_only) and (not transition) and (epoch >= int(getattr(criterion, "kl_beta_delay_epochs", 0)))
            if posterior_only or transition or not kl_active:
                criterion.kl_target_penalty = 0.0
                criterion.kl_target_stage1 = (0.0, 1e6)
            elif post_transition_epoch < 4:
                criterion.kl_target_penalty = 0.0
                criterion.kl_target_stage1 = (4.0, 20.0)
            elif post_transition_epoch < 8:
                criterion.kl_target_penalty = float(config.get('kl_target_penalty', 0.1)) * 0.4
                criterion.kl_target_stage1 = (3.0, 12.0)
            else:
                criterion.kl_target_penalty = float(config.get('kl_target_penalty', 0.1))
                criterion.kl_target_stage1 = tuple(config.get('kl_target_stage1', (2.0, 8.0)))
            # z-use 约束仅在 posterior-only 之后启用
            criterion.use_zuse_margin = (not posterior_only) and (not transition) and bool(config.get('use_zuse_margin', False))
            criterion.use_text_margin = (not posterior_only) and (not transition) and bool(config.get('use_text_margin', False))
            # PC 权重：posterior-only 期为0，之后线性引入
            pc_base = float(config.get('pc_weight_stage1', 0.0))
            pc_warmup = int(config.get('pc_warmup_epochs_stage1', 0))
            if posterior_only:
                criterion.pc_weight_stage1 = 0.0
            else:
                t_pc = 1.0 if pc_warmup <= 0 else min(1.0, post_transition_epoch / float(pc_warmup))
                criterion.pc_weight_stage1 = pc_base * t_pc
            # 先验重建辅助：posterior-only/transition 期关闭，其后线性引入
            prior_recon_base = float(config.get('prior_recon_weight_stage1', 0.0))
            prior_recon_warmup = int(config.get('prior_recon_warmup_epochs_stage1', 0))
            if posterior_only or transition:
                criterion.prior_recon_weight_stage1 = 0.0
            else:
                t_prior = 1.0 if prior_recon_warmup <= 0 else min(1.0, post_transition_epoch / float(prior_recon_warmup))
                criterion.prior_recon_weight_stage1 = prior_recon_base * t_prior
            # 判别器：posterior-only 期关闭，之后恢复配置
            if posterior_only or transition:
                criterion.disc_weight = 0.0
            else:
                criterion.disc_weight = float(config.get('disc_weight', 0.0))
            # epoch 级别的增强/权重覆盖
            epoch_cfg = dict(config)
            if posterior_only or transition:
                epoch_cfg['text_shuffle_weight'] = 0.0
                epoch_cfg['state_head_weight_stage1'] = 0.0
            else:
                text_shuffle_base = float(config.get('text_shuffle_weight', 0.0))
                text_shuffle_warmup = int(config.get('text_shuffle_warmup_epochs', 6))
                t_txt = 1.0 if text_shuffle_warmup <= 0 else min(1.0, post_transition_epoch / float(text_shuffle_warmup))
                epoch_cfg['text_shuffle_weight'] = text_shuffle_base * t_txt
            avg = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                config['device'],
                epoch,
                grad_accum_steps=config.get('grad_accum_steps', 1),
                grad_clip=config.get('grad_clip', 1.0),
                stage=1,
                stage_start_epoch=0,
                augment_cfg=epoch_cfg,
            )
            prior_metrics = None
            prior_eval_interval = int(config.get('prior_eval_interval', 0))
            prior_eval_stage2_only = bool(config.get('prior_eval_stage2_only', True))
            if prior_eval_interval > 0 and (epoch % prior_eval_interval == 0) and not prior_eval_stage2_only:
                prior_metrics = evaluate_prior(
                    model,
                    prior_eval_loader,
                    criterion,
                    config['device'],
                    stage=1,
                    max_batches=int(config.get('prior_eval_max_batches', 0)),
                )
                avg.update(prior_metrics)
                logger.info(
                    f"Epoch {epoch} PriorEval: recon_mu={prior_metrics['prior_recon']:.4f} "
                    f"retrieval@1={prior_metrics['prior_retrieval_top1']:.3f} "
                    f"retrieval@1(cond)={prior_metrics['prior_retrieval_top1_cond']:.3f}"
                )
            # 每 save_interval_epoch 轮保存一次（默认 10）
            save_int = int(config.get('save_interval_epoch', 10))
            if save_int > 0 and (epoch % save_int == 0):
                ckpt = {
                    'epoch': epoch,
                    'stage': 1,
                    'model_state_dict': model.state_dict(),
                    'criterion_state_dict': criterion.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': config,
                }
                torch.save(ckpt, config['save_dir'] / f'vlm_epoch_{epoch:03d}.pth')
            # 维护best
            metric_name = config.get('best_metric', 'recon')
            metric = avg.get(metric_name, avg['total'])
            prior_metric_name = config.get('prior_best_metric')
            prior_threshold = config.get('prior_select_recon_threshold')
            if prior_metrics is not None and prior_metric_name:
                recon_val = avg.get('recon', float('inf'))
                if prior_threshold is None or recon_val <= float(prior_threshold):
                    metric = prior_metrics.get(prior_metric_name, metric)
            if metric < best_val and config.get('save_best', True):
                best_val = metric
                ckpt = {
                    'epoch': epoch,
                    'stage': 1,
                    'model_state_dict': model.state_dict(),
                    'criterion_state_dict': criterion.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': config,
                }
                torch.save(ckpt, best_path)
        start_epoch_stage2 = config['num_epochs_stage1']
    
    # 阶段2：重新构建 horizon_stage2 模型（独立结构）
    model_stage2 = VLMSemanticLatentModel(
        siglip_vision_model,
        siglip_text_model,
        horizon=horizon_stage2,
        latent_dim=int(config.get('latent_dim', 256)),
        fusion_layers=int(config.get('fusion_layers', 12)),
        mu_fusion_init=config.get('mu_fusion_init', 0.0),
        state_head_hidden_dim=config.get('state_head_hidden_dim', 128),
        future_encoder_hidden_dim=int(config.get('future_encoder_hidden_dim', 384)),
        future_encoder_layers=int(config.get('future_encoder_layers', 2)),
        future_encoder_heads=int(config.get('future_encoder_heads', 6)),
        motion_decoder_layers=int(config.get('motion_decoder_layers', 2)),
        sigma_rho_max=float(config.get('sigma_rho_max', 2.0)),
        sigma_E_max=float(config.get('sigma_E_max', 1.5)),
        prior_sample_scale=float(config.get('prior_sample_scale', 1.0)),
        post_sample_scale=float(config.get('post_sample_scale', 1.0)),
    ).to(config['device'])
    if hasattr(model_stage2, "latent_drop_prob"):
        model_stage2.latent_drop_prob = float(config.get('latent_drop_prob_stage2', 0.05))
    # 尝试加载阶段1权重（strict=True 保证形状匹配）
    # 首先优先使用显示提供的阶段1 ckpt 初始化；否则回退到本地 best.pth
    if init_state_stage2 is not None:
        try:
            model_state = None
            if isinstance(init_state_stage2, dict):
                model_state = init_state_stage2.get('model_state_dict') or init_state_stage2.get('state_dict')
                if model_state is None and all(isinstance(k, str) for k in init_state_stage2.keys()):
                    model_state = init_state_stage2
            if model_state is None:
                raise KeyError("init_state_stage2 missing model_state_dict")
            _safe_load_state_dict(model_stage2, model_state)
            logger.info("阶段2加载阶段1权重（strict=False）成功 [来自 resume_stage2_ckpt]")
        except Exception as e:
            logger.warning(f"阶段2从 resume_stage2_ckpt 加载阶段1权重失败: {e}")
    elif start_stage == 1 and best_path.exists():
        try:
            ckpt_stage1 = torch.load(best_path, map_location=config['device'])
            _safe_load_state_dict(model_stage2, ckpt_stage1['model_state_dict'])
            logger.info("阶段2加载阶段1权重（strict=False）成功")
        except Exception as e:
            logger.warning(f"阶段2加载阶段1权重失败: {e}")
    model = model_stage2
    if hasattr(model, "text_cond_scale"):
        model.text_cond_scale = float(config.get('text_cond_scale_end', 1.0))
    # 阶段2：LoRA 或解冻
    if config.get('unfreeze_stage2', False):
        logger.warning("unfreeze_stage2 被强制关闭以保持SigLiP冻结；如需解冻，请修改代码确认风险。")
    if config.get('lora_stage2', True):
        apply_lora_to_siglip_vision_top_layers(
            model.vision_encoder,
            num_layers=config.get('lora_num_layers', 3),
            r=config.get('lora_rank', 8),
            alpha=config.get('lora_alpha', 16),
            target_mode=config.get('lora_target_mode', 'attn_mlp'),
        )
        model.to(config['device'])
    if config.get('text_lora_stage2', False):
        apply_lora_to_siglip_text_top_layers(
            model.text_encoder,
            num_layers=config.get('text_lora_num_layers', 3),
            r=config.get('text_lora_rank', 8),
            alpha=config.get('text_lora_alpha', 16),
            target_mode=config.get('text_lora_target_mode', 'attn_mlp'),
        )
        model.to(config['device'])
    else:
        logger.info("保持SigLiP编码器冻结（无 LoRA 或解冻）")
    # 若从阶段2 checkpoint 恢复，则在应用 LoRA 后严格加载
    if resume_state_stage2 is not None:
        model_state = None
        if isinstance(resume_state_stage2, dict):
            model_state = resume_state_stage2.get('model_state_dict') or resume_state_stage2.get('state_dict')
            if model_state is None and all(isinstance(k, str) for k in resume_state_stage2.keys()):
                model_state = resume_state_stage2
        if model_state is not None:
            _safe_load_state_dict(model, model_state)
        else:
            logger.warning("阶段2 checkpoint 缺少模型权重，跳过加载")
        if isinstance(resume_state_stage2, dict) and 'criterion_state_dict' in resume_state_stage2:
            _safe_load_state_dict(criterion, resume_state_stage2['criterion_state_dict'])
        logger.info(f"阶段2 checkpoint 加载完成（strict=False），恢复到 epoch {start_epoch_stage2}")
    # 阶段2：可选强制重置 mu_fusion_logit，避免被 ckpt 覆盖
    if config.get("force_mu_fusion_stage2", False):
        init_val = float(config.get("mu_fusion_init_stage2", config.get("mu_fusion_init", -1.5)))
        with torch.no_grad():
            model.mu_fusion_logit.fill_(init_val)
        logger.info(f"阶段2强制 mu_fusion_logit = {init_val}")
    # 继续同时优化 model 与 criterion 参数
    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters())) \
        + list(filter(lambda p: p.requires_grad, criterion.parameters()))
    # 为指令头单独分组 lr，避免过大梯度扰动主干
    base_lr = config['lr_stage2']
    instr_lr = float(config.get('instruction_lr', base_lr))
    instr_params = []
    main_params = []
    for n, p in criterion.named_parameters():
        if not p.requires_grad:
            continue
        if 'instruction_head' in n:
            instr_params.append(p)
        else:
            main_params.append(p)
    # 模型参数全部走主 lr
    main_params += [p for p in model.parameters() if p.requires_grad]
    param_groups = [{'params': main_params, 'lr': base_lr}]
    if instr_params:
        param_groups.append({'params': instr_params, 'lr': instr_lr})
    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=0.01)
    if resume_state_stage2 is not None and 'optimizer_state_dict' in resume_state_stage2:
        try:
            optimizer.load_state_dict(resume_state_stage2['optimizer_state_dict'])
            logger.info("已加载阶段2优化器状态")
        except Exception as e:
            logger.warning(f"加载阶段2优化器状态失败，使用新优化器: {e}")
    # 阶段2切换 dataset/dataloader/horizon（强增强可选）
    use_strong_aug_stage2 = bool(config.get('use_strong_aug_stage2', True))
    strong_aug_start_offset = int(config.get('strong_aug_start_epoch_stage2', 0))
    strong_transform = None
    if use_strong_aug_stage2:
        if T is not None:
            strong_transform = T.Compose([
                T.Resize((234, 234)),
                T.RandomCrop((224, 224)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.ConvertImageDtype(torch.float32),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                T.RandomErasing(p=0.2, scale=(0.02, 0.2)),
            ])
        else:
            strong_transform = nn.Identity()
    strong_aug_enabled = use_strong_aug_stage2 and strong_aug_start_offset <= 0
    train_ds_stage2 = build_dataset(
        horizon_stage2,
        strong_aug=strong_aug_enabled,
        transform=strong_transform if strong_aug_enabled else base_transform,
        anchor_noise_scale=config.get('anchor_noise_scale_stage2', 1.0),
    )
    if strong_aug_enabled:
        logger.info("阶段2启用强数据增强与 anchor 强噪声/drop")
    elif use_strong_aug_stage2 and strong_aug_start_offset > 0:
        logger.info(f"阶段2强增强延迟开启：{strong_aug_start_offset} epoch")
    # 阶段2可选开启轻度 free-bits
    if hasattr(criterion, "kl_free_bits_per_dim"):
        criterion.kl_free_bits_per_dim = float(config.get('kl_free_bits_stage2', 0.001))
    train_loader = build_dataloader(train_ds_stage2)
    prior_eval_ds_stage2 = build_dataset(
        horizon_stage2,
        strong_aug=False,
        transform=base_transform,
        augment=False,
        modality_dropout_prob=0.0,
        exo_dropout_prob=0.0,
        anchor_noise_scale=config.get('anchor_noise_scale_stage2', 1.0),
        text_only_enable=False,
        text_only_ratio=0.0,
    )
    prior_eval_loader_stage2 = build_dataloader(prior_eval_ds_stage2, increase_diversity=False)
    # 阶段2 更新趋势/细化配置的 horizon
    criterion.zonly_horizon = horizon_stage2

    # 阶段2独立的best
    best_val_stage2 = float('inf')
    best_path_stage2 = config['save_dir'] / 'best_stage2.pth'
    # 记录阶段2起始epoch，供 VL 权重暖启动使用
    criterion.stage2_start_epoch = start_epoch_stage2
    criterion.kl_beta_end = float(config.get('kl_beta_end_stage2', config.get('kl_beta_end', 0.18)))
    criterion.kl_beta_warmup_epochs = int(
        config.get('kl_beta_warmup_epochs_stage2', config.get('kl_beta_warmup_epochs', 22))
    )
    criterion.kl_beta_delay_epochs = int(config.get('kl_beta_delay_epochs_stage2', 0))
    criterion.kl_detach_posterior = bool(
        config.get('kl_detach_posterior_stage2', config.get('kl_detach_posterior', False))
    )

    for epoch in range(start_epoch_stage2, start_epoch_stage2 + config['num_epochs_stage2']):
        # 阶段2调度：VL 温度、VL 权重、硬负/跨任务权重（按 stage_epoch）
        stage_epoch = max(0, epoch - start_epoch_stage2)
        if use_strong_aug_stage2 and not strong_aug_enabled and stage_epoch >= strong_aug_start_offset:
            train_ds_stage2 = build_dataset(
                horizon_stage2,
                strong_aug=True,
                transform=strong_transform,
                anchor_noise_scale=config.get('anchor_noise_scale_stage2', 1.0),
            )
            train_loader = build_dataloader(train_ds_stage2)
            strong_aug_enabled = True
            logger.info("阶段2启用强数据增强与 anchor 强噪声/drop")
        if hasattr(model, "text_cond_scale"):
            text_cond_end = float(config.get('text_cond_scale_end', 1.0))
            text_cond_start = config.get('text_cond_scale_stage2_start', text_cond_end)
            if text_cond_start is None:
                text_cond_start = text_cond_end
            text_cond_warmup = int(config.get('text_cond_scale_stage2_warmup_epochs', 0))
            if text_cond_warmup > 0:
                t = min(1.0, stage_epoch / float(text_cond_warmup))
                model.text_cond_scale = float(text_cond_start + (text_cond_end - text_cond_start) * t)
            else:
                model.text_cond_scale = float(text_cond_end)
        # 硬负 warmup：相对阶段，默认为 1
        criterion.vl_hard_warmup_epochs = int(config.get('vl_hard_warmup_epochs_stage2', config.get('vl_hard_warmup_epochs', 3)))
        # 1) VL 温度：支持按配置可控调度（默认使用固定 vl_temperature）
        vl_temp = float(config.get('vl_temperature', criterion.vl_temperature))
        if bool(config.get('vl_temperature_stage2_schedule', False)):
            start = float(config.get('vl_temperature_stage2_start', vl_temp))
            mid = config.get('vl_temperature_stage2_mid', None)
            end = float(config.get('vl_temperature_stage2_end', vl_temp))
            mid_epoch = config.get('vl_temperature_stage2_mid_epoch', None)
            end_epoch = config.get('vl_temperature_stage2_end_epoch', None)
            if mid is not None and mid_epoch is not None and end_epoch is not None:
                mid = float(mid)
                mid_epoch = int(mid_epoch)
                end_epoch = int(end_epoch)
                if stage_epoch < mid_epoch:
                    t = stage_epoch / float(max(1, mid_epoch))
                    vl_temp = start + (mid - start) * t
                elif stage_epoch < end_epoch:
                    t = (stage_epoch - mid_epoch) / float(max(1, end_epoch - mid_epoch))
                    vl_temp = mid + (end - mid) * t
                else:
                    vl_temp = end
            else:
                warmup = int(config.get('vl_temperature_stage2_warmup_epochs', 0))
                if warmup > 0:
                    t = min(1.0, stage_epoch / float(warmup))
                    vl_temp = start + (end - start) * t
                else:
                    vl_temp = end
        criterion.vl_temperature = float(vl_temp)
        # 2) VL 权重：严格遵循配置，不再额外抬高
        base_w_stage2 = float(config.get('vl_weight_stage2', config.get('vl_weight', 0.9)))
        criterion.vl_weight_stage2 = base_w_stage2
        # 3) 硬负权重：支持 stage2 低权重保持 + 线性爬升
        target_hard_w = float(config.get('vl_hard_weight_stage2', criterion.vl_hard_weight_stage2))
        resume_skip_warmup = bool(config.get('stage2_resume_skip_warmup', False)) and start_epoch_stage2 > 0
        hard_start = config.get('vl_hard_weight_stage2_start', None)
        hard_delay = int(max(0, config.get('vl_hard_weight_stage2_delay_epochs', 0)))
        hard_warmup = int(max(0, config.get('vl_hard_weight_stage2_warmup_epochs', 0)))
        if resume_skip_warmup:
            criterion.vl_hard_weight_stage2 = target_hard_w
        elif hard_start is None and hard_delay == 0 and hard_warmup == 0:
            if stage_epoch < 3:
                criterion.vl_hard_weight_stage2 = float(0.5 * target_hard_w)
            elif stage_epoch < 6:
                r = (stage_epoch - 3) / 3.0
                criterion.vl_hard_weight_stage2 = float(0.5 * target_hard_w + r * 0.5 * target_hard_w)
            else:
                criterion.vl_hard_weight_stage2 = target_hard_w
        else:
            start_w = target_hard_w if hard_start is None else float(hard_start)
            if stage_epoch < hard_delay:
                criterion.vl_hard_weight_stage2 = start_w
            elif hard_warmup > 0:
                t = min(1.0, (stage_epoch - hard_delay) / float(hard_warmup))
                criterion.vl_hard_weight_stage2 = float(start_w + (target_hard_w - start_w) * t)
            else:
                criterion.vl_hard_weight_stage2 = target_hard_w
        # 4) 跨指令硬负权重：严格遵循配置，不再强行上调
        criterion.vl_cross_inst_weight = float(config.get('vl_cross_inst_weight', criterion.vl_cross_inst_weight))
        target_same_task = float(config.get('vl_same_task_inst_weight', criterion.vl_same_task_inst_weight))
        if resume_skip_warmup:
            criterion.vl_same_task_inst_weight = target_same_task
        elif stage_epoch < 5:
            criterion.vl_same_task_inst_weight = 0.0
        elif stage_epoch <= 10:
            t = (stage_epoch - 5) / 5.0
            criterion.vl_same_task_inst_weight = float(target_same_task * t)
        else:
            criterion.vl_same_task_inst_weight = target_same_task
        # 5) 跨任务硬负权重：前5关闭，5→10 线性到目标，之后保持
        target_cross_task = float(config.get('vl_cross_task_weight_stage2', config.get('vl_cross_task_weight', 0.0)))
        if resume_skip_warmup:
            criterion.vl_cross_task_weight = target_cross_task
        elif stage_epoch < 5:
            criterion.vl_cross_task_weight = 0.0
        elif stage_epoch <= 10:
            t = (stage_epoch - 5) / 5.0
            criterion.vl_cross_task_weight = float(target_cross_task * t)
        else:
            criterion.vl_cross_task_weight = target_cross_task
        det_epochs = int(config.get('posterior_deterministic_stage2_epochs', 0))
        model.force_deterministic_post = False if resume_skip_warmup else (stage_epoch < det_epochs)
        # 阶段2：w_rho 混入调度 & PC 冻结窗口
        w_rho_target = config.get('w_rho_stage2_target', None)
        if w_rho_target is not None:
            w_start = config.get('w_rho_stage2_start', config.get('w_rho_stage1_target', 0.0))
            w_start = float(0.0 if w_start is None else w_start)
            w_target = float(w_rho_target)
            warmup_start = int(config.get('w_rho_stage2_warmup_start', 0))
            warmup_epochs = int(config.get('w_rho_stage2_warmup_epochs', 0))
            if stage_epoch < warmup_start:
                model.force_w_rho = w_start
            elif warmup_epochs > 0:
                t = (stage_epoch - warmup_start) / float(warmup_epochs)
                t = min(1.0, max(0.0, t))
                model.force_w_rho = w_start + (w_target - w_start) * t
            else:
                model.force_w_rho = w_target
        else:
            model.force_w_rho = None
        criterion.force_kl_beta = None
        pc_freeze_epochs = int(config.get('pc_freeze_epochs_stage2', 0))
        if stage_epoch < pc_freeze_epochs:
            criterion.force_pc_weight = 0.0
        else:
            criterion.force_pc_weight = None
        pc_start = config.get('pc_weight_stage2_start', None)
        if pc_start is not None and stage_epoch >= pc_freeze_epochs:
            pc_target = float(config.get('pc_weight_stage2', criterion.pc_weight_stage2))
            pc_warmup = int(config.get('pc_weight_stage2_warmup_epochs', 0))
            if pc_warmup > 0:
                t = min(1.0, stage_epoch / float(pc_warmup))
                criterion.force_pc_weight = float(float(pc_start) + (pc_target - float(pc_start)) * t)
            else:
                criterion.force_pc_weight = pc_target
        # 先验重建辅助：阶段2按 warmup 引入
        prior_recon_base = float(config.get('prior_recon_weight_stage2', 0.0))
        prior_recon_warmup = int(config.get('prior_recon_warmup_epochs_stage2', 0))
        if prior_recon_warmup > 0:
            t_prior = min(1.0, stage_epoch / float(prior_recon_warmup))
            criterion.prior_recon_weight_stage2 = prior_recon_base * t_prior
        else:
            criterion.prior_recon_weight_stage2 = prior_recon_base
        # 阶段2：posterior 冻结（先适配，再冻结；冻结后仅拉 prior）
        freeze_epoch = int(config.get('posterior_freeze_stage2_epoch', -1))
        freeze_active = freeze_epoch >= 0 and stage_epoch >= freeze_epoch
        if freeze_active:
            if hasattr(model, "future_encoder"):
                for p in model.future_encoder.parameters():
                    p.requires_grad = False
            model.force_w_rho = 0.0
            model.force_deterministic_post = True
            criterion.kl_detach_posterior = True
        epoch_cfg = dict(config)
        text_shuffle_target = float(config.get('text_shuffle_weight', 0.0))
        text_shuffle_start = config.get('text_shuffle_weight_stage2_start', text_shuffle_target)
        if text_shuffle_start is None:
            text_shuffle_start = text_shuffle_target
        text_shuffle_warmup = int(config.get('text_shuffle_weight_stage2_warmup_epochs', 0))
        if text_shuffle_warmup > 0:
            t_txt = min(1.0, stage_epoch / float(text_shuffle_warmup))
            epoch_cfg['text_shuffle_weight'] = float(text_shuffle_start + (text_shuffle_target - text_shuffle_start) * t_txt)
        else:
            epoch_cfg['text_shuffle_weight'] = float(text_shuffle_target)
        avg = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            config['device'],
            epoch,
            grad_accum_steps=config.get('grad_accum_steps', 1),
            grad_clip=config.get('grad_clip', 1.0),
            stage=2,
            stage_start_epoch=start_epoch_stage2,
            augment_cfg=epoch_cfg,
        )
        prior_metrics = None
        prior_eval_interval = int(config.get('prior_eval_interval', 0))
        prior_eval_stage2_only = bool(config.get('prior_eval_stage2_only', True))
        if prior_eval_interval > 0 and (epoch % prior_eval_interval == 0):
            prior_metrics = evaluate_prior(
                model,
                prior_eval_loader_stage2,
                criterion,
                config['device'],
                stage=2,
                max_batches=int(config.get('prior_eval_max_batches', 0)),
            )
            avg.update(prior_metrics)
            logger.info(
                f"Epoch {epoch} PriorEval: recon_mu={prior_metrics['prior_recon']:.4f} "
                f"retrieval@1={prior_metrics['prior_retrieval_top1']:.3f} "
                f"retrieval@1(cond)={prior_metrics['prior_retrieval_top1_cond']:.3f}"
            )
        # 每 save_interval_epoch 轮保存一次（默认 10）
        save_int = int(config.get('save_interval_epoch', 10))
        if save_int > 0 and (epoch % save_int == 0):
            ckpt = {
                'epoch': epoch,
                'stage': 2,
                'model_state_dict': model.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
            }
            torch.save(ckpt, config['save_dir'] / f'vlm_epoch_{epoch:03d}.pth')
        # 维护best
        metric_name = config.get('best_metric', 'recon')
        metric = avg.get(metric_name, avg['total'])
        prior_metric_name = config.get('prior_best_metric')
        prior_threshold = config.get('prior_select_recon_threshold')
        if prior_metrics is not None and prior_metric_name:
            recon_val = avg.get('recon', float('inf'))
            if prior_threshold is None or recon_val <= float(prior_threshold):
                metric = prior_metrics.get(prior_metric_name, metric)
        if metric < best_val_stage2 and config.get('save_best', True):
            best_val_stage2 = metric
            ckpt = {
                'epoch': epoch,
                'stage': 2,
                'model_state_dict': model.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
            }
            torch.save(ckpt, best_path_stage2)
    
    # 保存
    save_path = config['save_dir'] / 'vlm_semantic_latent.pth'
    torch.save(model.state_dict(), save_path)
    full_path = config['save_dir'] / 'vlm_semantic_latent_full.pth'
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'criterion_state_dict': criterion.state_dict(),
            'config': config,
        },
        full_path,
    )
    logger.info(f"✅ 模型已保存到 {save_path} (model-only)")
    logger.info(f"✅ 完整模型+criterion已保存到 {full_path}")


if __name__ == "__main__":
    main()
