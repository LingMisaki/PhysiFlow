
import sys
import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vlm_semantic_latent_six_data import LeverbFullVLMDataset, EpisodeBatchSampler
from vlm_semantic_latent_six_loss import VLMTrainingLoss
from vlm_semantic_latent_six_model import VLMSemanticLatentModel
from vlm_semantic_latent_six_utils import logger

def train_one_epoch(
    model: VLMSemanticLatentModel,
    dataloader: DataLoader,
    criterion: VLMTrainingLoss,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int,
    grad_accum_steps: int = 1,
    grad_clip: float = 1.0,
    stage: int = 1,
    stage_start_epoch: int = 0,
    augment_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """训练一个epoch"""
    model.train()
    # 设置损失的当前epoch（用于KL warmup）
    if hasattr(criterion, "set_epoch"):
        criterion.set_epoch(epoch)
    if hasattr(criterion, "set_stage"):
        criterion.set_stage(stage)
    total_losses = {
        'total': 0.0,
        'recon': 0.0,
        'prior_recon': 0.0,
        'kl_cvae': 0.0,
        'disc': 0.0,
        'pc': 0.0,
        'vl': 0.0,
        'vl_cond': 0.0,
        'instr_cls': 0.0,
        'zonly': 0.0,
        'zuse': 0.0,
        'text_margin': 0.0,
        'text_use': 0.0,
        'state': 0.0,
        'posterior_gain': 0.0,
    }
    last_end = time.time()
    
    for batch_idx, batch in enumerate(dataloader):
        data_time = time.time() - last_end
        # 当前累积窗口大小（处理最后不足 grad_accum_steps 的情况）
        if batch_idx % grad_accum_steps == 0:
            current_window = min(grad_accum_steps, len(dataloader) - batch_idx)
        # 数据迁移到设备
        img_ego = batch['img_ego'].to(device)
        img_exo = batch.get('img_exo')
        if img_exo is not None:
            img_exo = img_exo.to(device)
        text_tokens = batch['text_tokens'].to(device)
        text_attn_mask = batch.get('text_attn_mask')
        if text_attn_mask is not None:
            text_attn_mask = text_attn_mask.to(device)
        future_anchor38 = batch['future_anchor38'].to(device)
        view_conf = batch.get('view_confidence')
        if view_conf is not None:
            view_conf = view_conf.to(device)
        modality_labels = batch.get('modality_label')
        if modality_labels is not None:
            modality_labels = modality_labels.to(device)
        instruction_ids = batch.get('instruction_id')
        if instruction_ids is not None:
            instruction_ids = instruction_ids.to(device)
        task_ids = batch.get('task_category_id')
        if task_ids is not None:
            task_ids = task_ids.to(device)
        attr_ids = {
            'attr_verb_ids': batch.get('attr_verb_id'),
            'attr_object_ids': batch.get('attr_object_id'),
            'attr_color_ids': batch.get('attr_color_id'),
            'attr_shade_ids': batch.get('attr_shade_id'),
            'attr_material_ids': batch.get('attr_material_id'),
            'attr_side_ids': batch.get('attr_side_id'),
        }
        for k, v in list(attr_ids.items()):
            if v is None:
                attr_ids[k] = None
            else:
                attr_ids[k] = v.to(device)
        stage_epoch = max(0, epoch - stage_start_epoch) if stage >= 2 else epoch
        p_drop = 0.0
        noise_std = 0.0
        mask_prob = 0.0
        future_anchor38_target = future_anchor38  # delta target (对当前锚点)
        future_anchor_delta = future_anchor38_target
        
        # 前向传播
        compute_t0 = time.time()
        output = model(
            img_ego,
            img_exo,
            text_tokens,
            future_anchor_delta=future_anchor_delta,
            view_confidence=view_conf,
            text_attn_mask=text_attn_mask,
            use_posterior=True,
        )
        # Ablations：zero-z 与 prior-mean z（可用于日志，也可用于可选 z-use 约束）
        z_vl = output.get('z_vl')
        recon_zero = torch.tensor(0.0, device=device)
        recon_zmu = torch.tensor(0.0, device=device)
        if z_vl is not None:
            with torch.no_grad():
                z_zero = torch.zeros_like(z_vl)
            pred_zero_delta = model.motion_decoder(z_zero)
            recon_zero = criterion.reconstruction_loss(pred_zero_delta, future_anchor38_target)
        pred_mu_delta = output.get('pred_future_anchor38_delta_prior')
        if pred_mu_delta is not None:
            recon_zmu = criterion.reconstruction_loss(pred_mu_delta, future_anchor38_target)
        pred_post_delta = output.get('pred_future_anchor38_delta')
        recon_post_raw = torch.zeros_like(recon_zmu)
        pred_post_mu = None
        mu_post = output.get('mu_post')
        l_t = output.get('l_t')
        if mu_post is not None and l_t is not None:
            cond = model.text_cond_mlp(l_t)
            scale, shift = cond.chunk(2, dim=-1)
            text_scale = float(getattr(model, "text_cond_scale", 1.0))
            scale = torch.tanh(scale) * (0.25 * text_scale)
            shift = shift * (0.1 * text_scale)
            mu_post_cond = mu_post * (1.0 + scale) + shift
            pred_post_mu = model.motion_decoder(mu_post_cond)
            recon_post_raw = criterion.reconstruction_loss(pred_post_mu, future_anchor38_target)
        elif pred_post_delta is not None:
            recon_post_raw = criterion.reconstruction_loss(pred_post_delta, future_anchor38_target)
        if pred_post_mu is not None:
            output['pred_post_mu'] = pred_post_mu
        output['recon_zero'] = recon_zero
        output['recon_mu'] = recon_zmu
        recon_text_true = torch.zeros_like(recon_zmu)
        if pred_post_delta is not None:
            recon_text_true = criterion.reconstruction_loss(pred_post_delta, future_anchor38_target)
        output['recon_text_true'] = recon_text_true

        use_text_margin = bool(getattr(criterion, 'use_text_margin', False))
        text_margin_use_shuffle = bool(getattr(criterion, 'text_margin_use_shuffle', True))
        text_margin_use_zero = bool(getattr(criterion, 'text_margin_use_zero', True))
        text_shuffle_weight = float((augment_cfg or {}).get('text_shuffle_weight', 0.0))
        text_shuffle_margin = float((augment_cfg or {}).get('text_shuffle_margin', 0.0))
        need_text_shuffle = (text_shuffle_weight > 0.0 and text_shuffle_margin > 0.0) or (
            use_text_margin and text_margin_use_shuffle
        )
        need_text_zero = use_text_margin and text_margin_use_zero
        recon_text_shuf = torch.zeros_like(recon_text_true)
        recon_text_zero = torch.zeros_like(recon_text_true)
        output_shuf = None
        output_zero = None
        if need_text_shuffle:
            with torch.no_grad():
                perm = torch.randperm(text_tokens.shape[0], device=device)
            text_tokens_shuf = text_tokens[perm]
            text_attn_mask_shuf = text_attn_mask[perm] if text_attn_mask is not None else None
            output_shuf = model(
                img_ego,
                img_exo,
                text_tokens_shuf,
                future_anchor_delta=future_anchor_delta,
                view_confidence=view_conf,
                text_attn_mask=text_attn_mask_shuf,
                use_posterior=True,
            )
            pred_shuf_delta = output_shuf.get('pred_future_anchor38_delta')
            if pred_shuf_delta is not None:
                recon_text_shuf = criterion.reconstruction_loss(pred_shuf_delta, future_anchor38_target)
        if need_text_zero:
            text_tokens_zero = torch.zeros_like(text_tokens)
            if text_attn_mask is not None:
                text_attn_mask_zero = torch.zeros_like(text_attn_mask)
                if text_attn_mask_zero.numel() > 0:
                    text_attn_mask_zero[:, 0] = 1
            else:
                text_attn_mask_zero = torch.zeros_like(text_tokens)
                if text_attn_mask_zero.numel() > 0:
                    text_attn_mask_zero[:, 0] = 1
            output_zero = model(
                img_ego,
                img_exo,
                text_tokens_zero,
                future_anchor_delta=future_anchor_delta,
                view_confidence=view_conf,
                text_attn_mask=text_attn_mask_zero,
                use_posterior=True,
            )
            pred_zero_delta = output_zero.get('pred_future_anchor38_delta')
            if pred_zero_delta is not None:
                recon_text_zero = criterion.reconstruction_loss(pred_zero_delta, future_anchor38_target)
        output['recon_text_shuf'] = recon_text_shuf
        output['recon_text_zero'] = recon_text_zero
        recon_text_true_prior = None
        recon_text_shuf_prior = None
        recon_text_zero_prior = None
        if pred_mu_delta is not None:
            recon_text_true_prior = recon_zmu
        if output_shuf is not None:
            pred_shuf_prior = output_shuf.get('pred_future_anchor38_delta_prior')
            if pred_shuf_prior is not None:
                recon_text_shuf_prior = criterion.reconstruction_loss(pred_shuf_prior, future_anchor38_target)
        if output_zero is not None:
            pred_zero_prior = output_zero.get('pred_future_anchor38_delta_prior')
            if pred_zero_prior is not None:
                recon_text_zero_prior = criterion.reconstruction_loss(pred_zero_prior, future_anchor38_target)
        # 先验一致性 / σ 正则：在 forward 主流程计算
        loss_z_consistency = torch.zeros((), device=device)
        loss_sigma_reg = torch.zeros((), device=device)
        if getattr(criterion, "z_consistency_weight", 0.0) > 0 and stage >= 2:
            mu_rho = output.get('mu_rho')
            sigma_rho = output.get('sigma_rho')
            if mu_rho is not None and sigma_rho is not None:
                eps = torch.randn_like(mu_rho) * float(getattr(criterion, "prior_sample_scale", 1.0))
                z_sample = mu_rho + sigma_rho * eps
                loss_z_consistency = float(criterion.z_consistency_weight) * F.mse_loss(z_sample, mu_rho)
        if getattr(criterion, "sigma_rho_l2_weight", 0.0) > 0:
            sigma_rho = output.get('sigma_rho')
            if sigma_rho is not None:
                loss_sigma_reg = float(criterion.sigma_rho_l2_weight) * (sigma_rho ** 2).mean()

        losses = criterion(
            output,
            future_anchor38_target,
            modality_labels=modality_labels,
            instruction_ids=instruction_ids,
            task_ids=task_ids,
            attr_verb_ids=attr_ids['attr_verb_ids'],
            attr_object_ids=attr_ids['attr_object_ids'],
            attr_color_ids=attr_ids['attr_color_ids'],
            attr_shade_ids=attr_ids['attr_shade_ids'],
            attr_material_ids=attr_ids['attr_material_ids'],
            attr_side_ids=attr_ids['attr_side_ids'],
        )
        losses['total'] = losses['total'] + loss_z_consistency + loss_sigma_reg
        losses['z_consistency'] = loss_z_consistency
        losses['sigma_rho_reg'] = loss_sigma_reg
        # 状态辅助关闭：保持占位但不训练
        losses['state'] = torch.zeros_like(losses['recon'])
        losses['w_state'] = torch.tensor(0.0, device=device)
        posterior_gain = recon_zmu.detach() - recon_post_raw
        losses['posterior_gain'] = posterior_gain

        # 文本打乱的 margin 约束：打乱后重建应明显变差，否则惩罚
        text_margin = torch.tensor(0.0, device=device)
        if text_shuffle_weight > 0.0 and text_shuffle_margin > 0.0:
            gap = recon_text_shuf - recon_text_true.detach()
            text_margin = text_shuffle_weight * F.relu(text_shuffle_margin - gap)
            losses['total'] = losses['total'] + text_margin
        losses['text_margin'] = text_margin

        prior_text_margin = torch.tensor(0.0, device=device)
        use_text_margin_prior = bool((augment_cfg or {}).get('use_text_margin_prior_stage2', False)) and stage >= 2
        if use_text_margin_prior and recon_text_true_prior is not None:
            margin = float((augment_cfg or {}).get('text_margin_end', 0.0)) if stage >= 2 else float((augment_cfg or {}).get('text_margin_start', 0.0))
            terms = []
            if text_margin_use_shuffle and recon_text_shuf_prior is not None:
                diff = recon_text_shuf_prior - recon_text_true_prior
                terms.append(F.relu(margin - diff))
            if text_margin_use_zero and recon_text_zero_prior is not None:
                diff = recon_text_zero_prior - recon_text_true_prior
                terms.append(F.relu(margin - diff))
            if terms:
                warm_epochs = int((augment_cfg or {}).get('text_margin_prior_warmup_epochs_stage2', 0))
                warm_ratio = min(1.0, stage_epoch / float(warm_epochs)) if warm_epochs > 0 else 1.0
                weight = float((augment_cfg or {}).get('text_margin_weight_prior_stage2', 0.0))
                prior_text_margin = weight * warm_ratio * (sum(terms) / float(len(terms)))
                losses['total'] = losses['total'] + prior_text_margin
        losses['text_margin_prior'] = prior_text_margin

        # 显式鼓励使用 z：recon(z=0) 应劣于 recon(z=mu)
        # 可选的 z 使用度约束由 criterion.use_zuse_margin 控制
        
        # 反向传播
        if batch_idx % grad_accum_steps == 0:
            optimizer.zero_grad(set_to_none=True)
        scaled_loss = losses['total'] / current_window
        scaled_loss.backward()
        if (batch_idx + 1) % grad_accum_steps == 0 or batch_idx == len(dataloader) - 1:
            try:
                params_for_clip = list(model.parameters()) + list(criterion.parameters())
            except Exception:
                params_for_clip = list(model.parameters())
            torch.nn.utils.clip_grad_norm_(params_for_clip, max_norm=grad_clip)
            optimizer.step()
        compute_time = time.time() - compute_t0
        last_end = time.time()
        
        # 累积损失
        for key in total_losses:
            total_losses[key] += losses.get(key, 0.0).item() if isinstance(losses.get(key, 0.0), torch.Tensor) else losses.get(key, 0.0)
        
        if batch_idx % 50 == 0:
            # 诊断统计：先验/后验分布与采样量纲
            mu_rho = output.get('mu_rho')
            sigma_rho = output.get('sigma_rho')
            mu_E = output.get('mu_E')
            sigma_E = output.get('sigma_E')
            z_vl = output.get('z_vl')
            try:
                mu_abs = mu_rho.detach().abs().mean().item() if mu_rho is not None else float('nan')
                sigma_rho_mean = sigma_rho.detach().mean().item() if sigma_rho is not None else float('nan')
                mu_post_val = output.get('mu_post', mu_rho + mu_E if (mu_rho is not None and mu_E is not None) else None)
                mu_post_abs = mu_post_val.detach().abs().mean().item() if mu_post_val is not None else float('nan')
                sigma_E_mean = sigma_E.detach().mean().item() if sigma_E is not None else float('nan')
                z_norm = z_vl.detach().pow(2).mean().sqrt().item() if z_vl is not None else float('nan')
                kl_eff = losses.get('kl_cvae', float('nan'))
                kl_target_penalty = losses.get('kl_target_penalty', torch.tensor(0.0)).item() if isinstance(losses.get('kl_target_penalty', 0.0), torch.Tensor) else losses.get('kl_target_penalty', 0.0)
                w_rho_val = output.get('w_rho', torch.tensor(float('nan'))).item() if isinstance(output.get('w_rho', None), torch.Tensor) else output.get('w_rho', float('nan'))
                # 趋势低通误差
                recon_trend_lp = float('nan')
                if output.get('pred_future_anchor38_delta_trend') is not None:
                    with torch.no_grad():
                        h_lp = min(
                            output['pred_future_anchor38_delta_trend'].shape[1],
                            future_anchor38_target.shape[1],
                            getattr(criterion, "zonly_horizon", future_anchor38_target.shape[1]),
                        )
                        target_lp = criterion.lowpass_time(future_anchor38_target[:, :h_lp, :])
                        recon_trend_lp = F.mse_loss(output['pred_future_anchor38_delta_trend'][:, :h_lp, :], target_lp).item()
                # VL retrieval@1（基于 text_proj + mu_rho）
                retrieval_top1 = float('nan')
                retrieval_top1_cond = float('nan')
                if mu_rho is not None and output.get('l_t') is not None:
                    with torch.no_grad():
                        latent_proj = getattr(criterion, "retrieval_proj", None)
                        latent_feat = latent_proj(mu_rho) if latent_proj is not None else mu_rho
                        latent_norm = F.normalize(latent_feat, dim=-1)
                        lproj = criterion.text_proj(output['l_t'])
                        lproj = F.normalize(lproj, dim=-1)
                        sims = latent_norm @ lproj.T
                        retrieval_top1 = (sims.argmax(dim=1) == torch.arange(sims.size(0), device=sims.device)).float().mean().item()
                        # 调制后的对齐（可选监控）
                        z_cond = output.get("z_cond")
                        mu_rho_cond = output.get("mu_rho_cond")
                        if mu_rho_cond is not None:
                            cond_feat = latent_proj(mu_rho_cond) if latent_proj is not None else mu_rho_cond
                            cond_norm = F.normalize(cond_feat, dim=-1)
                            sims_cond = cond_norm @ lproj.T
                            retrieval_top1_cond = (sims_cond.argmax(dim=1) == torch.arange(sims_cond.size(0), device=sims_cond.device)).float().mean().item()
                        elif z_cond is not None:
                            z_feat = latent_proj(z_cond) if latent_proj is not None else z_cond
                            z_cond_norm = F.normalize(z_feat, dim=-1)
                            sims_cond = z_cond_norm @ lproj.T
                            retrieval_top1_cond = (sims_cond.argmax(dim=1) == torch.arange(sims_cond.size(0), device=sims_cond.device)).float().mean().item()
                post_gain_val = losses.get('posterior_gain', float('nan'))
                if isinstance(post_gain_val, torch.Tensor):
                    post_gain_val = post_gain_val.item()
            except Exception:
                mu_abs = sigma_rho_mean = mu_post_abs = sigma_E_mean = z_norm = kl_eff = kl_target_penalty = w_rho_val = recon_trend_lp = retrieval_top1 = retrieval_top1_cond = float('nan')
                post_gain_val = float('nan')
            logger.info(
                f"Epoch {epoch} [{batch_idx}/{len(dataloader)}] "
                f"data {data_time:.2f}s compute {compute_time:.2f}s "
                f"Loss: {losses['total'].item():.4f} "
                f"(Recon: {losses['recon'].item():.4f}, KL_raw: {losses['kl_cvae_raw'].item():.4f}, KL: {losses['kl_cvae'].item():.4f}, PC: {losses.get('pc', float('nan')):.4f}, DISC: {losses['disc'].item():.4f}, VL: {losses.get('vl', 0.0).item():.4f}, VLc: {losses.get('vl_cond', 0.0).item():.4f}, Instr: {losses.get('instr_cls', 0.0).item():.4f}, Zonly: {losses.get('zonly', float('nan')):.4f}) "
                f"| beta: {losses.get('kl_beta', float('nan')):.3f} w_disc: {losses.get('w_disc', float('nan')):.4f} w_pc: {losses.get('w_pc', float('nan')):.4f} w_vl: {losses.get('w_vl', float('nan')):.4f} w_vlc: {losses.get('w_vl_cond', float('nan')):.4f} w_zonly: {losses.get('zonly_weight', float('nan')):.3f} "
                f"| recon(z=0): {recon_zero.item():.4f} recon(z=mu): {recon_zmu.item():.4f} p_drop: {p_drop:.2f} noise: {noise_std:.3f} mask: {mask_prob:.2f} "
                f"| recon_trend_lp: {recon_trend_lp:.4f} retrieval@1(prior): {retrieval_top1:.3f} retrieval@1(cond): {retrieval_top1_cond:.3f} post_gain: {post_gain_val:.4f} "
                f"| |mu_rho|: {mu_abs:.3f} sigma_rho: {sigma_rho_mean:.3f} |mu_post|: {mu_post_abs:.3f} sigma_E: {sigma_E_mean:.3f} z_norm: {z_norm:.3f} KL_eff: {kl_eff:.3f} KL_penalty: {kl_target_penalty:.3f} w_rho: {w_rho_val:.3f}"
            )
            sys.stdout.flush()
    
    # 平均损失
    for key in total_losses:
        total_losses[key] /= len(dataloader)
    logger.info(
        f"Epoch {epoch} Avg: Loss: {total_losses['total']:.4f} "
        f"(Recon: {total_losses['recon']:.4f}, KL: {total_losses['kl_cvae']:.4f}, PC: {total_losses['pc']:.4f}, DISC: {total_losses['disc']:.4f}, "
        f"VL: {total_losses.get('vl', 0.0):.4f}, VLc: {total_losses.get('vl_cond', 0.0):.4f}, Instr: {total_losses.get('instr_cls', 0.0):.4f}, "
        f"Zonly: {total_losses.get('zonly', 0.0):.4f}, State: {total_losses.get('state', 0.0):.4f}, "
        f"PostGain: {total_losses.get('posterior_gain', 0.0):.4f})"
    )
    
    return total_losses


@torch.no_grad()
def evaluate_prior(
    model: VLMSemanticLatentModel,
    dataloader: DataLoader,
    criterion: VLMTrainingLoss,
    device: str,
    stage: int = 2,
    max_batches: int = 0,
) -> Dict[str, float]:
    """prior-only 评估：use_posterior=False，计算 recon(z=mu) 与 retrieval@1(prior)."""
    was_training = model.training
    was_crit_training = criterion.training
    prev_stage = getattr(criterion, "current_stage", stage)
    prev_epoch = getattr(criterion, "current_epoch", 0)
    model.eval()
    criterion.eval()
    if hasattr(criterion, "set_stage"):
        criterion.set_stage(stage)
    if hasattr(criterion, "set_epoch"):
        criterion.set_epoch(prev_epoch)

    total_recon = 0.0
    total_retrieval = 0.0
    total_retrieval_cond = 0.0
    recon_count = 0
    retrieval_count = 0
    retrieval_cond_count = 0

    for batch_idx, batch in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        img_ego = batch['img_ego'].to(device)
        img_exo = batch.get('img_exo')
        if img_exo is not None:
            img_exo = img_exo.to(device)
        text_tokens = batch['text_tokens'].to(device)
        text_attn_mask = batch.get('text_attn_mask')
        if text_attn_mask is not None:
            text_attn_mask = text_attn_mask.to(device)
        future_anchor38 = batch['future_anchor38'].to(device)
        view_conf = batch.get('view_confidence')
        if view_conf is not None:
            view_conf = view_conf.to(device)
        instruction_ids = batch.get('instruction_id')
        if instruction_ids is not None:
            instruction_ids = instruction_ids.to(device)
        task_ids = batch.get('task_category_id')
        if task_ids is not None:
            task_ids = task_ids.to(device)

        output = model(
            img_ego,
            img_exo,
            text_tokens,
            future_anchor_delta=future_anchor38,
            view_confidence=view_conf,
            text_attn_mask=text_attn_mask,
            use_posterior=False,
        )
        pred_prior = output.get('pred_future_anchor38_delta_prior')
        if pred_prior is None:
            pred_prior = output.get('pred_future_anchor38_delta')
        if pred_prior is not None:
            loss_recon = criterion.reconstruction_loss(pred_prior, future_anchor38)
            total_recon += loss_recon.item()
            recon_count += 1

        mu_rho = output.get('mu_rho')
        l_t = output.get('l_t')
        if mu_rho is not None and l_t is not None:
            latent_proj = getattr(criterion, "retrieval_proj", None)
            latent_feat = latent_proj(mu_rho) if latent_proj is not None else mu_rho
            latent_norm = F.normalize(latent_feat, dim=-1)
            lproj = criterion.text_proj(l_t)
            lproj = F.normalize(lproj, dim=-1)
            sims = latent_norm @ lproj.T
            retrieval_top1 = (sims.argmax(dim=1) == torch.arange(sims.size(0), device=sims.device)).float().mean().item()
            total_retrieval += retrieval_top1
            retrieval_count += 1

            mu_rho_cond = output.get('mu_rho_cond')
            z_cond = output.get('z_cond')
            retrieval_top1_cond = None
            if mu_rho_cond is not None:
                cond_feat = latent_proj(mu_rho_cond) if latent_proj is not None else mu_rho_cond
                cond_norm = F.normalize(cond_feat, dim=-1)
                sims_cond = cond_norm @ lproj.T
                retrieval_top1_cond = (sims_cond.argmax(dim=1) == torch.arange(sims_cond.size(0), device=sims.device)).float().mean().item()
            elif z_cond is not None:
                z_feat = latent_proj(z_cond) if latent_proj is not None else z_cond
                z_cond_norm = F.normalize(z_feat, dim=-1)
                sims_cond = z_cond_norm @ lproj.T
                retrieval_top1_cond = (sims_cond.argmax(dim=1) == torch.arange(sims_cond.size(0), device=sims.device)).float().mean().item()
            if retrieval_top1_cond is not None:
                total_retrieval_cond += retrieval_top1_cond
                retrieval_cond_count += 1

    metrics = {
        'prior_recon': total_recon / recon_count if recon_count > 0 else float('inf'),
        'prior_retrieval_top1': total_retrieval / retrieval_count if retrieval_count > 0 else float('nan'),
        'prior_retrieval_top1_cond': total_retrieval_cond / retrieval_cond_count if retrieval_cond_count > 0 else float('nan'),
    }

    if hasattr(criterion, "set_stage"):
        criterion.set_stage(prev_stage)
    if hasattr(criterion, "set_epoch"):
        criterion.set_epoch(prev_epoch)
    if was_crit_training:
        criterion.train()
    if was_training:
        model.train()
    return metrics
