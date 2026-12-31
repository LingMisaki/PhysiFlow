#!/usr/bin/env python3
"""
FlowBody z_vl 推理脚本
---------------------
使用 FlowBodyActionFrameDataset (50Hz 动作 + 帧 + 指令) 和已训练好的
VLMSemanticLatentModel 生成语义 latent z_vl，可被其他脚本 import 复用。

快速示例：
    python infer_zvl_flowbody.py \\
        --motion-h5 /home/lingmisaki/Workspace/motion_dataset/leverb-hf/leverb_FlowBody.h5 \\
        --frames-h5 /home/lingmisaki/Workspace/motion_dataset/leverb-hf/leverb_full_frames.h5 \\
        --ckpt /home/lingmisaki/Workspace/FlowBody/models/vlm_semantic_latent_v2.pth \\
        --batch-size 8 --max-batches 2

导出 API：
    - load_vlm_model(...) -> (vlm_model, tokenizer)
    - build_flowbody_loader(...) -> DataLoader
    - infer_zvl_batches(...) -> 生成器，逐批返回 z_vl 和元信息
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Dict, Iterator, Tuple

import torch
from torch.utils.data import DataLoader

try:
    import torchvision.transforms as T
except Exception:  # pragma: no cover - 用户环境缺少 torchvision 时触发
    T = None

REPO_ROOT = Path(__file__).resolve().parent
VLM_DIR = REPO_ROOT / "leverb_fast_slow" / "multi_layer_control" / "offline_training"
for p in (REPO_ROOT, REPO_ROOT / "leverb_fast_slow", VLM_DIR):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from dataset.flowbody_action_frame_dataset import FlowBodyActionFrameDataset
from common_config import VLMSemanticConfig
from config.dataset_path import FLOWBODY_H5, FLOWBODY_FRAMES_H5, DEFAULT_FRAME_FPS


def _load_vlm_module():
    """按路径加载带空格文件名的 vlm_semantic_latent two.py。"""
    mod_path = VLM_DIR / "vlm_semantic_latent two.py"
    spec = importlib.util.spec_from_file_location("vlm_semantic_latent_two_module", mod_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"无法加载模块: {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_vlm_module = _load_vlm_module()
VLMSemanticLatentModel = _vlm_module.VLMSemanticLatentModel
load_siglip_models = _vlm_module.load_siglip_models


def build_default_transform(image_size: int = 224):
    """SigLiP 预处理：Resize → ToTensor → Normalize(ImageNet)。"""
    if T is None:
        raise ImportError("需要安装 torchvision 才能进行图像预处理")
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),  # PIL/ndarray -> float32, [0,1]
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def make_collate_fn(tokenizer, max_text_len: int = 64):
    """对齐字符串指令并做 tokenizer，返回批次张量。"""

    def _collate(batch):
        frames = torch.stack([b["frame"] for b in batch], dim=0)
        actions = torch.stack([b["action"] for b in batch], dim=0)
        texts = [b.get("text_instruction", "") or "" for b in batch]
        tokenized = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_text_len,
            return_tensors="pt",
        )
        out = {
            "frame": frames,
            "action": actions,
            "text_tokens": tokenized["input_ids"],
            "text_attn_mask": tokenized.get("attention_mask", torch.ones_like(tokenized["input_ids"])),
            "frame_index": torch.tensor([b["frame_index"] for b in batch], dtype=torch.long),
            "timestamp": torch.tensor([b["timestamp"] for b in batch], dtype=torch.float32),
            "episode_id": torch.tensor([b["episode_id"] for b in batch], dtype=torch.long),
            "seq_name": [b["seq_name"] for b in batch],
            "task_category": [b["task_category"] for b in batch],
            "step": torch.tensor([b["step"] for b in batch], dtype=torch.long),
        }
        return out

    return _collate


def load_vlm_model(ckpt_path: Path, device: str | torch.device | None = None, horizon: int = 10):
    """
    加载 SigLiP 编码器与 VLM 语义 latent 模型权重。

    Returns:
        vlm_model (eval模式, 参数冻结), tokenizer
    """
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到模型权重: {ckpt_path}")

    vision_model, text_model, tokenizer = load_siglip_models("/home/lingmisaki/Workspace/FlowBody/models/siglip-base-patch16-224")
    vlm_model = VLMSemanticLatentModel(vision_model, text_model, horizon=horizon).to(device)

    state = torch.load(ckpt_path, map_location=device)
    vlm_model.load_state_dict(state, strict=False)
    vlm_model.eval()
    for p in vlm_model.parameters():
        p.requires_grad = False

    return vlm_model, tokenizer


def build_flowbody_loader(
    motion_h5: Path,
    frames_h5: Path,
    tokenizer,
    batch_size: int = 8,
    num_workers: int = 4,
    view: str = "fpv",
    frame_fps: float = 30.0,
    max_seq_len: int | None = None,
):
    """构建基于 FlowBodyActionFrameDataset 的 DataLoader。"""
    transform = build_default_transform()
    dataset = FlowBodyActionFrameDataset(
        motion_h5=motion_h5,
        frames_h5=frames_h5,
        view=view,
        frame_fps=frame_fps,
        transform=transform,
        max_seq_len=max_seq_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=make_collate_fn(tokenizer),
    )
    return loader


def infer_zvl_batches(
    vlm_model: VLMSemanticLatentModel,
    loader: DataLoader,
    device: str | torch.device,
    deterministic: bool = True,
) -> Iterator[Dict[str, torch.Tensor]]:
    """
    逐批次推理 z_vl，返回包含 z_vl 以及必要元信息的字典生成器。
    """
    vlm_model.eval()
    with torch.no_grad():
        for batch in loader:
            img_ego = batch["frame"].to(device, non_blocking=True)
            text_tokens = batch["text_tokens"].to(device, non_blocking=True)
            text_mask = batch["text_attn_mask"].to(device, non_blocking=True)

            # 未提供第三视角，传入 None；view_confidence 让模型默认 0.5/0.5
            z_vl = vlm_model.inference_sample(
                img_ego=img_ego,
                img_exo=None,
                text_tokens=text_tokens,
                text_attn_mask=text_mask,
                deterministic=deterministic,
            )

            yield {
                "z_vl": z_vl.detach().cpu(),
                "action": batch["action"],
                "frame_index": batch["frame_index"],
                "timestamp": batch["timestamp"],
                "episode_id": batch["episode_id"],
                "seq_name": batch["seq_name"],
                "task_category": batch["task_category"],
                "step": batch["step"],
            }


def _parse_args():
    cfg = VLMSemanticConfig()
    parser = argparse.ArgumentParser(description="FlowBody → z_vl 推理")
    parser.add_argument("--motion-h5", type=Path, default=FLOWBODY_H5, help="FlowBody 50Hz 运动学H5")
    parser.add_argument("--frames-h5", type=Path, default=FLOWBODY_FRAMES_H5, help="帧 H5（fpv/tpv）")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path(cfg.save_dir) / "vlm_semantic_latent_v2.pth",
        help="z_vl 模型权重路径",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--view", type=str, default="fpv", choices=["fpv", "tpv", "both"])
    parser.add_argument("--frame-fps", type=float, default=DEFAULT_FRAME_FPS)
    parser.add_argument("--max-batches", type=int, default=2, help="仅CLI演示时的批次数上限")
    parser.add_argument("--deterministic", action="store_true", help="使用 μ_ρ 作为 z_vl（不采样）")
    return parser.parse_args()


def main():
    args = _parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    vlm_model, tokenizer = load_vlm_model(args.ckpt, device=device)
    loader = build_flowbody_loader(
        motion_h5=args.motion_h5,
        frames_h5=args.frames_h5,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        view=args.view,
        frame_fps=args.frame_fps,
    )

    for idx, out in enumerate(infer_zvl_batches(vlm_model, loader, device=device, deterministic=args.deterministic)):
        z = out["z_vl"]
        print(
            f"[{idx}] z_vl {tuple(z.shape)} | seq={out['seq_name'][0]} "
            f"ep={out['episode_id'][0].item()} step={out['step'][0].item()} frame={out['frame_index'][0].item()}"
        )
        if args.max_batches and idx + 1 >= args.max_batches:
            break


if __name__ == "__main__":
    main()
