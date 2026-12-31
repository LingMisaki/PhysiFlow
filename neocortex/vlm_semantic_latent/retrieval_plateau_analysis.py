#!/usr/bin/env python3
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from vlm_semantic_latent_six_data import LeverbFullVLMDataset, EpisodeBatchSampler


class DummyTokenizer:
    def __call__(self, *args, **kwargs):
        import torch
        return {
            "input_ids": torch.zeros(1, 64, dtype=torch.long),
            "attention_mask": torch.ones(1, 64, dtype=torch.long),
        }


def build_dataset(cfg: dict):
    return LeverbFullVLMDataset(
        h5_path=Path(cfg["preprocessed_h5"]),
        data_root=Path(cfg["data_root"]),
        tokenizer=DummyTokenizer(),
        transform=None,
        augment=False,
        use_preprocessed_frames=True,
        frames_root=Path(cfg["frames_root"]),
        video_fps=cfg.get("video_fps", 30),
        future_horizon=int(cfg.get("future_horizon_stage2", 10)),
        future_stride=int(cfg.get("future_stride", 1)),
        modality_dropout_prob=0.0,
        exo_dropout_prob=0.0,
        anchor_cache_size=0,
        strong_augment=False,
        sample_fps=int(cfg.get("vlm_sample_fps", cfg.get("sample_fps", 10))),
        anchor_h5_path=cfg.get("anchor_h5_path"),
    )


def build_norm_text2id(dataset: LeverbFullVLMDataset):
    norm_text2id = {}
    for _, _, _, text, _, _ in dataset.samples:
        t = dataset._normalize_text(text)
        if t not in norm_text2id:
            norm_text2id[t] = len(norm_text2id)
    return norm_text2id


def task_id_for_sample(dataset: LeverbFullVLMDataset, seq_name: str, text: str, task2id: dict):
    task_category = dataset.seq_task_category.get(seq_name, "")
    if task_category == "":
        t_norm = dataset._normalize_text(text)
        attrs = dataset._parse_attrs(t_norm)
        task_category = dataset._build_task_category(attrs)
    if task_category not in task2id:
        task2id[task_category] = len(task2id)
    return task2id[task_category]


def analyze_batches(
    dataset: LeverbFullVLMDataset,
    batch_size: int,
    episodes_per_batch: int,
    num_batches: int,
    seed: int,
):
    random.seed(seed)
    sampler = EpisodeBatchSampler(
        dataset,
        batch_size=int(batch_size),
        episodes_per_batch=int(episodes_per_batch),
        drop_last=False,
    )
    norm_text2id = build_norm_text2id(dataset)
    task2id = {}

    totals = {
        "batches": 0,
        "samples": 0,
        "mean_unique_ratio": 0.0,
        "mean_upper_top1": 0.0,
        "mean_group_size": 0.0,
        "mean_max_group": 0.0,
        "mean_unique_task_ratio": 0.0,
    }

    for i, batch_indices in enumerate(sampler):
        if num_batches > 0 and i >= num_batches:
            break
        instr_ids = []
        task_ids = []
        for idx in batch_indices:
            seq_name, _, _, text, _, _ = dataset.samples[idx]
            t_norm = dataset._normalize_text(text)
            instr_ids.append(norm_text2id[t_norm])
            task_ids.append(task_id_for_sample(dataset, seq_name, text, task2id))

        B = len(instr_ids)
        if B == 0:
            continue
        instr_counts = Counter(instr_ids)
        group_sizes = [instr_counts[x] for x in instr_ids]
        upper_top1 = sum(1.0 / g for g in group_sizes) / B
        unique_ratio = len(instr_counts) / B
        mean_group = sum(group_sizes) / B
        max_group = max(group_sizes)

        task_counts = Counter(task_ids)
        unique_task_ratio = len(task_counts) / B

        totals["batches"] += 1
        totals["samples"] += B
        totals["mean_unique_ratio"] += unique_ratio
        totals["mean_upper_top1"] += upper_top1
        totals["mean_group_size"] += mean_group
        totals["mean_max_group"] += max_group
        totals["mean_unique_task_ratio"] += unique_task_ratio

    if totals["batches"] > 0:
        for k in (
            "mean_unique_ratio",
            "mean_upper_top1",
            "mean_group_size",
            "mean_max_group",
            "mean_unique_task_ratio",
        ):
            totals[k] /= totals["batches"]
    return totals


def main():
    ap = argparse.ArgumentParser(
        description="Analyze batch-level instruction/task duplication to estimate retrieval ceiling."
    )
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument(
        "--num-batches",
        type=int,
        default=0,
        help="0 means all batches from EpisodeBatchSampler",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with args.config.open() as f:
        cfg = json.load(f)

    dataset = build_dataset(cfg)
    batch_size = int(cfg.get("batch_size", 64))
    episodes_per_batch = int(cfg.get("episodes_per_batch", 0))
    if episodes_per_batch <= 0:
        raise ValueError("episodes_per_batch must be > 0 to match current eval setup")

    totals = analyze_batches(dataset, batch_size, episodes_per_batch, args.num_batches, args.seed)

    print("=== Retrieval Plateau Analysis ===")
    print("config: {}".format(args.config))
    print("batches_analyzed: {}".format(totals["batches"]))
    print("samples_seen: {}".format(totals["samples"]))
    print("mean_unique_instruction_ratio: {:.4f}".format(totals["mean_unique_ratio"]))
    print("mean_expected_top1_ceiling_from_duplicates: {:.4f}".format(totals["mean_upper_top1"]))
    print("mean_instruction_group_size: {:.3f}".format(totals["mean_group_size"]))
    print("mean_max_group_size_in_batch: {:.3f}".format(totals["mean_max_group"]))
    print("mean_unique_task_ratio: {:.4f}".format(totals["mean_unique_task_ratio"]))


if __name__ == "__main__":
    main()
