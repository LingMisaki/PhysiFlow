#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=3
python3 /data/FlowBody/train_scripts/train_baselines.py\
        --model ddpm\
        --zvl-h5 /dataset/leverb_full/z_vl_merged5_epoch270.h5\
        --batch-size 256\
        --logdir runs/baseline_ddpm\
        --save-every 10\
        # --zvl-noise-scale 0.0
