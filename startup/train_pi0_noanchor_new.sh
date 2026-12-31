#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0
python3 /data/FlowBody/train_scripts/train_pi0.py\
        --zvl-h5 /dataset/leverb_full/zvl_noanchor_50hz.h5\
        --batch-size 256\
        --logdir runs/zvl_noanchor_50hz\
        # --device cuda:0