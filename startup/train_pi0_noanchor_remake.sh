#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=2
python3 /data/FlowBody/train_scripts/train_pi0.py\
        --zvl-h5 /dataset/leverb_full/z_vl_new_fintune_det.h5\
        --batch-size 256\
        --logdir runs/pi0_noanchor\
        --save-every 5