#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=3
python3 /data/FlowBody/train_scripts/train_pi0.py\
        --zvl-h5 /dataset/leverb_full/z_vl_merged5_epoch270.h5\
        --batch-size 256\
        --logdir runs/pi0_noanchor_remake\
        --save-every 5\
        --zvl-noise-scale 0.0