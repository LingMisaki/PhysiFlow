# PhysiFlow: Physics-Aware Humanoid Whole-Body VLA via Multi-Brain Latent Flow Matching and Robust Tracking

Official code repository for **PhysiFlow** (RCAR 2026), a bio-inspired multi-brain Vision-Language-Action (VLA) framework for physics-aware humanoid whole-body control on the Unitree G1 robot.

## Overview

PhysiFlow decouples high-level semantic-motion reasoning from high-frequency motion generation and physics-aware whole-body tracking via three coordinated modules:

1. **Neocortical Brain (`neocortex/`)**: A two-phase curriculum-based residual CVAE built on SigLIP ViT-B/16 with LoRA adaptation. It aligns egocentric/exocentric vision and language instructions into a 10 Hz semantic-motion latent vector $z_{vl} \in \mathbb{R}^{256}$.
2. **Basal Ganglionic Brain (`model/FM/`, `train_scripts/`)**: A lightweight single-stream Gemma-based Conditional Flow Matching policy conditioned on $z_{vl}$ and the 38D robot state $s_t$, generating smooth 50 Hz motion sequence chunks ($l=10$, stride $=2$, executing the first 5 frames per 10 Hz cycle).
3. **Cerebellar Brain (`model/MT/`, `deploy/`)**: A teacher-student RL motion tracker (built upon TWIST) enforcing physical consistency via joint fine-tuning (`model/FM_MT_model.py`) and closed-loop simulation/real-world execution on Unitree G1.

## Repository Structure

```text
PhysiFlow/
├── config/
│   └── dataset_path.py                  # Configurable H5 dataset paths (via environment variables)
├── neocortex/
│   ├── vlm_semantic_latent/             # Neocortical Brain: CVAE model, curriculum loss, training & ablation eval
│   │   ├── vlm_semantic_latent_six_model.py
│   │   ├── vlm_semantic_latent_six_loss.py
│   │   ├── vlm_semantic_latent_six_train.py
│   │   ├── eval_ablation.py
│   │   └── ablation_configs/            # Table I & latent-dimension sensitivity ablation configs
│   └── ZVL/
│       └── infer_zvl_flowbody.py        # Offline ZVL latent extraction & caching
├── model/
│   ├── FM/                              # Basal Ganglionic Brain: Flow Matching & Gemma action expert
│   │   ├── pi0_FM_model.py
│   │   └── FM_model.py
│   ├── MT/                              # Cerebellar Brain: TWIST motion tracker inference utilities
│   ├── FM_MT_model.py                   # Joint fine-tuning bridge (Flow Matching + frozen Motion Tracker)
│   └── baselines/                       # Comparison baselines (DDPM, Autoregressive VLA, MLP)
├── dataset/
│   ├── h5_io_interface.py               # Timestamp-aligned multi-source H5 I/O
│   ├── aligned_flowbody_dataset.py      # PyTorch Dataset for aligned (z_vl, state, motion) sequences
│   └── flowbody_action_frame_dataset.py
├── data_preprocessor/
│   └── leverb_local_preprocessor_flowbody.py
├── train_scripts/
│   ├── train_pi0.py                     # Main Flow Matching training script
│   ├── train_flow_matching_vlm.py       # VLM-conditioned Flow Matching training
│   └── train_baselines.py               # Baseline training (DDPM / AR / MLP)
├── startup/                             # Example training launch scripts
├── deploy/
│   └── infer_zvl_flowbody_noanchorVL.py # Closed-loop Isaac Lab simulation inference entry
└── visualize/                           # H5 tree inspection and motion/frame visualization tools
```

## Installation

```bash
conda create -n physiflow python=3.10 -y
conda activate physiflow
pip install -r requirements.txt
```

> **Note**: Simulation evaluation uses [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and Unitree G1 assets; low-level motion tracking builds upon [TWIST](https://github.com/YanjieZe/TWIST).

## Quick Start

### 1. Configure Dataset Paths

Dataset paths default to `/dataset/leverb_full` and can be overridden via environment variables (see `config/dataset_path.py`):

```bash
export FLOWBODY_DATA_ROOT=/path/to/leverb_full
```

### 2. Stage 2 — Train Neocortical Brain (CVAE + SigLIP LoRA)

```bash
python neocortex/vlm_semantic_latent/vlm_semantic_latent_six_train.py \
  --config neocortex/vlm_semantic_latent/config_vlm_v5_full_4_stage2_50hz_ft_inst_textlora_ft3.json
```

Extract offline $z_{vl}$ caches for Flow Matching training:

```bash
python neocortex/ZVL/infer_zvl_flowbody.py
```

### 3. Stage 3 & 4 — Train Basal Ganglionic Brain (Flow Matching & Joint Fine-Tuning)

```bash
bash startup/train_pi0_noanchor_remake.sh
```

Or run the baselines (DDPM / VLA / MLP):

```bash
bash startup/train_baseline_ddpm.sh
bash startup/train_baseline_vla.sh
bash startup/train_baseline_mlp.sh
```

### 4. Closed-Loop Simulation Inference

See `deploy/infer_zvl_flowbody_noanchorVL.py` for running closed-loop inference inside Isaac Lab with the trained Neocortical, Basal Ganglionic, and Cerebellar checkpoints.

## License

This project is released under the terms of the [LICENSE](LICENSE) file.
