#!/usr/bin/env python3
"""
Run TWIST offline inference on a 50Hz FlowBody HDF5 file and save actions.

Inputs:
    - FlowBody H5 produced by leverb_local_preprocessor_flowbody.py (target_fps=50)
    - TWIST traced policy (.pt)

Outputs:
    - New H5 with the same sequence keys as the input.
    - For each step: raw_action (23), scaled_action (23), pd_target_body (23),
      pd_target_with_wrist (25), and timestamps copied from the source for
      index alignment.

Example:
    python infer_twist_actions_from_h5.py \\
        --motion-h5 /path/to/leverb_FlowBody_50hz.h5 \\
        --policy /data/FlowBody/models/leverb_original_v4-40000-jit.pt \\
        --output /path/to/leverb_FlowBody_50hz_twist_actions.h5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

from MT.MT_offline_inference import DEFAULT_ROOT_ROT_XYZW, TwistOfflineInferencer
from MT.MT_math_utils import quatToEuler

# -----------------------------------------------------------------------------#
# Joint mapping helpers (reuse LeVERB -> URDF mapping from the converter script)
# -----------------------------------------------------------------------------#

REPO_ROOT = Path(__file__).resolve().parent
JOINT_MAPPING_DIR = REPO_ROOT / "leverb_fast_slow" / "multi_layer_control" / "offline_training"
if str(JOINT_MAPPING_DIR) not in sys.path:
    sys.path.append(str(JOINT_MAPPING_DIR))

from joint_mapping import (  # type: ignore  # imported dynamically
    URDF_29_JOINTS,
    URDF_29_TO_23_IDX,
    leverb_to_urdf,
)

LEFT_WRIST_YAW_IDX: int = URDF_29_JOINTS.index("left_wrist_yaw_joint")
RIGHT_WRIST_YAW_IDX: int = URDF_29_JOINTS.index("right_wrist_yaw_joint")


def angle_diff_min(a1: np.ndarray, a0: np.ndarray) -> np.ndarray:
    """Shortest signed angle difference, elementwise."""
    return ((a1 - a0 + np.pi) % (2 * np.pi)) - np.pi


def to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert [...,4] from xyzw to wxyz ordering."""
    return np.concatenate((quat_xyzw[..., 3:4], quat_xyzw[..., :3]), axis=-1)


def build_mimic_dof_25(urdf29: np.ndarray) -> np.ndarray:
    """
    Build the 25-DoF mimic vector expected by TWIST deploy code:
        [legs(12), torso(3), left arm(4)+left wrist yaw, right arm(4)+right wrist yaw]
    """
    body_23 = urdf29[..., URDF_29_TO_23_IDX]
    left_wrist = urdf29[..., LEFT_WRIST_YAW_IDX][..., None]
    right_wrist = urdf29[..., RIGHT_WRIST_YAW_IDX][..., None]
    left_part = body_23[..., :19]  # up to left_elbow
    right_arm = body_23[..., 19:]  # right shoulder/elbow
    mimic_25 = np.concatenate((left_part, left_wrist, right_arm, right_wrist), axis=-1)
    return mimic_25.astype(np.float32)


def to_urdf_23(urdf29: np.ndarray) -> np.ndarray:
    """Drop wrist DOFs to match the 23-DoF policy layout."""
    return urdf29[..., URDF_29_TO_23_IDX].astype(np.float32)


def fetch_joint_velocity(seq: h5py.Group, target_fps: float) -> np.ndarray:
    """Pick a joint velocity source, falling back to diffs if needed."""
    if "joint_angle_vel" in seq:
        return seq["joint_angle_vel"][()]
    if "actions" in seq:
        return seq["actions"][()] * float(target_fps)

    joint_angles = seq["joint_angles"][()]
    vel = np.zeros_like(joint_angles, dtype=np.float32)
    if len(joint_angles) > 1:
        vel[1:] = angle_diff_min(joint_angles[1:], joint_angles[:-1]) * float(target_fps)
    return vel


def run_inference(
    motion_h5: Path,
    policy_path: Path,
    output_path: Path,
    device: str = "cuda",
    history_len: int = 10,
    action_scale: float = 0.5,
    max_sequences: int | None = None,
    clip_action: float = 10.0,
):
    inferencer = TwistOfflineInferencer(
        policy_path=str(policy_path),
        device=device,
        history_len=history_len,
        action_scale=action_scale,
    )

    with h5py.File(motion_h5, "r") as src, h5py.File(output_path, "w") as dst:
        if "sequences" not in src:
            raise KeyError(f"{motion_h5} missing 'sequences' group")

        target_fps = float(src.attrs.get("target_fps", 50.0))
        dst.attrs["source_file"] = str(motion_h5)
        dst.attrs["target_fps"] = target_fps
        dst.attrs["policy_path"] = str(policy_path)
        dst.attrs["action_scale"] = action_scale

        seq_names = list(src["sequences"].keys())
        if max_sequences is not None:
            seq_names = seq_names[:max_sequences]

        dst_seq_group = dst.create_group("sequences")

        for seq_name in seq_names:
            seq = src["sequences"][seq_name]
            joint_angles = seq["joint_angles"][()]
            timestamps = seq["timestamps"][()]
            root_pos = seq["root_position"][()] if "root_position" in seq else None
            root_ori_xyzw = seq["root_orientation"][()] if "root_orientation" in seq else None

            if root_pos is None or root_ori_xyzw is None:
                raise KeyError(f"{seq_name} missing root_position or root_orientation")

            T = joint_angles.shape[0]
            joint_vel = fetch_joint_velocity(seq, target_fps)

            urdf_angles = leverb_to_urdf(joint_angles)
            urdf_vel = leverb_to_urdf(joint_vel)

            body_dof_23 = to_urdf_23(urdf_angles)
            body_vel_23 = to_urdf_23(urdf_vel)
            mimic_dof_25 = build_mimic_dof_25(urdf_angles)

            root_quat_wxyz = to_wxyz(root_ori_xyzw).astype(np.float32)
            rpy = np.stack([quatToEuler(q) for q in root_quat_wxyz], axis=0)

            root_lin_vel = (
                seq["root_linear_velocity"][()].astype(np.float32)
                if "root_linear_velocity" in seq
                else np.zeros((T, 3), dtype=np.float32)
            )
            root_ang_vel = (
                seq["root_angular_velocity"][()].astype(np.float32)
                if "root_angular_velocity" in seq
                else np.zeros((T, 3), dtype=np.float32)
            )

            height = root_pos[:, 2:3].astype(np.float32)
            mimic_obs_full = np.concatenate(
                (
                    height,
                    rpy,
                    root_lin_vel,
                    root_ang_vel[:, 2:3],
                    mimic_dof_25,
                ),
                axis=1,
            ).astype(np.float32)

            raw_actions = np.zeros((T, inferencer.num_actions), dtype=np.float32)
            scaled_actions = np.zeros_like(raw_actions)
            pd_body = np.zeros_like(raw_actions)
            pd_with_wrist = np.zeros((T, inferencer.num_actions + 2), dtype=np.float32)

            inferencer.reset_history()
            for t in range(T):
                proprio = inferencer.prepare_proprio_features(
                    quat_wxyz=root_quat_wxyz[t],
                    ang_vel=root_ang_vel[t],
                    body_dof_pos=body_dof_23[t],
                    body_dof_vel=body_vel_23[t],
                    ref_root_rot_xyzw=root_ori_xyzw[t],
                )
                out = inferencer.infer(
                    mimic_obs_full[t],
                    proprio,
                    clip_action=clip_action,
                )
                raw_actions[t] = out["raw_action"].astype(np.float32)
                scaled_actions[t] = out["scaled_action"].astype(np.float32)
                pd_body[t] = out["pd_target_body"].astype(np.float32)
                pd_with_wrist[t] = out["pd_target_with_wrist"].astype(np.float32)

            out_group = dst_seq_group.create_group(seq_name)
            out_group.create_dataset("timestamps", data=timestamps)
            out_group.create_dataset("raw_action", data=raw_actions)
            out_group.create_dataset("scaled_action", data=scaled_actions)
            out_group.create_dataset("pd_target_body", data=pd_body)
            out_group.create_dataset("pd_target_with_wrist", data=pd_with_wrist)
            out_group.create_dataset("mimic_obs", data=mimic_obs_full)

            for attr_key, attr_val in seq.attrs.items():
                out_group.attrs[attr_key] = attr_val
            out_group.attrs["source_seq"] = seq_name
            out_group.attrs["steps"] = T

    print(f"[infer_twist] Saved inferred actions to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TWIST offline inference on FlowBody 50Hz HDF5 data."
    )
    parser.add_argument("--motion-h5", type=Path, required=True, help="FlowBody 50Hz HDF5 path")
    parser.add_argument("--policy", type=Path, required=True, help="Traced TWIST policy .pt")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HDF5 path (default: <motion-h5>_twist_actions.h5)",
    )
    parser.add_argument("--device", type=str, default="cuda", help="torch device for policy")
    parser.add_argument("--history-len", type=int, default=10, help="Proprio history length")
    parser.add_argument("--action-scale", type=float, default=0.5, help="Action scale factor")
    parser.add_argument("--clip-action", type=float, default=10.0, help="Clip magnitude for raw actions")
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Optional limit on number of sequences (debug)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    motion_h5 = args.motion_h5
    policy_path = args.policy
    output = args.output or motion_h5.with_name(motion_h5.stem + "_twist_actions.h5")
    run_inference(
        motion_h5=motion_h5,
        policy_path=policy_path,
        output_path=output,
        device=args.device,
        history_len=args.history_len,
        action_scale=args.action_scale,
        max_sequences=args.max_sequences,
        clip_action=args.clip_action,
    )


if __name__ == "__main__":
    main()
