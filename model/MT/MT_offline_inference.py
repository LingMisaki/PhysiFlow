#!/usr/bin/env python
"""
Self-contained offline inference helper for the TWIST policy.

Design goals:
    - Can run entirely outside the TWIST_fintune package tree.
    - No dependency on the ``pose`` package or other in-repo modules.
    - Minimal, well-documented API for loading a traced TWIST ``.pt`` file,
      constructing observations, and running inference from provided obs only
      (no MotionLib dependency).

Dependencies: torch, numpy.
"""
from __future__ import annotations

import os
from collections import deque
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from MT.MT_math_utils import (
    quat_mul,
    quat_conjugate,
    rot_matrix_from_quaternion,
    quat_rotate_inverse_torch,
    quat_wxyz_to_xyzw,
    quatToEuler,
)


# -----------------------------------------------------------------------------
# Default constants (copied from deploy_real/data_utils/params.py)
# -----------------------------------------------------------------------------


DEFAULT_MIMIC_OBS_G1 = np.concatenate(
    [
        np.array([0.793]),
        np.array([0, 0, 0]),
        np.array([0, 0, 0]),
        np.array([0.0]),
        np.array(
            [
                -0.2,
                0.0,
                0.0,
                0.4,
                -0.2,
                0.0,  # left leg (6)
                -0.2,
                0.0,
                0.0,
                0.4,
                -0.2,
                0.0,  # right leg (6)
                0.0,
                0.0,
                0.0,  # torso (1)
                0.0,
                0.2,
                0.0,
                1.2,
                0.0,  # left arm (4)
                0.0,
                -0.2,
                0.0,
                1.2,
                0.0,  # right arm (4)
            ]
        ),
    ]
).astype(np.float32)


DEFAULT_ROOT_ROT_XYZW = np.array([0, 0, 1, 0], dtype=np.float32)  # aligns with deploy defaults


# -----------------------------------------------------------------------------
# Helpers mirrored from deploy_real server scripts
# -----------------------------------------------------------------------------


def extract_mimic_obs_to_body_and_wrist(mimic_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split a 33-dim mimic obs into the 31-dim body vector and 2 wrist DoFs."""
    total_degrees = 33
    wrist_ids = [27, 32]
    other_ids = [idx for idx in range(total_degrees) if idx not in wrist_ids]
    policy_target = mimic_obs[other_ids]
    wrist_dof_pos = mimic_obs[wrist_ids]
    return policy_target, wrist_dof_pos


def aggregate_wrist_dof_pos(body_dof_pos: np.ndarray, wrist_dof_pos: np.ndarray) -> np.ndarray:
    """Re-attach the 2 wrist joints to form a 25-DoF PD target for MuJoCo."""
    total_degrees = 25
    wrist_ids = [19, 24]
    other_ids = [idx for idx in range(total_degrees) if idx not in wrist_ids]
    whole_body_pd_target = np.zeros(total_degrees, dtype=np.float32)
    whole_body_pd_target[other_ids] = body_dof_pos
    whole_body_pd_target[wrist_ids] = wrist_dof_pos
    return whole_body_pd_target


def strip_wrist_if_present(dof: np.ndarray, wrist_ids: Sequence[int] = (19, 24)) -> np.ndarray:
    """
    Normalize DoF vectors to the 23-body-joint format used by the policy.
    If a 25-length vector is passed (i.e., includes two wrist joints), those
    wrist indices are removed automatically.
    """
    dof = np.asarray(dof, dtype=np.float32).reshape(-1)
    if dof.shape[0] == 23:
        return dof
    if dof.shape[0] == 25:
        keep_ids = [idx for idx in range(25) if idx not in wrist_ids]
        return dof[keep_ids]
    raise ValueError(f"body_dof vector must have length 23 or 25; got {dof.shape[0]}")


# -----------------------------------------------------------------------------
# Offline inferencer (no pose dependency)
# -----------------------------------------------------------------------------


class TwistOfflineInferencer:
    """
    Minimal offline policy runner that mirrors deploy_real/server_low_level_g1_sim.py
    but without Redis or MuJoCo side effects.
    """

    def __init__(
        self,
        policy_path: str,
        device: str = "cuda",
        history_len: int = 10,
        action_scale: float = 0.5,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.policy = torch.jit.load(policy_path, map_location=self.device)
        print(f"[TwistOfflineInferencer] Loaded policy from {os.path.abspath(policy_path)} on {self.device}")

        self.n_mimic_obs = 31  # mimic obs without wrists
        self.num_actions = 23
        self.history_len = history_len
        self.action_scale = action_scale
        self.ankle_idx = [4, 5, 10, 11]

        # Store both the 25-DoF version (with wrists) and the 23-DoF body-only
        # version the policy uses internally.
        self.default_dof_pos_with_wrist = np.array(
            [
                -0.2,
                0.0,
                0.0,
                0.4,
                -0.2,
                0.0,  # left leg (6)
                -0.2,
                0.0,
                0.0,
                0.4,
                -0.2,
                0.0,  # right leg (6)
                0.0,
                0.0,
                0.0,  # torso (1)
                0.0,
                0.4,
                0.0,
                1.2,
                0.0,  # left arm (4)
                0.0,
                -0.4,
                0.0,
                1.2,
                0.0,  # right arm (4)
            ],
            dtype=np.float32,
        )
        self.default_dof_pos_body = strip_wrist_if_present(self.default_dof_pos_with_wrist)
        # Backward-compat alias (23-dim, no wrists) to avoid mismatches if older code
        # still references ``default_dof_pos``.
        self.default_dof_pos = self.default_dof_pos_body

        # Observation length breakdown: 31 mimic + (3 + 2 + 6 + 3*23) proprio = 111
        self.n_proprio = self.n_mimic_obs + 3 + 2 + 6 + 3 * self.num_actions
        self.proprio_history_buf: deque[np.ndarray] = deque(maxlen=history_len)
        for _ in range(history_len):
            self.proprio_history_buf.append(np.zeros(self.n_proprio, dtype=np.float32))

        self.last_action = np.zeros(self.num_actions, dtype=np.float32)

    def reset_history(self, fill_with: Optional[Iterable[float]] = None) -> None:
        """Clear history buffer; optionally pre-fill with a provided 111-dim vector."""
        self.proprio_history_buf.clear()
        base_obs = (
            np.asarray(fill_with, dtype=np.float32)
            if fill_with is not None
            else np.zeros(self.n_proprio, dtype=np.float32)
        )
        for _ in range(self.history_len):
            self.proprio_history_buf.append(base_obs.copy())

    def prepare_proprio_features(
        self,
        quat_wxyz: np.ndarray,
        ang_vel: np.ndarray,
        body_dof_pos: np.ndarray,
        body_dof_vel: np.ndarray,
        ref_root_rot_xyzw: np.ndarray,
        last_action: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Build the proprioception vector exactly as done in the deploy controller.

        Args:
            quat_wxyz: Orientation quaternion from sensors (w, x, y, z).
            ang_vel: Angular velocity in the body frame (3,).
            body_dof_pos: 23 body joint positions (wrists excluded).
            body_dof_vel: 23 joint velocities.
            ref_root_rot_xyzw: Target root rotation in xyzw ordering.
            last_action: Optional override; defaults to the last policy output.
        """
        last_action = self.last_action if last_action is None else np.asarray(last_action, dtype=np.float32)

        quat_xyzw = quat_wxyz_to_xyzw(np.asarray(quat_wxyz, dtype=np.float32))
        ref_root_rot_xyzw = np.asarray(ref_root_rot_xyzw, dtype=np.float32)

        # Accept both 23-length (policy body joints) and 25-length (with wrists) inputs.
        body_dof_pos = strip_wrist_if_present(body_dof_pos)
        body_dof_vel = strip_wrist_if_present(body_dof_vel)

        quat_torch = torch.from_numpy(quat_xyzw)
        ref_root_rot_torch = torch.from_numpy(ref_root_rot_xyzw)
        dif_root_rot = rot_matrix_from_quaternion(quat_mul(quat_conjugate(quat_torch), ref_root_rot_torch))[..., :2]
        dif_root_rot = dif_root_rot.reshape(-1).numpy()

        rpy = quatToEuler(np.asarray(quat_wxyz, dtype=np.float32))
        obs_body_dof_vel = np.asarray(body_dof_vel, dtype=np.float32).copy()
        obs_body_dof_vel[self.ankle_idx] = 0.0  # ankle velocities are masked in deploy

        obs_proprio = np.concatenate(
            (
                np.asarray(ang_vel, dtype=np.float32) * 0.25,
                rpy[:2],
                dif_root_rot,
                np.asarray(body_dof_pos, dtype=np.float32) - self.default_dof_pos_body,
                obs_body_dof_vel * 0.05,
                last_action,
            )
        ).astype(np.float32)
        return obs_proprio

    def _build_policy_input(
        self, mimic_obs_full: np.ndarray, proprio_features: np.ndarray
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Combine mimic obs, proprio, and history into the single policy tensor.
        Returns the torch tensor and the wrist DoF slice needed for PD targets.
        """
        mimic_obs_full = np.asarray(mimic_obs_full, dtype=np.float32).reshape(-1)
        if mimic_obs_full.shape[0] != 33:
            raise ValueError(f"mimic_obs_full must have length 33 (got {mimic_obs_full.shape[0]})")

        proprio_features = np.asarray(proprio_features, dtype=np.float32).reshape(-1)
        if proprio_features.shape[0] != (self.n_proprio - self.n_mimic_obs):
            raise ValueError(
                f"proprio_features must have length {self.n_proprio - self.n_mimic_obs} "
                f"(got {proprio_features.shape[0]})"
            )

        action_mimic, wrist_dof_pos = extract_mimic_obs_to_body_and_wrist(mimic_obs_full)
        obs_full = np.concatenate((action_mimic, proprio_features))

        obs_hist = np.array(self.proprio_history_buf, dtype=np.float32).flatten()
        obs_buf = np.concatenate((obs_full, obs_hist))

        self.proprio_history_buf.append(obs_full)
        obs_tensor = torch.from_numpy(obs_buf).float().unsqueeze(0).to(self.device)
        return obs_tensor, wrist_dof_pos

    def infer(
        self,
        mimic_obs_full: np.ndarray,
        proprio_features: np.ndarray,
        clip_action: float = 10.0,
    ) -> dict:
        """
        Run a single forward pass and return a dictionary with:
            raw_action: unscaled policy output (23,)
            scaled_action: action * action_scale
            pd_target_body: scaled_action + default_dof_pos (body joints only)
            pd_target_with_wrist: body + wrist, ready for a PD controller
        """
        obs_tensor, wrist_dof_pos = self._build_policy_input(mimic_obs_full, proprio_features)
        with torch.no_grad():
            raw_action = self.policy(obs_tensor).cpu().numpy().squeeze()

        self.last_action = raw_action.copy()
        raw_action = np.clip(raw_action, -clip_action, clip_action)

        scaled_actions = raw_action * self.action_scale
        pd_target_body = scaled_actions + self.default_dof_pos_body
        pd_target_with_wrist = aggregate_wrist_dof_pos(pd_target_body, wrist_dof_pos)

        return {
            "raw_action": raw_action,
            "scaled_action": scaled_actions,
            "pd_target_body": pd_target_body,
            "pd_target_with_wrist": pd_target_with_wrist,
        }


if __name__ == "__main__":
    # Lightweight smoke test to verify shapes; replace paths with real data when running.
    default_policy = os.environ.get("TWIST_POLICY", "/data/FlowBody/models/leverb_original_v4-40000-jit.pt")
    inferencer = TwistOfflineInferencer(default_policy)
    inferencer.reset_history()

    mimic_obs = DEFAULT_MIMIC_OBS_G1  # includes wrists
    proprio = inferencer.prepare_proprio_features(
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        ang_vel=np.zeros(3, dtype=np.float32),
        body_dof_pos=inferencer.default_dof_pos_body,
        body_dof_vel=np.zeros_like(inferencer.default_dof_pos_body),
        ref_root_rot_xyzw=DEFAULT_ROOT_ROT_XYZW,
    )

    out = inferencer.infer(mimic_obs, proprio)
    print("[TwistOfflineInferencer] Forward pass ok. Raw action (first 5):", out["raw_action"][:5])
