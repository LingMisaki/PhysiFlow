from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from FM.FM_model import FlowMatchingModel
from MT.MT_offline_inference import TwistOfflineInferencer


class FlowMatchingTwistModel(torch.nn.Module):
    """
    Run FlowMatchingModel to propose reference mimic observations, then feed them to TwistOfflineInferencer to obtain actions.

    Pipeline:
        1) FlowMatchingModel consumes z_vl and the real-state sequence ``s_real`` to predict ``s_ref`` (seq_len, mimic_dim).
        2) Each ``s_ref[t]`` is used as TWIST ``mimic_obs``; ``s_real[t]`` concatenated with the running ``last_action`` forms proprio features.
        3) TwistOfflineInferencer rolls forward for ``seq_len`` steps and returns the action sequence.
    Expected shapes:
        - z_vl: [B, cond_dim], batch size must be 1 for the MT stage.
        - s_real: [seq_len, proprio_dim_without_action] or [1, seq_len, proprio_dim_without_action].
        - last_action: [num_actions] (23 for the bundled TWIST policy).
    """

    def __init__(
        self,
        fm_model: FlowMatchingModel,
        twist_policy: TwistOfflineInferencer | str,
        *,
        seq_len: Optional[int] = None,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.fm_model = fm_model.to(self.device)
        self.fm_model.eval()

        if isinstance(twist_policy, TwistOfflineInferencer):
            self.twist = twist_policy
        else:
            self.twist = TwistOfflineInferencer(policy_path=str(twist_policy), device=str(self.device))

        self.seq_len = seq_len or getattr(self.fm_model, "chunk_size", None)
        if self.seq_len is None:
            raise ValueError("seq_len is required when fm_model does not expose chunk_size")

        self.mimic_dim = self.twist.n_mimic_obs + 2  # n_mimic_obs excludes wrists
        self.expected_proprio_dim = self.twist.n_proprio - self.twist.n_mimic_obs
        self.num_actions = self.twist.num_actions
        fm_action_proj = getattr(self.fm_model, "action_proj", None)
        self.fm_action_dim: Optional[int] = None
        if fm_action_proj is not None and hasattr(fm_action_proj, "in_features"):
            self.fm_action_dim = int(fm_action_proj.in_features)

        if self.fm_action_dim is not None and self.fm_action_dim != self.mimic_dim:
            raise ValueError(
                f"FlowMatchingModel action_dim ({self.fm_action_dim}) must equal mimic_dim ({self.mimic_dim}) "
                f"to match Twist mimic_obs."
            )

    @torch.no_grad()
    def predict_sref(
        self,
        z_vl: torch.Tensor,
        s_real: torch.Tensor | np.ndarray,
        *,
        t_value: float = 0.0,
        noise: Optional[torch.Tensor] = None,
        ode_steps: Optional[int] = None,
        ode_method: str = "euler",
    ) -> np.ndarray:
        """
        Use the flow model to produce a sequence of reference mimic observations ``s_ref``.

        Args:
            z_vl: [B, cond_dim] semantic latent.
            s_real: [seq_len, D] or [B, seq_len, D] real-state features fed into FM.
                    If D > mimic_dim, the first mimic_dim channels are fed to FM while the
                    full vector is kept for proprio.
            t_value: fixed t used for reconstruction; default 0 yields a deterministic decode.
            noise: optional noise tensor matching the FM input shape; default zeros (direct decode)
                   or initial x0 when using ODE integration.
            ode_steps: if >1, run an ODE-style integrator from noise→data; otherwise use direct decode.
            ode_method: "euler" (default) or "heun" (predictor-corrector) for ODE integration.
        """
        z = z_vl.to(self.device)
        s_real_t = torch.as_tensor(s_real, device=self.device, dtype=torch.float32)
        if s_real_t.dim() == 2:
            s_real_t = s_real_t.unsqueeze(0)
        if s_real_t.shape[1] != self.seq_len:
            raise ValueError(f"s_real seq_len mismatch: got {s_real_t.shape[1]}, expected {self.seq_len}")
        if z.shape[0] != s_real_t.shape[0]:
            raise ValueError(f"batch mismatch between z_vl ({z.shape[0]}) and s_real ({s_real_t.shape[0]})")

        bsz = s_real_t.shape[0]
        fm_input = s_real_t
        if fm_input.shape[-1] > self.mimic_dim:
            fm_input = fm_input[..., : self.mimic_dim]
        if fm_input.shape[-1] != self.mimic_dim:
            raise ValueError(f"FM input dim {fm_input.shape[-1]} does not match mimic_dim {self.mimic_dim}")

        if ode_steps is None or ode_steps <= 1:
            t = torch.full((bsz,), float(t_value), device=self.device, dtype=s_real_t.dtype)
            noise_t = torch.zeros_like(fm_input) if noise is None else noise.to(device=self.device, dtype=s_real_t.dtype)
            if noise_t.shape != fm_input.shape:
                raise ValueError(f"noise shape {tuple(noise_t.shape)} does not match FM input {tuple(fm_input.shape)}")

            t_expand = t.view(bsz, 1, 1)
            x_t = t_expand * fm_input + (1.0 - t_expand) * noise_t
            v = self.fm_model(x_t, t, z)
            s_ref = x_t + (1.0 - t_expand) * v
        else:
            # ODE-style integration: start from noise at t=0, integrate forward to t=1.
            x_t = torch.randn((bsz, self.seq_len, self.mimic_dim), device=self.device, dtype=s_real_t.dtype)
            if noise is not None:
                noise_t = noise.to(device=self.device, dtype=s_real_t.dtype)
                if noise_t.shape != x_t.shape:
                    raise ValueError(f"noise shape {tuple(noise_t.shape)} does not match ODE state {tuple(x_t.shape)}")
                x_t = noise_t

            dt = 1.0 / float(ode_steps)
            for step in range(ode_steps):
                t_cur = float(step) * dt
                t_next = float(step + 1) * dt
                t_tensor = torch.full((bsz,), t_cur, device=self.device, dtype=x_t.dtype)
                v_cur = self.fm_model(x_t, t_tensor, z)
                if ode_method.lower() == "heun":
                    x_pred = x_t + dt * v_cur
                    t_next_tensor = torch.full((bsz,), t_next, device=self.device, dtype=x_t.dtype)
                    v_next = self.fm_model(x_pred, t_next_tensor, z)
                    x_t = x_t + 0.5 * dt * (v_cur + v_next)
                else:  # euler
                    x_t = x_t + dt * v_cur
            s_ref = x_t

        out = s_ref.detach().cpu().numpy()
        return out if out.shape[0] > 1 else out[0]

    def _build_proprio(self, s_real_step: np.ndarray, last_action: np.ndarray) -> np.ndarray:
        proprio = np.concatenate(
            (
                np.asarray(s_real_step, dtype=np.float32).reshape(-1),
                np.asarray(last_action, dtype=np.float32).reshape(-1),
            ),
            axis=-1,
        )
        if proprio.shape[0] != self.expected_proprio_dim:
            raise ValueError(
                f"proprio feature dim mismatch: got {proprio.shape[0]}, expected {self.expected_proprio_dim}"
            )
        return proprio

    def _rollout_twist(
        self,
        s_ref: np.ndarray,
        s_real: np.ndarray,
        last_action: Sequence[float],
        *,
        reset_history: bool = True,
        clip_action: float = 10.0,
    ) -> dict:
        s_ref_seq = np.asarray(s_ref, dtype=np.float32)
        s_real_seq = np.asarray(s_real, dtype=np.float32)

        if s_ref_seq.ndim == 3:
            if s_ref_seq.shape[0] != 1:
                raise ValueError("TwistOfflineInferencer currently only supports batch size 1")
            s_ref_seq = s_ref_seq[0]
        if s_real_seq.ndim == 3:
            if s_real_seq.shape[0] != 1:
                raise ValueError("TwistOfflineInferencer currently only supports batch size 1")
            s_real_seq = s_real_seq[0]

        if s_ref_seq.shape[0] != self.seq_len:
            raise ValueError(f"s_ref length {s_ref_seq.shape[0]} does not match seq_len {self.seq_len}")
        if s_ref_seq.shape[1] != self.mimic_dim:
            raise ValueError(f"s_ref dim {s_ref_seq.shape[1]} does not match expected mimic_obs {self.mimic_dim}")
        if s_real_seq.shape[0] != self.seq_len:
            raise ValueError(f"s_real length {s_real_seq.shape[0]} does not match seq_len {self.seq_len}")
        if s_real_seq.shape[1] + self.num_actions != self.expected_proprio_dim:
            raise ValueError(
                f"s_real dim {s_real_seq.shape[1]} + last_action {self.num_actions} != expected proprio {self.expected_proprio_dim}"
            )

        if reset_history:
            self.twist.reset_history()
        self.twist.last_action = np.asarray(last_action, dtype=np.float32).reshape(-1)
        if self.twist.last_action.shape[0] != self.num_actions:
            raise ValueError(f"last_action dim {self.twist.last_action.shape[0]} does not match num_actions {self.num_actions}")

        raw_actions = np.zeros((self.seq_len, self.num_actions), dtype=np.float32)
        scaled_actions = np.zeros_like(raw_actions)
        pd_body = np.zeros_like(raw_actions)
        pd_with_wrist = np.zeros((self.seq_len, self.num_actions + 2), dtype=np.float32)

        for t_idx in range(self.seq_len):
            proprio = self._build_proprio(s_real_seq[t_idx], self.twist.last_action)
            out = self.twist.infer(
                mimic_obs_full=s_ref_seq[t_idx],
                proprio_features=proprio,
                clip_action=clip_action,
            )
            raw_actions[t_idx] = out["raw_action"].astype(np.float32)
            scaled_actions[t_idx] = out["scaled_action"].astype(np.float32)
            pd_body[t_idx] = out["pd_target_body"].astype(np.float32)
            pd_with_wrist[t_idx] = out["pd_target_with_wrist"].astype(np.float32)

        return {
            "raw_action": raw_actions,
            "scaled_action": scaled_actions,
            "pd_target_body": pd_body,
            "pd_target_with_wrist": pd_with_wrist,
            "s_ref": s_ref_seq,
        }

    def forward(
        self,
        z_vl: torch.Tensor,
        s_real: torch.Tensor | np.ndarray,
        last_action: Sequence[float],
        *,
        t_value: float = 0.0,
        noise: Optional[torch.Tensor] = None,
        ode_steps: Optional[int] = None,
        ode_method: str = "euler",
        reset_history: bool = True,
        clip_action: float = 10.0,
    ) -> dict:
        """
        Full pipeline: z_vl + s_real -> s_ref via FM, then TWIST -> actions.
        Returns a dict with s_ref and action-related arrays shaped [seq_len, *].
        """
        s_ref = self.predict_sref(
            z_vl,
            s_real,
            t_value=t_value,
            noise=noise,
            ode_steps=ode_steps,
            ode_method=ode_method,
        )
        return self._rollout_twist(
            s_ref=s_ref,
            s_real=np.asarray(s_real, dtype=np.float32),
            last_action=last_action,
            reset_history=reset_history,
            clip_action=clip_action,
        )


__all__ = ["FlowMatchingTwistModel"]


def _main():
    """
    Lightweight sanity test:
        - Builds a FlowMatchingModel with mimic_dim (33) matching TWIST mimic_obs.
        - Generates random z_vl and proprio (s_real) to run the chained forward pass.
    """
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Sanity check for FlowMatchingTwistModel")
    parser.add_argument(
        "--policy",
        type=str,
        default="/data/FlowBody/models/leverb_original_v4-40000-jit.pt",
        help="Path to traced TWIST policy .pt",
    )
    parser.add_argument("--seq-len", type=int, default=5, help="Sequence length for the test rollout")
    parser.add_argument("--cond-dim", type=int, default=256, help="z_vl dimension for the flow model")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device for FM/TWIST")
    parser.add_argument("--ode-steps", type=int, default=0, help="If >1, run ODE sampler with this many steps")
    parser.add_argument(
        "--ode-method",
        type=str,
        default="euler",
        choices=["euler", "heun"],
        help="ODE integrator for flow matching",
    )
    args = parser.parse_args()

    policy_path = Path(args.policy)
    if not policy_path.exists():
        raise FileNotFoundError(f"TWIST policy not found at {policy_path}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    mimic_dim = 33  # TWIST expects 31 (no wrist) + 2 wrist joints

    fm_model = FlowMatchingModel(
        action_dim=mimic_dim,
        cond_dim=args.cond_dim,
        chunk_size=args.seq_len,
    )
    bridge = FlowMatchingTwistModel(
        fm_model=fm_model,
        twist_policy=str(policy_path),
        seq_len=args.seq_len,
        device=str(device),
    )

    z_vl = torch.randn(1, args.cond_dim, device=device)
    proprio_dim = bridge.expected_proprio_dim - bridge.num_actions
    s_real = torch.randn(args.seq_len, proprio_dim).cpu().numpy()
    last_action = np.zeros(bridge.num_actions, dtype=np.float32)

    out = bridge(
        z_vl=z_vl,
        s_real=s_real,
        last_action=last_action,
        reset_history=True,
        ode_steps=args.ode_steps if args.ode_steps > 1 else None,
        ode_method=args.ode_method,
    )
    print(
        f"[sanity] s_ref={out['s_ref'].shape}, raw_action={out['raw_action'].shape}, "
        f"pd_target_body={out['pd_target_body'].shape}"
    )


if __name__ == "__main__":
    _main()
