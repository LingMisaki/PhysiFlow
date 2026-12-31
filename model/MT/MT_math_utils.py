#!/usr/bin/env python
"""
Lightweight math helpers used by TWIST offline inference.

This module isolates quaternion and small kinematic utilities so they can be
reused without pulling in the rest of the project.
"""
from __future__ import annotations

import numpy as np
import torch
from typing import Tuple

__all__ = [
    "quat_mul",
    "quat_conjugate",
    "rot_matrix_from_quaternion",
    "quat_rotate_inverse_torch",
    "quat_wxyz_to_xyzw",
    "quatToEuler",
]


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Quaternion multiply for tensors shaped (..., 4) in xyzw ordering."""
    assert a.shape == b.shape
    x1, y1, z1, w1 = a.unbind(-1)
    x2, y2, z2, w2 = b.unbind(-1)
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))

    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return torch.stack((x, y, z, w), dim=-1)


def quat_conjugate(a: torch.Tensor) -> torch.Tensor:
    """Return the conjugate of quaternion(s) shaped (..., 4) in xyzw."""
    xyz, w = a[..., :3], a[..., 3:]
    return torch.cat((-xyz, w), dim=-1)


def rot_matrix_from_quaternion(q: torch.Tensor) -> torch.Tensor:
    """Return a 3x3 rotation matrix for quaternion(s) in xyzw ordering."""
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    rot = torch.stack(
        (
            torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)), dim=-1),
            torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), dim=-1),
            torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), dim=-1),
        ),
        dim=-2,
    )
    return rot


def quat_rotate_inverse_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Rotate vector(s) v by the inverse of quaternion(s) q (both torch tensors).
    q: (..., 4) in xyzw ordering.
    v: (..., 3)
    """
    q_w = q[..., 3]
    q_vec = q[..., :3]
    a = v * (2.0 * q_w ** 2 - 1.0).unsqueeze(-1)
    b = torch.cross(q_vec, v, dim=-1) * q_w.unsqueeze(-1) * 2.0
    c = q_vec * (torch.sum(q_vec * v, dim=-1, keepdim=True)) * 2.0
    return a - b + c


def quat_wxyz_to_xyzw(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convenience: convert (w, x, y, z) numpy array to (x, y, z, w)."""
    return np.concatenate((quat_wxyz[1:], [quat_wxyz[0]])).astype(np.float32)


def quatToEuler(quat_wxyz: np.ndarray) -> np.ndarray:
    """numpy version of roll/pitch/yaw for quaternion in wxyz ordering."""
    euler_vec = np.zeros(3, dtype=np.float32)
    qw, qx, qy, qz = quat_wxyz
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    euler_vec[0] = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (qw * qy - qz * qx)
    euler_vec[1] = np.copysign(np.pi / 2, sinp) if np.abs(sinp) >= 1 else np.arcsin(sinp)

    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    euler_vec[2] = np.arctan2(siny_cosp, cosy_cosp)
    return euler_vec
