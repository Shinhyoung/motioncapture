"""Spatial and temporal filters for joint positions."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


def median_depth_5x5(
    depth_raw: np.ndarray,
    u: float,
    v: float,
    depth_scale: float,
    win: int = 5,
) -> float:
    """Return median non-zero depth (meters) in a win x win window around (u,v).

    depth_raw is uint16 raw Z16; multiplied by depth_scale to get meters.
    Returns 0.0 if no valid samples.
    """
    h, w = depth_raw.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    r = win // 2
    u0, u1 = max(0, ui - r), min(w, ui + r + 1)
    v0, v1 = max(0, vi - r), min(h, vi + r + 1)
    if u1 <= u0 or v1 <= v0:
        return 0.0
    patch = depth_raw[v0:v1, u0:u1]
    valid = patch[patch > 0]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid)) * depth_scale


class OneEuroFilter:
    """One Euro Filter (Casiez et al.) for low-latency smoothing of noisy signals."""

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        te = 1.0 / freq
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float, freq: Optional[float] = None) -> float:
        if freq is not None and freq > 0:
            self.freq = freq
        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        dx = (x - self._x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, self.freq)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class OneEuroVec3:
    """Per-component One Euro filter for 3D positions."""

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        self._filters = [
            OneEuroFilter(freq, min_cutoff, beta, d_cutoff) for _ in range(3)
        ]

    def filter(self, xyz: np.ndarray, freq: Optional[float] = None) -> np.ndarray:
        return np.array(
            [self._filters[i].filter(float(xyz[i]), freq) for i in range(3)],
            dtype=np.float32,
        )


class JointSmoother:
    """Per-joint One Euro Vec3 filter bank for N joints."""

    def __init__(
        self,
        n_joints: int,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
    ) -> None:
        self._filters = [
            OneEuroVec3(freq=freq, min_cutoff=min_cutoff, beta=beta)
            for _ in range(n_joints)
        ]

    def apply(
        self,
        joints_xyz: np.ndarray,
        valid_mask: np.ndarray,
        freq: Optional[float] = None,
    ) -> np.ndarray:
        out = joints_xyz.copy()
        for i in range(joints_xyz.shape[0]):
            if not valid_mask[i]:
                continue
            out[i] = self._filters[i].filter(joints_xyz[i], freq=freq)
        return out


class KalmanCV3D:
    """Constant-velocity Kalman filter on a 3D position.

    State        = [x, y, z, vx, vy, vz]
    Measurement  = [x, y, z]

    Tunables:
      q : process noise scale (acceleration variance, units²/s⁴).
          Smaller = trust prediction more (smoother, more lag).
      r : measurement noise variance (units²).
          Larger = trust prediction more (smoother, more lag).
    """

    def __init__(self, q: float = 1.0, r: float = 0.01) -> None:
        self.q = q
        self.r = r
        self._x: Optional[np.ndarray] = None  # state (6,)
        self._P: Optional[np.ndarray] = None  # covariance (6, 6)

    def reset(self) -> None:
        self._x = None
        self._P = None

    def filter(self, z: np.ndarray, dt: float) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if self._x is None:
            self._x = np.array([z[0], z[1], z[2], 0.0, 0.0, 0.0], dtype=np.float64)
            self._P = np.eye(6, dtype=np.float64) * 0.1
            return z.astype(np.float32)

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt; F[1, 4] = dt; F[2, 5] = dt

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        # Continuous white-noise acceleration process model
        Q = self.q * np.array([
            [dt4 / 4, 0,       0,       dt3 / 2, 0,       0      ],
            [0,       dt4 / 4, 0,       0,       dt3 / 2, 0      ],
            [0,       0,       dt4 / 4, 0,       0,       dt3 / 2],
            [dt3 / 2, 0,       0,       dt2,     0,       0      ],
            [0,       dt3 / 2, 0,       0,       dt2,     0      ],
            [0,       0,       dt3 / 2, 0,       0,       dt2    ],
        ], dtype=np.float64)

        x_pred = F @ self._x
        P_pred = F @ self._P @ F.T + Q

        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = 1; H[1, 1] = 1; H[2, 2] = 1
        R = self.r * np.eye(3, dtype=np.float64)

        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        self._x = x_pred + K @ y
        self._P = (np.eye(6, dtype=np.float64) - K @ H) @ P_pred
        return self._x[:3].astype(np.float32)


class JointKalman:
    """Per-joint constant-velocity Kalman filter bank for N joints."""

    def __init__(self, n_joints: int, q: float = 1.0, r: float = 0.01) -> None:
        self._filters = [KalmanCV3D(q=q, r=r) for _ in range(n_joints)]

    def set_qr(self, q: float, r: float) -> None:
        for f in self._filters:
            f.q = q
            f.r = r

    def reset(self) -> None:
        for f in self._filters:
            f.reset()

    def apply(
        self,
        joints_xyz: np.ndarray,
        valid_mask: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        out = joints_xyz.copy()
        for i in range(joints_xyz.shape[0]):
            if not valid_mask[i]:
                continue
            out[i] = self._filters[i].filter(joints_xyz[i], dt=dt)
        return out
