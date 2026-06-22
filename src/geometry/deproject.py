"""2D keypoint + depth → 3D point deprojection using RealSense intrinsics."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pyrealsense2 as rs

from ..capture.realsense_stream import CameraIntrinsics
from .filters import median_depth_5x5


def deproject_keypoints(
    keypoints_uv: np.ndarray,        # (N, 2) float pixel coords
    keypoints_conf: np.ndarray,      # (N,)   confidence 0..1
    depth_raw: np.ndarray,           # (H, W) uint16
    depth_scale: float,              # meters per raw unit
    intrinsics: CameraIntrinsics,
    prev_xyz: Optional[np.ndarray] = None,   # (N, 3) previous frame, fallback for holes
    conf_threshold: float = 0.3,
    window: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (xyz_m, valid_mask) where xyz is in camera coords (meters)."""
    rs_intr = intrinsics.to_rs_intrinsics()
    n = keypoints_uv.shape[0]
    xyz_out = np.zeros((n, 3), dtype=np.float32)
    valid = np.zeros((n,), dtype=bool)

    for i in range(n):
        if keypoints_conf[i] < conf_threshold:
            if prev_xyz is not None:
                xyz_out[i] = prev_xyz[i]
            continue
        u, v = float(keypoints_uv[i, 0]), float(keypoints_uv[i, 1])
        d = median_depth_5x5(depth_raw, u, v, depth_scale, win=window)
        if d <= 0.0:
            if prev_xyz is not None:
                xyz_out[i] = prev_xyz[i]
            continue
        pt = rs.rs2_deproject_pixel_to_point(rs_intr, [u, v], d)
        xyz_out[i] = np.array(pt, dtype=np.float32)
        valid[i] = True

    return xyz_out, valid
