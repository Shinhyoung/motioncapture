"""Rotation-based BVH writer for the humanoid skeleton in skeleton.py.

Rest pose is taken from the first recorded frame (after bone-length normalization).
In the rest pose all per-joint local rotations are identity, so each bone's
OFFSET is simply (child_rest - parent_rest) in world coords.

For every frame we compute each joint's world rotation R_wJ by aligning the
rest-pose offsets of its children to the current world-space offsets. The
written local rotation is R_localJ = R_wParent^-1 * R_wJ, then encoded as
Euler angles in ZYX order (matching BVH `Zrotation Yrotation Xrotation`).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry.skeleton import (
    HIERARCHY,
    JOINT_INDEX,
    LEAF_OFFSETS_CM,
    children_of,
)


# DFS order across the hierarchy starting from Hips
def _dfs_order() -> List[str]:
    order: List[str] = []

    def walk(name: str) -> None:
        order.append(name)
        for c in children_of(name):
            walk(c)

    walk("Hips")
    return order


DFS_ORDER: List[str] = _dfs_order()


def _min_rotation(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix that minimally rotates v_from direction onto v_to direction."""
    nf = np.linalg.norm(v_from)
    nt = np.linalg.norm(v_to)
    if nf < 1e-9 or nt < 1e-9:
        return np.eye(3)
    f = v_from / nf
    t = v_to / nt
    dot = float(np.clip(np.dot(f, t), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3)
    if dot < -0.999999:
        axis = np.cross(f, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(f, np.array([0.0, 1.0, 0.0]))
        axis = axis / np.linalg.norm(axis)
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    axis = np.cross(f, t)
    s = np.linalg.norm(axis)
    angle = float(np.arctan2(s, dot))
    axis = axis / s
    return Rotation.from_rotvec(angle * axis).as_matrix()


def _solve_world_rotation(
    rest_offsets: List[np.ndarray],
    curr_offsets: List[np.ndarray],
) -> np.ndarray:
    """Solve R such that R * rest[i] ≈ curr[i] for all child offsets.

    1 child  → minimum-rotation alignment.
    >1 child → Procrustes via scipy align_vectors (weighted by current length).
    0 child  → identity (leaf, has no children to drive a rotation).
    """
    if not rest_offsets:
        return np.eye(3)
    if len(rest_offsets) == 1:
        return _min_rotation(rest_offsets[0], curr_offsets[0])
    rest = np.stack(rest_offsets, axis=0)
    curr = np.stack(curr_offsets, axis=0)
    weights = np.linalg.norm(curr, axis=1)
    if np.sum(weights) < 1e-6:
        weights = None
    rot, _ = Rotation.align_vectors(curr, rest, weights=weights)
    return rot.as_matrix()


def compute_local_rotations(
    rest_world: np.ndarray,   # (n_joints, 3) rest world positions (cm)
    curr_world: np.ndarray,   # (n_joints, 3) current world positions (cm)
) -> Dict[str, np.ndarray]:
    """Return {joint_name: 3x3 local rotation matrix} in BVH-compatible convention."""
    world_R: Dict[str, np.ndarray] = {}
    local_R: Dict[str, np.ndarray] = {}

    for name, _parent in HIERARCHY:
        ji = JOINT_INDEX[name]
        kids = children_of(name)
        rest_offs = []
        curr_offs = []
        for c in kids:
            ci = JOINT_INDEX[c]
            rest_offs.append(rest_world[ci] - rest_world[ji])
            curr_offs.append(curr_world[ci] - curr_world[ji])
        R_world = _solve_world_rotation(rest_offs, curr_offs)
        world_R[name] = R_world

    for name, parent in HIERARCHY:
        if parent is None:
            local_R[name] = world_R[name]
        else:
            local_R[name] = world_R[parent].T @ world_R[name]

    return local_R


def _euler_zyx_degrees(R_mat: np.ndarray) -> Tuple[float, float, float]:
    """Return (z, y, x) Euler angles in degrees matching BVH 'Zrotation Yrotation Xrotation'."""
    z, y, x = Rotation.from_matrix(R_mat).as_euler("ZYX", degrees=True)
    return float(z), float(y), float(x)


def _write_hierarchy(lines: List[str], rest_world: np.ndarray) -> List[str]:
    """Write the HIERARCHY block. Returns the channel order joint list (DFS, ROOT first)."""
    channel_joint_order: List[str] = []

    def emit(name: str, parent: Optional[str], depth: int) -> None:
        ind = "\t" * depth
        if parent is None:
            offset = (0.0, 0.0, 0.0)
            lines.append(f"{ind}ROOT {name}")
        else:
            pi = JOINT_INDEX[parent]
            ji = JOINT_INDEX[name]
            offset = tuple(rest_world[ji] - rest_world[pi])
            lines.append(f"{ind}JOINT {name}")
        lines.append(f"{ind}{{")
        inner = "\t" * (depth + 1)
        lines.append(f"{inner}OFFSET {offset[0]:.4f} {offset[1]:.4f} {offset[2]:.4f}")
        if parent is None:
            lines.append(
                f"{inner}CHANNELS 6 Xposition Yposition Zposition "
                f"Zrotation Yrotation Xrotation"
            )
        else:
            lines.append(f"{inner}CHANNELS 3 Zrotation Yrotation Xrotation")
        channel_joint_order.append(name)

        kids = children_of(name)
        if not kids:
            leaf_off = LEAF_OFFSETS_CM.get(name, (0.0, 5.0, 0.0))
            lines.append(f"{inner}End Site")
            lines.append(f"{inner}{{")
            lines.append(
                f"{inner}\tOFFSET {leaf_off[0]:.4f} {leaf_off[1]:.4f} {leaf_off[2]:.4f}"
            )
            lines.append(f"{inner}}}")
        else:
            for c in kids:
                emit(c, name, depth + 1)
        lines.append(f"{ind}}}")

    emit("Hips", None, 0)
    return channel_joint_order


def write_bvh(
    path: str,
    frames_world_cm: List[np.ndarray],   # list of (n_joints, 3) cm positions, hierarchy-friendly
    fps: float,
) -> None:
    """Write a humanoid BVH from a sequence of world-space joint positions.

    The rest pose is the first frame. All joints are assumed already to be in
    BVH coords (Y-up, cm) and bone-length-normalized.
    """
    if not frames_world_cm:
        raise ValueError("frames_world_cm is empty")
    rest_world = frames_world_cm[0].astype(np.float32)

    lines: List[str] = ["HIERARCHY"]
    channel_order = _write_hierarchy(lines, rest_world)

    n_frames = len(frames_world_cm)
    frame_time = 1.0 / max(fps, 1e-3)
    lines.append("MOTION")
    lines.append(f"Frames: {n_frames}")
    lines.append(f"Frame Time: {frame_time:.6f}")

    for fi, frame in enumerate(frames_world_cm):
        local_R = compute_local_rotations(rest_world, frame.astype(np.float32))
        values: List[float] = []
        # Root translation = world Hips position
        hips_pos = frame[JOINT_INDEX["Hips"]]
        values.extend([float(hips_pos[0]), float(hips_pos[1]), float(hips_pos[2])])
        # Root rotation
        z, y, x = _euler_zyx_degrees(local_R["Hips"])
        values.extend([z, y, x])
        # All other joints' rotations in DFS order (skipping Hips already done)
        for name in channel_order[1:]:
            z, y, x = _euler_zyx_degrees(local_R[name])
            values.extend([z, y, x])
        lines.append(" ".join(f"{v:.4f}" for v in values))

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")
