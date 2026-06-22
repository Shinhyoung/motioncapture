"""COCO-17 → 22-joint humanoid skeleton.

Derived joints, axis/unit conversion, bone-length normalization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# COCO-17 indices
NOSE = 0
LEYE = 1; REYE = 2
LEAR = 3; REAR = 4
LSHO = 5; RSHO = 6
LELB = 7; RELB = 8
LWRI = 9; RWRI = 10
LHIP = 11; RHIP = 12
LKNE = 13; RKNE = 14
LANK = 15; RANK = 16

# 22-joint humanoid layout (index → name)
HUMAN_JOINTS: List[str] = [
    "Hips",          # 0
    "Spine",         # 1
    "Neck",          # 2
    "Head",          # 3
    "LeftShoulder",  # 4
    "LeftElbow",     # 5
    "LeftWrist",     # 6
    "RightShoulder", # 7
    "RightElbow",    # 8
    "RightWrist",    # 9
    "LeftHip",       # 10
    "LeftKnee",      # 11
    "LeftAnkle",     # 12
    "RightHip",      # 13
    "RightKnee",     # 14
    "RightAnkle",    # 15
    "MidShoulder",   # 16  (helper, not exported as bone end)
    "LeftEar",       # 17  (helper)
    "RightEar",      # 18  (helper)
    "Nose",          # 19  (helper)
    "LeftEye",       # 20  (helper)
    "RightEye",      # 21  (helper)
]
JOINT_INDEX: Dict[str, int] = {n: i for i, n in enumerate(HUMAN_JOINTS)}

# Hierarchy used for BVH export. Each entry: (joint_name, parent_name or None).
# Matches the diagram in CLAUDE.md: shoulders and hips are direct children of Hips.
HIERARCHY: List[Tuple[str, Optional[str]]] = [
    ("Hips",          None),
    ("Spine",         "Hips"),
    ("Neck",          "Spine"),
    ("Head",          "Neck"),
    ("LeftShoulder",  "Hips"),
    ("LeftElbow",     "LeftShoulder"),
    ("LeftWrist",     "LeftElbow"),
    ("RightShoulder", "Hips"),
    ("RightElbow",    "RightShoulder"),
    ("RightWrist",    "RightElbow"),
    ("LeftHip",       "Hips"),
    ("LeftKnee",      "LeftHip"),
    ("LeftAnkle",     "LeftKnee"),
    ("RightHip",      "Hips"),
    ("RightKnee",     "RightHip"),
    ("RightAnkle",    "RightKnee"),
]

# Leaves get an End Site with this offset (cm)
LEAF_OFFSETS_CM = {
    "Head":       (0.0, 8.0, 0.0),
    "LeftWrist":  (0.0, -5.0, 0.0),
    "RightWrist": (0.0, -5.0, 0.0),
    "LeftAnkle":  (0.0, -8.0, 0.0),
    "RightAnkle": (0.0, -8.0, 0.0),
}


def children_of(parent: str) -> List[str]:
    return [c for c, p in HIERARCHY if p == parent]


# Canonical T-pose directions for each child bone, expressed in the parent's
# world frame (cm, Y-up, X-right, Z-forward). Used to synthesize a bind-pose
# T-pose with the same hierarchy as the recorded animation.
_T_POSE_DIRS: Dict[str, Tuple[float, float, float]] = {
    "Spine":         (0.0,  1.0,  0.0),
    "Neck":          (0.0,  1.0,  0.0),
    "Head":          (0.0,  1.0,  0.0),
    "LeftShoulder":  (0.5,  0.866, 0.0),  # up-and-out from Hips
    "LeftElbow":     (1.0,  0.0,  0.0),
    "LeftWrist":     (1.0,  0.0,  0.0),
    "RightShoulder": (-0.5, 0.866, 0.0),
    "RightElbow":    (-1.0, 0.0,  0.0),
    "RightWrist":    (-1.0, 0.0,  0.0),
    "LeftHip":       (0.3,  -0.954, 0.0),  # down-and-out from Hips
    "LeftKnee":      (0.0,  -1.0, 0.0),
    "LeftAnkle":     (0.0,  -1.0, 0.0),
    "RightHip":      (-0.3, -0.954, 0.0),
    "RightKnee":     (0.0,  -1.0, 0.0),
    "RightAnkle":    (0.0,  -1.0, 0.0),
}

# Fallback bone lengths (cm) when no measured reference is available.
_DEFAULT_BONE_LENGTHS_CM: Dict[str, float] = {
    "Spine":         20.0,
    "Neck":          15.0,
    "Head":          15.0,
    "LeftShoulder":  35.0,
    "LeftElbow":     27.0,
    "LeftWrist":     25.0,
    "RightShoulder": 35.0,
    "RightElbow":    27.0,
    "RightWrist":    25.0,
    "LeftHip":       10.0,
    "LeftKnee":      42.0,
    "LeftAnkle":     42.0,
    "RightHip":      10.0,
    "RightKnee":     42.0,
    "RightAnkle":    42.0,
}


def build_t_pose_frame(
    bone_ref: Optional["BoneLengthReference"] = None,
    hips_origin_cm: Tuple[float, float, float] = (0.0, 100.0, 0.0),
) -> np.ndarray:
    """Synthesize a single-frame T-pose for the 22-joint humanoid.

    Bone lengths are taken from bone_ref when available, falling back to a
    sensible default. The resulting array is in BVH/FBX coords (Y-up, cm).
    """
    n = len(HUMAN_JOINTS)
    pos = np.zeros((n, 3), dtype=np.float32)
    pos[JOINT_INDEX["Hips"]] = np.array(hips_origin_cm, dtype=np.float32)

    for child, parent in HIERARCHY:
        if parent is None:
            continue
        dir_vec = np.array(_T_POSE_DIRS[child], dtype=np.float32)
        n_dir = float(np.linalg.norm(dir_vec))
        if n_dir < 1e-6:
            continue
        dir_vec /= n_dir
        length: Optional[float] = None
        if bone_ref is not None:
            length = bone_ref.lengths_cm.get((child, parent))
        if length is None or length <= 1e-3:
            length = _DEFAULT_BONE_LENGTHS_CM.get(child, 10.0)
        pos[JOINT_INDEX[child]] = pos[JOINT_INDEX[parent]] + dir_vec * length

    # Helper joints — populated so downstream code that touches the full 22-array
    # still gets reasonable values (these don't appear in the BVH hierarchy).
    pos[JOINT_INDEX["MidShoulder"]] = (
        pos[JOINT_INDEX["LeftShoulder"]] + pos[JOINT_INDEX["RightShoulder"]]
    ) * 0.5
    head = pos[JOINT_INDEX["Head"]]
    pos[JOINT_INDEX["LeftEar"]]  = head + np.array([ 5.0, 0.0, 0.0], dtype=np.float32)
    pos[JOINT_INDEX["RightEar"]] = head + np.array([-5.0, 0.0, 0.0], dtype=np.float32)
    pos[JOINT_INDEX["Nose"]]     = head + np.array([ 0.0, 0.0, 8.0], dtype=np.float32)
    pos[JOINT_INDEX["LeftEye"]]  = head + np.array([ 3.0, 2.0, 7.0], dtype=np.float32)
    pos[JOINT_INDEX["RightEye"]] = head + np.array([-3.0, 2.0, 7.0], dtype=np.float32)

    return pos

# Bone chain pairs used for length normalization (parent, child)
BONE_PAIRS: List[Tuple[str, str]] = [(c, p) for c, p in HIERARCHY if p is not None]


def derive_humanoid(coco_xyz: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build 22-joint humanoid array from COCO-17 3D positions.

    Returns (xyz22, valid22) — positions in same units/axes as input (RealSense camera, meters).
    """
    n22 = len(HUMAN_JOINTS)
    out = np.zeros((n22, 3), dtype=np.float32)
    ok = np.zeros((n22,), dtype=bool)

    def get(i: int) -> Tuple[np.ndarray, bool]:
        return coco_xyz[i], bool(valid[i])

    def midpoint(a: int, b: int) -> Tuple[np.ndarray, bool]:
        pa, va = get(a); pb, vb = get(b)
        if va and vb:
            return (pa + pb) * 0.5, True
        if va:
            return pa, True
        if vb:
            return pb, True
        return np.zeros(3, dtype=np.float32), False

    lhip, lhip_v = get(LHIP); rhip, rhip_v = get(RHIP)
    lsho, lsho_v = get(LSHO); rsho, rsho_v = get(RSHO)
    lear, lear_v = get(LEAR); rear, rear_v = get(REAR)

    hips, hips_v = midpoint(LHIP, RHIP)
    mid_sh, mid_sh_v = midpoint(LSHO, RSHO)
    spine_v = hips_v and mid_sh_v
    spine = hips + (mid_sh - hips) * 0.5 if spine_v else np.zeros(3, dtype=np.float32)
    neck, neck_v = mid_sh, mid_sh_v
    head, head_v = midpoint(LEAR, REAR)

    out[JOINT_INDEX["Hips"]] = hips; ok[JOINT_INDEX["Hips"]] = hips_v
    out[JOINT_INDEX["Spine"]] = spine; ok[JOINT_INDEX["Spine"]] = spine_v
    out[JOINT_INDEX["Neck"]] = neck; ok[JOINT_INDEX["Neck"]] = neck_v
    out[JOINT_INDEX["Head"]] = head; ok[JOINT_INDEX["Head"]] = head_v
    out[JOINT_INDEX["MidShoulder"]] = mid_sh; ok[JOINT_INDEX["MidShoulder"]] = mid_sh_v

    mapping = [
        ("LeftShoulder",  LSHO),
        ("LeftElbow",     LELB),
        ("LeftWrist",     LWRI),
        ("RightShoulder", RSHO),
        ("RightElbow",    RELB),
        ("RightWrist",    RWRI),
        ("LeftHip",       LHIP),
        ("LeftKnee",      LKNE),
        ("LeftAnkle",     LANK),
        ("RightHip",      RHIP),
        ("RightKnee",     RKNE),
        ("RightAnkle",    RANK),
        ("LeftEar",       LEAR),
        ("RightEar",      REAR),
        ("Nose",          NOSE),
        ("LeftEye",       LEYE),
        ("RightEye",      REYE),
    ]
    for name, src in mapping:
        idx = JOINT_INDEX[name]
        out[idx] = coco_xyz[src]
        ok[idx] = bool(valid[src])

    return out, ok


def realsense_to_fbx_cm(xyz_m: np.ndarray) -> np.ndarray:
    """Convert RealSense (X-right, Y-down, Z-forward, meters) → FBX (Y-up, cm).

    X' =  X * 100
    Y' = -Y * 100
    Z' = -Z * 100
    """
    out = xyz_m.astype(np.float32) * 100.0
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


@dataclass
class BoneLengthReference:
    """Stores reference bone lengths used for rigidity normalization."""
    lengths_cm: Dict[Tuple[str, str], float] = field(default_factory=dict)

    def is_set(self) -> bool:
        return len(self.lengths_cm) > 0


def measure_bone_lengths(frame_joints_cm: np.ndarray) -> Dict[Tuple[str, str], float]:
    lengths = {}
    for child, parent in BONE_PAIRS:
        ci = JOINT_INDEX[child]; pi = JOINT_INDEX[parent]
        lengths[(child, parent)] = float(
            np.linalg.norm(frame_joints_cm[ci] - frame_joints_cm[pi])
        )
    return lengths


def build_reference_from_frames(frames_cm: List[np.ndarray]) -> BoneLengthReference:
    """Take median bone length over the first N frames."""
    if not frames_cm:
        return BoneLengthReference()
    all_len: Dict[Tuple[str, str], List[float]] = {pair: [] for pair in BONE_PAIRS}
    for fr in frames_cm:
        lens = measure_bone_lengths(fr)
        for k, v in lens.items():
            if v > 1e-3:
                all_len[k].append(v)
    ref = BoneLengthReference()
    for k, vs in all_len.items():
        if vs:
            ref.lengths_cm[k] = float(np.median(vs))
    return ref


def normalize_bone_lengths(
    frame_joints_cm: np.ndarray, ref: BoneLengthReference
) -> np.ndarray:
    """Walk hierarchy from root and rescale each child so |child-parent| matches reference."""
    if not ref.is_set():
        return frame_joints_cm
    out = frame_joints_cm.copy()

    # Iterate in declared hierarchy order — parents come before children by construction.
    for child, parent in HIERARCHY:
        if parent is None:
            continue
        ci = JOINT_INDEX[child]; pi = JOINT_INDEX[parent]
        ref_len = ref.lengths_cm.get((child, parent))
        if ref_len is None or ref_len <= 1e-3:
            continue
        vec = out[ci] - out[pi]
        cur_len = float(np.linalg.norm(vec))
        if cur_len < 1e-3:
            continue
        out[ci] = out[pi] + vec * (ref_len / cur_len)
    return out
