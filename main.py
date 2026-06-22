"""RealSense D455 + YOLO Pose → BVH/FBX motion capture (single person).

Controls (window must have focus):
    r : toggle recording start/stop
    q : quit

Outputs to output/motion.bvh and output/motion.fbx (if Blender is found).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional


def _app_root() -> Path:
    """Directory of the running app — exe folder if frozen, source folder otherwise."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent


def _bundle_root() -> Path:
    """Directory where bundled data files live (sys._MEIPASS when frozen)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", sys.executable))
    return Path(__file__).parent

import cv2
import numpy as np

from src.capture.realsense_stream import RealSenseStream
from src.exporter.bvh_writer import write_bvh
from src.exporter.fbx_convert import bvh_to_fbx, find_blender_executable
from src.geometry.deproject import deproject_keypoints
from src.geometry.filters import JointKalman, JointSmoother
from src.geometry.skeleton import (
    BoneLengthReference,
    build_reference_from_frames,
    build_t_pose_frame,
    derive_humanoid,
    HUMAN_JOINTS,
    JOINT_INDEX,
    normalize_bone_lengths,
    realsense_to_fbx_cm,
)
from src.pose.yolo_pose import YoloPoseEstimator, draw_pose


def file_sha1(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# YOLOv8-pose model variants. Filenames follow ultralytics convention; missing
# files are auto-downloaded by the ultralytics library on first use.
MODEL_SIZES = [
    ("NANO",   "yolov8n-pose.pt"),
    ("SMALL",  "yolov8s-pose.pt"),
    ("MEDIUM", "yolov8m-pose.pt"),
]


def _resolve_model_path(filename: str) -> str:
    """Look in bundle / app dir / CWD for a model file; fall back to the bare
    filename so ultralytics can download it on first use."""
    for root in (_bundle_root(), _app_root(), Path.cwd()):
        p = root / filename
        if p.exists():
            return str(p)
    return filename


def _default_model_path() -> str:
    return _resolve_model_path("yolov8n-pose.pt")


def _default_output_dir() -> str:
    return str(_app_root() / "output")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="D455 + YOLO Pose → BVH/FBX mocap")
    ap.add_argument(
        "--model-size", choices=["n", "s", "m"], default="n",
        help="YOLOv8-pose model size: n=nano (fast), s=small, m=medium (best)",
    )
    ap.add_argument(
        "--model", default=None,
        help="Explicit Ultralytics pose model path (overrides --model-size)",
    )
    ap.add_argument("--device", default=None, help="torch device (e.g. cuda:0, cpu)")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold")
    ap.add_argument("--ref-frames", type=int, default=30, help="Frames to estimate bone-length reference")
    ap.add_argument("--output-dir", default=_default_output_dir(), help="Output directory")
    ap.add_argument("--no-fbx", action="store_true", help="Skip BVH→FBX conversion")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[main] Starting RealSense stream...")
    stream = RealSenseStream()
    stream.start()
    print("[main] Stream started. Depth scale:", stream.depth_scale)

    # Resolve initial model. --model overrides --model-size.
    size_filenames = {"n": "yolov8n-pose.pt", "s": "yolov8s-pose.pt", "m": "yolov8m-pose.pt"}
    if args.model:
        initial_model_path = args.model
        model_size_idx = next(
            (i for i, (_, fn) in enumerate(MODEL_SIZES) if fn in args.model),
            0,
        )
    else:
        model_size_idx = {"n": 0, "s": 1, "m": 2}[args.model_size]
        initial_model_path = _resolve_model_path(size_filenames[args.model_size])

    print(f"[main] Loading YOLO model ({MODEL_SIZES[model_size_idx][0]}): {initial_model_path}")
    pose = YoloPoseEstimator(
        model_path=initial_model_path, conf_threshold=args.conf, device=args.device
    )
    current_model_path = initial_model_path

    smoother = JointSmoother(n_joints=17, freq=30.0, min_cutoff=1.0, beta=0.05)

    # Kalman smoothing levels (applied on COCO-17 3D positions in meters,
    # after the One Euro pass). Tunables are (q, r):
    #   q = process noise (acceleration variance, m²/s⁴)
    #   r = measurement noise (m²)
    # Smaller q/r ratio = smoother but laggier.
    # When Kalman is ON it REPLACES the One Euro filter (rather than cascading on
    # top of it). The One Euro is already an aggressive low-pass — chaining a
    # second filter behind it left almost no jitter for Kalman to remove and the
    # toggle had no visible effect. Replacing One Euro lets each Kalman level
    # produce a distinctly smoother result.
    KALMAN_LEVELS = [
        ("OFF",    None),                 # One Euro only
        ("LIGHT",  (0.5,   2e-2)),        # ≈ One Euro, slightly less twitchy
        ("MEDIUM", (0.05,  1e-1)),        # ~35% smoother than OFF, mild lag
        ("STRONG", (0.005, 5e-1)),        # ~50% smoother, noticeable lag
    ]
    kalman = JointKalman(n_joints=17, q=0.05, r=1e-1)
    kalman_level = 0

    recording = False
    recorded_humanoid_cm: List[np.ndarray] = []
    bone_ref: Optional[BoneLengthReference] = None
    pre_ref_buffer: Deque[np.ndarray] = deque(maxlen=args.ref_frames)

    prev_xyz_m: Optional[np.ndarray] = None
    last_print_t = time.time()
    fps_smooth = 30.0
    last_frame_t = time.time()
    recorded_frame_times: List[float] = []

    print(
        "[main] Controls: 'r' toggle recording, 'k' cycle Kalman level, "
        "'m' cycle YOLO model size, 'q' quit."
    )
    try:
        while True:
            bundle = stream.read()
            if bundle is None:
                continue

            now = time.time()
            dt = max(now - last_frame_t, 1e-3)
            last_frame_t = now
            inst_fps = 1.0 / dt
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps

            detection = pose.infer(bundle.color_bgr)
            display = bundle.color_bgr.copy()

            if detection is not None:
                xyz_m, valid = deproject_keypoints(
                    keypoints_uv=detection.keypoints_uv,
                    keypoints_conf=detection.keypoints_conf,
                    depth_raw=bundle.depth_raw,
                    depth_scale=stream.depth_scale,
                    intrinsics=stream.color_intrinsics,
                    prev_xyz=prev_xyz_m,
                    conf_threshold=0.3,
                )
                xyz_m_oe = smoother.apply(xyz_m, valid, freq=fps_smooth)
                if kalman_level > 0:
                    # Kalman bypasses One Euro to keep its smoothing effect visible.
                    xyz_m = kalman.apply(xyz_m, valid, dt=dt)
                else:
                    xyz_m = xyz_m_oe
                prev_xyz_m = xyz_m

                humanoid_m, _ok = derive_humanoid(xyz_m, valid)
                humanoid_cm = realsense_to_fbx_cm(humanoid_m)

                draw_pose(display, detection)

                if recording:
                    if bone_ref is None:
                        pre_ref_buffer.append(humanoid_cm.copy())
                        if len(pre_ref_buffer) >= args.ref_frames:
                            bone_ref = build_reference_from_frames(list(pre_ref_buffer))
                            print(
                                f"[main] Bone-length reference fixed from "
                                f"{len(pre_ref_buffer)} frames."
                            )
                            for fr in pre_ref_buffer:
                                recorded_humanoid_cm.append(
                                    normalize_bone_lengths(fr, bone_ref)
                                )
                                recorded_frame_times.append(now)
                            pre_ref_buffer.clear()
                    else:
                        recorded_humanoid_cm.append(
                            normalize_bone_lengths(humanoid_cm, bone_ref)
                        )
                        recorded_frame_times.append(now)

            status = "REC" if recording else "IDLE"
            color = (0, 0, 255) if recording else (0, 255, 0)
            cv2.putText(
                display, f"{status}  FPS:{fps_smooth:5.1f}  Frames:{len(recorded_humanoid_cm)}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
            cv2.putText(
                display, f"Kalman: {KALMAN_LEVELS[kalman_level][0]}  (k to cycle)",
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            cv2.putText(
                display, f"YOLO: {MODEL_SIZES[model_size_idx][0]}  (m to cycle)",
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            cv2.imshow("D455 Mocap", display)

            if now - last_print_t > 2.0:
                last_print_t = now
                print(
                    f"[main] FPS={fps_smooth:.1f}  REC={recording}  "
                    f"Captured={len(recorded_humanoid_cm)}"
                )

            raw_key = cv2.waitKey(1)
            # Only treat events that came from the focused cv2 window.
            # The high-order byte of a true cv2 key event is 0; spurious events
            # from a parent console (when stdin is interactive under PyInstaller)
            # show up with high bits set and would otherwise alias to 'q' / 'r'.
            if 0 <= raw_key < 256:
                key = raw_key
                if key == ord("q"):
                    print(f"[main] Quit key received (raw={raw_key}).")
                    break
                if key == ord("r"):
                    recording = not recording
                    if recording:
                        print("[main] Recording started.")
                    else:
                        print(
                            f"[main] Recording paused. {len(recorded_humanoid_cm)} "
                            "frames captured so far. Press 'r' to resume, "
                            "'q' to finish."
                        )
                if key == ord("k"):
                    kalman_level = (kalman_level + 1) % len(KALMAN_LEVELS)
                    name, qr = KALMAN_LEVELS[kalman_level]
                    if qr is None:
                        print(f"[main] Kalman: {name}")
                    else:
                        q, r = qr
                        kalman.set_qr(q, r)
                        kalman.reset()
                        print(f"[main] Kalman: {name}  (q={q}, r={r})")
                if key == ord("m"):
                    if recording:
                        print("[main] Cannot switch YOLO model while recording.")
                    else:
                        next_idx = (model_size_idx + 1) % len(MODEL_SIZES)
                        size_name, filename = MODEL_SIZES[next_idx]
                        model_path = _resolve_model_path(filename)
                        print(f"[main] Loading YOLO model ({size_name}): {model_path} ...")
                        try:
                            pose = YoloPoseEstimator(
                                model_path=model_path,
                                conf_threshold=args.conf,
                                device=args.device,
                            )
                            model_size_idx = next_idx
                            current_model_path = model_path
                            print(f"[main] YOLO model switched to {size_name}.")
                        except Exception as e:
                            print(f"[main] Failed to load {size_name}: {e}")
    finally:
        cv2.destroyAllWindows()
        stream.stop()

    if not recorded_humanoid_cm:
        print("[main] No frames captured. Nothing to write.")
        return

    if len(recorded_frame_times) >= 2:
        total = recorded_frame_times[-1] - recorded_frame_times[0]
        avg_fps = max((len(recorded_frame_times) - 1) / total, 1e-3)
    else:
        avg_fps = 30.0
    print(f"[main] Average recording FPS: {avg_fps:.2f}")

    bvh_path = out_dir / "motion.bvh"
    print(f"[main] Writing BVH: {bvh_path}")
    write_bvh(str(bvh_path), recorded_humanoid_cm, fps=avg_fps)

    meta = {
        "frames": len(recorded_humanoid_cm),
        "fps": avg_fps,
        "depth_scale": stream.depth_scale,
        "yolo_model": current_model_path,
        "yolo_model_size": MODEL_SIZES[model_size_idx][0],
        "yolo_model_sha1": file_sha1(Path(current_model_path)),
        "intrinsics": {
            "fx": stream.color_intrinsics.fx,
            "fy": stream.color_intrinsics.fy,
            "cx": stream.color_intrinsics.cx,
            "cy": stream.color_intrinsics.cy,
            "width": stream.color_intrinsics.width,
            "height": stream.color_intrinsics.height,
            "coeffs": list(stream.color_intrinsics.coeffs),
        },
        "joint_names": HUMAN_JOINTS,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    # T-pose bind-pose file — single frame, identical 16-bone hierarchy. Useful
    # as a retarget source rig. Uses the recording's measured bone lengths so
    # proportions match motion.bvh exactly.
    tpose_bvh_path = out_dir / "base_t_pose.bvh"
    tpose_frame = build_t_pose_frame(bone_ref=bone_ref)
    print(f"[main] Writing T-pose BVH: {tpose_bvh_path}")
    write_bvh(str(tpose_bvh_path), [tpose_frame], fps=avg_fps)

    if args.no_fbx:
        print("[main] --no-fbx given, skipping FBX conversion.")
        return

    fbx_path = out_dir / "motion.fbx"
    tpose_fbx_path = out_dir / "base_t_pose.fbx"
    script_path = _bundle_root() / "assets" / "bvh_to_fbx.py"
    if not script_path.exists():
        script_path = _app_root() / "assets" / "bvh_to_fbx.py"
    if not find_blender_executable():
        print("[main] Blender not found; BVH saved. Skipping FBX conversion.")
        return

    print(f"[main] Converting BVH → FBX: {fbx_path}")
    ok = bvh_to_fbx(str(bvh_path), str(fbx_path), str(script_path))
    if ok:
        print(f"[main] FBX written: {fbx_path}")
    else:
        print("[main] FBX conversion failed; BVH is still available.")

    print(f"[main] Converting T-pose BVH → FBX: {tpose_fbx_path}")
    ok_t = bvh_to_fbx(str(tpose_bvh_path), str(tpose_fbx_path), str(script_path))
    if ok_t:
        print(f"[main] T-pose FBX written: {tpose_fbx_path}")
    else:
        print("[main] T-pose FBX conversion failed; BVH is still available.")


def _hold_console_if_double_clicked() -> None:
    """When launched by double-click (no parent console of our own), keep the
    window open so the user can read messages / errors."""
    if not sys.stdout.isatty():
        return
    try:
        input("\n[main] Press Enter to close...")
    except EOFError:
        pass


if __name__ == "__main__":
    import traceback
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        print("\n[main] Unhandled exception:")
        traceback.print_exc()
        _hold_console_if_double_clicked()
        sys.exit(1)
    _hold_console_if_double_clicked()
