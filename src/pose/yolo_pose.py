"""YOLO Pose inference with single-person selection (largest bounding box)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

COCO17_SKELETON_EDGES = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12),
    (0, 1), (0, 2), (1, 3), (2, 4),
]


@dataclass
class PoseDetection:
    keypoints_uv: np.ndarray   # (17, 2) float pixel coords
    keypoints_conf: np.ndarray # (17,)  float confidence 0..1
    bbox_xyxy: np.ndarray      # (4,)   float


class YoloPoseEstimator:
    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        conf_threshold: float = 0.35,
        device: Optional[str] = None,
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.device = device

    def infer(self, frame_bgr: np.ndarray) -> Optional[PoseDetection]:
        """Run inference and return the single largest-bbox person, or None."""
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf_threshold,
            verbose=False,
            device=self.device,
        )
        if not results:
            return None
        res = results[0]
        if res.keypoints is None or res.boxes is None:
            return None
        if res.boxes.xyxy is None or len(res.boxes.xyxy) == 0:
            return None

        boxes = res.boxes.xyxy.cpu().numpy()  # (N, 4)
        kpts_xy = res.keypoints.xy.cpu().numpy()  # (N, 17, 2)
        kpts_conf = (
            res.keypoints.conf.cpu().numpy()
            if res.keypoints.conf is not None
            else np.ones((kpts_xy.shape[0], kpts_xy.shape[1]), dtype=np.float32)
        )

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best = int(np.argmax(areas))

        return PoseDetection(
            keypoints_uv=kpts_xy[best].astype(np.float32),
            keypoints_conf=kpts_conf[best].astype(np.float32),
            bbox_xyxy=boxes[best].astype(np.float32),
        )


def draw_pose(
    frame_bgr: np.ndarray,
    detection: PoseDetection,
    kp_conf_thr: float = 0.3,
    color_pt: Tuple[int, int, int] = (0, 255, 0),
    color_line: Tuple[int, int, int] = (255, 200, 0),
) -> np.ndarray:
    out = frame_bgr
    x1, y1, x2, y2 = detection.bbox_xyxy.astype(int)
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)

    for a, b in COCO17_SKELETON_EDGES:
        if detection.keypoints_conf[a] < kp_conf_thr:
            continue
        if detection.keypoints_conf[b] < kp_conf_thr:
            continue
        pa = tuple(detection.keypoints_uv[a].astype(int))
        pb = tuple(detection.keypoints_uv[b].astype(int))
        cv2.line(out, pa, pb, color_line, 2)

    for i in range(detection.keypoints_uv.shape[0]):
        if detection.keypoints_conf[i] < kp_conf_thr:
            continue
        p = tuple(detection.keypoints_uv[i].astype(int))
        cv2.circle(out, p, 3, color_pt, -1)

    return out
