"""RealSense D455 RGB+Depth streaming with alignment to color."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pyrealsense2 as rs


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    coeffs: Tuple[float, float, float, float, float]
    model: int

    def to_rs_intrinsics(self) -> rs.intrinsics:
        intr = rs.intrinsics()
        intr.fx = self.fx
        intr.fy = self.fy
        intr.ppx = self.cx
        intr.ppy = self.cy
        intr.width = self.width
        intr.height = self.height
        intr.coeffs = list(self.coeffs)
        intr.model = rs.distortion(self.model)
        return intr


@dataclass
class FrameBundle:
    color_bgr: np.ndarray
    depth_raw: np.ndarray
    depth_frame: rs.depth_frame
    timestamp_ms: float


class RealSenseStream:
    """Wraps pyrealsense2 pipeline for D455.

    Color: 1280x720@30 BGR8
    Depth: 848x480@30  (aligned to color)
    """

    def __init__(
        self,
        color_size: Tuple[int, int] = (1280, 720),
        depth_size: Tuple[int, int] = (848, 480),
        fps: int = 30,
    ) -> None:
        self.color_size = color_size
        self.depth_size = depth_size
        self.fps = fps

        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(
            rs.stream.color, color_size[0], color_size[1], rs.format.bgr8, fps
        )
        self.config.enable_stream(
            rs.stream.depth, depth_size[0], depth_size[1], rs.format.z16, fps
        )

        self.align = rs.align(rs.stream.color)
        self.profile: Optional[rs.pipeline_profile] = None
        self.depth_scale: float = 0.001
        self._color_intrinsics: Optional[CameraIntrinsics] = None

    def start(self) -> None:
        self.profile = self.pipeline.start(self.config)

        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        color_stream = self.profile.get_stream(rs.stream.color)
        intr = color_stream.as_video_stream_profile().get_intrinsics()
        self._color_intrinsics = CameraIntrinsics(
            fx=intr.fx,
            fy=intr.fy,
            cx=intr.ppx,
            cy=intr.ppy,
            width=intr.width,
            height=intr.height,
            coeffs=tuple(intr.coeffs),
            model=int(intr.model),
        )

        for _ in range(5):
            try:
                self.pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                pass

    def stop(self) -> None:
        try:
            self.pipeline.stop()
        except RuntimeError:
            pass

    @property
    def color_intrinsics(self) -> CameraIntrinsics:
        if self._color_intrinsics is None:
            raise RuntimeError("Stream not started; call start() first.")
        return self._color_intrinsics

    def read(self, timeout_ms: int = 2000) -> Optional[FrameBundle]:
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=timeout_ms)
        except RuntimeError:
            return None

        aligned = self.align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None

        color_bgr = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())

        return FrameBundle(
            color_bgr=color_bgr,
            depth_raw=depth_raw,
            depth_frame=depth_frame,
            timestamp_ms=color_frame.get_timestamp(),
        )

    def __enter__(self) -> "RealSenseStream":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
