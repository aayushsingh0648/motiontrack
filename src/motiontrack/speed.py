"""Pixel-space motion to real-world speed."""

from __future__ import annotations

import math
from typing import Optional

from .tracker import Track

MS_TO_KMH = 3.6


class SpeedEstimator:
    """Estimates speed from a track's recent trail.

    Args:
        meters_per_pixel: Calibration for the scene (distance covered by one pixel).
        fps: Video frame rate.
        window: Number of most recent trail points to measure across.
    """

    def __init__(self, meters_per_pixel: float, fps: float, window: int = 10) -> None:
        if meters_per_pixel <= 0 or fps <= 0:
            raise ValueError("meters_per_pixel and fps must be positive")
        if window < 2:
            raise ValueError("window must be at least 2")
        self.mpp, self.fps, self.window = meters_per_pixel, fps, window

    def speed_kmh(self, track: Track) -> Optional[float]:
        pts = list(track.trail)[-self.window:]
        if len(pts) < 3:
            return None
        (f0, x0, y0), (f1, x1, y1) = pts[0], pts[-1]
        dt = (f1 - f0) / self.fps
        if dt <= 0:
            return None
        metres = math.hypot(x1 - x0, y1 - y0) * self.mpp
        return metres / dt * MS_TO_KMH
