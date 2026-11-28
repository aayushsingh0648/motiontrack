"""Foreground detection using MOG2 background subtraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]  # x, y, w, h


@dataclass(frozen=True)
class Detection:
    """A single moving blob found in one frame."""

    bbox: BBox
    area: float

    @property
    def centroid(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


class MotionDetector:
    """Detects moving objects with a learned background model.

    Args:
        history: Frames used to learn the background.
        var_threshold: MOG2 sensitivity (lower = more sensitive).
        min_area: Ignore blobs smaller than this many pixels.
        warmup: Initial frames used only to train the model.
        kernel_size: Morphology kernel size for noise cleanup.
    """

    def __init__(self, history: int = 200, var_threshold: float = 25.0,
                 min_area: float = 200.0, warmup: int = 15, kernel_size: int = 5) -> None:
        if min_area <= 0:
            raise ValueError("min_area must be positive")
        self.min_area = float(min_area)
        self.warmup = int(warmup)
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        self._seen = 0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.ndim not in (2, 3):
            raise ValueError("frame must be a 2D or 3D image array")
        mask = self._bg.apply(cv2.GaussianBlur(frame, (5, 5), 0))
        self._seen += 1
        if self._seen <= self.warmup:
            return []
        # MOG2 marks shadows as 127; keep only confident foreground (255).
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            area = cv2.contourArea(c)
            if area >= self.min_area:
                out.append(Detection(bbox=tuple(int(v) for v in cv2.boundingRect(c)), area=area))
        return out
