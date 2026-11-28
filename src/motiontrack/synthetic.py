"""Synthetic traffic videos with known ground truth, for demos and tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class SyntheticObject:
    y: int                      # vertical centre in pixels
    vx: float                   # horizontal speed in pixels per frame
    w: int = 60
    h: int = 36
    color: tuple = (40, 90, 220)


DEFAULT_OBJECTS = (
    SyntheticObject(y=110, vx=6.0, color=(40, 90, 220)),
    SyntheticObject(y=240, vx=9.0, w=70, h=40, color=(60, 200, 90)),
)


def generate_video(path: str, objects: Sequence[SyntheticObject] = DEFAULT_OBJECTS,
                   width: int = 640, height: int = 360, fps: int = 30,
                   frames: int = 120, lead_in: int = 25, seed: int = 0) -> List[SyntheticObject]:
    """Write a video of rectangles crossing a noisy road-like background.

    Objects are off-screen for `lead_in` frames so the background model can
    learn an empty scene, then drive in from the left at constant speed.
    """
    rng = np.random.default_rng(seed)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    base = np.full((height, width, 3), 110, np.uint8)
    cv2.rectangle(base, (0, 60), (width, 300), (90, 90, 90), -1)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    for f in range(frames):
        frame = base.astype(np.int16) + rng.normal(0, 2.5, base.shape).astype(np.int16)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if f >= lead_in:
            for o in objects:
                x = int(-o.w + o.vx * (f - lead_in))
                cv2.rectangle(frame, (x, o.y - o.h // 2), (x + o.w, o.y + o.h // 2), o.color, -1)
        writer.write(frame)
    writer.release()
    return list(objects)
