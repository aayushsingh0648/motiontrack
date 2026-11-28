"""Multi-object tracker: Hungarian assignment with constant-velocity prediction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import BBox, Detection


@dataclass
class Track:
    id: int
    centroid: Tuple[float, float]
    bbox: BBox
    first_frame: int
    last_frame: int
    hits: int = 1
    missing: int = 0
    velocity: Tuple[float, float] = (0.0, 0.0)  # pixels per frame
    trail: Deque[Tuple[int, float, float]] = field(default_factory=lambda: deque(maxlen=64))
    min_hits: int = 3

    def __post_init__(self) -> None:
        self.trail.append((self.last_frame, *self.centroid))

    @property
    def confirmed(self) -> bool:
        return self.hits >= self.min_hits

    @property
    def predicted(self) -> Tuple[float, float]:
        gap = self.missing + 1
        return (self.centroid[0] + self.velocity[0] * gap,
                self.centroid[1] + self.velocity[1] * gap)

    def apply(self, det: Detection, frame_idx: int) -> None:
        gap = max(frame_idx - self.last_frame, 1)
        cx, cy = det.centroid
        vx, vy = (cx - self.centroid[0]) / gap, (cy - self.centroid[1]) / gap
        self.velocity = (0.5 * self.velocity[0] + 0.5 * vx, 0.5 * self.velocity[1] + 0.5 * vy)
        self.centroid, self.bbox = (cx, cy), det.bbox
        self.last_frame, self.missing = frame_idx, 0
        self.hits += 1
        self.trail.append((frame_idx, cx, cy))


class CentroidTracker:
    """Assigns persistent IDs to detections across frames.

    Args:
        max_distance: Max pixel gap between a prediction and a detection to match.
        max_missing: Frames a track may go unseen before it is dropped.
        min_hits: Detections required before a track is reported as confirmed.
    """

    def __init__(self, max_distance: float = 80.0, max_missing: int = 15, min_hits: int = 3) -> None:
        self.max_distance, self.max_missing, self.min_hits = max_distance, max_missing, min_hits
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: Sequence[Detection], frame_idx: int) -> List[Track]:
        """Match detections to tracks; return confirmed tracks seen this frame."""
        tracks = list(self._tracks.values())
        matched_t, matched_d = set(), set()
        if tracks and detections:
            pred = np.array([t.predicted for t in tracks])
            cent = np.array([d.centroid for d in detections])
            cost = np.linalg.norm(pred[:, None, :] - cent[None, :, :], axis=2)
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] <= self.max_distance:
                    tracks[r].apply(detections[c], frame_idx)
                    matched_t.add(r)
                    matched_d.add(c)
        for i, t in enumerate(tracks):
            if i not in matched_t:
                t.missing += 1
        for j, d in enumerate(detections):
            if j not in matched_d:
                self._tracks[self._next_id] = Track(
                    id=self._next_id, centroid=d.centroid, bbox=d.bbox,
                    first_frame=frame_idx, last_frame=frame_idx, min_hits=self.min_hits)
                self._next_id += 1
        self._tracks = {k: t for k, t in self._tracks.items() if t.missing <= self.max_missing}
        return [t for t in self._tracks.values() if t.confirmed and t.missing == 0]
