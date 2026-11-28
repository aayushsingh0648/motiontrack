"""End-to-end video processing: detect -> track -> estimate speed -> annotate."""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .detector import MotionDetector
from .speed import SpeedEstimator
from .tracker import CentroidTracker, Track


@dataclass
class TrackStats:
    track_id: int
    frames_seen: int = 0
    speeds_kmh: List[float] = field(default_factory=list)

    @property
    def median_kmh(self) -> Optional[float]:
        return statistics.median(self.speeds_kmh) if self.speeds_kmh else None

    @property
    def max_kmh(self) -> Optional[float]:
        return max(self.speeds_kmh) if self.speeds_kmh else None


@dataclass
class Summary:
    frames: int
    fps: float
    tracks: Dict[int, TrackStats]

    def to_dict(self) -> dict:
        return {
            "frames": self.frames,
            "fps": self.fps,
            "tracks": {
                tid: {"frames_seen": s.frames_seen, "median_kmh": s.median_kmh, "max_kmh": s.max_kmh}
                for tid, s in self.tracks.items()
            },
        }


def _color(track_id: int):
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def _annotate(frame: np.ndarray, track: Track, speed: Optional[float]) -> None:
    x, y, w, h = track.bbox
    color = _color(track.id)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    label = f"#{track.id}" + (f" {speed:.1f} km/h" if speed is not None else "")
    cv2.putText(frame, label, (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    pts = np.array([(int(px), int(py)) for _, px, py in track.trail], dtype=np.int32)
    if len(pts) > 1:
        cv2.polylines(frame, [pts], False, color, 1)


def process_video(
    input_path: str,
    output_path: Optional[str] = None,
    meters_per_pixel: float = 0.05,
    csv_path: Optional[str] = None,
    max_frames: Optional[int] = None,
    show: bool = False,
    detector: Optional[MotionDetector] = None,
    tracker: Optional[CentroidTracker] = None,
) -> Summary:
    """Run the full pipeline on a video file and return per-track statistics."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = detector or MotionDetector()
    tracker = tracker or CentroidTracker()
    estimator = SpeedEstimator(meters_per_pixel, fps)

    writer = None
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    csv_file = csv_writer = None
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "track_id", "x", "y", "w", "h", "speed_kmh"])

    stats: Dict[int, TrackStats] = {}
    idx = 0
    try:
        while max_frames is None or idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            for track in tracker.update(detector.detect(frame), idx):
                speed = estimator.speed_kmh(track)
                s = stats.setdefault(track.id, TrackStats(track.id))
                s.frames_seen += 1
                if speed is not None:
                    s.speeds_kmh.append(speed)
                if csv_writer:
                    x, y, w, h = track.bbox
                    csv_writer.writerow([idx, track.id, x, y, w, h,
                                         "" if speed is None else f"{speed:.2f}"])
                _annotate(frame, track, speed)
            if writer:
                writer.write(frame)
            if show:
                cv2.imshow("motiontrack", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            idx += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        if show:
            cv2.destroyAllWindows()
    return Summary(frames=idx, fps=fps, tracks=stats)
