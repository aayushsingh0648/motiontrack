"""motiontrack: motion detection, multi-object tracking and speed estimation."""

from .detector import Detection, MotionDetector
from .pipeline import Summary, TrackStats, process_video
from .speed import SpeedEstimator
from .tracker import CentroidTracker, Track

__all__ = [
    "Detection", "MotionDetector", "CentroidTracker", "Track",
    "SpeedEstimator", "process_video", "Summary", "TrackStats",
]
__version__ = "1.0.0"
