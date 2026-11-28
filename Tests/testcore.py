import tempfile
import unittest
from pathlib import Path

import numpy as np

from motiontrack import CentroidTracker, Detection, MotionDetector, SpeedEstimator, process_video
from motiontrack.synthetic import SyntheticObject, generate_video


def det(x, y, w=40, h=30):
    return Detection(bbox=(x, y, w, h), area=w * h)


class TrackerTests(unittest.TestCase):
    def test_id_persists_for_moving_object(self):
        t = CentroidTracker(min_hits=2)
        ids = set()
        for f in range(10):
            for tr in t.update([det(10 + f * 5, 50)], f):
                ids.add(tr.id)
        self.assertEqual(ids, {1})

    def test_two_objects_keep_distinct_ids(self):
        t = CentroidTracker(min_hits=2)
        seen = {}
        for f in range(12):
            for tr in t.update([det(10 + f * 6, 40), det(300 - f * 6, 200)], f):
                seen.setdefault(tr.id, []).append(tr.centroid[1] < 100)
        self.assertEqual(len(seen), 2)
        for flags in seen.values():
            self.assertEqual(len(set(flags)), 1)  # no identity swaps

    def test_track_dropped_after_max_missing(self):
        t = CentroidTracker(max_missing=3, min_hits=1)
        t.update([det(10, 10)], 0)
        for f in range(1, 6):
            t.update([], f)
        self.assertEqual(len(t._tracks), 0)

    def test_survives_short_occlusion(self):
        t = CentroidTracker(min_hits=2, max_missing=5)
        ids = set()
        for f in range(20):
            dets = [] if 8 <= f <= 10 else [det(10 + f * 5, 60)]
            ids.update(tr.id for tr in t.update(dets, f))
        self.assertEqual(ids, {1})


class SpeedTests(unittest.TestCase):
    def test_known_speed(self):
        t = CentroidTracker(min_hits=1)
        est = SpeedEstimator(meters_per_pixel=0.1, fps=30)
        track = None
        for f in range(15):  # 10 px/frame -> 1 m/frame -> 30 m/s -> 108 km/h
            track = t.update([det(10 * f, 20)], f)[0]
        self.assertAlmostEqual(est.speed_kmh(track), 108.0, delta=1.0)

    def test_invalid_calibration(self):
        with self.assertRaises(ValueError):
            SpeedEstimator(0, 30)
        with self.assertRaises(ValueError):
            SpeedEstimator(0.1, 30, window=1)


class DetectorTests(unittest.TestCase):
    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            MotionDetector().detect(None)

    def test_static_scene_has_no_detections(self):
        d = MotionDetector(warmup=5)
        frame = np.full((120, 160, 3), 100, np.uint8)
        for _ in range(30):
            out = d.detect(frame)
        self.assertEqual(out, [])


class EndToEndTests(unittest.TestCase):
    def test_estimated_speed_matches_ground_truth(self):
        fps, mpp = 30, 0.05
        objs = [SyntheticObject(y=110, vx=6.0), SyntheticObject(y=240, vx=9.0, w=70, h=40)]
        with tempfile.TemporaryDirectory() as tmp:
            video = str(Path(tmp) / "v.mp4")
            generate_video(video, objs, fps=fps)
            summary = process_video(video, str(Path(tmp) / "o.mp4"), mpp, str(Path(tmp) / "t.csv"))
            self.assertTrue((Path(tmp) / "o.mp4").exists())
            self.assertGreater((Path(tmp) / "t.csv").stat().st_size, 0)
        expected = sorted(o.vx * fps * mpp * 3.6 for o in objs)
        measured = sorted(s.median_kmh for s in summary.tracks.values() if s.frames_seen > 20)
        self.assertEqual(len(measured), 2, summary.to_dict())
        for e, m in zip(expected, measured):
            self.assertAlmostEqual(m, e, delta=e * 0.15)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            process_video("/nonexistent/video.mp4")


if __name__ == "__main__":
    unittest.main()
