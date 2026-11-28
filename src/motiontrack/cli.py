"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from . import __version__
from .pipeline import process_video
from .synthetic import generate_video


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="motiontrack", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Process a video file")
    run.add_argument("input", help="Input video path")
    run.add_argument("-o", "--output", help="Annotated output video (mp4)")
    run.add_argument("--csv", help="Write per-frame track data to this CSV")
    run.add_argument("--mpp", type=float, default=0.05, help="Metres per pixel (default 0.05)")
    run.add_argument("--max-frames", type=int, help="Stop after N frames")
    run.add_argument("--show", action="store_true", help="Preview window (needs opencv-python)")

    demo = sub.add_parser("demo", help="Generate a synthetic video and analyse it")
    demo.add_argument("-d", "--dir", default=None, help="Output directory")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            summary = process_video(args.input, args.output, args.mpp, args.csv,
                                    args.max_frames, args.show)
        else:
            out = Path(args.dir or tempfile.mkdtemp(prefix="motiontrack_"))
            video = out / "synthetic.mp4"
            truth = generate_video(str(video))
            print("Ground truth (km/h at 0.05 m/px, 30 fps):",
                  [round(o.vx * 30 * 0.05 * 3.6, 1) for o in truth])
            summary = process_video(str(video), str(out / "annotated.mp4"), 0.05,
                                    str(out / "tracks.csv"))
            print(f"Outputs written to {out}")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
