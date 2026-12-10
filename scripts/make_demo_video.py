#!/usr/bin/env python3
"""Write one cycle of the mock scene to an AVI file.

The video is generated on your machine. It is not committed.
OpenCV's MJPG writer is used because it does not need a separate encoder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pet_guard.config import load_config  # noqa: E402
from pet_guard.scene import CYCLE, FPS, HEIGHT, WIDTH, render_frame  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the mock demo to an AVI file.")
    parser.add_argument("--config", default="config.mock.yaml")
    parser.add_argument("--output", default="data/demo.avi")
    args = parser.parse_args(argv)

    import cv2

    cfg = load_config(args.config)
    width = cfg.source.width or WIDTH
    height = cfg.source.height or HEIGHT
    fps = cfg.source.fps if cfg.source.fps > 0 else FPS
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        print(f"OpenCV could not open a video writer for {output}", file=sys.stderr)
        return 1
    step = 1.0 / float(fps)
    t = 0.0
    frames = 0
    while t < CYCLE - 1e-6:
        writer.write(render_frame(t, cfg.zones, width, height))
        frames += 1
        t += step
    writer.release()
    print(f"Wrote {frames} frames to {output.resolve()}")
    print(f"Try: python -m pet_guard --config {args.config} --mock --source {output} --no-pace --no-mqtt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
