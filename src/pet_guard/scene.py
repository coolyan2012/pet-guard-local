"""Built-in demo animation used when no camera or video file is available.

The cat's path is aimed at the polygons in ``config.mock.yaml``. Tests lock
that agreement. Times are seconds from the start of a 14 second cycle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pet_guard.events import Detection
from pet_guard.geometry import Zone

WIDTH = 640
HEIGHT = 480
FPS = 10.0
RADIUS = 26
CYCLE = 14.0


@dataclass(frozen=True)
class Key:
    t: float
    x: float
    y: float
    present: bool


# Normalized center of the orange circle. Keep the polygons in config.mock.yaml.
KEYS: tuple[Key, ...] = (
    Key(0.0, 0.80, 0.20, True),
    Key(1.5, 0.80, 0.20, True),
    Key(2.0, 0.45, 0.81, True),
    Key(6.0, 0.45, 0.81, True),
    Key(6.8, 0.80, 0.20, True),
    Key(7.6, 0.80, 0.20, True),
    Key(8.4, 0.22, 0.30, True),
    Key(10.6, 0.22, 0.30, True),
    Key(11.4, 0.80, 0.20, True),
    Key(12.2, 0.80, 0.20, False),
    Key(14.0, 0.80, 0.20, False),
)


def position_at(t: float) -> tuple[float, float, bool]:
    """Return normalized center ``(x, y, present)`` at time ``t`` seconds."""
    if t < 0:
        t = 0.0
    if t >= KEYS[-1].t:
        last = KEYS[-1]
        return last.x, last.y, last.present
    for start, end in zip(KEYS, KEYS[1:]):
        if t > end.t:
            continue
        span = end.t - start.t
        u = 0.0 if span == 0 else (t - start.t) / span
        if start.present and end.present:
            x = start.x + (end.x - start.x) * u
            y = start.y + (end.y - start.y) * u
            return x, y, True
        if not start.present and not end.present:
            return end.x, end.y, False
        if u < 0.5:
            return start.x, start.y, start.present
        return end.x, end.y, end.present
    last = KEYS[-1]
    return last.x, last.y, last.present


def demo_detection(
    t: float,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> Detection | None:
    """Box around the demo cat, or None when the cat is hidden."""
    x, y, present = position_at(t)
    if not present:
        return None
    cx = x * width
    cy = y * height
    r = float(RADIUS)
    return Detection("cat", 0.99, (cx - r, cy - r, cx + r, cy + r))


def render_frame(
    t: float,
    zones: list[Zone],
    width: int = WIDTH,
    height: int = HEIGHT,
) -> np.ndarray:
    """Draw the room, zone outlines, and the orange cat."""
    import cv2

    frame = np.full((height, width, 3), 32, dtype=np.uint8)
    for zone in zones:
        poly = zone.normalized(width, height)
        pts = np.array(
            [[int(round(px * width)), int(round(py * height))] for px, py in poly],
            dtype=np.int32,
        )
        color = (40, 40, 180) if zone.kind == "no_go" else (0, 120, 0)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_8)
    x, y, present = position_at(t)
    if present:
        center = (int(round(x * width)), int(round(y * height)))
        cv2.circle(frame, center, RADIUS, (0, 140, 255), thickness=-1, lineType=cv2.LINE_8)
    return frame
