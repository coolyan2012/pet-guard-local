"""Point-in-polygon tests and zone hit testing.

A polygon is normalized when every coordinate is in ``0..1`` (origin at the
top-left of the frame). If any coordinate is greater than 1, the whole
polygon is treated as pixels and scaled by the frame size at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Zone:
    name: str
    kind: str  # "bowl" or "no_go"
    polygon: tuple[tuple[float, float], ...]
    eating_seconds: float = 8.0

    def normalized(self, width: int, height: int) -> tuple[tuple[float, float], ...]:
        if is_pixel_polygon(self.polygon):
            if width <= 0 or height <= 0:
                raise ValueError("frame size must be positive")
            return tuple((x / width, y / height) for x, y in self.polygon)
        return self.polygon


def is_pixel_polygon(polygon: tuple[tuple[float, float], ...]) -> bool:
    return any(x > 1.0 or y > 1.0 for x, y in polygon)


def point_in_polygon(
    x: float,
    y: float,
    polygon: tuple[tuple[float, float], ...],
) -> bool:
    """Even-odd ray cast. ``x``, ``y`` and ``polygon`` share one coordinate space."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            dy = yj - yi
            if dy != 0.0:
                x_cross = (xj - xi) * (y - yi) / dy + xi
                if x < x_cross:
                    inside = not inside
        j = i
    return inside


def anchor_xy(
    xyxy: tuple[float, float, float, float],
    width: int,
    height: int,
    anchor: str,
) -> tuple[float, float]:
    """Return the point used for zone tests, in normalized coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("frame size must be positive")
    x1, y1, x2, y2 = xyxy
    if anchor == "center":
        px = (x1 + x2) / 2.0
        py = (y1 + y2) / 2.0
    elif anchor == "bottom_center":
        px = (x1 + x2) / 2.0
        py = y2
    else:
        raise ValueError(f"unknown anchor {anchor!r} (use bottom_center or center)")
    return px / width, py / height


def zones_containing(
    xyxy: tuple[float, float, float, float],
    zones: list[Zone],
    width: int,
    height: int,
    anchor: str,
) -> list[Zone]:
    nx, ny = anchor_xy(xyxy, width, height, anchor)
    hits: list[Zone] = []
    for zone in zones:
        if point_in_polygon(nx, ny, zone.normalized(width, height)):
            hits.append(zone)
    return hits
