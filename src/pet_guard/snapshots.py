"""Annotated JPEG snapshots, kept to a fixed count so a loop cannot fill the disk."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from pet_guard.events import Detection, Event
from pet_guard.geometry import Zone

log = logging.getLogger(__name__)

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class SnapshotWriter:
    def __init__(self, directory: str, max_keep: int = 200) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_keep = max(1, max_keep)

    def save(
        self,
        frame: np.ndarray,
        zones: list[Zone],
        detections: list[Detection],
        event: Event,
    ) -> Path | None:
        import cv2

        try:
            image = annotate(frame, zones, detections, event)
            stamp = event.ts.strftime("%Y%m%dT%H%M%S%fZ")
            name = f"{stamp}_{_slug(event.type)}"
            if event.zone:
                name += f"_{_slug(event.zone)}"
            path = self.directory / f"{name}.jpg"
            if not cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 85]):
                log.error("failed to write snapshot %s", path)
                return None
            self._trim()
            return path
        except Exception:
            log.exception("snapshot failed")
            return None

    def _trim(self) -> None:
        files = sorted(self.directory.glob("*.jpg"))
        extra = len(files) - self.max_keep
        for old in files[: max(0, extra)]:
            try:
                old.unlink()
            except OSError:
                log.warning("could not delete old snapshot %s", old)


def annotate(
    frame: np.ndarray,
    zones: list[Zone],
    detections: list[Detection],
    event: Event,
) -> np.ndarray:
    import cv2

    out = frame.copy()
    height, width = out.shape[:2]
    for zone in zones:
        poly = zone.normalized(width, height)
        pts = np.array(
            [[int(round(x * width)), int(round(y * height))] for x, y in poly],
            dtype=np.int32,
        )
        color = (40, 40, 220) if zone.kind == "no_go" else (40, 180, 40)
        cv2.polylines(out, [pts], True, color, 2, cv2.LINE_8)
        if len(pts):
            cv2.putText(
                out,
                zone.name,
                (int(pts[0][0]), max(16, int(pts[0][1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(
            out,
            f"{det.class_name} {det.confidence:.2f}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )
    label = event.type
    if event.zone:
        label = f"{label} {event.zone}"
    cv2.rectangle(out, (0, 0), (width, 28), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def _slug(text: str) -> str:
    cleaned = _SAFE.sub("_", text).strip("_")
    return cleaned[:80] or "event"
