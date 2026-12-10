"""Frame sources: USB webcam, RTSP, video file, or the built-in mock scene."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import Iterator

import numpy as np

from pet_guard.config import AppConfig
from pet_guard.scene import CYCLE, HEIGHT, WIDTH, render_frame


def redact_url(url: str) -> str:
    """Hide userinfo in rtsp://user:pass@host/path."""
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    _creds, sep, host = rest.rpartition("@")
    if not sep or not host:
        return url
    return f"{scheme}://***@{host}"


def describe_source(kind: str, path: str) -> str:
    if kind == "webcam":
        return f"webcam index {path}"
    if kind == "rtsp":
        return redact_url(path)
    if kind == "mock":
        return "built-in mock scene"
    return path


class MockSource:
    """Animated room. Timestamps follow frame index / fps, not render speed."""

    def __init__(
        self,
        cfg: AppConfig,
        tz: tzinfo,
    ) -> None:
        self.zones = cfg.zones
        self.fps = cfg.source.fps if cfg.source.fps > 0 else 10.0
        self.width = cfg.source.width or WIDTH
        self.height = cfg.source.height or HEIGHT
        self.loop = cfg.source.loop
        self.tz = tz

    def frames(self) -> Iterator[tuple[np.ndarray, datetime]]:
        start = datetime.now(self.tz)
        index = 0
        while True:
            phase = index / self.fps
            if not self.loop and phase >= CYCLE:
                break
            if self.loop:
                phase = phase % CYCLE
            ts = start + timedelta(seconds=index / self.fps)
            yield render_frame(phase, self.zones, self.width, self.height), ts
            index += 1

    def release(self) -> None:
        return None


class OpenCvSource:
    def __init__(self, cfg: AppConfig, tz: tzinfo) -> None:
        self.kind = cfg.source.kind
        self.path = cfg.source.path
        self.loop = cfg.source.loop
        self.width = cfg.source.width
        self.height = cfg.source.height
        self.fps_override = cfg.source.fps
        self.tz = tz
        self.cap = self._open()
        measured = float(self.cap.get(_fps_prop()) or 0.0)
        if self.fps_override and self.fps_override > 0:
            self.fps = float(self.fps_override)
        elif 1.0 <= measured <= 240.0:
            self.fps = measured
        else:
            self.fps = 10.0

    def frames(self) -> Iterator[tuple[np.ndarray, datetime]]:
        start = datetime.now(self.tz)
        index = 0
        failures = 0
        retried_eof = False
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                if self.kind == "file":
                    if self.loop and not retried_eof:
                        retried_eof = True
                        self.cap.set(_pos_prop(), 0)
                        continue
                    break
                failures += 1
                if failures >= 30:
                    self._reopen()
                    failures = 0
                time.sleep(0.05)
                continue
            failures = 0
            retried_eof = False
            if self.kind == "file":
                ts = start + timedelta(seconds=index / self.fps)
            else:
                ts = datetime.now(self.tz)
            index += 1
            yield frame, ts

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()

    def _open(self):
        import cv2

        if self.kind == "file":
            if not self.path or not Path(self.path).is_file():
                raise RuntimeError(f"video file not found: {self.path}")
            cap = cv2.VideoCapture(self.path)
        elif self.kind == "webcam":
            try:
                index = int(self.path)
            except ValueError as exc:
                raise RuntimeError(
                    f"webcam path must be a device index such as 0, got {self.path!r}"
                ) from exc
            cap = cv2.VideoCapture(index)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif self.kind == "rtsp":
            cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            raise RuntimeError(f"unsupported source kind {self.kind!r}")
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
        if not cap.isOpened():
            hint = describe_source(self.kind, self.path)
            raise RuntimeError(f"could not open {hint}")
        return cap

    def _reopen(self) -> None:
        import logging

        logging.getLogger(__name__).warning(
            "stream stalled, reopening %s",
            describe_source(self.kind, self.path),
        )
        try:
            self.cap.release()
        except Exception:
            pass
        self.cap = self._open()


def open_source(cfg: AppConfig, tz: tzinfo) -> MockSource | OpenCvSource:
    if cfg.source.kind == "mock":
        return MockSource(cfg, tz)
    return OpenCvSource(cfg, tz)


def _fps_prop() -> int:
    import cv2

    return int(cv2.CAP_PROP_FPS)


def _pos_prop() -> int:
    import cv2

    return int(cv2.CAP_PROP_POS_FRAMES)
