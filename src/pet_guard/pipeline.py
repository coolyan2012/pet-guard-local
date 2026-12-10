"""Wire a source, a detector, the zone engine, the JSONL log, and MQTT."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime

from pet_guard.config import AppConfig
from pet_guard.events import ZoneEngine, resolve_timezone
from pet_guard.jsonl_log import JsonlLog
from pet_guard.mqtt_io import MqttPublisher
from pet_guard.snapshots import SnapshotWriter
from pet_guard.sources import describe_source, open_source

log = logging.getLogger(__name__)


@dataclass
class RunOptions:
    max_frames: int = 0
    pace: bool | None = None


def build_detector(cfg: AppConfig):
    backend = cfg.detector.backend
    if backend == "mock":
        from pet_guard.mock_detect import MockDetector

        return MockDetector()
    if backend == "onnx":
        from pet_guard.onnx_detect import OnnxDetector

        return OnnxDetector(
            cfg.detector.model_path,
            input_size=cfg.detector.input_size,
            confidence=cfg.detector.confidence,
            iou=cfg.detector.iou,
            threads=cfg.detector.threads,
            class_ids=cfg.detector.classes,
        )
    if backend == "rknn":
        from pet_guard.rknn_detect import RknnDetector

        return RknnDetector(
            cfg.detector.model_path,
            input_size=cfg.detector.input_size,
            confidence=cfg.detector.confidence,
            iou=cfg.detector.iou,
            threads=cfg.detector.threads,
            class_ids=cfg.detector.classes,
        )
    raise RuntimeError(f"unknown detector backend {backend!r}")


def run(cfg: AppConfig, options: RunOptions | None = None) -> int:
    options = options or RunOptions()
    tz = resolve_timezone(cfg.timezone)
    source = open_source(cfg, tz)
    detector = None
    journal: JsonlLog | None = None
    mqtt: MqttPublisher | None = None
    frames = 0
    try:
        detector = build_detector(cfg)
        engine = ZoneEngine(
            zones=cfg.zones,
            no_pet_hours=cfg.no_pet_hours,
            grace_seconds=cfg.grace_seconds,
            anchor=cfg.anchor,
            tz=tz,
        )
        journal = JsonlLog(cfg.output.jsonl_path)
        snaps = (
            SnapshotWriter(cfg.output.snapshot_dir, cfg.output.max_snapshots)
            if cfg.output.snapshot
            else None
        )
        mqtt = MqttPublisher(cfg.mqtt)
        pace = _pace(cfg, options)
        fps = _pace_fps(cfg)
        log.info(
            "pet-guard-local source=%s backend=%s zones=%s mqtt=%s",
            describe_source(cfg.source.kind, cfg.source.path),
            cfg.detector.backend,
            ",".join(zone.name for zone in cfg.zones),
            "on" if cfg.mqtt.enabled else "off",
        )
        last_ts: datetime | None = None
        last_state_ts: datetime | None = None
        frame = None
        detections: list = []
        next_tick = time.monotonic()
        mqtt.start()
        for frame, ts in source.frames():
            detections = detector.detect(frame)
            events = engine.update(detections, frame.shape[1], frame.shape[0], ts)
            _emit(events, engine, ts, frame, detections, cfg, journal, snaps, mqtt)
            due = (
                last_state_ts is None
                or (ts - last_state_ts).total_seconds() >= cfg.mqtt.publish_seconds
            )
            if mqtt.connected and (events or due):
                mqtt.publish_state(engine.state_dict(ts))
                last_state_ts = ts
            last_ts = ts
            frames += 1
            if options.max_frames and frames >= options.max_frames:
                break
            if pace and fps > 0:
                next_tick += 1.0 / fps
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.monotonic()
        if last_ts is not None and frame is not None:
            tail = engine.close(last_ts)
            _emit(tail, engine, last_ts, frame, detections, cfg, journal, snaps, mqtt)
            if mqtt.connected:
                mqtt.publish_state(engine.state_dict(last_ts))
    finally:
        if mqtt is not None:
            mqtt.stop()
        if journal is not None:
            journal.close()
        source.release()
        closer = getattr(detector, "close", None)
        if callable(closer):
            closer()
    log.info("stopped after %s frames", frames)
    return 0


def _emit(events, engine, ts, frame, detections, cfg, journal, snaps, mqtt) -> None:
    for event in events:
        journal.write(event)
        log.info(
            "event %s zone=%s species=%s duration=%s",
            event.type,
            event.zone or "-",
            event.species or "-",
            f"{event.duration_seconds:.1f}s" if event.duration_seconds is not None else "-",
        )
        if mqtt.connected:
            mqtt.publish_event(event.to_dict())
        if snaps is not None and event.type in cfg.output.snapshot_events and frame is not None:
            snaps.save(frame, cfg.zones, detections, event)


def _pace(cfg: AppConfig, options: RunOptions) -> bool:
    if options.pace is not None:
        return options.pace
    if cfg.source.kind in {"webcam", "rtsp"}:
        return True
    return cfg.source.pace


def _pace_fps(cfg: AppConfig) -> float:
    if cfg.source.kind in {"webcam", "rtsp"}:
        return cfg.max_fps
    if cfg.source.fps > 0:
        return cfg.source.fps
    return cfg.max_fps
