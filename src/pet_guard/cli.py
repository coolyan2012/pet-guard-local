"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import sys

from pet_guard import __version__
from pet_guard.config import ConfigError, load_config
from pet_guard.pipeline import RunOptions, run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pet-guard",
        description="Local pet camera: cats and dogs, zones, MQTT, no cloud.",
    )
    parser.add_argument("--config", required=True, help="path to YAML config")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="color-blob detector; use the built-in scene if the source is a camera",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="override source: webcam index, rtsp:// URL, or a video file",
    )
    parser.add_argument("--no-mqtt", action="store_true", help="do not connect to MQTT")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="stop after this many frames (0 means run until the source ends)",
    )
    parser.add_argument("--pace", action="store_true", help="sleep to match source fps")
    parser.add_argument("--no-pace", action="store_true", help="process frames as fast as possible")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--version", action="version", version=f"pet-guard-local {__version__}")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        cfg = load_config(args.config)
        _apply_cli(cfg, args)
        pace = None
        if args.pace:
            pace = True
        elif args.no_pace:
            pace = False
        return run(cfg, RunOptions(max_frames=max(0, args.max_frames), pace=pace))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 0


def _apply_cli(cfg, args) -> None:
    if args.no_mqtt:
        cfg.mqtt.enabled = False
    if args.source:
        _apply_source(cfg, args.source)
    if args.mock:
        cfg.detector.backend = "mock"
        if args.source is None and cfg.source.kind in {"webcam", "rtsp"}:
            cfg.source.kind = "mock"
            cfg.source.path = ""


def _apply_source(cfg, source: str) -> None:
    if source.startswith("rtsp://") or source.startswith("rtsps://"):
        cfg.source.kind = "rtsp"
        cfg.source.path = source
        return
    if source.isdigit():
        cfg.source.kind = "webcam"
        cfg.source.path = source
        return
    if source.startswith("/dev/video") and source.removeprefix("/dev/video").isdigit():
        cfg.source.kind = "webcam"
        cfg.source.path = source.removeprefix("/dev/video")
        return
    from pathlib import Path

    cfg.source.kind = "file"
    path = Path(source)
    if not path.is_absolute():
        path = Path.cwd() / path
    cfg.source.path = str(path.resolve())
    cfg.source.loop = False
