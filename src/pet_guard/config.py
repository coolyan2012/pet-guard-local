"""YAML configuration.

Paths inside the file are resolved relative to the config file's directory.
Environment variables override the MQTT connection after the file is read,
and the CLI overrides source and backend after that.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pet_guard.geometry import Zone


class ConfigError(ValueError):
    """The config file is missing a field or has a value we cannot use."""


_TOP_LEVEL = {"source", "detector", "zones", "events", "mqtt", "output", "runtime"}
_SOURCE_KEYS = {"kind", "path", "loop", "width", "height", "fps", "pace"}
_DETECTOR_KEYS = {
    "backend",
    "model_path",
    "input_size",
    "confidence",
    "iou",
    "threads",
    "classes",
}
_ZONE_KEYS = {"name", "kind", "polygon", "eating_seconds"}
_EVENT_KEYS = {"no_pet_hours", "absence_grace_seconds", "anchor", "timezone"}
_MQTT_KEYS = {
    "enabled",
    "required",
    "host",
    "port",
    "username",
    "password",
    "topic_prefix",
    "discovery_prefix",
    "client_id",
    "device_name",
    "publish_seconds",
}
_OUTPUT_KEYS = {
    "jsonl_path",
    "snapshot",
    "snapshot_dir",
    "snapshot_events",
    "max_snapshots",
}
_RUNTIME_KEYS = {"max_fps"}
_SOURCE_KINDS = {"webcam", "rtsp", "file", "mock"}
_BACKENDS = {"onnx", "rknn", "mock"}
_ANCHORS = {"bottom_center", "center"}
_TOPIC_UNSAFE = set(" +#\n\t")


@dataclass
class SourceConfig:
    kind: str
    path: str = ""
    loop: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    pace: bool = True


@dataclass
class DetectorConfig:
    backend: str = "onnx"
    model_path: str = "models/yolo11n.onnx"
    input_size: int = 640
    confidence: float = 0.35
    iou: float = 0.45
    threads: int = 2
    classes: dict[str, int] = field(default_factory=lambda: {"cat": 15, "dog": 16})


@dataclass
class MqttConfig:
    enabled: bool = True
    required: bool = False
    host: str = "127.0.0.1"
    port: int = 1883
    username: str = ""
    password: str = ""
    topic_prefix: str = "petguard"
    discovery_prefix: str = "homeassistant"
    client_id: str = "pet-guard-local"
    device_name: str = "Pet Guard"
    publish_seconds: float = 1.0

    @property
    def state_topic(self) -> str:
        return f"{self.topic_prefix}/state"

    @property
    def event_topic(self) -> str:
        return f"{self.topic_prefix}/event"

    @property
    def availability_topic(self) -> str:
        return f"{self.topic_prefix}/availability"


@dataclass
class OutputConfig:
    jsonl_path: str = "data/events.jsonl"
    snapshot: bool = True
    snapshot_dir: str = "data/snapshots"
    snapshot_events: tuple[str, ...] = (
        "eating_session",
        "no_go_zone_alert",
        "no_pet_seen_for_X_hours",
    )
    max_snapshots: int = 200


@dataclass
class AppConfig:
    source: SourceConfig
    detector: DetectorConfig
    zones: list[Zone]
    no_pet_hours: float
    grace_seconds: float
    anchor: str
    timezone: str
    mqtt: MqttConfig
    output: OutputConfig
    max_fps: float
    config_path: str


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    _reject_unknown(raw, _TOP_LEVEL, "config")

    base = config_path.resolve().parent
    source = _source(raw.get("source", {}), base)
    detector = _detector(raw.get("detector", {}), base)
    zones = _zones(raw.get("zones"))
    events = _events(raw.get("events", {}))
    mqtt = _mqtt(raw.get("mqtt", {}))
    output = _output(raw.get("output", {}), base)
    runtime = _section(raw.get("runtime", {}), _RUNTIME_KEYS, "runtime")
    max_fps = _float(runtime.get("max_fps", 5), "runtime.max_fps")
    if max_fps <= 0:
        raise ConfigError("runtime.max_fps must be > 0")

    cfg = AppConfig(
        source=source,
        detector=detector,
        zones=zones,
        no_pet_hours=events[0],
        grace_seconds=events[1],
        anchor=events[2],
        timezone=events[3],
        mqtt=mqtt,
        output=output,
        max_fps=max_fps,
        config_path=str(config_path.resolve()),
    )
    _apply_mqtt_env(cfg.mqtt)
    return cfg


def _source(raw: object, base: Path) -> SourceConfig:
    data = _section(raw, _SOURCE_KEYS, "source")
    kind = str(data.get("kind", "webcam"))
    if kind not in _SOURCE_KINDS:
        raise ConfigError(f"source.kind must be one of {sorted(_SOURCE_KINDS)}")
    path = str(data.get("path", "0" if kind == "webcam" else ""))
    if kind == "file" and path:
        path = _resolve(base, path)
    return SourceConfig(
        kind=kind,
        path=path,
        loop=_bool(data.get("loop", False), "source.loop"),
        width=_int(data.get("width", 0), "source.width"),
        height=_int(data.get("height", 0), "source.height"),
        fps=_float(data.get("fps", 0), "source.fps"),
        pace=_bool(data.get("pace", True), "source.pace"),
    )


def _detector(raw: object, base: Path) -> DetectorConfig:
    data = _section(raw, _DETECTOR_KEYS, "detector")
    backend = str(data.get("backend", "onnx"))
    if backend not in _BACKENDS:
        raise ConfigError(f"detector.backend must be one of {sorted(_BACKENDS)}")
    model_path = str(data.get("model_path", "models/yolo11n.onnx"))
    if model_path and not Path(model_path).is_absolute():
        model_path = _resolve(base, model_path)
    confidence = _float(data.get("confidence", 0.35), "detector.confidence")
    iou = _float(data.get("iou", 0.45), "detector.iou")
    if not 0.0 < confidence <= 1.0:
        raise ConfigError("detector.confidence must be in (0, 1]")
    if not 0.0 < iou <= 1.0:
        raise ConfigError("detector.iou must be in (0, 1]")
    threads = _int(data.get("threads", 2), "detector.threads")
    if threads < 1:
        raise ConfigError("detector.threads must be >= 1")
    input_size = _int(data.get("input_size", 640), "detector.input_size")
    if input_size < 32:
        raise ConfigError("detector.input_size must be >= 32")
    classes = _classes(data.get("classes", {"cat": 15, "dog": 16}))
    return DetectorConfig(
        backend=backend,
        model_path=model_path,
        input_size=input_size,
        confidence=confidence,
        iou=iou,
        threads=threads,
        classes=classes,
    )


def _classes(raw: object) -> dict[str, int]:
    if not isinstance(raw, dict) or not raw:
        raise ConfigError("detector.classes must be a non-empty mapping of name to COCO id")
    classes: dict[str, int] = {}
    for name, index in raw.items():
        classes[str(name)] = _int(index, f"detector.classes.{name}")
    return classes


def _zones(raw: object) -> list[Zone]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("zones must be a non-empty list")
    zones: list[Zone] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        data = _section(item, _ZONE_KEYS, f"zones[{index}]")
        name = str(data.get("name", "")).strip()
        if not name:
            raise ConfigError(f"zones[{index}].name is required")
        if name in seen:
            raise ConfigError(f"duplicate zone name {name!r}")
        seen.add(name)
        kind = str(data.get("kind", ""))
        if kind not in {"bowl", "no_go"}:
            raise ConfigError(f"zone {name!r} kind must be bowl or no_go")
        polygon = _polygon(data.get("polygon"), name)
        eating = _float(data.get("eating_seconds", 8), f"zone {name}.eating_seconds")
        if kind == "bowl" and eating <= 0:
            raise ConfigError(f"zone {name!r} eating_seconds must be > 0")
        zones.append(
            Zone(
                name=name,
                kind=kind,
                polygon=polygon,
                eating_seconds=eating,
            )
        )
    return zones


def _polygon(raw: object, name: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, list) or len(raw) < 3:
        raise ConfigError(f"zone {name!r} polygon needs at least 3 points")
    points: list[tuple[float, float]] = []
    for index, point in enumerate(raw):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ConfigError(f"zone {name!r} polygon point {index} must be [x, y]")
        points.append(
            (
                _float(point[0], f"zone {name} polygon"),
                _float(point[1], f"zone {name} polygon"),
            )
        )
    return tuple(points)


def _events(raw: object) -> tuple[float, float, str, str]:
    data = _section(raw, _EVENT_KEYS, "events")
    hours = _float(data.get("no_pet_hours", 8), "events.no_pet_hours")
    if hours < 0:
        raise ConfigError("events.no_pet_hours must be >= 0")
    grace = _float(data.get("absence_grace_seconds", 1), "events.absence_grace_seconds")
    if grace < 0:
        raise ConfigError("events.absence_grace_seconds must be >= 0")
    anchor = str(data.get("anchor", "bottom_center"))
    if anchor not in _ANCHORS:
        raise ConfigError("events.anchor must be bottom_center or center")
    timezone = str(data.get("timezone", "UTC"))
    if timezone not in {"", "local"}:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            ZoneInfo(timezone)
        except ZoneInfoNotFoundError as exc:
            raise ConfigError(f"unknown events.timezone {timezone!r}") from exc
    return hours, grace, anchor, timezone


def _mqtt(raw: object) -> MqttConfig:
    data = _section(raw, _MQTT_KEYS, "mqtt")
    cfg = MqttConfig(
        enabled=_bool(data.get("enabled", True), "mqtt.enabled"),
        required=_bool(data.get("required", False), "mqtt.required"),
        host=str(data.get("host", "127.0.0.1")),
        port=_int(data.get("port", 1883), "mqtt.port"),
        username=str(data.get("username", "") or ""),
        password=str(data.get("password", "") or ""),
        topic_prefix=str(data.get("topic_prefix", "petguard")).strip("/"),
        discovery_prefix=str(data.get("discovery_prefix", "homeassistant")).strip("/"),
        client_id=str(data.get("client_id", "pet-guard-local")),
        device_name=str(data.get("device_name", "Pet Guard")),
        publish_seconds=_float(data.get("publish_seconds", 1), "mqtt.publish_seconds"),
    )
    if not 1 <= cfg.port <= 65535:
        raise ConfigError("mqtt.port is out of range")
    if cfg.publish_seconds < 0.2:
        raise ConfigError("mqtt.publish_seconds must be >= 0.2")
    for label, value in (
        ("mqtt.topic_prefix", cfg.topic_prefix),
        ("mqtt.discovery_prefix", cfg.discovery_prefix),
        ("mqtt.client_id", cfg.client_id),
    ):
        if not value or any(ch in value for ch in _TOPIC_UNSAFE):
            raise ConfigError(f"{label} is empty or contains spaces, +, or #")
    return cfg


def _output(raw: object, base: Path) -> OutputConfig:
    data = _section(raw, _OUTPUT_KEYS, "output")
    events = data.get(
        "snapshot_events",
        ["eating_session", "no_go_zone_alert", "no_pet_seen_for_X_hours"],
    )
    if not isinstance(events, list) or not all(isinstance(item, str) for item in events):
        raise ConfigError("output.snapshot_events must be a list of strings")
    max_snapshots = _int(data.get("max_snapshots", 200), "output.max_snapshots")
    if max_snapshots < 1:
        raise ConfigError("output.max_snapshots must be >= 1")
    return OutputConfig(
        jsonl_path=_resolve(base, str(data.get("jsonl_path", "data/events.jsonl"))),
        snapshot=_bool(data.get("snapshot", True), "output.snapshot"),
        snapshot_dir=_resolve(base, str(data.get("snapshot_dir", "data/snapshots"))),
        snapshot_events=tuple(events),
        max_snapshots=max_snapshots,
    )


def _apply_mqtt_env(mqtt: MqttConfig) -> None:
    if host := os.environ.get("PETGUARD_MQTT_HOST"):
        mqtt.host = host
    if port := os.environ.get("PETGUARD_MQTT_PORT"):
        mqtt.port = _int(port, "PETGUARD_MQTT_PORT")
    if user := os.environ.get("PETGUARD_MQTT_USERNAME"):
        mqtt.username = user
    if "PETGUARD_MQTT_PASSWORD" in os.environ:
        mqtt.password = os.environ["PETGUARD_MQTT_PASSWORD"]


def _section(raw: object, allowed: set[str], label: str) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} must be a mapping")
    _reject_unknown(raw, allowed, label)
    return raw


def _reject_unknown(raw: dict, allowed: set[str], label: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"unknown {label} field {unknown[0]!r}")


def _resolve(base: Path, value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((base / path).resolve())


def _bool(value: object, label: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{label} must be true or false")


def _int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ConfigError(f"{label} must be an integer")
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigError(f"{label} must be an integer") from exc
    if not number.is_integer():
        raise ConfigError(f"{label} must be an integer")
    return int(number)


def _float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ConfigError(f"{label} must be a number")
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"{label} must be a number") from exc
