"""Config loading, source overrides, and CLI exit codes."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pet_guard.cli import _apply_source, main
from pet_guard.config import ConfigError, load_config
from pet_guard.sources import redact_url

ROOT = Path(__file__).resolve().parents[1]


def test_example_and_mock_configs_load():
    example = load_config(ROOT / "config.example.yaml")
    mock = load_config(ROOT / "config.mock.yaml")
    assert [zone.name for zone in example.zones] == ["food_bowl", "water_bowl", "sofa"]
    assert example.detector.backend == "onnx"
    assert example.detector.classes["cat"] == 15
    assert example.anchor == "bottom_center"
    assert mock.detector.backend == "mock"
    assert mock.source.kind == "mock"
    assert mock.zones[0].eating_seconds == 3
    assert mock.grace_seconds == 0.4
    assert Path(example.output.jsonl_path).is_absolute()


def test_unknown_field_duplicate_zone_and_bad_timezone(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "zones:\n"
        "  - {name: food, kind: bowl, polygon: [[0, 0], [1, 0], [0, 1]]}\n"
        "extra: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="extra"):
        load_config(path)

    path.write_text(
        "zones:\n"
        "  - {name: food, kind: bowl, polygon: [[0, 0], [1, 0], [0, 1]]}\n"
        "  - {name: food, kind: no_go, polygon: [[0, 0], [1, 0], [0, 1]]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="duplicate"):
        load_config(path)

    path.write_text(
        "events: {timezone: Not/AZone}\n"
        "zones:\n"
        "  - {name: food, kind: bowl, polygon: [[0, 0], [1, 0], [0, 1]]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="timezone"):
        load_config(path)


def test_mqtt_env_overrides(monkeypatch):
    monkeypatch.setenv("PETGUARD_MQTT_HOST", "broker.local")
    monkeypatch.setenv("PETGUARD_MQTT_PORT", "1884")
    monkeypatch.setenv("PETGUARD_MQTT_USERNAME", "ada")
    monkeypatch.setenv("PETGUARD_MQTT_PASSWORD", "s3cret-password")
    cfg = load_config(ROOT / "config.mock.yaml")
    assert cfg.mqtt.host == "broker.local"
    assert cfg.mqtt.port == 1884
    assert cfg.mqtt.username == "ada"
    assert cfg.mqtt.password == "s3cret-password"


def test_redact_and_source_override():
    assert redact_url("rtsp://user:pass@cam.local:554/live") == "rtsp://***@cam.local:554/live"
    assert redact_url("rtsp://cam.local/live") == "rtsp://cam.local/live"
    cfg = load_config(ROOT / "config.mock.yaml")
    _apply_source(cfg, "rtsp://user:pass@cam/live")
    assert cfg.source.kind == "rtsp"
    _apply_source(cfg, "0")
    assert cfg.source.kind == "webcam" and cfg.source.path == "0"
    _apply_source(cfg, "/dev/video2")
    assert cfg.source.kind == "webcam" and cfg.source.path == "2"


def test_cli_help_and_bad_config(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("source: {kind: webcam}\n", encoding="utf-8")
    assert main(["--config", str(bad)]) == 2


def test_cli_mock_writes_events(tmp_path):
    text = (ROOT / "config.mock.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    data["output"]["jsonl_path"] = str(tmp_path / "events.jsonl")
    data["output"]["snapshot_dir"] = str(tmp_path / "snaps")
    data["mqtt"]["enabled"] = False
    data["source"]["loop"] = False
    data["source"]["pace"] = False
    path = tmp_path / "mock.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    code = main(["--config", str(path), "--mock", "--no-mqtt", "--no-pace", "--max-frames", "20"])
    assert code == 0
    assert path.with_name("events.jsonl").exists() or (tmp_path / "events.jsonl").exists()


def test_script_help_mentions_its_job():
    convert = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "convert_to_rknn.py"), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert convert.returncode == 0
    assert "UNTESTED" in convert.stdout
    download = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "download_model.py"), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert download.returncode == 0
    assert "onnx" in download.stdout.lower() or "YOLO" in download.stdout


def test_compose_file_includes_mosquitto():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(text)
    assert "eclipse-mosquitto" in text
    assert "mosquitto" in compose["services"]
    assert "petguard" in compose["services"]
    assert (ROOT / "deploy" / "mosquitto.conf").is_file()
    assert (ROOT / "Dockerfile").is_file()
