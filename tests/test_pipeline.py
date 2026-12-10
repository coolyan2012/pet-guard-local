"""Mock scene, color detector, JSONL pipeline, and a generated video file."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from pet_guard.config import load_config
from pet_guard.events import EATING_SESSION, NO_GO_ZONE_ALERT, PET_ENTERED_ZONE, ZoneEngine
from pet_guard.geometry import zones_containing
from pet_guard.mock_detect import MockDetector
from pet_guard.pipeline import RunOptions, run
from pet_guard.scene import CYCLE, FPS, HEIGHT, WIDTH, demo_detection, render_frame

ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc


def _zones():
    return load_config(ROOT / "config.mock.yaml").zones


def _names(detection, zones):
    if detection is None:
        return set()
    return {zone.name for zone in zones_containing(detection.xyxy, zones, WIDTH, HEIGHT, "bottom_center")}


def test_color_detector_matches_the_scripted_cat():
    zones = _zones()
    detector = MockDetector()
    for t in (0.5, 4.0, 9.5, 13.0):
        frame = render_frame(t, zones, WIDTH, HEIGHT)
        found = detector.detect(frame)
        expected = demo_detection(t, WIDTH, HEIGHT)
        got = found[0] if found else None
        assert _names(got, zones) == _names(expected, zones)
        if expected is None:
            assert found == []
        else:
            assert found[0].class_name == "cat"


def test_scripted_cycle_emits_one_meal_and_one_sofa_alert():
    cfg = load_config(ROOT / "config.mock.yaml")
    machine = ZoneEngine(
        zones=cfg.zones,
        no_pet_hours=cfg.no_pet_hours,
        grace_seconds=cfg.grace_seconds,
        anchor=cfg.anchor,
        tz=UTC,
    )
    start = datetime(2026, 12, 10, tzinfo=UTC)
    events = []
    frames = int(CYCLE * FPS)
    for index in range(frames):
        t = index / FPS
        det = demo_detection(t)
        events.extend(
            machine.update(
                [det] if det else [],
                WIDTH,
                HEIGHT,
                start + timedelta(seconds=t),
            )
        )
    events.extend(machine.close(start + timedelta(seconds=(frames - 1) / FPS)))
    meals = [event for event in events if event.type == EATING_SESSION]
    alerts = [event for event in events if event.type == NO_GO_ZONE_ALERT]
    assert len(meals) == 1
    assert meals[0].zone == "food_bowl"
    assert meals[0].species == "cat"
    assert 3.0 <= meals[0].duration_seconds <= 6.0
    assert len(alerts) == 1 and alerts[0].zone == "sofa"
    assert not any(event.zone == "water_bowl" for event in events)
    entered = [event.zone for event in events if event.type == PET_ENTERED_ZONE]
    assert entered.count("food_bowl") == 1
    assert entered.count("sofa") == 1
    assert machine.meals_today == 1


def _isolated(tmp_path: Path):
    cfg = load_config(ROOT / "config.mock.yaml")
    cfg.output.jsonl_path = str(tmp_path / "events.jsonl")
    cfg.output.snapshot_dir = str(tmp_path / "snaps")
    cfg.output.snapshot = True
    cfg.mqtt.enabled = False
    cfg.source.loop = False
    cfg.source.pace = False
    return cfg


def test_pipeline_writes_jsonl_and_snapshots(tmp_path):
    cfg = _isolated(tmp_path)
    assert run(cfg, RunOptions(pace=False)) == 0
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    payloads = [json.loads(line) for line in lines]
    types = [item["type"] for item in payloads]
    assert types.count(EATING_SESSION) == 1
    assert types.count(NO_GO_ZONE_ALERT) == 1
    meal = next(item for item in payloads if item["type"] == EATING_SESSION)
    assert meal["zone"] == "food_bowl"
    assert "start" in meal and "end" in meal and meal["duration_seconds"] >= 3
    jpegs = list((tmp_path / "snaps").glob("*.jpg"))
    assert len(jpegs) >= 2
    assert jpegs[0].read_bytes().startswith(b"\xff\xd8")


def test_video_file_end_to_end(tmp_path):
    cv2 = pytest.importorskip("cv2")
    cfg = _isolated(tmp_path)
    video = tmp_path / "demo.avi"
    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"MJPG"),
        FPS,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV could not open an MJPG writer in this environment")
    t = 0.0
    while t < CYCLE - 1e-6:
        writer.write(render_frame(t, cfg.zones, WIDTH, HEIGHT))
        t += 1.0 / FPS
    writer.release()
    assert video.stat().st_size > 1000

    cfg.source.kind = "file"
    cfg.source.path = str(video)
    cfg.source.loop = False
    cfg.source.fps = FPS
    cfg.detector.backend = "mock"
    cfg.output.jsonl_path = str(tmp_path / "file.jsonl")
    assert run(cfg, RunOptions(pace=False)) == 0
    payloads = [
        json.loads(line)
        for line in (tmp_path / "file.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(item["type"] == EATING_SESSION and item["zone"] == "food_bowl" for item in payloads)
    assert any(item["type"] == NO_GO_ZONE_ALERT and item["zone"] == "sofa" for item in payloads)


def test_compose_mock_config_is_valid_yaml():
    data = yaml.safe_load((ROOT / "config.mock.yaml").read_text(encoding="utf-8"))
    assert data["source"]["kind"] == "mock"
    assert data["detector"]["backend"] == "mock"
