# pet-guard-local

Your pet camera, 100% local. No subscription, no cloud.

A small Python service for Home Assistant and other self-hosted setups. It
watches a USB webcam, an RTSP camera, or a video file, detects cats and dogs
with YOLO on your own CPU, and reports bowl visits, meals, and no-go zones
over MQTT. Events also land in a JSONL file on disk. There is no account, no
telemetry, and no phone-home.

No demo GIF is checked in. After a mock run, annotated JPEGs are in
`data/snapshots/` on your machine.

## What it does

1. Reads frames with OpenCV.
2. Runs a YOLO nano ONNX model with ONNX Runtime on the CPU. COCO classes
   **cat (15)** and **dog (16)** only.
3. Tests the bottom-center of each box (the feet) against polygons you draw
   in YAML: `food_bowl`, `water_bowl`, a sofa no-go zone, or your own names.
4. Emits `pet_entered_zone`, `eating_session` (start, end, and duration once
   the pet has stayed long enough), `no_go_zone_alert`, and
   `no_pet_seen_for_X_hours`.
5. Publishes Home Assistant MQTT discovery, appends `data/events.jsonl`, and
   can save a JPEG on selected events.

A short detection dropout does not split a meal (`absence_grace_seconds`).
`meals_today` and `minutes_eating_today` reset at midnight in the timezone
you set. A meal that crosses midnight is counted on the day the pet leaves,
and only the minutes after midnight are added to that day. The JSONL line
still has the full duration.

`--mock` replaces the model with an orange-blob stand-in and, unless you pass
a file, plays a built-in animation. It is there so you can try zones and MQTT
without weights or a camera. It is not an animal detector.

## Quick start: Docker

```bash
docker compose up --build
```

That starts Mosquitto and the mock scene. No webcam and no model download.
Watch the log:

```bash
tail -f data/events.jsonl
```

Point the Home Assistant MQTT integration at this machine, port **1883**.
The compose broker allows anonymous clients so the demo works on a laptop.
Put a password on it before that port is reachable from anywhere else.
`PETGUARD_MQTT_HOST` is set to `mosquitto` inside the compose network.

For a real camera, export a model (below), then use the commented `devices`,
`volumes`, and `command` in `docker-compose.yml`.

## Quick start: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pet_guard --config config.mock.yaml --mock --no-mqtt --no-pace --max-frames 140
```

The log includes one `eating_session` for `food_bowl` and one
`no_go_zone_alert` for `sofa`, plus the zone entries, in `data/events.jsonl`.

MQTT, still on your machine:

```bash
docker compose up mosquitto
python -m pet_guard --config config.mock.yaml --mock
```

## Real camera and model

Weights are not in git.

```bash
pip install -r requirements-export.txt
python scripts/download_model.py --output models/yolo11n.onnx
```

That downloads `yolo11n.pt` through Ultralytics and exports ONNX.
`yolov8n.pt` uses the same output layout (`--model yolov8n.pt`).

Copy `config.example.yaml` to `config.yaml`, move the polygons, set
`events.timezone`, and run:

```bash
python -m pet_guard --config config.yaml
```

Other sources:

```bash
python -m pet_guard --config config.yaml --source 0
python -m pet_guard --config config.yaml --source rtsp://user:pass@cam/stream
python -m pet_guard --config config.yaml --mock --source clip.mp4 --no-pace
```

`--mock --source clip.mp4` runs the color stand-in on a file, which is useful
for checking polygons before the ONNX model is in place. Drop `--mock` to use
YOLO. A generated file of the built-in scene:

```bash
python scripts/make_demo_video.py --output data/demo.avi
```

## Config

Full annotated file: [`config.example.yaml`](config.example.yaml).
The fields that matter:

```yaml
source:
  kind: webcam          # webcam | rtsp | file | mock
  path: "0"
zones:
  - name: food_bowl
    kind: bowl          # bowl | no_go
    eating_seconds: 8
    polygon:            # 0..1, top-left origin. Values > 1 mean pixels.
      - [0.35, 0.70]
      - [0.55, 0.70]
      - [0.55, 0.92]
      - [0.35, 0.92]
  - name: sofa
    kind: no_go
    polygon:
      - [0.05, 0.12]
      - [0.42, 0.12]
      - [0.42, 0.48]
      - [0.05, 0.48]
events:
  no_pet_hours: 8
  absence_grace_seconds: 1.0
  anchor: bottom_center
  timezone: UTC
mqtt:
  host: 127.0.0.1
  topic_prefix: petguard
  discovery_prefix: homeassistant
```

Broker password, if you use one, can stay out of the file:

```bash
export PETGUARD_MQTT_HOST=127.0.0.1
export PETGUARD_MQTT_PORT=1883
export PETGUARD_MQTT_USERNAME=petguard
export PETGUARD_MQTT_PASSWORD=...
```

A finished meal looks like this (shape of a JSONL line, not a captured log):

```json
{"ts":"2026-12-10T12:00:04+00:00","type":"eating_session","zone":"food_bowl","species":"cat","confidence":0.91,"start":"2026-12-10T12:00:00+00:00","end":"2026-12-10T12:00:04+00:00","duration_seconds":4.0}
```

The same object is published, not retained, on `petguard/event`.
Retained state is on `petguard/state`:

```json
{"pet_present":"ON","eating":"OFF","active_zones":[],"last_meal":"unknown","meals_today":0,"minutes_eating_today":0.0}
```

`last_meal` stays `"unknown"` until the first meal ends. Home Assistant shows
that as unknown on a timestamp sensor.

## Home Assistant

Discovery creates four entities:

| Entity | What it is |
| --- | --- |
| `binary_sensor.pet_guard_pet_present` | a cat or dog is in frame |
| `sensor.pet_guard_last_meal` | when the last meal ended |
| `sensor.pet_guard_meals_today` | meals finished today |
| `sensor.pet_guard_minutes_eating_today` | minutes in bowl zones today |

`eating` and `active_zones` are extra keys on the state topic. They are not
separate discovery entities. The no-go alert is the event
`no_go_zone_alert`, so you can notify on it without a sensor that sticks on.

If your Home Assistant build ignores `object_id`, the entities will follow
the display names instead (`binary_sensor.pet_present`, `sensor.last_meal`,
`sensor.meals_today`, `sensor.minutes_eating_today`).

Dashboard card, also in
[`deploy/home-assistant-dashboard.yaml`](deploy/home-assistant-dashboard.yaml):

```yaml
type: vertical-stack
title: Pet Guard
cards:
  - type: entities
    title: Today
    entities:
      - entity: binary_sensor.pet_guard_pet_present
        name: Pet present
      - entity: sensor.pet_guard_last_meal
        name: Last meal
      - entity: sensor.pet_guard_meals_today
        name: Meals today
      - entity: sensor.pet_guard_minutes_eating_today
        name: Minutes eating today
```

Notify when the pet steps on the sofa:

```yaml
alias: Pet on the sofa
trigger:
  - platform: mqtt
    topic: petguard/event
condition:
  - condition: template
    value_template: "{{ trigger.payload_json.type == 'no_go_zone_alert' }}"
action:
  - service: notify.notify
    data:
      message: "Pet entered {{ trigger.payload_json.zone }}"
```

## Hardware

- **Any PC** with a USB webcam, or a machine that can open an RTSP URL.
  Detection is ONNX Runtime on the CPU. No GPU is required.
- **Raspberry Pi 5.** Same CPU path. A USB webcam is the straightforward
  input. A CSI camera works only when it already shows up as a V4L2 device
  OpenCV can open. This project does not configure libcamera.
- **RK3588.** There is a conversion script and an `rknn` backend. Both are
  **UNTESTED on real RK3588 hardware.** Read [docs/rk3588.md](docs/rk3588.md)
  before you spend time on the NPU. The CPU ONNX path is the one the tests run.

`runtime.max_fps` is a cap so a live camera does not pin a small board. It
is not a benchmark.

## Roadmap

- **ESP32 smart feeder.** An ESPHome device on the same MQTT broker can react
  when `petguard/event` carries `eating_session` (or when a meal starts and
  `petguard/state` has `"eating":"ON"`). The feeder firmware is not in this
  repo. A Home Assistant automation can also flip a switch the feeder already
  exposes.
- **Local daily summary.** A small local LLM, running on your own machine,
  can read `data/events.jsonl` and write a paragraph about the day. No cloud
  API is planned for that.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests cover polygon hits, the meal state machine, MQTT discovery payloads,
YOLO output decoding, the mock scene, and a generated video file. They do
not need a camera or a broker.

## Privacy

The process does not contain telemetry. It opens the camera URL you set and
the MQTT broker you set. The model download is a separate command you run
yourself. Snapshots and the event log stay on disk.

## License

Apache-2.0. See [LICENSE](LICENSE). Copyright 2026 Yan.

## Need hands-on help?

Built by Yan, 20+ years wireless/embedded (Wi-Fi, BLE, OpenWrt, Linux). Paid help available: integration review / setup on your hardware (from $75), 45-min remote session ($180). No guarantees. Contact coolyan2012@gmail.com or X @coolyan2012. Blog: https://coolyan2012.github.io .
