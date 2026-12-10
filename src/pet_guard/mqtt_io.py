"""Home Assistant MQTT discovery and state publishing.

Discovery messages describe four entities:

* binary_sensor pet present
* sensor last meal (timestamp)
* sensor meals today
* sensor minutes eating today

Nothing in the discovery payload includes the broker password or username.
The process does not publish anywhere except the broker configured by the user.
"""

from __future__ import annotations

import json
import logging
import socket
import time
from typing import Any

from pet_guard import __version__
from pet_guard.config import MqttConfig

log = logging.getLogger(__name__)

PAYLOAD_ON = "ON"
PAYLOAD_OFF = "OFF"
PAYLOAD_ONLINE = "online"
PAYLOAD_OFFLINE = "offline"


def discovery_messages(mqtt: MqttConfig, sw_version: str = __version__) -> list[tuple[str, dict]]:
    """Return ``(topic, payload)`` pairs for retained HA discovery configs."""
    device = {
        "identifiers": [mqtt.client_id],
        "name": mqtt.device_name,
        "manufacturer": "pet-guard-local",
        "model": "local",
        "sw_version": sw_version,
    }
    origin = {
        "name": "pet-guard-local",
        "sw_version": sw_version,
    }
    shared = {
        "availability_topic": mqtt.availability_topic,
        "payload_available": PAYLOAD_ONLINE,
        "payload_not_available": PAYLOAD_OFFLINE,
        "device": device,
        "origin": origin,
        "state_topic": mqtt.state_topic,
    }
    entities = [
        (
            "binary_sensor",
            "pet_present",
            {
                "name": "Pet present",
                "unique_id": f"{mqtt.client_id}_pet_present",
                "object_id": "pet_guard_pet_present",
                "device_class": "occupancy",
                "payload_on": PAYLOAD_ON,
                "payload_off": PAYLOAD_OFF,
                "value_template": "{{ value_json.pet_present }}",
                "icon": "mdi:paw",
            },
        ),
        (
            "sensor",
            "last_meal",
            {
                "name": "Last meal",
                "unique_id": f"{mqtt.client_id}_last_meal",
                "object_id": "pet_guard_last_meal",
                "device_class": "timestamp",
                "value_template": "{{ value_json.last_meal }}",
                "icon": "mdi:food-drumstick",
            },
        ),
        (
            "sensor",
            "meals_today",
            {
                "name": "Meals today",
                "unique_id": f"{mqtt.client_id}_meals_today",
                "object_id": "pet_guard_meals_today",
                "state_class": "measurement",
                "unit_of_measurement": "meals",
                "value_template": "{{ value_json.meals_today }}",
                "icon": "mdi:counter",
            },
        ),
        (
            "sensor",
            "minutes_eating_today",
            {
                "name": "Minutes eating today",
                "unique_id": f"{mqtt.client_id}_minutes_eating_today",
                "object_id": "pet_guard_minutes_eating_today",
                "state_class": "measurement",
                "unit_of_measurement": "min",
                "suggested_display_precision": 1,
                "value_template": "{{ value_json.minutes_eating_today }}",
                "icon": "mdi:timer-outline",
            },
        ),
    ]
    messages: list[tuple[str, dict]] = []
    for component, slug, body in entities:
        payload = dict(shared)
        payload.update(body)
        topic = f"{mqtt.discovery_prefix}/{component}/{mqtt.client_id}/{slug}/config"
        messages.append((topic, payload))
    return messages


def will_message(mqtt: MqttConfig) -> tuple[str, str, int, bool]:
    """Last-will so HA marks the device offline if the process dies."""
    return (mqtt.availability_topic, PAYLOAD_OFFLINE, 1, True)


class MqttPublisher:
    """Publish discovery, availability, state, and one-shot events.

    Pass ``client`` in tests. A failed broker connection is logged and local
    logging continues, unless ``mqtt.required`` is set.
    """

    def __init__(self, mqtt: MqttConfig, client: Any | None = None) -> None:
        self.mqtt = mqtt
        self._client = client
        self._owns_client = client is None
        self.connected = False
        self._stopping = False

    def start(self) -> bool:
        if not self.mqtt.enabled:
            log.info("MQTT disabled")
            return False
        if self._client is None:
            self._client = self._connect()
        if self._client is None:
            return False
        for topic, payload in discovery_messages(self.mqtt):
            self._publish(topic, json.dumps(payload, separators=(",", ":")), qos=1, retain=True)
        self._publish(self.mqtt.availability_topic, PAYLOAD_ONLINE, qos=1, retain=True)
        self.connected = True
        log.info(
            "MQTT connected to %s:%s as %s",
            self.mqtt.host,
            self.mqtt.port,
            self.mqtt.client_id,
        )
        return True

    def publish_state(self, state: dict) -> None:
        if not self.connected:
            return
        self._publish(
            self.mqtt.state_topic,
            json.dumps(state, separators=(",", ":")),
            qos=1,
            retain=True,
        )

    def publish_event(self, payload: dict) -> None:
        if not self.connected:
            return
        self._publish(
            self.mqtt.event_topic,
            json.dumps(payload, separators=(",", ":")),
            qos=0,
            retain=False,
        )

    def stop(self) -> None:
        self._stopping = True
        if not self.connected or self._client is None:
            return
        try:
            self._publish(self.mqtt.availability_topic, PAYLOAD_OFFLINE, qos=1, retain=True)
        except Exception:
            log.warning("could not publish MQTT offline state", exc_info=True)
        self.connected = False
        if not self._owns_client:
            return
        try:
            self._client.loop_stop()
            self._client.disconnect()
        except Exception:
            log.warning("MQTT disconnect failed", exc_info=True)

    def _connect(self) -> Any | None:
        attempts = 15
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return _open_client(self.mqtt, self)
            except Exception as exc:
                last_error = exc
                log.warning(
                    "MQTT connect to %s:%s failed (%s), retry %s/%s",
                    self.mqtt.host,
                    self.mqtt.port,
                    exc.__class__.__name__,
                    attempt,
                    attempts,
                )
                time.sleep(1.0)
        message = f"MQTT broker {self.mqtt.host}:{self.mqtt.port} is not reachable"
        if self.mqtt.required:
            raise RuntimeError(message) from last_error
        log.error("%s. Continuing with the local JSONL log only.", message)
        return None

    def _publish(self, topic: str, payload: str, qos: int, retain: bool) -> None:
        if self._client is None:
            return
        info = self._client.publish(topic, payload, qos=qos, retain=retain)
        # Short runs (a video file, --max-frames) exit immediately. Wait so the
        # QoS 1 discovery and state messages leave the process before disconnect.
        waiter = getattr(info, "wait_for_publish", None)
        if qos > 0 and callable(waiter):
            try:
                waiter(timeout=5)
            except Exception:
                log.warning("MQTT publish to %s was not acknowledged", topic)


def _open_client(mqtt: MqttConfig, owner: MqttPublisher) -> Any:
    import paho.mqtt.client as paho

    client_id = mqtt.client_id
    if hasattr(paho, "CallbackAPIVersion"):
        client = paho.Client(
            paho.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            protocol=paho.MQTTv311,
        )
    else:
        client = paho.Client(client_id=client_id, protocol=paho.MQTTv311)
    if mqtt.username:
        client.username_pw_set(mqtt.username, mqtt.password or None)
    topic, payload, qos, retain = will_message(mqtt)
    client.will_set(topic, payload=payload, qos=qos, retain=retain)
    if hasattr(client, "reconnect_delay_set"):
        client.reconnect_delay_set(min_delay=1, max_delay=30)

    def _on_disconnect(*_args: object) -> None:
        if not owner._stopping:
            log.warning("MQTT disconnected from %s:%s", mqtt.host, mqtt.port)

    client.on_disconnect = _on_disconnect
    # Docker DNS often returns an IPv6 address that never answers. Prefer IPv4
    # and don't let one attempt block the retry loop for the OS default timeout.
    host = _ipv4_host(mqtt.host)
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(5)
    try:
        client.connect(host, mqtt.port, keepalive=30)
    finally:
        socket.setdefaulttimeout(previous)
    client.loop_start()
    return client


def _ipv4_host(host: str) -> str:
    try:
        infos = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    except socket.gaierror:
        return host
    if not infos:
        return host
    return str(infos[0][4][0])
