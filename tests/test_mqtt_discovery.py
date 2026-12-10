"""Home Assistant discovery payloads and the publisher's retain flags."""

import json
import socket

from pet_guard import __version__
from pet_guard.config import MqttConfig
from pet_guard.mqtt_io import (
    PAYLOAD_OFF,
    PAYLOAD_OFFLINE,
    PAYLOAD_ON,
    PAYLOAD_ONLINE,
    MqttPublisher,
    discovery_messages,
    will_message,
)


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def publish(self, topic, payload, qos=0, retain=False, **_kwargs):
        self.calls.append((topic, payload, qos, retain))


def _settings() -> MqttConfig:
    return MqttConfig(
        username="pet-user",
        password="s3cret-password",
        client_id="pet-guard-local",
        topic_prefix="petguard",
        discovery_prefix="homeassistant",
    )


def test_discovery_topics_and_required_entities():
    messages = discovery_messages(_settings())
    topics = [topic for topic, _payload in messages]
    assert topics == [
        "homeassistant/binary_sensor/pet-guard-local/pet_present/config",
        "homeassistant/sensor/pet-guard-local/last_meal/config",
        "homeassistant/sensor/pet-guard-local/meals_today/config",
        "homeassistant/sensor/pet-guard-local/minutes_eating_today/config",
    ]
    by_topic = dict(messages)
    present = by_topic[topics[0]]
    assert present["device_class"] == "occupancy"
    assert present["payload_on"] == PAYLOAD_ON
    assert present["payload_off"] == PAYLOAD_OFF
    assert present["value_template"] == "{{ value_json.pet_present }}"
    assert present["unique_id"] == "pet-guard-local_pet_present"
    assert present["object_id"] == "pet_guard_pet_present"
    assert present["state_topic"] == "petguard/state"
    assert present["availability_topic"] == "petguard/availability"
    assert present["payload_available"] == PAYLOAD_ONLINE
    assert present["payload_not_available"] == PAYLOAD_OFFLINE
    assert present["device"]["identifiers"] == ["pet-guard-local"]
    assert present["device"]["sw_version"] == __version__

    last_meal = by_topic[topics[1]]
    assert last_meal["device_class"] == "timestamp"
    assert last_meal["value_template"] == "{{ value_json.last_meal }}"

    meals = by_topic[topics[2]]
    assert meals["unit_of_measurement"] == "meals"
    assert meals["state_class"] == "measurement"
    assert "device_class" not in meals

    minutes = by_topic[topics[3]]
    assert minutes["unit_of_measurement"] == "min"
    assert minutes["value_template"] == "{{ value_json.minutes_eating_today }}"
    # duration device_class would treat the number as seconds
    assert minutes.get("device_class") != "duration"


def test_templates_point_at_state_keys():
    state_keys = {
        "pet_present",
        "last_meal",
        "meals_today",
        "minutes_eating_today",
    }
    for _topic, payload in discovery_messages(_settings()):
        template = payload["value_template"]
        key = template.split("value_json.", 1)[1].split(" ", 1)[0].strip(" }")
        assert key in state_keys


def test_discovery_does_not_contain_broker_secrets():
    blob = json.dumps([payload for _topic, payload in discovery_messages(_settings())])
    assert "s3cret-password" not in blob
    assert "pet-user" not in blob


def test_will_marks_the_device_offline():
    topic, payload, qos, retain = will_message(_settings())
    assert topic == "petguard/availability"
    assert payload == PAYLOAD_OFFLINE
    assert qos == 1
    assert retain is True


def test_broker_host_prefers_ipv4(monkeypatch):
    from pet_guard import mqtt_io

    def fake_getaddrinfo(host, _port, family, _socktype):
        assert host == "mosquitto"
        assert family == socket.AF_INET
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.16.0.2", 0))]

    monkeypatch.setattr(mqtt_io.socket, "getaddrinfo", fake_getaddrinfo)
    assert mqtt_io._ipv4_host("mosquitto") == "172.16.0.2"


def test_publisher_retains_discovery_and_state_but_not_events():
    client = _FakeClient()
    publisher = MqttPublisher(_settings(), client=client)
    assert publisher.start() is True
    config_calls = [call for call in client.calls if call[0].endswith("/config")]
    assert len(config_calls) == 4
    assert all(call[2] == 1 and call[3] is True for call in config_calls)
    online = [call for call in client.calls if call[0] == "petguard/availability"]
    assert online[-1][1] == PAYLOAD_ONLINE
    assert online[-1][3] is True

    publisher.publish_state({"pet_present": "ON", "meals_today": 1})
    state = client.calls[-1]
    assert state[0] == "petguard/state"
    assert json.loads(state[1])["meals_today"] == 1
    assert state[2] == 1 and state[3] is True

    publisher.publish_event({"type": "no_go_zone_alert", "zone": "sofa"})
    event = client.calls[-1]
    assert event[0] == "petguard/event"
    assert event[3] is False

    publisher.stop()
    assert client.calls[-1][1] == PAYLOAD_OFFLINE
    assert publisher.connected is False
