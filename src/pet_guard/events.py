"""Zone occupancy state machine.

The caller supplies timestamps. A video file can therefore run faster than
wall-clock time, and tests can step the clock without sleeping.

A bowl visit becomes an ``eating_session`` only when the pet has stayed for
at least ``eating_seconds``. Brief detection dropouts shorter than
``grace_seconds`` do not split a visit. ``meals_today`` and
``minutes_eating_today`` reset at local midnight. A session that crosses
midnight is counted on the day it ends, and only the portion after midnight
is added to that day's minutes. The JSONL record still carries the full
``duration_seconds``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, tzinfo
from typing import Iterable
from zoneinfo import ZoneInfo

from pet_guard.geometry import Zone, zones_containing

PET_ENTERED_ZONE = "pet_entered_zone"
EATING_SESSION = "eating_session"
NO_GO_ZONE_ALERT = "no_go_zone_alert"
NO_PET_SEEN = "no_pet_seen_for_X_hours"

PET_CLASSES = frozenset({"cat", "dog"})
_EVENT_TYPES = frozenset(
    {PET_ENTERED_ZONE, EATING_SESSION, NO_GO_ZONE_ALERT, NO_PET_SEEN}
)


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class Event:
    type: str
    ts: datetime
    zone: str | None = None
    species: str | None = None
    confidence: float | None = None
    start: datetime | None = None
    end: datetime | None = None
    duration_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.type not in _EVENT_TYPES:
            raise ValueError(f"unknown event type {self.type!r}")

    def to_dict(self) -> dict:
        payload: dict = {"ts": self.ts.isoformat(), "type": self.type}
        if self.zone is not None:
            payload["zone"] = self.zone
        if self.species is not None:
            payload["species"] = self.species
        if self.confidence is not None:
            payload["confidence"] = round(float(self.confidence), 4)
        if self.start is not None:
            payload["start"] = self.start.isoformat()
        if self.end is not None:
            payload["end"] = self.end.isoformat()
        if self.duration_seconds is not None:
            payload["duration_seconds"] = round(float(self.duration_seconds), 3)
        return payload


@dataclass
class _Visit:
    occupied: bool = False
    enter_ts: datetime | None = None
    last_inside_ts: datetime | None = None
    species: str | None = None
    confidence: float | None = None


def resolve_timezone(name: str) -> tzinfo:
    if name in {"", "local"}:
        current = datetime.now().astimezone().tzinfo
        if current is None:
            from datetime import timezone

            return timezone.utc
        return current
    return ZoneInfo(name)


@dataclass
class ZoneEngine:
    zones: list[Zone]
    no_pet_hours: float = 8.0
    grace_seconds: float = 1.0
    anchor: str = "bottom_center"
    tz: tzinfo | None = None
    _visits: dict[str, _Visit] = field(init=False)
    _started_at: datetime | None = field(default=None, init=False)
    last_pet_seen: datetime | None = field(default=None, init=False)
    no_pet_alerted: bool = field(default=False, init=False)
    pet_present: bool = field(default=False, init=False)
    meals_today: int = field(default=0, init=False)
    seconds_eating_today: float = field(default=0.0, init=False)
    last_meal_end: datetime | None = field(default=None, init=False)
    _day: object | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        from datetime import timezone

        if self.tz is None:
            self.tz = timezone.utc
        names = [zone.name for zone in self.zones]
        if len(names) != len(set(names)):
            raise ValueError("zone names must be unique")
        for zone in self.zones:
            if zone.kind not in {"bowl", "no_go"}:
                raise ValueError(f"zone {zone.name!r} has unknown kind {zone.kind!r}")
        self._visits = {zone.name: _Visit() for zone in self.zones}

    def update(
        self,
        detections: Iterable[Detection],
        width: int,
        height: int,
        now: datetime,
    ) -> list[Event]:
        now = self._aware(now)
        self._roll_day(now)
        if self._started_at is None:
            self._started_at = now

        pets = [det for det in detections if det.class_name in PET_CLASSES]
        events: list[Event] = []

        if pets:
            self.last_pet_seen = now
            self.no_pet_alerted = False
            self.pet_present = True
        else:
            held = (
                self.last_pet_seen is not None
                and (now - self.last_pet_seen).total_seconds() <= self.grace_seconds
            )
            self.pet_present = held
            if not held:
                self._maybe_no_pet(now, events)

        hits = self._best_hits(pets, width, height)
        for zone in self.zones:
            visit = self._visits[zone.name]
            hit = hits.get(zone.name)
            if hit is not None:
                species, confidence = hit
                if not visit.occupied:
                    events.append(
                        Event(
                            type=PET_ENTERED_ZONE,
                            ts=now,
                            zone=zone.name,
                            species=species,
                            confidence=confidence,
                        )
                    )
                    if zone.kind == "no_go":
                        events.append(
                            Event(
                                type=NO_GO_ZONE_ALERT,
                                ts=now,
                                zone=zone.name,
                                species=species,
                                confidence=confidence,
                            )
                        )
                    visit.enter_ts = now
                visit.occupied = True
                visit.last_inside_ts = now
                visit.species = species
                visit.confidence = confidence
            elif visit.occupied and visit.last_inside_ts is not None:
                gap = (now - visit.last_inside_ts).total_seconds()
                if gap > self.grace_seconds:
                    self._end_visit(zone, visit, now, events)
        return events

    def close(self, now: datetime) -> list[Event]:
        """Finish open visits when the stream or process stops."""
        now = self._aware(now)
        self._roll_day(now)
        events: list[Event] = []
        for zone in self.zones:
            visit = self._visits[zone.name]
            if visit.occupied:
                self._end_visit(zone, visit, now, events)
        self.pet_present = False
        return events

    def active_zones(self, now: datetime) -> list[str]:
        now = self._aware(now)
        names: list[str] = []
        for zone in self.zones:
            if self._effectively_inside(self._visits[zone.name], now):
                names.append(zone.name)
        return names

    def eating(self, now: datetime) -> bool:
        now = self._aware(now)
        for zone in self.zones:
            if zone.kind != "bowl":
                continue
            visit = self._visits[zone.name]
            if not self._confirmed_open(visit, zone, now):
                continue
            return True
        return False

    def minutes_eating_today(self, now: datetime) -> float:
        now = self._aware(now)
        total = self.seconds_eating_today
        day_start = self._day_start(now)
        for zone in self.zones:
            if zone.kind != "bowl":
                continue
            visit = self._visits[zone.name]
            if not self._confirmed_open(visit, zone, now):
                continue
            assert visit.enter_ts is not None and visit.last_inside_ts is not None
            seg_start = max(visit.enter_ts, day_start)
            total += max(0.0, (visit.last_inside_ts - seg_start).total_seconds())
        return total / 60.0

    def state_dict(self, now: datetime) -> dict:
        now = self._aware(now)
        last_meal = self.last_meal_end.isoformat() if self.last_meal_end else "unknown"
        return {
            "pet_present": "ON" if self.pet_present else "OFF",
            "eating": "ON" if self.eating(now) else "OFF",
            "active_zones": self.active_zones(now),
            "last_meal": last_meal,
            "meals_today": self.meals_today,
            "minutes_eating_today": round(self.minutes_eating_today(now), 2),
        }

    def _confirmed_open(self, visit: _Visit, zone: Zone, now: datetime) -> bool:
        if not self._effectively_inside(visit, now):
            return False
        if visit.enter_ts is None or visit.last_inside_ts is None:
            return False
        held = (visit.last_inside_ts - visit.enter_ts).total_seconds()
        return held + 1e-9 >= zone.eating_seconds

    def _best_hits(
        self,
        pets: list[Detection],
        width: int,
        height: int,
    ) -> dict[str, tuple[str, float]]:
        best: dict[str, tuple[str, float]] = {}
        for det in pets:
            for zone in zones_containing(det.xyxy, self.zones, width, height, self.anchor):
                current = best.get(zone.name)
                if current is None or det.confidence > current[1]:
                    best[zone.name] = (det.class_name, float(det.confidence))
        return best

    def _effectively_inside(self, visit: _Visit, now: datetime) -> bool:
        if not visit.occupied or visit.last_inside_ts is None:
            return False
        return (now - visit.last_inside_ts).total_seconds() <= self.grace_seconds

    def _end_visit(
        self,
        zone: Zone,
        visit: _Visit,
        now: datetime,
        events: list[Event],
    ) -> None:
        enter = visit.enter_ts
        end = visit.last_inside_ts
        species = visit.species
        confidence = visit.confidence
        visit.occupied = False
        visit.enter_ts = None
        visit.last_inside_ts = None
        visit.species = None
        visit.confidence = None
        if zone.kind != "bowl" or enter is None or end is None:
            return
        duration = (end - enter).total_seconds()
        if duration + 1e-9 < zone.eating_seconds:
            return
        events.append(
            Event(
                type=EATING_SESSION,
                ts=now,
                zone=zone.name,
                species=species,
                confidence=confidence,
                start=enter,
                end=end,
                duration_seconds=duration,
            )
        )
        day_start = self._day_start(now)
        portion = max(0.0, (end - max(enter, day_start)).total_seconds())
        # Count the meal on the day the pet actually left the bowl.
        if end.astimezone(self.tz).date() == now.astimezone(self.tz).date():
            self.seconds_eating_today += portion
            self.meals_today += 1
        self.last_meal_end = end

    def _maybe_no_pet(self, now: datetime, events: list[Event]) -> None:
        if self.no_pet_hours <= 0 or self.no_pet_alerted:
            return
        ref = self.last_pet_seen if self.last_pet_seen is not None else self._started_at
        if ref is None:
            return
        elapsed = (now - ref).total_seconds()
        limit = self.no_pet_hours * 3600.0
        if elapsed + 1e-9 >= limit:
            events.append(
                Event(
                    type=NO_PET_SEEN,
                    ts=now,
                    duration_seconds=elapsed,
                )
            )
            self.no_pet_alerted = True

    def _roll_day(self, now: datetime) -> None:
        day = now.astimezone(self.tz).date()
        if self._day is None:
            self._day = day
            return
        if day != self._day:
            self.meals_today = 0
            self.seconds_eating_today = 0.0
            self._day = day

    def _day_start(self, now: datetime) -> datetime:
        local = now.astimezone(self.tz)
        assert self.tz is not None
        start = datetime.combine(local.date(), time.min, tzinfo=self.tz)
        return start.astimezone(now.tzinfo)

    def _aware(self, now: datetime) -> datetime:
        assert self.tz is not None
        if now.tzinfo is None:
            return now.replace(tzinfo=self.tz)
        return now.astimezone(self.tz)
