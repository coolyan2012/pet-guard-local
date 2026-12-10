"""Meal state machine: enter, grace, sessions, no-go, absence, midnight."""

from datetime import datetime, timedelta, timezone

from pet_guard.events import (
    EATING_SESSION,
    NO_GO_ZONE_ALERT,
    NO_PET_SEEN,
    PET_ENTERED_ZONE,
    Detection,
    ZoneEngine,
)
from pet_guard.geometry import Zone

UTC = timezone.utc
T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
ROOM = Zone("food_bowl", "bowl", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), 3.0)
CAT = Detection("cat", 0.88, (10.0, 10.0, 40.0, 40.0))
DOG = Detection("dog", 0.95, (10.0, 10.0, 40.0, 40.0))


def engine(*zones: Zone, **kwargs) -> ZoneEngine:
    if not zones:
        zones = (ROOM,)
    settings = dict(grace_seconds=1.0, no_pet_hours=0.0, anchor="bottom_center", tz=UTC)
    settings.update(kwargs)
    return ZoneEngine(list(zones), **settings)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def step(machine: ZoneEngine, dets, seconds: float, size: int = 100):
    return machine.update(dets, size, size, at(seconds))


def test_enter_fires_once_while_the_pet_stays():
    machine = engine()
    first = step(machine, [CAT], 0)
    second = step(machine, [CAT], 1)
    assert [event.type for event in first] == [PET_ENTERED_ZONE]
    assert first[0].zone == "food_bowl"
    assert first[0].species == "cat"
    assert second == []
    assert machine.pet_present is True


def test_short_visit_is_not_a_meal():
    machine = engine()
    step(machine, [CAT], 0)
    step(machine, [CAT], 1)
    events = step(machine, [], 3)
    assert events == []
    assert machine.meals_today == 0
    assert machine.last_meal_end is None


def test_long_visit_records_start_end_and_duration():
    machine = engine()
    step(machine, [CAT], 0)
    step(machine, [CAT], 4)
    assert machine.eating(at(4)) is True
    assert machine.minutes_eating_today(at(4)) == 4 / 60
    events = step(machine, [], 6)
    meals = [event for event in events if event.type == EATING_SESSION]
    assert len(meals) == 1
    meal = meals[0]
    assert meal.start == at(0)
    assert meal.end == at(4)
    assert meal.duration_seconds == 4
    assert meal.zone == "food_bowl"
    assert machine.meals_today == 1
    assert machine.seconds_eating_today == 4
    assert machine.state_dict(at(6))["last_meal"] == at(4).isoformat()
    assert machine.state_dict(at(6))["minutes_eating_today"] == round(4 / 60, 2)


def test_grace_merges_a_brief_miss_and_holds_presence():
    machine = engine(grace_seconds=1.0)
    events = []
    events += step(machine, [CAT], 0)
    events += step(machine, [CAT], 2)
    missed = step(machine, [], 2.5)
    events += missed
    assert missed == []
    assert machine.pet_present is True
    assert machine.active_zones(at(2.5)) == ["food_bowl"]
    events += step(machine, [CAT], 3.0)
    events += step(machine, [], 5.0)
    enters = [event for event in events if event.type == PET_ENTERED_ZONE]
    meals = [event for event in events if event.type == EATING_SESSION]
    assert len(enters) == 1
    assert len(meals) == 1
    assert meals[0].duration_seconds == 3.0


def test_a_gap_longer_than_grace_splits_the_session():
    machine = engine()
    step(machine, [CAT], 0)
    step(machine, [CAT], 4)
    left = step(machine, [], 6)
    assert [event.type for event in left] == [EATING_SESSION]
    entered = step(machine, [CAT], 6.5)
    assert [event.type for event in entered] == [PET_ENTERED_ZONE]
    step(machine, [CAT], 10)
    second = step(machine, [], 12)
    assert [event.type for event in second] == [EATING_SESSION]
    assert machine.meals_today == 2
    assert machine.seconds_eating_today == 4 + (10 - 6.5)


def test_no_go_alerts_on_each_entry_and_never_counts_as_a_meal():
    sofa = Zone("sofa", "no_go", ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)))
    machine = engine(sofa, grace_seconds=0.5)
    inside = Detection("dog", 0.7, (10.0, 10.0, 20.0, 20.0))
    outside = Detection("dog", 0.7, (70.0, 70.0, 90.0, 90.0))
    first = step(machine, [inside], 0)
    assert [event.type for event in first] == [PET_ENTERED_ZONE, NO_GO_ZONE_ALERT]
    assert step(machine, [inside], 2) == []
    assert step(machine, [outside], 4) == []
    assert machine.meals_today == 0
    again = step(machine, [inside], 5)
    assert [event.type for event in again] == [PET_ENTERED_ZONE, NO_GO_ZONE_ALERT]


def test_highest_confidence_species_wins_and_people_are_ignored():
    machine = engine()
    person = Detection("person", 0.99, CAT.xyxy)
    assert step(machine, [person], 0) == []
    assert machine.pet_present is False
    weak_cat = Detection("cat", 0.4, CAT.xyxy)
    events = step(machine, [weak_cat, DOG], 1)
    assert events[0].species == "dog"
    assert events[0].confidence == 0.95


def test_presence_drops_after_grace_when_the_pet_is_still_unseen():
    machine = engine(grace_seconds=1.0)
    step(machine, [CAT], 0)
    step(machine, [], 0.5)
    assert machine.pet_present is True
    step(machine, [], 1.5)
    assert machine.pet_present is False


def test_no_pet_alert_fires_once_then_resets_after_a_sighting():
    machine = engine(no_pet_hours=1 / 60, grace_seconds=0.0)
    assert step(machine, [], 0) == []
    assert step(machine, [], 30) == []
    first = step(machine, [], 61)
    assert [event.type for event in first] == [NO_PET_SEEN]
    assert first[0].duration_seconds >= 60
    assert step(machine, [], 120) == []
    step(machine, [CAT], 121)
    assert machine.no_pet_alerted is False
    second = step(machine, [], 200)
    assert [event.type for event in second] == [NO_PET_SEEN]


def test_no_pet_alert_can_be_disabled():
    machine = engine(no_pet_hours=0)
    assert step(machine, [], 0) == []
    assert step(machine, [], 100000) == []


def test_two_meals_sum_and_the_counter_resets_at_midnight():
    machine = engine()
    step(machine, [CAT], 0)
    step(machine, [CAT], 4)
    step(machine, [], 6)
    step(machine, [CAT], 10)
    step(machine, [CAT], 16)
    step(machine, [], 18)
    assert machine.meals_today == 2
    assert machine.seconds_eating_today == 4 + 6
    next_day = step(machine, [], 24 * 3600)
    assert next_day == []
    assert machine.meals_today == 0
    assert machine.seconds_eating_today == 0
    assert machine.last_meal_end is not None


def test_session_crossing_midnight_counts_only_the_new_day():
    bowl = Zone("food_bowl", "bowl", ROOM.polygon, eating_seconds=60)
    machine = engine(bowl, grace_seconds=1.0)
    start = datetime(2026, 12, 10, 23, 50, tzinfo=UTC)
    machine.update([CAT], 100, 100, start)
    later = datetime(2026, 12, 11, 0, 10, tzinfo=UTC)
    machine.update([CAT], 100, 100, later)
    assert machine.meals_today == 0
    assert machine.minutes_eating_today(later) == 10
    end = datetime(2026, 12, 11, 0, 12, tzinfo=UTC)
    events = machine.update([], 100, 100, end)
    meal = events[0]
    assert meal.type == EATING_SESSION
    assert meal.duration_seconds == 20 * 60
    assert machine.meals_today == 1
    assert machine.seconds_eating_today == 10 * 60
    assert machine.last_meal_end == later


def test_timezone_changes_which_day_a_meal_belongs_to():
    from zoneinfo import ZoneInfo

    machine = engine(tz=ZoneInfo("America/Los_Angeles"))
    # 07:00 UTC is 23:00 PST the previous evening.
    evening = datetime(2026, 12, 10, 7, 0, tzinfo=UTC)
    machine.update([CAT], 100, 100, evening)
    machine.update([CAT], 100, 100, evening + timedelta(seconds=4))
    machine.update([], 100, 100, evening + timedelta(seconds=6))
    assert machine.meals_today == 1
    assert machine.last_meal_end == evening + timedelta(seconds=4)
    # 08:30 UTC is 00:30 PST the next calendar day.
    morning = datetime(2026, 12, 10, 8, 30, tzinfo=UTC)
    machine.update([], 100, 100, morning)
    assert machine.meals_today == 0
    assert machine.last_meal_end == evening + timedelta(seconds=4)


def test_close_flushes_an_open_meal_at_end_of_stream():
    machine = engine()
    step(machine, [CAT], 0)
    step(machine, [CAT], 5)
    events = machine.close(at(5))
    assert len(events) == 1
    assert events[0].type == EATING_SESSION
    assert events[0].duration_seconds == 5
    assert machine.pet_present is False


def test_close_does_not_invent_a_meal_for_a_short_visit():
    machine = engine()
    step(machine, [CAT], 0)
    assert machine.close(at(1)) == []
    assert machine.meals_today == 0


def test_event_json_has_the_meal_fields():
    machine = engine()
    step(machine, [CAT], 0)
    step(machine, [CAT], 4)
    meal = step(machine, [], 6)[0]
    payload = meal.to_dict()
    assert payload["type"] == EATING_SESSION
    assert payload["start"] == at(0).isoformat()
    assert payload["end"] == at(4).isoformat()
    assert payload["duration_seconds"] == 4.0
    assert payload["zone"] == "food_bowl"
