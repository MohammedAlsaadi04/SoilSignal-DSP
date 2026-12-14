"""Discrete teaching replays. All events and telemetry provenance are explicit fixtures."""

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import isfinite

from soilsignal.irrigation_replay import eligible_reading, replay_zone_decisions
from soilsignal.runs import read_profile
from soilsignal.testing_lab import PROFILE, replay_availability

PRIMARY = {
    "telemetry": "Missing telemetry",
    "command": "Irrigation needed, but no command recorded",
    "response": "Command issued, response unconfirmed",
}

# These are invented probe-scale values and log intervals for the exercise.
# Nothing here establishes calibrated crop limits or actuates a controller.
FIXTURE = {
    "threshold": 25,
    "consecutive": 2,
    "command_delay_minutes": 15,
    "minimum_rise": 4,
    "minimum_eligible": 3,
    "maximum_eligible_gap_minutes": 15,
    "minimum_sustained_minutes": 10,
}
ORIGIN = datetime(2025, 1, 1, tzinfo=timezone.utc)
ZONE_SENSORS = {"Zone 1": "SUT00001", "Zone 2": "SUT00002"}
RESPONSE_MINUTES = (10, 20, 30, 40, 50, 60)
RESPONSE_FIXTURES = {
    "low": ((19, 20, 19, 20, 21, 20), None),
    "zero": ((19, 20, 19, 20, 21, 20), (0, 0, 0, 0, 0, 0)),
    "normal": ((22, 26, 28, 28, 27, 29), (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)),
    "missing": ((-20, None, -20, None, None, None), None),
}


@lru_cache(maxsize=1)
def replay_profile():
    return read_profile(PROFILE)


def eligible(value):
    return eligible_reading(value, replay_profile())


def needed_at(samples, zone, threshold, consecutive):
    zoned = ((ORIGIN + timedelta(minutes=minute), value)
             for minute, sample_zone, value in samples if sample_zone == zone)
    decisions = replay_zone_decisions(
        zoned, sensor=ZONE_SENSORS[zone], profile=replay_profile(),
        threshold=threshold, consecutive=consecutive,
    )
    request = next((item for item in decisions if item["expected_request"]), None)
    if request is None:
        return None
    return (datetime.fromisoformat(request["sample_utc"]) - ORIGIN).total_seconds() / 60


def command_status(needed, deadline, sensor, coverage, commands):
    if needed is None:
        return "No irrigation need detected"
    if any(zone == sensor and needed <= time <= deadline for time, zone in commands):
        return "Irrigation command recorded"
    if coverage and coverage[0] <= needed and coverage[1] >= deadline:
        return "Irrigation needed; no command recorded"
    return "Cannot verify whether an irrigation command was issued"


def response_status(baseline, readings, window, *, settings=FIXTURE):
    """Verify coverage and a sustained rise on the fixed observation clock."""
    if not eligible(baseline):
        return "Cannot evaluate the response"
    usable_times = []
    prior = 0
    rising_since = None
    sustained = False
    gap = settings["maximum_eligible_gap_minutes"]
    for minute, value in readings:
        if not 0 < minute <= window:
            continue
        if minute <= prior:
            rising_since = None
            continue
        if minute - prior > gap:
            rising_since = None
        prior = minute
        if not eligible(value):
            rising_since = None
            continue
        usable_times.append(minute)
        if value - baseline < settings["minimum_rise"]:
            rising_since = None
            continue
        if rising_since is None:
            rising_since = minute
        sustained |= minute - rising_since >= settings["minimum_sustained_minutes"]
    edges = [0, *usable_times, window]
    if (len(usable_times) < settings["minimum_eligible"]
            or any(right - left > gap for left, right in zip(edges, edges[1:]))):
        return "Cannot evaluate the response"
    return "No response alert" if sustained else "Irrigation response unconfirmed"


def flow_status(covered, volume):
    if not covered or volume is None or not isfinite(volume) or volume < 0:
        return "No flow evidence"
    return "No flow recorded" if volume == 0 else "Flow recorded"


def evaluate(scenario, option, extra=None):
    if scenario == "telemetry":
        timeout = {"2": 120, "3": 180}[option]
        samples = [(0, 38), (40, 38), (85, -20), (260, 39)]
        events = replay_availability([
            (str(minute), ORIGIN + timedelta(minutes=minute), eligible(value))
            for minute, value in samples
        ], timeout * 60)
        stale = next(event for event in events if event["reason"] == "STALE")
        stale_seconds = int((datetime.fromisoformat(stale["issue_utc"]) - ORIGIN).total_seconds())
        return {"message": "Stale alert during the silence", "samples": samples,
                "stale_seconds": stale_seconds, "timeout": timeout,
                "invalid_arrivals": sum(event["reason"] == "PACKET_UNUSABLE" for event in events),
                "recovered": any(event["reason"] == "RECOVERED" for event in events)}
    if scenario == "command":
        coverage, commands = {"covered": ((0, 80), []), "unknown": (None, []),
                              "timely": ((0, 80), [(55, "Zone 1")])}[option]
        samples = [(0, "Zone 1", 19), (10, "Zone 2", 19), (10, "Zone 1", -20),
                   (20, "Zone 1", -20), (30, "Zone 2", 19),
                   (40, "Zone 1", 19), (50, "Zone 1", 18)]
        needed = needed_at(samples, "Zone 1", FIXTURE["threshold"], FIXTURE["consecutive"])
        deadline = needed + FIXTURE["command_delay_minutes"] if needed is not None else None
        result = command_status(needed, deadline, "Zone 1", coverage, commands)
        return {"message": result, "samples": [(minute, value) for minute, zone, value in samples if zone == "Zone 1"],
                "threshold": FIXTURE["threshold"], "consecutive": FIXTURE["consecutive"],
                "needed": needed, "deadline": deadline,
                "alert_zone": "Zone 1" if result == "Irrigation needed; no command recorded" else None,
                "coverage": coverage, "commands": commands}
    if scenario == "response":
        minutes = {"30": 30, "60": 60}[extra]
        readings, meter = RESPONSE_FIXTURES[option]
        samples = [(minute, value) for minute, value in zip(RESPONSE_MINUTES, readings, strict=True)
                   if minute <= minutes]
        # Meter entries are totals for each fixed 10-minute interval.
        volume = sum(value for minute, value in zip(RESPONSE_MINUTES, meter, strict=True)
                     if minute <= minutes) if meter is not None else None
        return {"message": response_status(18, samples, minutes),
                "flow": flow_status(meter is not None, volume), "volume": volume,
                "samples": [(0, 18), *samples], "window": minutes,
                "rise": FIXTURE["minimum_rise"], "sustain": FIXTURE["minimum_sustained_minutes"],
                "minimum_eligible": FIXTURE["minimum_eligible"],
                "maximum_gap": FIXTURE["maximum_eligible_gap_minutes"]}
    raise KeyError(scenario)

