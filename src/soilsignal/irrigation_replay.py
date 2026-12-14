"""Read-only course replay of a causal, zone-scoped request rule."""

from math import isfinite

from pandas import isna

from soilsignal.qc.availability import exceeds_gap_limit
from soilsignal.qc.engine import gap_threshold, outside_bounds

DEMO_THRESHOLD = 20
DEFAULT_CONSECUTIVE = 2
CONSECUTIVE_OPTIONS = (1, 2, 3)
DEMO_SENSOR = "SUT00001"


def eligible_reading(value, profile):
    return not isna(value) and isfinite(value) and all(
        not outside_bounds(value, profile[key])
        for key in ("hard_range", "review_range") if profile.get(key)
    )


def replay_zone_decisions(samples, *, sensor, profile, threshold, consecutive=DEFAULT_CONSECUTIVE):
    """Apply the sampling limit for the sensor that supplied the replay."""
    limit = gap_threshold(profile, sensor)
    if limit is None:
        raise ValueError(f"No replay continuity limit for {sensor}")
    return replay_decisions(
        samples, profile=profile, stale_seconds=limit, threshold=threshold, consecutive=consecutive,
    )


def replay_decisions(samples, *, profile, stale_seconds, threshold, consecutive=DEFAULT_CONSECUTIVE):
    """Emit dry readings and expected request transitions; perform no I/O."""
    if consecutive not in CONSECUTIVE_OPTIONS:
        raise ValueError("Choose one to three consecutive readings")
    run = 0
    previous_packet = None
    for timestamp, value in samples:
        if isna(timestamp) or (previous_packet is not None and timestamp <= previous_packet):
            run = 0
            continue
        if previous_packet is not None and exceeds_gap_limit(
            (timestamp - previous_packet).total_seconds(), stale_seconds
        ):
            run = 0
        previous_packet = timestamp
        if not eligible_reading(value, profile):
            run = 0
            continue
        dry = value <= threshold
        run = run + 1 if dry else 0
        if dry:
            yield {
                "sample_utc": timestamp.isoformat(),
                "value": value,
                "expected_request": run == consecutive,
            }
