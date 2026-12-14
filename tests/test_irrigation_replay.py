from datetime import UTC, datetime, timedelta

import pytest

from soilsignal.irrigation_replay import replay_decisions
from soilsignal.testing_lab import PROFILE
from soilsignal.runs import read_profile

START = datetime(2025, 1, 1, tzinfo=UTC)


def replay(values, *, seconds=None, consecutive=2):
    if seconds is None:
        seconds = range(0, 600 * len(values), 600)
    samples = ((START + timedelta(seconds=offset), value)
               for offset, value in zip(seconds, values))
    return list(replay_decisions(samples, profile=read_profile(PROFILE), stale_seconds=924, threshold=20, consecutive=consecutive))


def requests(records):
    return [record for record in records if record["expected_request"]]


@pytest.mark.parametrize("consecutive, value", [(1, 20), (2, 19), (3, 18)])
def test_equality_and_request_only_when_the_required_sample_arrives(consecutive, value):
    observed = replay([20, 19, 18, 17], consecutive=consecutive)
    assert [row["value"] for row in requests(observed)] == [value]
    assert [row["value"] for row in replay([20])] == [20]


def test_single_dip_and_explicit_missing_reset_consecutive_readings():
    assert not requests(replay([25, 19, 25, 20, None, 18, 25]))
    assert not requests(replay([20, float("nan"), 19]))
    assert [row["value"] for row in requests(replay([20, None, 19, 18]))] == [18]


def test_exact_stale_boundary_allows_equality_and_blocks_beyond_it():
    assert len(requests(replay([20, 19], seconds=[0, 924]))) == 1
    assert not requests(replay([20, 19], seconds=[0, 925]))
    assert [row["value"] for row in requests(replay([20, 19, 18], seconds=[0, 925, 1525]))] == [18]


def test_out_of_range_returns_reset_dry_streak():
    assert not requests(replay([19, -20, -20]))
    assert [row["value"] for row in requests(replay([19, -20, 20, 18]))] == [18]


@pytest.mark.parametrize("bad_time", [600, 300])
def test_nonincreasing_packets_cannot_count_or_lower_watermark(bad_time):
    assert [row["value"] for row in requests(
        replay([25, 20, 17, 19, 18], seconds=[0, 600, bad_time, 1200, 1800])
    )] == [18]


def test_unusable_packet_after_stale_does_not_recover():
    from soilsignal.testing_lab import replay_availability

    arrivals = [(identifier, START + timedelta(seconds=offset), usable)
                for identifier, offset, usable in [
                    ("warmup", 0, False), ("valid", 600, True),
                    ("invalid-return", 1800, False), ("valid-return", 2400, True),
                ]]
    events = replay_availability(arrivals, 924)
    assert [(event["reason"], event["observation_id"]) for event in events] == [
        ("PACKET_UNUSABLE", "warmup"), ("STALE", "valid"),
        ("PACKET_UNUSABLE", "invalid-return"), ("RECOVERED", "valid-return"),
    ]

