import numpy as np
from soilsignal.qc.hampel import hampel_flags
from soilsignal.qc.flatline import flatline_flags


def test_hampel_flags_isolated_large_spike():
    values = [30, 31, 30, 32, 31, 30, 31, 96, 30, 31, 30, 32]
    flags = hampel_flags(values, window=6, min_history=5, minimum_deviation=5)
    assert flags[7]
    assert int(flags.sum()) == 1


def test_hampel_does_not_flag_stable_values():
    values = [30, 30.2, 29.9, 30.1, 30.0, 30.2, 29.8, 30.1]
    flags = hampel_flags(values, window=5, min_history=4, minimum_deviation=5)
    assert not flags.any()


def test_flatline_flags_long_constant_run():
    values = [29, 29.5, 30, 30, 30, 30, 30, 30]
    flags = flatline_flags(values, min_run=5, tolerance=0.01)
    assert flags[2:].all()
    assert not flags[:2].any()


def test_flatline_does_not_flag_short_run():
    flags = flatline_flags([30, 30, 30, 31, 31], min_run=4, tolerance=0.01)
    assert not flags.any()


def test_gap_flags_detects_missing_interval():
    from soilsignal.qc.gaps import gap_flags
    import pandas as pd
    times = pd.to_datetime([
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:10:00Z",
        "2026-01-01T00:40:00Z",
    ])
    flags = gap_flags(times, expected_seconds=600, gap_factor=1.5)
    assert flags.tolist() == [False, False, True]
