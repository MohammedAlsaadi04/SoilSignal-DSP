import json
from pathlib import Path

import pandas as pd
import pytest

from soilsignal.qc.engine import analyze

PROJECT = Path(__file__).resolve().parents[1]
DEMO_UNIT = "% (synthetic fixture scale)"


def profile(name="demo"):
    return json.loads(
        (PROJECT / "config" / f"qc_{name}.json").read_text(encoding="utf-8")
    )


def canonical(values, *, seconds=None, series="demo-1", unit=DEMO_UNIT):
    if seconds is None:
        seconds = range(0, 600 * len(values), 600)
    offsets = pd.to_timedelta(
        [float("nan") if value is None else value for value in seconds], unit="s"
    )
    times = pd.Timestamp("2026-01-01T00:00:00Z") + offsets
    return pd.DataFrame(
        {
            "observation_id": [f"{series}-{index}" for index in range(len(values))],
            "series_id": series,
            "timestamp_original": [
                "" if pd.isna(value) else value.isoformat() for value in times
            ],
            "timestamp_utc": times,
            "raw_value": values,
            "value": values,
            "unit": unit,
            "source_file": "observations.csv",
            "source_row": range(2, len(values) + 2),
            "sample_origin": "synthetic",
        }
    )


def test_characterize_greedy_flatline_and_masked_infinity():
    # Frozen detector behavior. The overlapping last 12 values span 0.04.
    frame = canonical([30, 30.04] + [30.08] * 11)
    _, flags = analyze(frame, profile())
    assert "FLATLINE" not in flags.reason_code.tolist()
    source = canonical([float("nan")]).assign(raw_value="inf")
    _, flags = analyze(source, profile())
    assert "VALUE_MALFORMED" in flags.reason_code.tolist()


def test_hampel_uses_only_preceding_values_and_enforces_zero_mad_floor():
    source = canonical([30] * 5 + [35, 36, 30])
    result, flags = analyze(source, profile())
    spikes = flags.loc[flags.reason_code.eq("SPIKE_HAMPEL")]
    assert spikes.observation_id.tolist() == [source.observation_id.iloc[6]]
    assert spikes.iloc[0].evidence["mad"] == 0
    assert spikes.iloc[0].evidence["threshold"] == 5
    assert result.hampel_evaluated.tolist() == [False] * 5 + [True] * 3
    assert result.status.iloc[6] == "SUSPECT"


def test_flatline_uses_elapsed_duration_and_total_spread_with_delayed_alert():
    creeping = canonical([30 + 0.04 * index for index in range(13)])
    _, creep_flags = analyze(creeping, profile())
    assert "FLATLINE" not in creep_flags.reason_code.to_list()

    plateau = canonical([30] * 13)
    result, flags = analyze(plateau, profile())
    flat = flags.loc[flags.reason_code.eq("FLATLINE")]
    assert flat.observation_id.tolist() == plateau.observation_id.tolist()
    assert flat.start_utc.eq(plateau.timestamp_utc.iloc[0]).all()
    assert flat.end_utc.eq(plateau.timestamp_utc.iloc[-1]).all()
    assert flat.alert_at_utc.eq(plateau.timestamp_utc.iloc[11]).all()
    assert result.status.eq("SUSPECT").all()

    compressed = canonical([30] * 12, seconds=range(0, 1200, 100))
    _, short_flags = analyze(compressed, profile())
    assert "FLATLINE" not in short_flags.reason_code.to_list()


def test_step_reports_normalized_rate_only_after_confirmation():
    source = canonical([30, 45, 30, 30, 46, 46.5, 46])
    _, flags = analyze(source, profile())
    steps = flags.loc[flags.reason_code.eq("STEP_RATE")]
    assert steps.observation_id.tolist() == [source.observation_id.iloc[4]]
    assert steps.iloc[0].evidence["rate_per_hour"] == pytest.approx(96)
    assert steps.iloc[0].alert_at_utc == source.timestamp_utc.iloc[6]


def test_gap_splits_history_and_preserves_auditable_interval():
    source = canonical(
        [30] * 5 + [70, 30], seconds=[0, 600, 1200, 1800, 2400, 5000, 5600]
    )
    result, flags = analyze(source, profile())
    gaps = flags.loc[flags.reason_code.eq("GAP")]
    assert len(gaps) == 1
    gap = gaps.iloc[0]
    assert gap.start_utc == source.timestamp_utc.iloc[4]
    assert gap.end_utc == gap.alert_at_utc == source.timestamp_utc.iloc[5]
    assert gap.evidence["elapsed_seconds"] == 2600
    assert result.segment_id.nunique() == 2
    assert result.status.iloc[5] == "NEEDS_REVIEW"
    assert not result.hampel_evaluated.any()


def test_structural_flags_preserve_rows_and_apply_status_precedence():
    source = canonical(
        [30, "invalid", 31, 32, 110, float("inf"), None],
        seconds=[0, 600, 600, 1200, 1800, 2400, None],
    )
    source.loc[3, "sample_origin"] = "carried_forward"
    source.loc[5, "unit"] = "m³/m³"
    source.index = [2, 2, 5, 7, 9, 10, 11]
    structural = profile()
    for name in ("hampel", "flatline", "step"):
        structural.pop(name)
    result, flags = analyze(source, structural)
    assert result.index.tolist() == source.index.tolist()
    assert result.observation_id.tolist() == source.observation_id.tolist()
    assert result.raw_value.tolist() == source.raw_value.tolist()
    assert result.status.tolist() == [
        "GOOD",
        "INVALID",
        "NEEDS_REVIEW",
        "NEEDS_REVIEW",
        "INVALID",
        "INVALID",
        "INVALID",
    ]
    assert result.reason_codes.iloc[1] == ("VALUE_MALFORMED", "DUPLICATE_TIMESTAMP")
    assert result.reason_codes.iloc[5] == ("VALUE_NONFINITE", "CHANNEL_UNIT_MISMATCH")
    assert result.reason_codes.iloc[6] == ("VALUE_MISSING", "TIMESTAMP_UNRESOLVED")
    assert result.qc_eligible.tolist() == [True] + [False] * 6
    duplicate_flags = flags.loc[flags.reason_code.eq("DUPLICATE_TIMESTAMP")]
    assert (
        duplicate_flags.observation_id.tolist()
        == source.observation_id.iloc[1:3].tolist()
    )
    assert result.profile_sha256.nunique() == flags.profile_sha256.nunique() == 1


def test_field_accepts_published_order_and_checks_documented_relative_scale():
    source = canonical(
        [30, 717, 30, 30],
        seconds=[3300, 1200, 600, 0],
        series="SUT00001",
        unit="relative %",
    )
    source["sample_origin"] = "native"
    result, flags = analyze(source, profile("mendeley_v2"))
    assert "TIMESTAMP_ORDER" not in flags.reason_code.to_list()
    assert result.reason_codes.tolist() == [
        ("GAP",),
        ("RANGE_DOCUMENTED",),
        ("INSUFFICIENT_SIGNAL_COVERAGE",),
        ("INSUFFICIENT_SIGNAL_COVERAGE",),
    ]
    assert result.status.tolist() == [
        "NEEDS_REVIEW",
        "SUSPECT",
        "NEEDS_REVIEW",
        "NEEDS_REVIEW",
    ]
    assert result.qc_eligible.tolist() == [True, False, True, True]


def test_field_irregular_series_leaves_gap_unevaluated_with_continuity_cap():
    source = canonical(
        [32, 30, 30], seconds=[15000, 600, 0], series="SUT00006", unit="relative %"
    )
    result, flags = analyze(source, profile("mendeley_v2"))
    assert "GAP" not in flags.reason_code.to_list()
    assert not result.gap_evaluated.any()
    assert result.segment_id.nunique() == 2


def test_unresolved_timestamp_resets_history_within_its_own_series():
    first = canonical(
        [30, 30, 999, 30, 30], seconds=[0, 600, None, 1200, 1800], series="a"
    )
    second = canonical([30, 30, 30], series="b")
    result, flags = analyze(pd.concat([first, second]), profile())
    assert result.loc[result.series_id.eq("a"), "segment_id"].nunique() == 2
    assert result.loc[result.series_id.eq("b"), "segment_id"].nunique() == 1
    assert "TIMESTAMP_UNRESOLVED" in flags.reason_code.to_list()
    assert "DUPLICATE_TIMESTAMP" not in flags.reason_code.to_list()


def test_naive_canonical_time_is_not_assumed_to_be_utc():
    source = canonical([30])
    source["timestamp_utc"] = ["2026-01-01 00:00:00"]
    result, flags = analyze(source, profile())
    assert pd.isna(result.timestamp_utc.iloc[0])
    assert flags.reason_code.tolist() == ["TIMESTAMP_UNRESOLVED"]


def test_insufficient_temporal_support_requires_review_only_when_checks_are_enabled():
    source = canonical([30, 30, 30])
    settings = profile()
    result, flags = analyze(source, settings)
    assert result.status.eq("NEEDS_REVIEW").all()
    assert flags.reason_code.eq("INSUFFICIENT_SIGNAL_COVERAGE").all()
    assert flags.iloc[0].evidence["configured_checks"] == ["hampel", "flatline", "step"]
    for name in ("hampel", "flatline", "step"):
        settings.pop(name)
    structural, structural_flags = analyze(source, settings)
    assert structural.status.eq("GOOD").all()
    assert structural_flags.empty
