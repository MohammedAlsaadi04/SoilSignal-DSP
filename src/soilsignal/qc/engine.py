"""Explainable quality checks for canonical, per-series soil observations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from .availability import exceeds_gap_limit

DETECTOR_VERSION = "1.0.0"
REQUIRED_COLUMNS = {
    "observation_id",
    "series_id",
    "timestamp_original",
    "timestamp_utc",
    "raw_value",
    "value",
    "unit",
    "source_file",
    "source_row",
    "sample_origin",
}
FLAG_COLUMNS = [
    "observation_id",
    "series_id",
    "reason_code",
    "status",
    "evidence",
    "start_utc",
    "end_utc",
    "alert_at_utc",
    "detector_version",
    "profile_version",
    "profile_sha256",
]
REASON_STATUS = {
    "SERIES_UNRESOLVED": "NEEDS_REVIEW",
    "TIMESTAMP_UNRESOLVED": "NEEDS_REVIEW",
    "TIMESTAMP_ORDER": "NEEDS_REVIEW",
    "DUPLICATE_TIMESTAMP": "NEEDS_REVIEW",
    "CHANNEL_UNIT_MISMATCH": "NEEDS_REVIEW",
    "INSUFFICIENT_SIGNAL_COVERAGE": "NEEDS_REVIEW",
    "SOURCE_DERIVED": "NEEDS_REVIEW",
    "VALUE_MISSING": "INVALID",
    "VALUE_MALFORMED": "INVALID",
    "VALUE_NONFINITE": "INVALID",
    "RANGE_HARD": "INVALID",
    "RANGE_DOCUMENTED": "SUSPECT",
    "GAP": "NEEDS_REVIEW",
    "SPIKE_HAMPEL": "SUSPECT",
    "FLATLINE": "SUSPECT",
    "STEP_RATE": "SUSPECT",
}
STATUS_RANK = {"GOOD": 0, "SUSPECT": 1, "NEEDS_REVIEW": 2, "INVALID": 3}


def _number(section, key, *, minimum=0, integer=False):
    value = section.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < minimum
        or (integer and not isinstance(value, int))
    ):
        raise ValueError(f"Invalid QC profile parameter: {key}")
    return value


def _profile_gap_seconds(profile):
    """Validate configured checks and return the continuity limit, if any."""
    for key in ("sampling", "hard_range", "review_range", "hampel", "flatline", "step"):
        if key in profile and not isinstance(profile[key], Mapping):
            raise ValueError(f"QC profile section {key} must be a mapping")
    value_checks = ("hard_range", "review_range", "hampel", "flatline", "step")
    unit = profile.get("unit")
    if any(profile.get(key) for key in value_checks) and (
        not isinstance(unit, str) or not unit.strip()
    ):
        raise ValueError("An exact channel unit is required for value checks")
    for name in ("hard_range", "review_range"):
        bounds = profile.get(name)
        if not bounds:
            continue
        low = _number(bounds, "minimum", minimum=-np.inf)
        high = _number(bounds, "maximum", minimum=-np.inf)
        basis = bounds.get("basis")
        if low >= high or not isinstance(basis, str) or not basis.strip():
            raise ValueError(
                f"{name} requires increasing limits and a documented basis"
            )
    if "analysis_continuity_seconds" in profile:
        _number(profile, "analysis_continuity_seconds", minimum=1)
    if hampel := profile.get("hampel"):
        _number(hampel, "window_seconds", minimum=1)
        _number(hampel, "min_history", minimum=2, integer=True)
        _number(hampel, "n_sigma", minimum=np.finfo(float).eps)
        _number(hampel, "minimum_deviation")
    if flatline := profile.get("flatline"):
        _number(flatline, "minimum_duration_seconds", minimum=1)
        _number(flatline, "minimum_samples", minimum=3, integer=True)
        _number(flatline, "maximum_spread")
    if step := profile.get("step"):
        _number(step, "minimum_change", minimum=np.finfo(float).eps)
        _number(step, "minimum_rate_per_hour", minimum=np.finfo(float).eps)
        _number(step, "confirmation_samples", minimum=2, integer=True)
        _number(step, "confirmation_tolerance")
    sampling = profile.get("sampling")
    if not sampling:
        return None
    limit_modes = {
        "maximum_interval_seconds",
        "maximum_intervals_by_series",
        "expected_interval_seconds",
    }
    if len(limit_modes.intersection(sampling)) != 1:
        raise ValueError(
            "Choose one sampling mode: continuity limit, per-series limits, or expected cadence"
        )
    if "expected_interval_seconds" not in sampling:
        basis = sampling.get("basis")
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError(
                "An irregular-series continuity limit requires a documented basis"
            )
        if "maximum_interval_seconds" in sampling:
            return _number(sampling, "maximum_interval_seconds", minimum=1)
        limits = sampling["maximum_intervals_by_series"]
        if not isinstance(limits, Mapping):
            raise ValueError("Per-series continuity limits must be a mapping")
        return {key: _number(limits, key, minimum=1) for key in limits}
    interval = _number(sampling, "expected_interval_seconds", minimum=1)
    factor = _number(sampling, "gap_factor", minimum=1)
    if factor <= 1:
        raise ValueError("Sampling gap_factor must be greater than one")
    return interval * factor


def _canonical_times(values):
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("UTC")

    def aware_time(value):
        try:
            timestamp = pd.Timestamp(value)
        except (ValueError, TypeError, OverflowError):
            return pd.NaT
        return timestamp if timestamp.tzinfo is not None else pd.NaT

    return pd.to_datetime(values.map(aware_time), utc=True, errors="coerce")


def gap_limit_for_series(limits, series_id):
    """Resolve the validated profile's fixed or per-series gap threshold."""
    return limits.get(series_id) if isinstance(limits, Mapping) else limits


def outside_bounds(values, bounds):
    """Compare scalar or vector samples against an inclusive QC range."""
    return (values < bounds["minimum"]) | (values > bounds["maximum"])


def gap_threshold(profile, series_id):
    return gap_limit_for_series(_profile_gap_seconds(profile), series_id)


def analyze(frame: pd.DataFrame, profile: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve canonical rows and return their annotations and one row per flag.

    Time-based methods use ordered, eligible observations within one segment of
    one series. Retrospective interval annotations record when an alert first
    became supportable. Coverage columns distinguish an unflagged sample from
    an observation for which a particular check did not run.
    """
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Missing canonical columns: {', '.join(sorted(missing_columns))}"
        )
    if (
        frame["observation_id"].isna().any()
        or frame["observation_id"].duplicated().any()
    ):
        raise ValueError("Canonical observation IDs must be present and unique")
    if not isinstance(profile, Mapping):
        raise TypeError("A versioned QC profile mapping is required")
    profile_version = profile.get("profile_version")
    if not isinstance(profile_version, str) or not profile_version.strip():
        raise ValueError("QC profile_version must be a populated string")
    gap_limits = _profile_gap_seconds(profile)
    continuity_seconds = profile.get("analysis_continuity_seconds")
    source_order = frame.attrs.get(
        "source_order", profile.get("source_order", "ascending")
    )
    if source_order not in {"ascending", "descending"}:
        raise ValueError("Canonical source_order must be ascending or descending")
    profile_bytes = json.dumps(
        profile, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    profile_hash = hashlib.sha256(profile_bytes.encode()).hexdigest()

    result = frame.copy()
    rows = frame.reset_index(drop=True)
    times = _canonical_times(rows["timestamp_utc"])
    values = pd.to_numeric(rows["value"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    finite = np.isfinite(values)
    native = rows["sample_origin"].isin(["native", "synthetic"]).to_numpy()
    identifiers = rows["observation_id"].to_numpy()
    series_ids = rows["series_id"].astype("string")
    series_known = series_ids.notna() & series_ids.str.strip().ne("")
    time_known = times.notna().to_numpy()
    reasons = [[] for _ in range(len(rows))]
    flag_records = []

    def flag(position, code, evidence, *, start=None, end=None, alert=None):
        timestamp = times.iat[position]
        reasons[position].append(code)
        flag_records.append(
            {
                "observation_id": identifiers[position],
                "series_id": rows["series_id"].iat[position],
                "reason_code": code,
                "status": REASON_STATUS[code],
                "evidence": evidence,
                "start_utc": timestamp if start is None else start,
                "end_utc": timestamp if end is None else end,
                "alert_at_utc": timestamp if alert is None else alert,
                "detector_version": DETECTOR_VERSION,
                "profile_version": profile_version,
                "profile_sha256": profile_hash,
            }
        )

    for position in np.flatnonzero(~series_known.to_numpy(dtype=bool)):
        flag(position, "SERIES_UNRESOLVED", {})
    for position in np.flatnonzero(~time_known):
        flag(
            position,
            "TIMESTAMP_UNRESOLVED",
            {"timestamp_original": _text(rows["timestamp_original"].iat[position])},
        )
    for position in np.flatnonzero(~native):
        flag(
            position,
            "SOURCE_DERIVED",
            {"sample_origin": _text(rows["sample_origin"].iat[position])},
        )
    for position in np.flatnonzero(~finite):
        raw = _text(rows["raw_value"].iat[position])
        if raw is None or not raw.strip():
            code = "VALUE_MISSING"
        elif np.isinf(values[position]) or raw.strip().casefold() in {
            "nan",
            "+nan",
            "-nan",
        }:
            code = "VALUE_NONFINITE"
        else:
            code = "VALUE_MALFORMED"
        flag(position, code, {"raw_value": raw})

    expected_unit = profile.get("unit")
    wrong_unit = np.zeros(len(rows), dtype=bool)
    if expected_unit is not None:
        wrong_unit = ~rows["unit"].eq(expected_unit).fillna(False).to_numpy(dtype=bool)
        for position in np.flatnonzero(wrong_unit & native):
            flag(
                position,
                "CHANNEL_UNIT_MISMATCH",
                {
                    "observed_unit": _text(rows["unit"].iat[position]),
                    "profile_unit": expected_unit,
                },
            )

    outside_range = np.zeros(len(rows), dtype=bool)
    for range_key, code in (
        ("hard_range", "RANGE_HARD"),
        ("review_range", "RANGE_DOCUMENTED"),
    ):
        bounds = profile.get(range_key)
        if not bounds:
            continue
        violations = (
            finite
            & native
            & ~wrong_unit
            & outside_bounds(values, bounds)
        )
        outside_range |= violations
        for position in np.flatnonzero(violations):
            flag(
                position,
                code,
                {
                    "value": values[position],
                    "unit": expected_unit,
                    **bounds,
                },
            )

    timeline = pd.DataFrame(
        {
            "series": series_ids,
            "timestamp": times,
            "file": rows["source_file"],
            "source_row": pd.to_numeric(rows["source_row"], errors="coerce"),
        }
    )
    native_timeline = timeline.loc[native & series_known.to_numpy(dtype=bool)]
    chronological = native_timeline.loc[native_timeline["timestamp"].notna()]
    duplicate_times = chronological.duplicated(["series", "timestamp"], keep=False)
    duplicates = duplicate_times.index[duplicate_times].to_numpy()
    for position in duplicates:
        flag(
            position,
            "DUPLICATE_TIMESTAMP",
            {"timestamp_utc": times.iat[position].isoformat()},
        )

    reversed_rows = np.zeros(len(rows), dtype=bool)
    reset_before = np.zeros(len(rows), dtype=bool)
    for _, source in native_timeline.groupby(
        ["series", "file"], sort=False, dropna=False
    ):
        source = source.sort_values(
            "source_row", ascending=source_order == "ascending", kind="stable"
        )
        previous = source["timestamp"].shift()
        reversed_times = source["timestamp"].lt(previous)
        for position, prior in previous.loc[reversed_times].items():
            reversed_rows[position] = True
            flag(
                position,
                "TIMESTAMP_ORDER",
                {"previous_source_timestamp_utc": prior.isoformat()},
            )
        # A first row has no predecessor. An unresolved row within a file does.
        after_unknown = source["timestamp"].notna() & previous.isna()
        after_unknown.iloc[0] = False
        reset_before[after_unknown.index[after_unknown]] = True

    eligible = (
        native
        & time_known
        & series_known.to_numpy(dtype=bool)
        & finite
        & ~wrong_unit
        & ~outside_range
        & ~reversed_rows
    )
    eligible[duplicates] = False
    segments = np.full(len(rows), None, dtype=object)
    gap_evaluated = np.zeros(len(rows), dtype=bool)
    coverage = {
        name: np.zeros(len(rows), dtype=bool) for name in ("hampel", "flatline", "step")
    }

    for series_id, series in chronological.groupby("series", sort=True):
        ordered = series.sort_values("timestamp", kind="stable")
        points = ordered.index.to_numpy(dtype=int)
        elapsed = ordered["timestamp"].diff().dt.total_seconds().to_numpy()
        gaps = np.zeros(len(points), dtype=bool)
        gap_seconds = gap_limit_for_series(gap_limits, series_id)
        if gap_seconds is not None:
            gap_evaluated[points[elapsed > 0]] = True
            gaps = exceeds_gap_limit(elapsed, gap_seconds)
            for index in np.flatnonzero(gaps):
                previous_point, point = points[index - 1 : index + 1]
                flag(
                    point,
                    "GAP",
                    {
                        "elapsed_seconds": elapsed[index],
                        "limit_seconds": gap_seconds,
                        "previous_observation_id": _text(identifiers[previous_point]),
                        "basis": profile["sampling"].get(
                            "basis", "expected cadence × gap factor"
                        ),
                    },
                    start=times.iat[previous_point],
                )

        usable = eligible[points]
        discontinuities = (
            gaps
            if continuity_seconds is None
            else gaps | (elapsed > continuity_seconds)
        )
        starts = usable & (
            discontinuities | reset_before[points] | ~np.r_[False, usable[:-1]]
        )
        for number, start in enumerate(np.flatnonzero(starts), start=1):
            # The next start can follow excluded rows or immediately follow a gap.
            end = start + 1
            while end < len(points) and usable[end] and not starts[end]:
                end += 1
            segment = points[start:end]
            segments[segment] = f"{series_id}:{number}"
            seconds = (
                (times.iloc[segment] - times.iat[segment[0]])
                .dt.total_seconds()
                .to_numpy()
            )
            _check_segment(
                segment, values[segment], seconds, times, profile, coverage, flag
            )

    configured_checks = [name for name in coverage if profile.get(name)]
    if configured_checks:
        covered = np.logical_or.reduce([coverage[name] for name in configured_checks])
        for position in np.flatnonzero(eligible & ~covered):
            if not reasons[position]:
                flag(
                    position,
                    "INSUFFICIENT_SIGNAL_COVERAGE",
                    {
                        "configured_checks": configured_checks,
                        "segment_id": segments[position],
                    },
                )

    for codes in reasons:
        codes.sort(key=lambda code: (-STATUS_RANK[REASON_STATUS[code]], code))
    result["timestamp_utc"] = times.array
    result["status"] = [
        REASON_STATUS[codes[0]] if codes else "GOOD" for codes in reasons
    ]
    result["reason_codes"] = [tuple(codes) for codes in reasons]
    result["segment_id"] = segments
    result["qc_eligible"] = eligible
    result["gap_evaluated"] = gap_evaluated
    for name, evaluated in coverage.items():
        result[f"{name}_evaluated"] = evaluated
    result["profile_version"] = profile_version
    result["profile_sha256"] = profile_hash
    flags = pd.DataFrame.from_records(flag_records, columns=FLAG_COLUMNS)
    for column in ("start_utc", "end_utc", "alert_at_utc"):
        flags[column] = pd.to_datetime(flags[column], utc=True)
    return result, flags


def _text(value):
    return None if pd.isna(value) else str(value)


def _check_segment(points, values, seconds, times, profile, coverage, flag):
    if settings := profile.get("hampel"):
        starts = np.searchsorted(
            seconds, seconds - settings["window_seconds"], side="left"
        )
        candidates = np.flatnonzero(
            np.arange(len(points)) - starts >= settings["min_history"]
        )
        coverage["hampel"][points[candidates]] = True
        for index in candidates:
            history = values[starts[index] : index]
            median = np.median(history)
            mad = np.median(np.abs(history - median))
            threshold = max(
                settings["n_sigma"] * 1.4826 * mad, settings["minimum_deviation"]
            )
            deviation = abs(values[index] - median)
            if deviation > threshold:
                flag(
                    points[index],
                    "SPIKE_HAMPEL",
                    {
                        "deviation": deviation,
                        "median": median,
                        "mad": mad,
                        "threshold": threshold,
                        "history_count": len(history),
                    },
                )

    if settings := profile.get("flatline"):
        minimum_samples = settings["minimum_samples"]
        duration = settings["minimum_duration_seconds"]
        if len(points) >= minimum_samples and seconds[-1] >= duration:
            coverage["flatline"][points] = True
            start = 0
            low = high = values[0]
            for end in range(1, len(points) + 1):
                if end < len(points):
                    next_low, next_high = min(low, values[end]), max(high, values[end])
                    if next_high - next_low <= settings["maximum_spread"]:
                        low, high = next_low, next_high
                        continue
                if (
                    end - start >= minimum_samples
                    and seconds[end - 1] - seconds[start] >= duration
                ):
                    alert = max(
                        start + minimum_samples - 1,
                        np.searchsorted(seconds, seconds[start] + duration),
                    )
                    evidence = {
                        "spread": high - low,
                        "duration_seconds": seconds[end - 1] - seconds[start],
                        "sample_count": end - start,
                    }
                    for point in points[start:end]:
                        flag(
                            point,
                            "FLATLINE",
                            evidence,
                            start=times.iat[points[start]],
                            end=times.iat[points[end - 1]],
                            alert=times.iat[points[alert]],
                        )
                if end < len(points):
                    start = end
                    low = high = values[end]

    if settings := profile.get("step"):
        confirmation = settings["confirmation_samples"]
        candidates = np.arange(1, len(points) - confirmation + 1, dtype=int)
        coverage["step"][points[candidates]] = True
        for index in candidates:
            change = values[index] - values[index - 1]
            rate_per_hour = 3600 * change / (seconds[index] - seconds[index - 1])
            if (
                abs(change) < settings["minimum_change"]
                or abs(rate_per_hour) < settings["minimum_rate_per_hour"]
            ):
                continue
            end = index + confirmation
            if (
                np.max(np.abs(values[index:end] - values[index]))
                <= settings["confirmation_tolerance"]
            ):
                flag(
                    points[index],
                    "STEP_RATE",
                    {
                        "change": change,
                        "rate_per_hour": rate_per_hour,
                        "confirmation_samples": confirmation,
                    },
                    alert=times.iat[points[end - 1]],
                )
