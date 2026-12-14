"""Reproduce and score course tests without exposing truth to the detector."""

import json
from collections import Counter
from dataclasses import dataclass
from math import floor

import pandas as pd

from soilsignal.qc.availability import AvailabilityMonitor
from soilsignal.qc.engine import REQUIRED_COLUMNS, analyze, gap_threshold
from soilsignal.runs import PROJECT_ROOT, read_profile, sha256_file

SPEC = PROJECT_ROOT / "config/testing_acceptance.json"
PROFILE = PROJECT_ROOT / "config/qc_mendeley_v2.json"
FIXTURES = PROJECT_ROOT / "data/fixtures"
SCENARIOS = {
    "jump": "Same jump · isolated spike and sustained step",
    "pause-30": "Missing data · 30-minute preset",
    "pause-60": "Missing data · 60-minute preset",
    "pause-120": "Missing data · 120-minute preset",
    "delayed": "Below-threshold control · 12-minute delayed delivery",
    "field": "Untouched field replay",
}
TICK_SECONDS = 1
MAX_QC_REPLAY_ROWS = 128


@dataclass
class Lab:
    spec: dict
    profile: dict
    source: dict
    windows: pd.DataFrame

    @classmethod
    def load(cls):
        source = json.loads((FIXTURES / "testing_native_manifest.json").read_bytes())
        fixture = FIXTURES / "testing_native_windows.csv"
        if sha256_file(fixture) != source["fixture_sha256"]:
            raise ValueError(
                "The native lab fixture SHA-256 does not match its manifest"
            )
        if sha256_file(SPEC) != source["acceptance_spec_sha256"]:
            raise ValueError("The frozen acceptance specification changed")
        windows = pd.read_csv(fixture, dtype=str, keep_default_na=False)
        windows["timestamp_utc"] = pd.to_datetime(
            windows["timestamp_utc"], utc=True, format="ISO8601"
        )
        windows["value"] = pd.to_numeric(windows["value"])
        windows["source_row"] = pd.to_numeric(windows["source_row"])
        return cls(
            json.loads(SPEC.read_bytes()), read_profile(PROFILE), source, windows
        )

    def backgrounds(self, scenario):
        role = "untouched" if scenario == "field" else "controlled"
        return [row for row in self.source["segments"] if row["role"] == role]


def detector_input(frame):
    """Only real/injected observations reach QC. Role, oracle and test IDs stay outside."""
    columns = [column for column in frame if column in REQUIRED_COLUMNS]
    return frame.loc[:, columns].copy()


def replay_qc(samples, profile):
    """Invoke actual QC on arriving prefixes. Emission time is the simulated present."""
    if not 1 <= len(samples) <= MAX_QC_REPLAY_ROWS:
        raise ValueError(f"Prefix replay requires 1 to {MAX_QC_REPLAY_ROWS} recorded samples")
    canonical = detector_input(samples)
    emitted = {}
    for stop in range(1, len(canonical) + 1):
        now = canonical["timestamp_utc"].iloc[stop - 1]
        observations, flags = analyze(canonical.iloc[:stop], profile)
        for flag in flags.itertuples(index=False):
            if pd.notna(flag.alert_at_utc) and flag.alert_at_utc <= now:
                key = (flag.observation_id, flag.reason_code)
                emitted.setdefault(
                    key,
                    {
                        "observation_id": flag.observation_id,
                        "reason": flag.reason_code,
                        "sample_utc": flag.start_utc.isoformat()
                        if pd.notna(flag.start_utc)
                        else None,
                        "issue_utc": now.isoformat(),
                    },
                )
    return observations, list(emitted.values()), flags


def replay_availability(deliveries, threshold_seconds):
    """Jump to the next one-second stale transition or packet arrival."""
    if not deliveries:
        return []
    monitor = AvailabilityMonitor(threshold_seconds)
    origin = deliveries[0][1]
    prior_id = None
    events = []
    previous = None

    def record(kind, elapsed, identifier):
        if kind:
            events.append(
                {
                    "reason": kind,
                    "issue_utc": (origin + pd.Timedelta(seconds=elapsed)).isoformat(),
                    "observation_id": identifier,
                }
            )

    for identifier, timestamp, valid in deliveries:
        elapsed = (timestamp - origin).total_seconds()
        if previous is not None and elapsed <= previous:
            raise ValueError("Packet delivery times must be strictly increasing")
        previous = elapsed
        if monitor.last_valid is not None and not monitor.stale:
            tick = (floor((monitor.last_valid + threshold_seconds) / TICK_SECONDS) + 1) * TICK_SECONDS
            if tick < elapsed:
                record(monitor.update(tick), tick, prior_id)
        record(
            monitor.update(elapsed, valid_sample=valid),
            elapsed,
            identifier if valid else prior_id,
        )
        if valid:
            prior_id = identifier
        else:
            record("PACKET_UNUSABLE", elapsed, identifier)
    return events


def _seconds(later, earlier):
    return (pd.Timestamp(later) - pd.Timestamp(earlier)).total_seconds()


def _first(alerts, *, reason=None, identifier=None):
    return next(
        (
            event
            for event in alerts
            if (reason is None or event["reason"] == reason)
            and (identifier is None or event["observation_id"] == identifier)
            and event["reason"] != "INSUFFICIENT_SIGNAL_COVERAGE"
        ),
        None,
    )


def _at(event):
    return event["issue_utc"] if event else None


def _check(label, expected, observed, passed):
    return {
        "label": label,
        "expected": expected,
        "observed": observed,
        "passed": passed,
    }


def _jump(lab, background):
    start = lab.spec["jump_sample_index"]
    amplitude = lab.spec["jump_points"]
    origin = background.iloc[start]
    sample_id, onset = origin["observation_id"], origin["timestamp_utc"]
    offset = lab.spec["step_confirmation_offset_samples"]
    expected_step = background["timestamp_utc"].iloc[start + offset]
    traces, alert_sets, checks, metrics = {}, {}, [], {}
    for name, rows in (
        ("spike", [start]),
        ("step", list(range(start, len(background)))),
    ):
        signal = detector_input(background)
        signal.loc[rows, "value"] += amplitude
        signal.loc[rows, "raw_value"] = signal.loc[rows, "value"].map(str)
        trace, alerts, _ = replay_qc(signal, lab.profile)
        traces[name], alert_sets[name] = trace, alerts
        first = _first(alerts, identifier=sample_id)
        hampel = _first(alerts, reason="SPIKE_HAMPEL", identifier=sample_id)
        step = _first(alerts, reason="STEP_RATE", identifier=sample_id)
        other_steps = [
            item
            for item in alerts
            if item["reason"] == "STEP_RATE" and item["observation_id"] != sample_id
        ]
        metrics[name] = {
            "first_at_jump": first,
            "hampel_at_jump": hampel,
            "step_at_jump": step,
            "hampel_delay_seconds": _seconds(_at(hampel), onset) if hampel else None,
            "step_delay_seconds": _seconds(_at(step), onset) if step else None,
            "other_step_alert_count": len(other_steps),
            "first_other_step": other_steps[0] if other_steps else None,
            "other_step_delay_seconds": _seconds(
                other_steps[0]["issue_utc"], other_steps[0]["sample_utc"]
            )
            if other_steps
            else None,
            "injected_observation_ids": signal.loc[rows, "observation_id"].tolist(),
        }
    spike = metrics["spike"]
    step = metrics["step"]
    retained = traces["step"]["value"].equals(
        background["value"].where(
            background.index < start, background["value"] + amplitude
        )
    )
    checks.extend(
        (
            _check(
                "Isolated spike at the jump",
                "SPIKE_HAMPEL at the jump after causal history",
                _at(spike["hampel_at_jump"]),
                spike["hampel_delay_seconds"] == lab.spec["spike_delay_seconds"],
            ),
            _check(
                "Isolated spike confirmation at onset",
                "No STEP_RATE assigned to the jump sample",
                _at(spike["step_at_jump"]),
                spike["step_at_jump"] is None,
            ),
            _check(
                "Persistent level change",
                f"STEP_RATE at the +{offset} sample",
                _at(step["step_at_jump"]),
                _at(step["step_at_jump"]) == expected_step.isoformat(),
            ),
            _check(
                "Retained persistent readings",
                "The annotated values retain the injected level",
                "Retained" if retained else "Values differ",
                retained,
            ),
        )
    )
    return {
        "traces": traces,
        "alerts": alert_sets,
        "checks": checks,
        "metrics": metrics,
        "sample_id": sample_id,
        "onset_utc": onset.isoformat(),
        "jump_points": amplitude,
        "onset_value": float(origin["value"]) + amplitude,
    }


def _pause(lab, scenario, background):
    start = lab.spec["jump_sample_index"]
    anchor = background["timestamp_utc"].iloc[start]
    below = scenario == "delayed"
    minutes = (
        lab.spec["delayed_delivery_minutes"]
        if below
        else int(scenario.removeprefix("pause-"))
    )
    target = anchor + pd.Timedelta(minutes=minutes)
    first = (
        start + 1 if below else int(background["timestamp_utc"].searchsorted(target))
    )
    if first >= len(background):
        raise ValueError("The native window does not contain a resumed sample")
    delivered = background.iloc[
        list(range(start + 1)) + list(range(first, len(background)))
    ].copy()
    delivery_times = delivered["timestamp_utc"].copy()
    if below:
        delivery_times.loc[first] = target
    resumed = delivery_times.loc[first]
    if not delivery_times.is_monotonic_increasing or delivery_times.duplicated().any():
        raise ValueError("The delayed-delivery control overlaps the next native sample")
    sensor = str(background["series_id"].iloc[0])
    threshold = gap_threshold(lab.profile, sensor)
    if threshold is None:
        raise ValueError(f"No supported sampling threshold for {sensor}")
    expected_limit = lab.spec["expected_threshold_seconds"][sensor]
    trace, flags = analyze(detector_input(delivered), lab.profile)
    deliveries = list(
        zip(
            delivered["observation_id"],
            delivery_times,
            trace["qc_eligible"],
            strict=True,
        )
    )
    alerts = replay_availability(deliveries, threshold)
    stale, recovery = _first(alerts, reason="STALE"), _first(alerts, reason="RECOVERED")
    age = _seconds(_at(stale), anchor) if stale else None
    silence = _seconds(resumed, anchor)
    tolerance = lab.spec["max_stale_delay_after_threshold_seconds"]
    checks = [
        _check(
            "Configured stale threshold",
            f"{expected_limit} s (strictly greater)",
            f"{threshold:g} s",
            threshold == expected_limit,
        )
    ]
    if below:
        checks.append(
            _check(
                "Below-threshold control",
                "No stale alarm",
                _at(stale),
                silence < expected_limit and stale is None,
            )
        )
    else:
        checks.extend(
            (
                _check(
                    "Stale before resumption",
                    f"0 < delay past the threshold ≤ {tolerance} s",
                    _at(stale),
                    age is not None
                    and 0 < age - expected_limit <= tolerance
                    and age < silence,
                ),
                _check(
                    "Recovery on valid resumed data",
                    resumed.isoformat(),
                    _at(recovery),
                    recovery is not None
                    and recovery["observation_id"]
                    == delivered.loc[first, "observation_id"]
                    and _at(recovery) == resumed.isoformat(),
                ),
            )
        )
    trace["timestamp_utc"] = delivery_times
    if not below:
        # Even an exploratory acquisition profile must not draw across the injected absence.
        trace.loc[first:, "segment_id"] = "after-pause:" + trace.loc[
            first:, "segment_id"
        ].astype("string")
    resumed_id = delivered.loc[first, "observation_id"]
    return {
        "traces": {"delivery": trace},
        "alerts": {"availability": alerts},
        "checks": checks,
        "sample_id": resumed_id,
        "anchor_utc": anchor.isoformat(),
        "onset_utc": anchor.isoformat(),
        "resumed_utc": resumed.isoformat(),
        "resumed_acquisition_utc": delivered.loc[first, "timestamp_utc"].isoformat(),
        "preset_minutes": minutes,
        "threshold_seconds": threshold,
        "silence_seconds": silence,
        "stale_age_seconds": age,
        "stale_slip_seconds": age - threshold if age is not None else None,
        "withheld_observation_ids": background.iloc[start + 1 : first][
            "observation_id"
        ].tolist(),
        "gap_observed": bool(
            (
                flags["reason_code"].eq("GAP") & flags["observation_id"].eq(resumed_id)
            ).any()
        ),
    }


def run_case(lab, scenario, info=None):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown testing scenario")
    info = info or lab.backgrounds(scenario)[0]
    source = lab.windows.loc[
        lab.windows["background_id"].eq(info["background_id"])
    ].reset_index(drop=True)
    if source["observation_id"].tolist() != info["observation_ids"]:
        raise ValueError("The native window does not match its source rows")
    if scenario == "jump":
        result = _jump(lab, source)
    elif scenario == "field":
        trace, alerts, flags = replay_qc(source, lab.profile)
        first = _first(alerts)
        distinct = flags.loc[flags["start_utc"].lt(flags["end_utc"])].drop_duplicates(
            ["series_id", "reason_code", "start_utc", "end_utc"]
        )
        result = {
            "traces": {"field": trace},
            "alerts": {"field": alerts},
            "checks": [],
            "sample_id": first["observation_id"] if first else None,
            "observed_counts": dict(Counter(item["reason"] for item in alerts)),
            "observed_final_intervals": distinct["reason_code"]
            .value_counts()
            .to_dict(),
        }
    else:
        result = _pause(lab, scenario, source)
    checks = result["checks"]
    native_intervals = source["timestamp_utc"].diff().dt.total_seconds().dropna()
    return result | {
        "scenario": scenario,
        "label": SCENARIOS[scenario],
        "background": info,
        "cadence_seconds": float(native_intervals.median()),
        "result": ("PASS" if all(item["passed"] for item in checks) else "FAIL")
        if checks
        else "N/A",
    }


def campaign(lab):
    records = []
    for scenario in SCENARIOS:
        for info in lab.backgrounds(scenario):
            result = run_case(lab, scenario, info)
            records.append(
                {key: value for key, value in result.items() if key != "traces"}
            )
    return records
