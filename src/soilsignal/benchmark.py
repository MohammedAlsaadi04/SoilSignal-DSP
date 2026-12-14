"""Generate and score a split, deterministic, synthetic soil-moisture benchmark."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GENERATOR_VERSION = "1.0.0"
CADENCE = pd.Timedelta(minutes=10)
SERIES_LENGTH = 300
UNIT = "% (synthetic fixture scale)"
FAULT_REASONS = {
    "spike": ("SPIKE_HAMPEL",),
    "flatline": ("FLATLINE",),
    "step": ("STEP_RATE",),
    "dropout": ("GAP",),
    "range": ("RANGE_HARD",),
    "duplicate": ("DUPLICATE_TIMESTAMP",),
    "drift": (),
    "jitter": (),
}
OBSERVATION_COLUMNS = (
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
)
TRUTH_COLUMNS = (
    "injection_id",
    "split",
    "series_id",
    "fault_type",
    "start_utc",
    "end_utc",
    "seed",
    "severity",
    "duration_samples",
    "parameters",
    "generator_version",
    "source_segment_id",
    "affected_observation_ids",
    "positive_observation_ids",
    "scenario_role",
    "background_missingness",
)


def _observation_id(series_id: str, position: int, occurrence: int = 0) -> str:
    return f"{series_id}:{position:03}:{occurrence}"


def _inject(fault, start, repetition, values, timestamps, omitted, duplicates):
    """Apply one named fault and return the labelled slots and parameters."""
    direction = 1 if repetition == 0 else -1
    duration = 1
    if fault == "spike":
        duration = (1, 3)[repetition]
        amplitude = direction * (12, 17)[repetition]
        values[start : start + duration] += amplitude
        parameters = {"amplitude_pp": amplitude}
    elif fault == "flatline":
        duration = (15, 24)[repetition]
        plateau = float(values[start - 1])
        values[start : start + duration] = plateau
        parameters = {"plateau_pp": plateau}
    elif fault == "step":
        amplitude = direction * (15, 19)[repetition]
        offsets = np.concatenate(
            (np.full(5, amplitude), np.linspace(amplitude, 0, 25)[1:])
        )
        values[start : start + len(offsets)] += offsets
        parameters = {
            "onset_amplitude_pp": amplitude,
            "level_samples": 5,
            "recovery_samples": 24,
        }
    elif fault == "range":
        out_of_range_value = (105, -5)[repetition]
        values[start] = out_of_range_value
        parameters = {
            "injected_value_pp": out_of_range_value,
            "documented_scale_pp": [0, 100],
        }
    elif fault == "duplicate":
        duplicates.add(start)
        parameters = {"additional_observations": 1}
    elif fault == "dropout":
        duration = (5, 14)[repetition]
        omitted.update(range(start, start + duration))
        parameters = {"missing_observations": duration}
    elif fault == "drift":
        duration = 43
        excursion = direction * (7, 11)[repetition]
        offsets = np.linspace(0, excursion, 23)[1:]
        values[start : start + duration] += np.concatenate((offsets, offsets[-2::-1]))
        parameters = {"peak_offset_pp": excursion, "ramp_samples": len(offsets)}
    elif fault == "jitter":
        offset_seconds = direction * (85, 145)[repetition]
        timestamps[start] += pd.Timedelta(seconds=offset_seconds)
        parameters = {"offset_seconds": offset_seconds}
    else:
        raise ValueError(f"Unknown benchmark fault: {fault}")
    return duration, parameters


def _generate_series(
    split, index, segment_seed, fault, background, start_time, filename
):
    rng = np.random.default_rng(segment_seed)
    series_id = f"bench-{split}-{index + 1:02}"
    truth = []
    omitted = set()
    duplicates = set()
    grid = list(pd.date_range(start_time, periods=SERIES_LENGTH, freq=CADENCE))
    timestamps = grid.copy()
    positions = np.arange(SERIES_LENGTH)
    values = rng.uniform(27, 55) + 1.4 * np.sin(positions / 16 + rng.uniform(0, 6))
    values += rng.normal(0, 0.35, SERIES_LENGTH)
    # A gradual, naturally plausible transition is explicitly part of the unlabelled signal.
    wetting_offset = np.maximum(positions - int(rng.integers(122, 141)), 0)
    values += (1 - np.exp(-wetting_offset / 6)) * np.exp(-wetting_offset / 50) * 5

    events = []
    first_target = 91 + int(rng.integers(-5, 6))
    if fault:
        second_target = 166 + int(rng.integers(-5, 6))
        events.extend(
            ((fault, first_target, 0, "target"), (fault, second_target, 1, "target"))
        )
    if background == "added_dropouts":
        early_gap = first_target - int(rng.integers(8, 11))
        late_gap = 239 + int(rng.integers(-3, 4))
        events.extend(
            (
                ("dropout", early_gap, 0, "background"),
                ("dropout", late_gap, 1, "background"),
            )
        )

    for event_index, (fault_type, start, repetition, role) in enumerate(
        sorted(events, key=lambda event: event[1]), start=1
    ):
        duration, parameters = _inject(
            fault_type, start, repetition, values, timestamps, omitted, duplicates
        )
        end = start + duration - 1
        affected = [_observation_id(series_id, item) for item in range(start, end + 1)]
        if fault_type == "duplicate":
            affected.append(_observation_id(series_id, start, 1))
        if fault_type == "dropout":
            affected = []
        positive = affected
        if fault_type == "step":
            # Only the onset is a point-level positive. The changed level and its recovery
            # also cease to be clean controls for the aggregate false-alarm rate.
            affected_duration = (
                parameters["level_samples"] + parameters["recovery_samples"]
            )
            affected = [
                _observation_id(series_id, item)
                for item in range(start, start + affected_duration)
            ]

        truth.append(
            {
                "injection_id": f"{series_id}:injection:{event_index:02}",
                "split": split,
                "series_id": series_id,
                "fault_type": fault_type,
                "start_utc": timestamps[start],
                "end_utc": timestamps[end],
                "seed": segment_seed,
                "severity": ("lower", "higher")[repetition],
                "duration_samples": duration,
                "parameters": json.dumps(parameters, sort_keys=True),
                "generator_version": GENERATOR_VERSION,
                "source_segment_id": f"generated:{series_id}",
                "affected_observation_ids": json.dumps(affected),
                "positive_observation_ids": json.dumps(positive),
                "scenario_role": role,
                "background_missingness": background,
            }
        )

    rows = []
    for position, (timestamp, value) in enumerate(zip(timestamps, values, strict=True)):
        if position in omitted:
            continue
        raw_value = f"{value:.8f}"
        for occurrence in range(2 if position in duplicates else 1):
            rows.append(
                {
                    "observation_id": _observation_id(series_id, position, occurrence),
                    "series_id": series_id,
                    "timestamp_original": timestamp.isoformat(),
                    "timestamp_utc": timestamp,
                    "raw_value": raw_value,
                    "value": float(raw_value),
                    "unit": UNIT,
                    "source_file": filename,
                    "sample_origin": "synthetic",
                }
            )

    return (
        rows,
        truth,
        {
            "series_id": series_id,
            "source_segment_id": f"generated:{series_id}",
            "segment_seed": segment_seed,
            "start_utc": grid[0].isoformat(),
            "end_utc": grid[-1].isoformat(),
            "expected_slots": SERIES_LENGTH,
            "background_missingness": background,
        },
    )


def generate_benchmark(output: Path, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write separate validation/held-out observations and truth, returning held-out frames."""
    rng_seed = np.random.SeedSequence(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "seed": int(seed),
        "cadence_seconds": int(CADENCE.total_seconds()),
        "unit": UNIT,
        "split_policy": (
            "Independent RNG branches, unique source segments and nonoverlapping calendar ranges. "
            "Fit parameters on validation only, then freeze them before scoring held-out test."
        ),
        "context_policy": (
            "Injection starts are at least 46 slots from either boundary. "
            "Scoring uses observations only, within each independently generated series. "
            "The first background gap ends four to six slots before the first target onset "
            "to test reduced detector history without overlapping labelled events."
        ),
        "splits": {},
    }
    scenarios = [
        (fault, background)
        for background in ("complete", "added_dropouts")
        for fault in (*FAULT_REASONS, None, None)
    ]
    split_files = {
        "validation": (
            "synthetic_validation_observations.csv",
            "synthetic_validation_truth.csv",
        ),
        "test": ("synthetic_observations.csv", "synthetic_truth.csv"),
    }
    for month, ((split, (observations_file, truth_file)), split_seed) in enumerate(
        zip(split_files.items(), rng_seed.spawn(len(split_files)), strict=True), start=1
    ):
        order_seed, *series_seeds = split_seed.spawn(len(scenarios) + 1)
        order = np.random.default_rng(order_seed).permutation(len(scenarios))
        rows = []
        truth_rows = []
        series_manifest = []
        for index, scenario_index in enumerate(order):
            segment_seed = int(
                series_seeds[index].generate_state(1, dtype=np.uint64)[0]
            )
            series_rows, series_truth, series_info = _generate_series(
                split,
                index,
                segment_seed,
                *scenarios[scenario_index],
                pd.Timestamp(year=2025, month=month, day=1, tz="UTC"),
                observations_file,
            )
            rows.extend(series_rows)
            truth_rows.extend(series_truth)
            series_manifest.append(series_info)

        observations = pd.DataFrame(rows)
        observations["source_row"] = np.arange(1, len(observations) + 1)
        observations = observations.loc[:, list(OBSERVATION_COLUMNS)]
        truth = pd.DataFrame(truth_rows, columns=TRUTH_COLUMNS)
        observations.to_csv(
            output / observations_file, index=False, lineterminator="\n"
        )
        truth.to_csv(output / truth_file, index=False, lineterminator="\n")
        manifest["splits"][split] = {
            "observations_file": observations_file,
            "truth_file": truth_file,
            "series": series_manifest,
        }

    (output / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return observations, truth


@dataclass
class _Prediction:
    series_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    alert: pd.Timestamp
    flag_rows: list[int]


def _read_times(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    parsed = frame.copy().reset_index(drop=True)
    for column in columns:
        parsed[column] = pd.to_datetime(
            parsed[column], utc=True, format="mixed", errors="coerce"
        )
    return parsed


def _predictions(flags, timestamp_by_id, fault):
    windows = {}
    for row in flags.itertuples():
        timestamp = timestamp_by_id.get(row.observation_id, pd.NaT)
        start = row.start_utc if pd.notna(row.start_utc) else timestamp
        end = row.end_utc if pd.notna(row.end_utc) else timestamp
        alert = row.alert_at_utc if pd.notna(row.alert_at_utc) else end
        if pd.isna(start) or pd.isna(end) or start > end:
            continue
        key = (row.series_id, start, end)
        if key in windows:
            windows[key].flag_rows.append(row.Index)
            windows[key].alert = min(windows[key].alert, alert)
        else:
            windows[key] = _Prediction(row.series_id, start, end, alert, [row.Index])

    predictions = []
    for prediction in sorted(
        windows.values(), key=lambda event: (event.series_id, event.start, event.end)
    ):
        previous = predictions[-1] if predictions else None
        if (
            fault == "spike"
            and previous
            and previous.series_id == prediction.series_id
            and prediction.start <= previous.end + CADENCE
        ):
            # Consecutive spike flags form one episode, with their original point flags retained.
            previous.end = max(previous.end, prediction.end)
            previous.alert = min(previous.alert, prediction.alert)
            previous.flag_rows.extend(prediction.flag_rows)
        else:
            predictions.append(prediction)
    return predictions


def _overlap(prediction, actual, fault):
    if fault == "dropout":
        # Gap windows use observed timestamps as anchors. Only their interior is missing.
        return prediction.start < actual.end_utc and prediction.end > actual.start_utc
    return prediction.start <= actual.end_utc and prediction.end >= actual.start_utc


def _match(predictions, actual, fault):
    actual_by_series = defaultdict(list)
    for event in actual.itertuples():
        actual_by_series[event.series_id].append(event)
    edges = [
        [
            event.Index
            for event in actual_by_series[prediction.series_id]
            if _overlap(prediction, event, fault)
        ]
        for prediction in predictions
    ]
    claimed = {}

    def claim(prediction_number, visited):
        for truth_number in edges[prediction_number]:
            if truth_number in visited:
                continue
            visited.add(truth_number)
            if truth_number not in claimed or claim(claimed[truth_number], visited):
                claimed[truth_number] = prediction_number
                return True
        return False

    # A maximum one-to-one matching handles predictions covering multiple nearby events.
    for prediction_number in sorted(
        range(len(predictions)), key=lambda index: predictions[index].alert
    ):
        claim(prediction_number, set())
    return claimed


def _divide(numerator, denominator):
    return numerator / denominator if denominator else None


def _scores(true_positives, false_positives, false_negatives):
    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": _divide(true_positives, true_positives + false_positives),
        "recall": _divide(true_positives, true_positives + false_negatives),
        "f1": _divide(
            2 * true_positives, 2 * true_positives + false_positives + false_negatives
        ),
    }


def _scores_with_delay(tp, fp, fn, delays):
    return {
        **_scores(tp, fp, fn),
        "delay_seconds": delays,
        "median_delay_seconds": float(np.median(delays)) if delays else None,
    }


def _missingness(observations, truth, detected):
    dropout = truth.loc[truth["fault_type"].eq("dropout")]
    unique_slots = observations.groupby("series_id")["timestamp_utc"].nunique()
    missing_slots = dropout.groupby("series_id")["duration_samples"].sum()
    total_observed = int(unique_slots.sum())
    total_missing = int(missing_slots.sum())
    target = truth.loc[
        truth["fault_type"].isin(
            fault for fault, reasons in FAULT_REASONS.items() if reasons
        )
        & truth.get("scenario_role", pd.Series("target", index=truth.index)).eq(
            "target"
        )
    ]
    background = truth.get(
        "background_missingness", pd.Series("complete", index=truth.index)
    )
    added_dropouts = set(truth.loc[background.eq("added_dropouts"), "series_id"])
    breakdown = {}
    for name in ("complete", "added_dropouts"):
        in_stratum = unique_slots.index.isin(added_dropouts)
        series = unique_slots.index[
            in_stratum if name == "added_dropouts" else ~in_stratum
        ]
        observed = int(unique_slots.reindex(series).sum())
        missing = int(missing_slots.reindex(series, fill_value=0).sum())
        targets = set(target.index[target["series_id"].isin(series)])
        breakdown[name] = {
            "series_count": len(series),
            "observed_slots": observed,
            "missing_slots": missing,
            "coverage": _divide(observed, observed + missing),
            "scored_target_events": len(targets),
            "detected_target_events": len(targets & detected),
            "target_event_recall": _divide(len(targets & detected), len(targets)),
        }

    return {
        "observed_slots": total_observed,
        "missing_slots": total_missing,
        "expected_slots": total_observed + total_missing,
        "coverage": _divide(total_observed, total_observed + total_missing),
        "by_background": breakdown,
        "by_dropout_duration": [
            {
                "duration_samples": int(duration),
                "truth_events": len(group),
                "detected_events": len(set(group.index) & detected),
            }
            for duration, group in dropout.groupby("duration_samples", sort=True)
        ],
    }


def evaluate(
    observations: pd.DataFrame,
    flags: pd.DataFrame,
    truth: pd.DataFrame,
    runtime_seconds: float,
) -> dict:
    """Score held-out flags after inference, keeping point and interval metrics distinct."""
    observations = _read_times(observations, ("timestamp_utc",))
    truth = _read_times(truth, ("start_utc", "end_utc"))
    flags = _read_times(flags, ("start_utc", "end_utc", "alert_at_utc"))
    timestamp_by_id = observations.set_index("observation_id")["timestamp_utc"]
    affected_by_event = truth["affected_observation_ids"].map(json.loads)
    point_positive_by_event = truth.get(
        "positive_observation_ids", truth["affected_observation_ids"]
    ).map(json.loads)
    affected_points = {point for point_ids in affected_by_event for point in point_ids}
    native = observations["sample_origin"].isin(("native", "synthetic"))
    available = observations["timestamp_utc"].notna() & np.isfinite(
        pd.to_numeric(observations["value"], errors="coerce")
    )
    eligible = set(observations.loc[native & available, "observation_id"])
    clean = eligible - affected_points

    results = {}
    baseline = {}
    detected = set()
    matched_gap_rows = set()
    for fault, reason_codes in FAULT_REASONS.items():
        actual = truth.loc[truth["fault_type"].eq(fault)].sort_values(
            "start_utc", kind="stable"
        )
        matching_flags = flags.loc[flags["reason_code"].isin(reason_codes)]
        events = points = baseline_events = baseline_points = None
        if reason_codes:
            predictions = _predictions(matching_flags, timestamp_by_id, fault)
            matched = _match(predictions, actual, fault)
            detected.update(matched)
            delays = [
                float(
                    (
                        predictions[matched[index]].alert
                        - actual.at[index, "start_utc"]
                    ).total_seconds()
                )
                for index in actual.index
                if index in matched
            ]
            events = _scores_with_delay(
                len(matched),
                len(predictions) - len(matched),
                len(actual) - len(matched),
                delays,
            )
            baseline_events = _scores_with_delay(0, 0, len(actual), [])
            if fault == "dropout":
                matched_gap_rows.update(
                    row
                    for index in matched.values()
                    for row in predictions[index].flag_rows
                )
            else:
                actual_points = {
                    point for i in actual.index for point in point_positive_by_event[i]
                } & eligible
                predicted_points = set(matching_flags["observation_id"]) & eligible
                points = _scores(
                    len(actual_points & predicted_points),
                    len(predicted_points - actual_points),
                    len(actual_points - predicted_points),
                )
                baseline_points = _scores(0, 0, len(actual_points))

        results[fault] = {
            "reason_codes": list(reason_codes),
            "truth_events": len(actual),
            "events": events,
            "points": points,
        }
        baseline[fault] = {"events": baseline_events, "points": baseline_points}

    detection_flags = flags.loc[flags["reason_code"].ne("INSUFFICIENT_SIGNAL_COVERAGE")]
    false_alarms = clean & set(
        detection_flags.loc[
            ~detection_flags.index.isin(matched_gap_rows), "observation_id"
        ]
    )
    coverage_columns = [
        column
        for column in (
            "gap_evaluated",
            "hampel_evaluated",
            "flatline_evaluated",
            "step_evaluated",
        )
        if column in observations
    ]
    return {
        "schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "faults": results,
        "counts": {
            "observations": len(observations),
            "eligible_points": len(clean),
            "false_alarm_points": len(false_alarms),
            "truth_events": len(truth),
            "flags": len(flags),
        },
        "false_alarms_per_1000_valid_observations": _divide(
            1000 * len(false_alarms), len(clean)
        ),
        "runtime_seconds": float(runtime_seconds),
        "check_coverage": {
            column: int(observations[column].sum()) for column in coverage_columns
        },
        "missingness": _missingness(observations, truth, detected),
        "baseline": {
            "name": "no_flags",
            "false_alarms_per_1000_valid_observations": 0.0 if clean else None,
            "faults": baseline,
        },
        "scoring_notes": [
            "One-to-one, same-series matches use interval overlap. Gap intervals exclude their observed endpoints.",
            "Point scores use flagged observation IDs. Dropouts have no measured point and cannot be scored by point.",
            "False alarm counts use unique clean, finite observations with resolved time and omit matched gap alerts and coverage-only notes.",
            "Alert delay is measured from the labelled event start. Negative delays represent an overlapping prediction with an earlier alert.",
            "Drift and jitter lack dedicated detectors and are reported as exploratory conditions without accuracy scores.",
            "Background-gap strata compare small synthetic cohorts and show the effect of reduced history in this generator.",
        ],
    }
