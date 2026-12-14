"""Causal comparison for the optional synthetic DSP course replay."""

import numpy as np
from pandas import Timedelta, isna

FILTERS = {"mean": "3-sample moving average", "median": "3-sample median"}
CADENCE = Timedelta(minutes=10)
ONSET = 5


def is_course_demo(run):
    source = run.metadata.get("source")
    return (
        run.source_kind == "synthetic_demo"
        and isinstance(source, dict)
        and source.get("generated_by") == "scripts/dsp_course_demo.py"
        and source.get("fixture") == "synthetic_jump_replay.csv"
    )


def filter_series(frame, method):
    """Return one value per source row, aligned to the original index."""
    ordered = frame.sort_values("timestamp_utc", kind="stable")
    segment = ordered["segment_id"].astype("string")
    values = ordered["value"]
    valid = (
        segment.notna()
        & segment.ne("")
        & ordered["timestamp_utc"].notna()
        & np.isfinite(values)
    )
    starts = (
        segment.ne(segment.shift()).fillna(True)
        | ordered["timestamp_utc"].diff().ne(CADENCE)
        | ~valid
        | ~valid.shift(fill_value=False)
    )
    result = (
        values.where(valid)
        .groupby(starts.cumsum(), sort=False)
        .transform(lambda group: getattr(group.rolling(3, min_periods=3), method)())
    )
    return result.reindex(frame.index)


def half_step_delay(step, values, onset, midpoint):
    """Return samples and minutes until crossing within the observed step segment."""
    start = step.iloc[onset]["timestamp_utc"]
    segment = step.iloc[onset]["segment_id"]
    if isna(segment) or not segment:
        return None
    for samples, ((_, row), value) in enumerate(
        zip(step.iloc[onset:].iterrows(), values.iloc[onset:], strict=True)
    ):
        elapsed = row["timestamp_utc"] - start
        if (
            elapsed != samples * CADENCE
            or isna(row["segment_id"])
            or row["segment_id"] != segment
        ):
            break
        if value >= midpoint:
            return samples, elapsed.total_seconds() / 60
    return None


def demo_outcomes(frame, method):
    def series(name):
        return frame.loc[frame["series_id"].eq(name)].sort_values(
            "timestamp_utc", kind="stable"
        )

    spike = series("02-single-spike")
    step = series("03-sustained-step")
    if len(spike) <= ONSET or len(step) <= ONSET:
        return None

    spike_baseline = spike["value"].iloc[ONSET - 1]
    spike_raw = spike["value"].iloc[ONSET]
    spike_filtered = filter_series(spike, method).iloc[ONSET]
    baseline, level = step["value"].iloc[ONSET - 1 : ONSET + 1]
    midpoint = baseline + (level - baseline) / 2
    return {
        "raw_spike": spike_raw - spike_baseline,
        "filtered_spike": spike_filtered - spike_baseline
        if np.isfinite(spike_filtered)
        else None,
        "step_delay": half_step_delay(
            step, filter_series(step, method), ONSET, midpoint
        ),
    }
