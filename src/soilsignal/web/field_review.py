"""Field review cases checked against the pinned native archive and import."""

import numpy as np
from pandas import Timestamp, notna

from soilsignal.qc.engine import gap_threshold
from soilsignal.runs import read_profile

REGULAR = ("2025-09-02T04:00:00Z", "2025-09-02T16:00:00Z")
INVALID = ("2025-09-05T23:00:00Z", "2025-09-06T01:00:00Z")
INVALID_ID = "mendeley_c837v6p8ph_v2:sut:12866"
VALVE_COVERAGE_END = Timestamp("2025-08-31T15:59:00Z")


def review_cases(sensor):
    return (
        ("Regular cadence, not verified fault-free", sensor if sensor in ("SUT00001", "SUT00002") else "SUT00001", REGULAR, None),
        ("Readings outside the documented range", "SUT00001", INVALID, INVALID_ID),
    )


def window_bounds(bounds):
    return tuple(int(Timestamp(value).timestamp()) for value in bounds)


def window_evidence(run, sensor, series, visible, *, bounds=None, bundle=None, slice_bounds=None):
    if bundle is not None and slice_bounds is not None:
        lo, hi = slice_bounds
        threshold = bundle["threshold"]
        gaps = bundle["gaps"]
        gap_records = bundle["gap_records"]
        valid_seconds = bundle["valid_seconds"]
        vis_seconds = valid_seconds[lo:hi]
        eligible_arr = bundle["qc_eligible"][lo:hi]
        out_arr = bundle["out_of_range"][lo:hi]

        if bounds is not None:
            earliest, latest = bounds
        elif len(vis_seconds):
            earliest = bundle["valid_sorted"]["timestamp_utc"].iat[lo]
            latest = bundle["valid_sorted"]["timestamp_utc"].iat[hi - 1]
        else:
            earliest = latest = visible["timestamp_utc"].min()

        if len(valid_seconds) == 0:
            coverage_unknown = True
        elif notna(earliest) and notna(latest):
            e_sec = earliest.timestamp()
            l_sec = latest.timestamp()
            coverage_unknown = e_sec < bundle["min_seconds"] or l_sec > bundle["max_seconds"]
        else:
            coverage_unknown = False

        elig_count = int(eligible_arr.sum())
        latest_eligible = (
            bundle["valid_sorted"]["timestamp_utc"].iloc[lo:hi].loc[eligible_arr].max()
            if elig_count
            else Timestamp("NaT")
        )
        if len(vis_seconds) > 1:
            diffs = np.diff(vis_seconds)
            pos = diffs[diffs > 0]
            cadence = float(np.median(pos)) if len(pos) else np.nan
        else:
            cadence = np.nan

        if notna(earliest) and notna(latest) and gap_records:
            e_sec = earliest.timestamp()
            l_sec = latest.timestamp()
            gap_count = sum(1 for b_s, e_s, _, _ in gap_records if b_s < l_sec and e_s > e_sec)
        else:
            gap_count = 0

        summary = {
            "eligible": elig_count,
            "out_of_range": int(out_arr.sum()),
            "latest_eligible": latest_eligible,
            "cadence": cadence,
            "gaps": gap_count,
            "coverage_unknown": coverage_unknown,
            "threshold": threshold,
        }
        return summary, gaps

    threshold = gap_threshold(read_profile(run.path / "profile.json"), sensor)
    times = series["timestamp_utc"].dropna().sort_values()
    elapsed = times.diff().dt.total_seconds()
    starts = times.shift()
    gaps = list(zip(starts[elapsed.gt(threshold)], times[elapsed.gt(threshold)])) if threshold is not None else []
    visible_times = visible["timestamp_utc"].dropna().sort_values()
    earliest, latest = bounds if bounds is not None else (visible_times.min(), visible_times.max())
    coverage_unknown = times.empty or (notna(earliest) and (earliest < times.iloc[0] or latest > times.iloc[-1]))
    intervals = visible_times.diff().dt.total_seconds()
    eligible = visible["qc_eligible"].eq("True")
    summary = {
        "eligible": int(eligible.sum()),
        "out_of_range": int(visible["reason_codes"].str.contains(r"RANGE_(?:HARD|DOCUMENTED)").sum()),
        "latest_eligible": visible.loc[eligible, "timestamp_utc"].max(),
        "cadence": intervals[intervals.gt(0)].median(),
        "gaps": sum(start < latest and finish > earliest for start, finish in gaps),
        "coverage_unknown": coverage_unknown,
        "threshold": threshold,
    }
    return summary, gaps
