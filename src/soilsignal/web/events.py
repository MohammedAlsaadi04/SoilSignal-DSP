"""Build run-local investigation events from detector output."""

import json
from hashlib import sha256
from math import ceil, floor

import pandas as pd

STATUS_ORDER = {"INVALID": 0, "NEEDS_REVIEW": 1, "SUSPECT": 2}
CHECK_COVERAGE = {
    "GAP": "gap_evaluated",
    "SPIKE_HAMPEL": "hampel_evaluated",
    "FLATLINE": "flatline_evaluated",
    "STEP_RATE": "step_evaluated",
}


def _event_key(flag):
    start, end = flag["start_utc"], flag["end_utc"]
    timed = pd.notna(start) and pd.notna(end)
    shared = timed and (start < end or flag["reason_code"] == "DUPLICATE_TIMESTAMP")
    key = (str(flag["series_id"]), flag["reason_code"], str(start), str(end))
    return key if shared else (*key, flag["observation_id"])


def index_events(flags):
    """Collapse repeated interval flags, retaining their exact observation links."""
    events, by_observation = {}, {}
    ids = {}
    columns = tuple(flags.columns)
    for values in flags.itertuples(index=False, name=None):
        flag = dict(zip(columns, values, strict=True))
        identity = _event_key(flag)
        key = ids.get(identity)
        if key is None:
            # Interval members share the same serialized identity and digest.
            key = sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
            ids[identity] = key
        observation = flag["observation_id"]
        event = events.get(key)
        if event is None:
            event = {**flag, "event_id": key, "members": {}, "alert": flag["alert_at_utc"]}
            events[key] = event
        event["members"].setdefault(observation, flag)
        alert = flag["alert_at_utc"]
        if pd.notna(alert) and (pd.isna(event["alert"]) or alert < event["alert"]):
            event["alert"] = alert
        by_observation.setdefault(observation, {})[key] = event
    for observation, matching in by_observation.items():
        by_observation[observation] = sorted(
            matching.values(),
            key=lambda event: (
                STATUS_ORDER.get(event["status"], 3),
                event["reason_code"] != "STEP_RATE",
                event["reason_code"],
            ),
        )
    return events, by_observation


def recent_events(events, visible_ids, limit=6):
    visible = set(visible_ids)
    recent = []
    for event in events.values():
        members = event["members"]
        observation = next((key for key in members if key in visible), None)
        if observation is not None:
            recent.append(
                {
                    **members[observation],
                    "event_id": event["event_id"],
                    "alert": event["alert"],
                }
            )
    return sorted(
        recent,
        key=lambda flag: (
            pd.notna(flag["alert"]),
            flag["alert"].value if pd.notna(flag["alert"]) else 0,
        ),
        reverse=True,
    )[:limit]


def recurrence(selected, events, series):
    """Look backward by alert availability inside this saved run and sensor."""
    alert = selected["alert"]
    start = selected["start_utc"]
    times = series["timestamp_utc"]
    known = times.loc[times.le(alert)] if pd.notna(alert) else times.iloc[:0]
    prior = [
        event
        for event in events.values()
        if event["series_id"] == selected["series_id"]
        and event["reason_code"] == selected["reason_code"]
        and pd.notna(event["alert"])
        and pd.notna(alert)
        and event["alert"] < alert
    ]
    previous = max(prior, key=lambda event: event["alert"]) if prior else None
    boundary = start if pd.notna(start) else alert
    comparable = known.lt(boundary)
    coverage_column = CHECK_COVERAGE.get(selected["reason_code"])
    if coverage_column in series:
        recorded_coverage = (
            series.loc[known.index, coverage_column]
            .astype("string")
            .str.lower()
            .eq("true")
        )
        comparable &= recorded_coverage.fillna(False)
    if previous:
        label = "Previous recorded occurrence"
    elif pd.isna(alert) or not comparable.any():
        label = "Insufficient history"
    else:
        label = "First recorded in this history"
    return {
        "label": label,
        "count": len(prior),
        "previous": previous,
        "first_sample": known.min(),
        "last_sample": known.max(),
        "sample_count": len(known),
    }


def context_window(series, observation, event):
    """Frame the exact sample and available evidence with up to three neighbors per side."""
    sample = observation["timestamp_utc"]
    if pd.isna(sample):
        return None
    bounds = [sample]
    if event:
        bounds.extend(
            event[key]
            for key in ("start_utc", "end_utc", "alert")
            if pd.notna(event[key])
        )
    times = series["timestamp_utc"].dropna().drop_duplicates().sort_values()
    first = max(0, times.searchsorted(min(bounds), side="left") - 3)
    end = min(len(times) - 1, times.searchsorted(max(bounds), side="right") + 2)
    lower, upper = (
        floor(times.iloc[first].timestamp()),
        ceil(times.iloc[end].timestamp()),
    )
    return lower, max(lower + 1, upper)


def event_interval(event):
    """STEP_RATE uses the onset and confirmation alert to mark its support."""
    if event is None or pd.isna(event["start_utc"]) or pd.isna(event["end_utc"]):
        return None
    end = event["end_utc"]
    if event["reason_code"] == "STEP_RATE" and pd.notna(event["alert"]):
        end = max(end, event["alert"])
    return event["start_utc"], end


def evidence_fields(value):
    try:
        result = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        result = None
    if isinstance(result, dict):
        return result
    return {"recorded evidence": value} if value else {}
