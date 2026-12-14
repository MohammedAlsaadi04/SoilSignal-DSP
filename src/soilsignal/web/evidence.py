"""Field presentation rules. Saved observations and detector decisions are immutable."""

import json

import pandas as pd

CONTEXT = frozenset(("GAP", "FLATLINE", "INSUFFICIENT_SIGNAL_COVERAGE"))
DETECTORS = frozenset(("SPIKE_HAMPEL", "STEP_RATE"))
LABELS = {
    "unflagged": "Eligible · no notes",
    "context": "Contextual QC note",
    "detector": "Detector evidence",
    "excluded": "QC-excluded reading",
    "invalid": "Invalid measurement",
    "unknown": "Unresolved evidence",
}
FILTERS = tuple(key for key in LABELS if key != "unknown")


def normalize_codes(raw):
    if isinstance(raw, str):
        raw = raw.strip()
        if raw.startswith("["):
            try:
                raw = json.loads(raw)
            except ValueError:
                return (raw,)
        else:
            raw = raw.split(",")
    if not isinstance(raw, (tuple, list)):
        return () if pd.isna(raw) else (str(raw),)
    return tuple(dict.fromkeys(str(code).strip() for code in raw
                               if isinstance(code, str) and code.strip()))


def reasons_map(flags):
    grouped = {}
    if flags is None or not {"observation_id", "reason_code"} <= set(flags):
        return grouped
    for oid, code in zip(flags["observation_id"], flags["reason_code"]):
        if isinstance(oid, str) and oid and isinstance(code, str) and code:
            grouped.setdefault(oid, {})[code] = None
    return {oid: tuple(codes) for oid, codes in grouped.items()}


def category(status, eligibility, codes):
    if status == "INVALID":
        return "invalid"
    if str(eligibility) == "False":
        return "excluded"
    if str(eligibility) != "True":
        return "unknown"
    if DETECTORS.intersection(codes):
        return "detector"
    if not codes:
        return "unflagged" if status == "GOOD" else "unknown"
    return "context" if CONTEXT.issuperset(codes) else "unknown"
