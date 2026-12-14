"""Pinned field source, verified run selection and one publisher valve example."""

import json
from functools import lru_cache
from pathlib import Path

from pandas import Timestamp

from soilsignal.data.mendeley import RELATIVE_MOISTURE_UNIT, SUT_FILE
from soilsignal.data.source import ARCHIVE_SHA256, SOURCE_DOI
from soilsignal.runs import sha256_file

from .runs import ROOT, export_path, list_runs

FIELD_RANGES = {"7d": ("7 days", 7), "30d": ("30 days", 30), "all": ("All available dates", None)}
FIELD_MANIFEST = ROOT / "data/metadata/field_milestone.json"
PREPARE_COMMAND = "uv run --locked soilsignal field"


@lru_cache(maxsize=1)
def field_evidence():
    return json.loads(FIELD_MANIFEST.read_bytes())


@lru_cache(maxsize=16)
def _artifact_matches(path: Path, mtime_ns: int, size: int, expected: str):
    return sha256_file(path) == expected


def verified_field_runs(root):
    if not FIELD_MANIFEST.is_file():
        return []
    manifest = field_evidence()
    accepted = []
    for run in list_runs(root, include_demo=False):
        source = run.metadata.get("source")
        if (
            run.source_kind != "field" or run.source_hash != ARCHIVE_SHA256
            or run.row_count != manifest["archive_unique_keys"]
            or run.unit != RELATIVE_MOISTURE_UNIT or not isinstance(source, dict)
            or source.get("doi") != SOURCE_DOI or source.get("version") != 2
            or source.get("file") != SUT_FILE.as_posix()
        ):
            continue
        outputs = run.metadata.get("outputs")
        if not isinstance(outputs, dict):
            continue
        profile = run.path / "profile.json"
        if profile.is_symlink():
            continue
        artifacts = (export_path(run, name) for name in ("observations", "flags", "report"))
        try:
            for path in (profile, *artifacts):
                if path is None:
                    break
                stat = path.stat()
                if not _artifact_matches(path, stat.st_mtime_ns, stat.st_size, outputs.get(path.name, "")):
                    break
            else:
                accepted.append(run)
        except OSError:
            continue
    return sorted(accepted, key=lambda run: (run.started_at, run.run_id), reverse=True)


@lru_cache(maxsize=1)
def irrigation_reference():
    path = ROOT / "data/metadata/irrigation_reference.json"
    return json.loads(path.read_bytes()) if path.is_file() else {}


@lru_cache(maxsize=1)
def june14_valve_states():
    path = ROOT / "data/metadata/june14_valve_states.json"
    payload = json.loads(path.read_bytes())
    if payload["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("Unexpected source for June 14 valve evidence")
    return payload


def opening_readings(example):
    readings = example["moisture_samples"]
    start = Timestamp(example["start_utc"])
    end = Timestamp(example["end_utc"])
    timed = sorted(((Timestamp(point["utc"]), point["raw_value"]) for point in readings))
    before = next((entry for entry in reversed(timed) if entry[0] < start), None)
    after_opening = next((entry for entry in timed if entry[0] > start), None)
    before_end = next((entry for entry in reversed(timed) if entry[0] < end), None)
    after_end = next((entry for entry in timed if entry[0] > end), None)
    later = (entry for entry in timed if after_opening and after_opening[0] < entry[0] < end)
    return {
        "before": before, "first_after_opening": after_opening, "before_end": before_end,
        "later_low": min(later, key=lambda entry: float(entry[1]), default=None),
        "after_end": after_end,
        "last_reading_lead_seconds": (end - before_end[0]).total_seconds() if before_end else None,
        "first_reading_delay_minutes": (after_opening[0] - start).total_seconds() / 60 if after_opening else None,
    }


def valve_example(sensor):
    example = field_evidence()["example"]
    if sensor != example["sensor"]:
        return None
    evidence = june14_valve_states()
    records = evidence["records"]
    if (evidence["valve"] != example["valve"] or evidence["member"] != example["valve_member"]
            or records[0]["utc"] != example["start_utc"] or records[-1]["utc"] != example["end_utc"]):
        raise ValueError("June 14 valve records do not match the reconstructed event")
    log_records = [record | {"timestamp": Timestamp(record["utc"])} for record in records]
    return example | opening_readings(example) | {
        "edge_records": {"opened": log_records[0], "closed": log_records[-1]},
        "log_records": log_records,
        "interval": (Timestamp(example["start_utc"]), Timestamp(example["end_utc"])),
        "window": tuple(int(Timestamp(example[key]).timestamp()) for key in (
            "window_start_utc", "window_end_utc"
        )),
    }
