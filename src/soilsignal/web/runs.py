"""Read completed local runs and adapt the bundled synthetic demonstration."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from soilsignal import __version__
from soilsignal.qc.engine import analyze, gap_threshold
from soilsignal.runs import demo_observations, read_profile, sha256_file

from .chart import BAGHDAD, BAGHDAD_LABEL
from .evidence import category, reasons_map

ROOT = Path(__file__).resolve().parents[3]
DEMO_FILE = ROOT / "data" / "fixtures" / "demo_soil_telemetry.csv"
DEMO_PROFILE = ROOT / "config" / "qc_demo.json"
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}")
SOURCE_ORDER = {"synthetic_demo": 0, "field": 1, "synthetic_benchmark": 2}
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
    "status",
    "reason_codes",
    "segment_id",
)
FLAG_COLUMNS = (
    "observation_id",
    "series_id",
    "reason_code",
    "status",
    "evidence",
    "start_utc",
    "end_utc",
    "alert_at_utc",
    "detector_version",
)
ARTIFACT_FILES = {
    "observations": "observations.csv",
    "flags": "flags.csv",
    "metadata": "run.json",
    "report": "report.json",
}
_TIME_UNIT_DIVISORS = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


@dataclass(frozen=True)
class Run:
    run_id: str
    title: str
    source_kind: str
    source_label: str
    unit: str
    source_hash: str
    config_hash: str
    code_version: str
    started_at: str
    row_count: int
    flag_count: int
    path: Path | None
    metadata: dict = field(default_factory=dict)


def _regular_file(directory: Path, name: str) -> Path | None:
    candidate = directory / name
    if (
        not directory.is_symlink()
        and candidate.is_file()
        and candidate.resolve() == candidate
    ):
        return candidate
    return None


def _read_json(path: Path | None) -> dict | None:
    if path is None:
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _has_columns(path: Path | None, columns: tuple[str, ...]) -> bool:
    if path is None:
        return False
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
    except (OSError, ValueError, csv.Error):
        return False
    return len(header) == len(set(header)) and set(columns).issubset(header)


def _stored_run(path: Path) -> Run | None:
    metadata = _read_json(_regular_file(path, "run.json"))
    if metadata is None or metadata.get("run_id") != path.name:
        return None

    text_fields = (
        "title",
        "source_kind",
        "source_label",
        "unit",
        "source_hash",
        "config_hash",
        "code_version",
        "started_at",
    )
    text = {key: metadata.get(key, "") for key in text_fields}
    if not all(isinstance(value, str) for value in text.values()):
        return None
    if not text["title"] or text["source_kind"] not in SOURCE_ORDER:
        return None

    counts = {key: metadata.get(key) for key in ("row_count", "flag_count")}
    if not all(type(count) is int and count >= 0 for count in counts.values()):
        return None
    if not _has_columns(_regular_file(path, "observations.csv"), OBSERVATION_COLUMNS):
        return None
    if not _has_columns(_regular_file(path, "flags.csv"), FLAG_COLUMNS):
        return None
    return Run(run_id=path.name, path=path, metadata=metadata, **text, **counts)


@lru_cache(maxsize=1)
def _demo_data() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    profile = read_profile(DEMO_PROFILE)
    observations = demo_observations(DEMO_FILE)
    observations, flags = analyze(observations, profile)
    observations["reason_codes"] = observations["reason_codes"].map(json.dumps)
    flags["evidence"] = flags["evidence"].map(json.dumps)
    profile_bytes = json.dumps(
        profile,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    metadata = {
        "title": "Synthetic Teaching Demo",
        "source_kind": "synthetic_demo",
        "source_label": "SoilSignal teaching fixture",
        "unit": str(observations["unit"].iloc[0]),
        "source_hash": sha256_file(DEMO_FILE),
        "config_hash": hashlib.sha256(profile_bytes.encode("utf-8")).hexdigest(),
        "code_version": __version__,
        "started_at": "",
        "row_count": len(observations),
        "flag_count": len(flags),
    }
    return metadata, observations, flags


def list_runs(run_dir: Path | None, *, include_demo: bool = True) -> list[Run]:
    runs = []
    if run_dir is not None and Path(run_dir).is_dir():
        root = Path(run_dir).resolve()
        for path in root.iterdir():
            if (
                not RUN_ID.fullmatch(path.name)
                or path.is_symlink()
                or not path.is_dir()
            ):
                continue
            run = _stored_run(path)
            if run is not None:
                runs.append(run)

    if include_demo and not any(run.source_kind == "synthetic_demo" for run in runs):
        metadata, _, _ = _demo_data()
        ids = {run.run_id for run in runs}
        run_id = "demo-fixture"
        while run_id in ids:
            run_id += "-builtin"
        runs.append(
            Run(
                run_id=run_id,
                path=None,
                metadata={"run_id": run_id, **metadata},
                **metadata,
            )
        )
    return sorted(runs, key=lambda run: (SOURCE_ORDER[run.source_kind], run.run_id))


def export_path(run: Run, artifact: str) -> Path | None:
    filename = ARTIFACT_FILES.get(artifact)
    if run.path is None or filename is None:
        return None
    return _regular_file(run.path, filename)


def _file_sig(path: Path | None) -> tuple[int, int, int] | None:
    if path is None:
        return None
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def run_cache_key(run: Run) -> tuple:
    """Return an immutable fingerprint that changes whenever run files change."""
    if run.path is None:
        return ("demo", run.run_id, run.config_hash, run.code_version)
    obs_path = export_path(run, "observations")
    flags_path = export_path(run, "flags")
    report_path = export_path(run, "report")
    profile_path = _regular_file(run.path, "profile.json")
    if obs_path is None or flags_path is None:
        raise FileNotFoundError("Stored run artifacts disappeared.")
    return (
        "disk",
        run.run_id,
        str(run.path),
        _file_sig(_regular_file(run.path, "run.json")),
        _file_sig(obs_path),
        _file_sig(flags_path),
        _file_sig(report_path),
        _file_sig(profile_path),
        run.config_hash,
        run.code_version,
    )


def _read_csv(path: Path | None, datetime_columns: tuple[str, ...]) -> pd.DataFrame:
    if path is None:
        raise FileNotFoundError("Run artifact is missing.")
    frame = pd.read_csv(path, dtype=str, na_filter=False, encoding="utf-8-sig")
    for column in datetime_columns:
        frame[column] = pd.to_datetime(
            frame[column], utc=True, format="mixed", errors="coerce"
        )
    return frame


@lru_cache(maxsize=4)
def _cached_run_tables(
    cache_key: tuple,
    obs_path_str: str | None,
    flags_path_str: str | None,
    report_path_str: str | None,
):
    if cache_key[0] == "demo":
        _, observations, flags = _demo_data()
        report = None
    else:
        if obs_path_str is None:
            raise FileNotFoundError("Missing stored observations.")
        observations = _read_csv(Path(obs_path_str), ("timestamp_utc",))
        observations["value"] = pd.to_numeric(observations["value"], errors="coerce")
        flags = _read_csv(
            Path(flags_path_str) if flags_path_str else None,
            ("start_utc", "end_utc", "alert_at_utc"),
        )
        report = _read_json(Path(report_path_str)) if report_path_str else None

    series_list = sorted(
        str(value) for value in observations["series_id"].dropna().unique()
    )
    series_frames = {
        str(key): group
        for key, group in observations.groupby("series_id", sort=False)
    }
    series_flags = {
        str(key): group
        for key, group in flags.groupby("series_id", sort=False)
    }
    return observations, flags, report, series_list, series_frames, series_flags


def load_run_cached_info(run: Run):
    """Return cached immutable tables and per-series partitions for a run."""
    key = run_cache_key(run)
    if run.path is None:
        return key, *_cached_run_tables(key, None, None, None)
    obs_path = export_path(run, "observations")
    flags_path = export_path(run, "flags")
    report_path = export_path(run, "report")
    if run.source_kind == "field" and (report_path is None or None in key[3:8]):
        raise OSError("The field run changed during loading.")
    return (
        key,
        *_cached_run_tables(
            key,
            str(obs_path) if obs_path is not None else None,
            str(flags_path) if flags_path is not None else None,
            str(report_path) if report_path is not None else None,
        ),
    )


def load_run(run: Run) -> tuple[pd.DataFrame, pd.DataFrame, dict | None]:
    _, observations, flags, report, _, _, _ = load_run_cached_info(run)
    return observations.copy(), flags.copy(), report


def _epoch_seconds_array(series: pd.Series) -> np.ndarray:
    if series.empty:
        return np.empty(0, dtype=np.float64)
    div = _TIME_UNIT_DIVISORS[series.dt.unit]
    return series.astype("int64").to_numpy(dtype=np.float64) / div


@lru_cache(maxsize=24)
def _cached_series_bundle(
    cache_key: tuple,
    obs_path_str: str | None,
    flags_path_str: str | None,
    report_path_str: str | None,
    series_id: str,
    profile_path_str: str | None,
    is_field: bool,
):
    from .events import index_events

    observations, flags, _report, _series_list, series_frames, series_flags_map = (
        _cached_run_tables(cache_key, obs_path_str, flags_path_str, report_path_str)
    )
    s_frame = series_frames.get(series_id)
    if s_frame is None:
        s_frame = observations.iloc[:0]
    s_flags = series_flags_map.get(series_id)
    if s_flags is None:
        s_flags = flags.iloc[:0]

    events, by_observation = index_events(s_flags)

    reasons_by_observation = reasons_map(s_flags)
    if is_field:
        if "qc_eligible" not in s_frame or not s_frame["qc_eligible"].isin(["True", "False"]).all():
            raise ValueError("Stored field run has no reliable eligibility data.")
        s_frame = s_frame.assign(_evidence=[
            category(status, eligible, reasons_by_observation.get(oid, ()))
            for oid, status, eligible in zip(s_frame.observation_id, s_frame.status, s_frame.qc_eligible)
        ])

    valid_mask = s_frame["timestamp_utc"].notna()
    has_nat = not bool(valid_mask.all())
    valid_sorted = s_frame.loc[valid_mask].sort_values("timestamp_utc", kind="stable")
    valid_seconds = _epoch_seconds_array(valid_sorted["timestamp_utc"])
    finite_mask = np.isfinite(
        valid_sorted["value"].to_numpy(dtype=np.float64, na_value=np.nan)
    )
    fixed_scale_values = valid_sorted.loc[finite_mask, "value"].to_numpy(
        dtype=np.float64
    )

    if not valid_sorted.empty:
        baghdad_dt = valid_sorted["timestamp_utc"].dt.tz_convert(BAGHDAD)
        short_strs = baghdad_dt.dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        full_strs = [f"{s} {BAGHDAD_LABEL}" for s in short_strs]
    else:
        short_strs = []
        full_strs = []

    qc_eligible = (
        valid_sorted["qc_eligible"].astype(str).eq("True").to_numpy()
        if "qc_eligible" in valid_sorted
        else np.ones(len(valid_sorted), dtype=bool)
    )
    out_of_range = (
        valid_sorted["reason_codes"]
        .str.contains(r"RANGE_(?:HARD|DOCUMENTED)")
        .to_numpy()
        if "reason_codes" in valid_sorted
        else np.zeros(len(valid_sorted), dtype=bool)
    )

    threshold = None
    gaps = []
    gap_records = []
    if not is_field:
        gaps = sorted({(event["start_utc"], event["end_utc"]) for event in events.values()
                       if event["reason_code"] == "GAP" and event["start_utc"] < event["end_utc"]})
    if is_field and profile_path_str:
        threshold = gap_threshold(read_profile(Path(profile_path_str)), series_id)
        if threshold is not None and len(valid_seconds) > 1:
            elapsed = np.diff(valid_seconds)
            gap_idx = np.flatnonzero(elapsed > threshold)
            ts_col = valid_sorted["timestamp_utc"]
            for idx in gap_idx:
                b_ts = ts_col.iat[int(idx)]
                e_ts = ts_col.iat[int(idx) + 1]
                gaps.append((b_ts, e_ts))
                gap_records.append(
                    (
                        float(valid_seconds[int(idx)]),
                        float(valid_seconds[int(idx) + 1]),
                        full_strs[int(idx)],
                        full_strs[int(idx) + 1],
                    )
                )

    return {
        "series_frame": s_frame,
        "valid_sorted": valid_sorted,
        "valid_seconds": valid_seconds,
        "has_nat": has_nat,
        "finite_mask": finite_mask,
        "fixed_scale_values": fixed_scale_values,
        "short_strs": short_strs,
        "full_strs": full_strs,
        "qc_eligible": qc_eligible,
        "out_of_range": out_of_range,
        "events": events,
        "by_observation": by_observation,
        "reasons_by_observation": reasons_by_observation,
        "threshold": threshold,
        "gaps": gaps,
        "gap_records": gap_records,
        "max_seconds": float(valid_seconds[-1]) if len(valid_seconds) else None,
        "min_seconds": float(valid_seconds[0]) if len(valid_seconds) else None,
    }


def series_bundle(run: Run, series_id: str, *, is_field: bool = False, expected_key=None) -> dict:
    """Return cached per-series sorted frames, event index, timestamps, and gaps."""
    key = run_cache_key(run)
    if expected_key is not None and key != expected_key:
        raise OSError("The selected run changed during the request.")
    if run.path is None:
        return _cached_series_bundle(key, None, None, None, series_id, None, is_field)
    obs_path = export_path(run, "observations")
    flags_path = export_path(run, "flags")
    report_path = export_path(run, "report")
    profile_path = _regular_file(run.path, "profile.json") if is_field else None
    return _cached_series_bundle(
        key,
        str(obs_path) if obs_path is not None else None,
        str(flags_path) if flags_path is not None else None,
        str(report_path) if report_path is not None else None,
        series_id,
        str(profile_path) if profile_path is not None else None,
        is_field,
    )
