"""Write self-contained, inspectable QC runs for the CLI and the local web UI."""

import hashlib
import json
import platform
import subprocess
import tempfile
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_text(data: dict) -> str:
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def read_profile(path: Path) -> dict:
    with path.open(encoding="utf-8") as profile_file:
        profile = json.load(profile_file)
    if not isinstance(profile, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return profile


def _code_version() -> str:
    digest = hashlib.sha256()
    package_dir = Path(__file__).parent
    code = [
        path
        for path in package_dir.rglob("*")
        if path.suffix in {".py", ".html", ".css", ".js"}
    ]
    for path in sorted(code):
        digest.update(path.relative_to(package_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    try:
        release = version("soilsignal-dsp-qc")
    except PackageNotFoundError:
        release = "source"
    return f"{release}+{digest.hexdigest()[:16]}"


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def demo_observations(path: Path) -> pd.DataFrame:
    """Preserve fixture source fields while presenting the canonical QC columns."""
    source = pd.read_csv(path, dtype=str, keep_default_na=False)
    source_rows = pd.RangeIndex(1, len(source) + 1)
    return source.assign(
        observation_id=[f"demo:{row}" for row in source_rows],
        series_id=source["sector_id"],
        timestamp_original=source["timestamp"],
        timestamp_utc=pd.to_datetime(source["timestamp"], utc=True, errors="coerce"),
        raw_value=source["soil_moisture_pct"],
        value=pd.to_numeric(source["soil_moisture_pct"], errors="coerce"),
        unit="% (synthetic fixture scale)",
        source_file=path.name,
        source_row=source_rows,
        sample_origin="synthetic",
    )


def field_report(observations: pd.DataFrame, flags: pd.DataFrame) -> dict:
    grouped = observations.groupby("series_id", sort=True, dropna=False)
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
    sensor_summary = []
    for series_id, series in grouped:
        coverage = series["qc_eligible"].mean() if "qc_eligible" in series else None
        sensor_summary.append(
            {
                "series_id": str(series_id),
                "observations": len(series),
                "eligible_fraction": round(float(coverage), 6)
                if coverage is not None
                else None,
                "status_counts": series["status"].value_counts().to_dict(),
                "check_coverage": {
                    key: int(series[key].sum()) for key in coverage_columns
                },
            }
        )
    example_fields = [
        "series_id",
        "observation_id",
        "reason_code",
        "status",
        "start_utc",
        "end_utc",
        "evidence",
    ]
    examples = flags.drop_duplicates(["series_id", "reason_code"]).head(24)
    return {
        "schema_version": 1,
        "mode": "descriptive_field_review",
        "profile_interpretation": (
            "Exploratory field thresholds on relative probe output. Counts describe flagged records "
            "and intervals. Controlled accuracy is reported in the synthetic benchmark."
        ),
        "status_counts": observations["status"].value_counts().to_dict(),
        "reason_counts": flags["reason_code"].value_counts().to_dict(),
        "series": sensor_summary,
        "examples": [
            {
                name: row[name] if name == "evidence" else str(row[name])
                for name in example_fields
            }
            for _, row in examples.iterrows()
        ],
    }


def write_run(
    run_root: Path,
    *,
    kind: str,
    title: str,
    source_label: str,
    source_hash: str,
    observations: pd.DataFrame,
    flags: pd.DataFrame,
    profile: dict,
    report: dict | None = None,
    seed: int | None = None,
    provenance: dict | None = None,
    started_at: datetime | None = None,
) -> Path:
    """Publish the directory atomically so readers always see complete runs."""
    run_root.mkdir(parents=True, exist_ok=True)
    started_at = started_at or datetime.now(UTC)
    run_id = f"{kind}-{started_at:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    profile_text = _json_text(profile)
    canonical_profile = json.dumps(
        profile, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    unit_values = observations["unit"].dropna().astype(str).unique()
    units = [unit for unit in unit_values if unit]
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "title": title,
        "source_kind": kind,
        "source_label": source_label,
        "source_hash": source_hash,
        "config_hash": hashlib.sha256(canonical_profile.encode()).hexdigest(),
        "code_version": _code_version(),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "started_at": started_at.isoformat(),
        "seed": seed,
        "unit": units[0] if len(units) == 1 else " / ".join(units),
        "row_count": len(observations),
        "flag_count": len(flags),
        "source": provenance or {},
    }
    with tempfile.TemporaryDirectory(prefix=".writing-", dir=run_root) as stage_dir:
        stage = Path(stage_dir) / run_id
        stage.mkdir()
        export = observations.assign(
            reason_codes=observations["reason_codes"].map(json.dumps)
        )
        export.to_csv(stage / "observations.csv", index=False, lineterminator="\n")
        evidence_export = flags.assign(evidence=flags["evidence"].map(json.dumps))
        evidence_export.to_csv(stage / "flags.csv", index=False, lineterminator="\n")
        (stage / "profile.json").write_text(
            profile_text, encoding="utf-8", newline="\n"
        )
        if report is not None:
            (stage / "report.json").write_text(
                _json_text(report), encoding="utf-8", newline="\n"
            )
        metadata["outputs"] = {
            item.name: sha256_file(item) for item in sorted(stage.iterdir())
        }
        (stage / "run.json").write_text(
            _json_text(metadata), encoding="utf-8", newline="\n"
        )
        stage.rename(run_root / run_id)
    return run_root / run_id
