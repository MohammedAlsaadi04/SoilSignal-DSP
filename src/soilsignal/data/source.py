"""Acquire, verify, and audit the public Mendeley Data V2 archive."""

import csv
import hashlib
import shutil
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

from .mendeley import (
    RELATIVE_MOISTURE_UNIT,
    SOURCE_TIMEZONE,
    SUT_FILE,
    load_mendeley,
    source_root,
)

SOURCE_DOI = "10.17632/c837v6p8ph.2"
SOURCE_URL = "https://data.mendeley.com/datasets/c837v6p8ph/2"
ARCHIVE_METADATA_URL = (
    "https://data.mendeley.com/api/datasets-v2/datasets/c837v6p8ph/zip?version=2"
)
ARCHIVE_URL = "https://data.mendeley.com/public-api/zip/c837v6p8ph/download/2"
ARCHIVE_NAME = "c837v6p8ph-2.zip"
ARCHIVE_SIZE = 44_483_799
ARCHIVE_SHA256 = "a6043b8e44db7adfdfc5a7f5ff8157a0ed38d29a861a1555dcd73d0cec9853e8"
CHUNK_SIZE = 1 << 20


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verify_archive(path: Path) -> None:
    if path.stat().st_size != ARCHIVE_SIZE or _sha256(path) != ARCHIVE_SHA256:
        raise ValueError(
            f"{path} does not match the published Mendeley V2 archive size and SHA-256"
        )


def _store_archive(target: Path, supplied: Path | None) -> str:
    if supplied is not None:
        _verify_archive(supplied)
    if target.exists():
        _verify_archive(target)
        return "existing verified local archive"

    with TemporaryDirectory(prefix="archive-", dir=target.parent) as temp:
        staged = Path(temp) / ARCHIVE_NAME
        if supplied is not None:
            shutil.copyfile(supplied, staged)
            method = "provided archive, verified against publisher SHA-256"
        else:
            request = Request(ARCHIVE_URL, headers={"User-Agent": "SoilSignal/0.3"})
            try:
                with (
                    urlopen(request, timeout=90) as response,
                    staged.open("wb") as handle,
                ):
                    total = 0
                    while chunk := response.read(CHUNK_SIZE):
                        total += len(chunk)
                        if total > ARCHIVE_SIZE:
                            raise ValueError(
                                "Mendeley download exceeds the verified V2 archive size"
                            )
                        handle.write(chunk)
            except (URLError, TimeoutError) as error:
                raise ValueError(
                    "Could not download Mendeley V2. Supply the official ZIP from the DOI page."
                ) from error
            method = "publisher Download All endpoint"
        _verify_archive(staged)
        staged.replace(target)
    return method


def _members(archive: ZipFile):
    seen = set()
    for member in archive.infolist():
        relative = PurePosixPath(member.filename)
        parts = member.filename.rstrip("/").split("/")
        mode = (member.external_attr >> 16) & 0o170000
        comparison_key = relative.as_posix().casefold()
        if (
            relative.is_absolute()
            or any(
                part in ("", ".", "..") or "\\" in part or ":" in part for part in parts
            )
            or mode not in (0, 0o040000, 0o100000)
            or comparison_key in seen
        ):
            raise ValueError(f"Unsafe or duplicate ZIP member: {member.filename!r}")
        seen.add(comparison_key)
        if not member.is_dir():
            yield member, Path(*relative.parts)


def _extract_archive(archive_path: Path, extracted: Path) -> list[dict]:
    extract = not extracted.exists()
    manifest = []
    with (
        ZipFile(archive_path) as archive,
        TemporaryDirectory(prefix="extract-", dir=extracted.parent) as temp,
    ):
        staging = Path(temp) / "files" if extract else extracted
        for member, relative in _members(archive):
            destination = staging / relative
            with archive.open(member) as original:
                digest = hashlib.sha256()
                if extract:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as output:
                        while chunk := original.read(CHUNK_SIZE):
                            output.write(chunk)
                            digest.update(chunk)
                else:
                    digest = hashlib.file_digest(original, "sha256")
                    if (
                        not destination.is_file()
                        or _sha256(destination) != digest.hexdigest()
                    ):
                        raise ValueError(
                            f"Existing extraction differs at {relative}. Use a fresh data directory."
                        )
            manifest.append(
                {
                    "archive_path": member.filename,
                    "size_bytes": member.file_size,
                    "sha256": digest.hexdigest(),
                }
            )
        if extract:
            staging.replace(extracted)
    return manifest


def _audit_csv(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        columns = next(reader)
        result = {"columns": columns, "rows": 0}
        if "is_raw" in columns:
            column = columns.index("is_raw")
            origins: dict[str, int] = {}
            for row in reader:
                marker = row[column]
                origins[marker] = origins.get(marker, 0) + 1
            result.update(rows=sum(origins.values()), is_raw_counts=origins)
        else:
            result["rows"] = sum(1 for _ in reader)
    return result


def _audit_native(root: Path) -> dict:
    frame = load_mendeley(root)
    native = pd.read_csv(root / SUT_FILE, dtype="string", keep_default_na=False)
    combined = pd.read_csv(
        root / SUT_FILE.with_name("MEASUREMENT_all.csv"),
        dtype="string",
        keep_default_na=False,
    )
    combined = combined.loc[combined["fk_iot_node"].str.startswith("SUT")]
    source_fields = native.columns.drop("#")
    native_keyed = native[source_fields].set_index("pk_measurement").sort_index()
    combined_keyed = combined[source_fields].set_index("pk_measurement").sort_index()
    per_sensor = []
    for key, group in frame.groupby("series_id", sort=True):
        time = group["timestamp_utc"]
        unique_valid_time = time.sort_values().diff().dt.total_seconds().dropna()
        delta = unique_valid_time[unique_valid_time.gt(0)]
        value = group["value"]
        per_sensor.append(
            {
                "series_id": key,
                "rows": len(group),
                "start_utc": time.min().isoformat(),
                "end_utc": time.max().isoformat(),
                "non_increasing_source_order": bool(
                    time.dropna().is_monotonic_decreasing
                ),
                "duplicate_timestamp_excess_rows": int(
                    time.dropna().duplicated().sum()
                ),
                "positive_delta_mode_seconds": float(delta.mode().iloc[0])
                if not delta.empty
                else None,
                "positive_delta_quantiles_seconds": {
                    str(percentile): float(delta.quantile(percentile))
                    if not delta.empty
                    else None
                    for percentile in (0.25, 0.5, 0.75, 0.95)
                },
                "value_min": float(value.min()),
                "value_max": float(value.max()),
                "outside_relative_scale": int((value.lt(0) | value.gt(100)).sum()),
            }
        )

    value = frame["value"]
    return {
        "rows": len(frame),
        "source_order": frame.attrs["source_order"],
        "unique_sensor_ids": frame["series_id"].nunique(),
        "duplicate_source_key_excess_rows": int(frame["source_key"].duplicated().sum()),
        "duplicate_timestamp_excess_rows": sum(
            row["duplicate_timestamp_excess_rows"] for row in per_sensor
        ),
        "rows_with_duplicate_timestamp": int(
            frame.duplicated(["series_id", "timestamp_utc"], keep=False).sum()
        ),
        "timestamp_status_counts": frame["timestamp_status"].value_counts().to_dict(),
        "blank_source_units": int(native["unit_of_measure"].eq("").sum()),
        "blank_uncalibrated_values": int(native["uncalibrated_value"].eq("").sum()),
        "invalid_or_missing_moisture_values": int(value.isna().sum()),
        "generic_value_differs_from_moisture": int(
            pd.to_numeric(native["value"], errors="coerce").ne(value).sum()
        ),
        "min": float(value.min()),
        "max": float(value.max()),
        "below_relative_scale": int(value.lt(0).sum()),
        "above_relative_scale": int(value.gt(100).sum()),
        "all_export_sut_fields_match_by_measurement_key": bool(
            native_keyed.equals(combined_keyed)
        ),
        "all_export_sut_order_mismatch_rows": int(
            native["pk_measurement"]
            .reset_index(drop=True)
            .ne(combined["pk_measurement"].reset_index(drop=True))
            .sum()
        ),
        "per_sensor": per_sensor,
    }


def acquire_and_audit(work_dir: Path, *, archive: Path | None = None) -> dict:
    """Verify the complete archive and return a reproducible manifest and source audit."""
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    archive_path = work_dir / ARCHIVE_NAME
    method = _store_archive(
        archive_path, Path(archive) if archive is not None else None
    )
    extracted = work_dir / "extracted"
    files = _extract_archive(archive_path, extracted)
    root = source_root(extracted)

    readme = (root / "README.md").read_text(encoding="utf-8-sig")
    dictionary = (root / "DATA_DICTIONARY.md").read_text(encoding="utf-8-sig")
    for record in files:
        path = extracted / record["archive_path"]
        if path.suffix.casefold() == ".csv":
            record.update(_audit_csv(path))

    return {
        "schema_version": 1,
        "source_doi": SOURCE_DOI,
        "source_version": 2,
        "source_title": "Soil Moisture, Irrigation Actuator and Weather Dataset from a Multi-Sector Precision-Irrigation",
        "source_authors": [
            "Tommaso Adamo",
            "Lucio Colizzi",
            "Giovanni Dimauro",
            "Emanuela Guerriero",
            "Nunzia Lomonte",
        ],
        "source_publication_date": "2026-09-14",
        "source_url": SOURCE_URL,
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "archive_url": ARCHIVE_URL,
        "archive_metadata_url": ARCHIVE_METADATA_URL,
        "archive_filename": ARCHIVE_NAME,
        "archive_size_bytes": ARCHIVE_SIZE,
        "archive_sha256": ARCHIVE_SHA256,
        "archive_staged_at_utc": datetime.fromtimestamp(
            archive_path.stat().st_mtime, UTC
        ).isoformat(),
        "archive_acquisition": method,
        "extracted_root": str(root),
        "selected_file": SUT_FILE.as_posix(),
        "files": files,
        "documentation": {
            "readme_reports_version_1": "**Version:** 1.0" in readme,
            "readme_reports_doi_placeholder": "[assigned by Mendeley Data on publication]"
            in readme,
            "readme_lists_publisher_file_manifest": "file_manifest.csv" in readme,
            "publisher_file_manifest_in_archive": (
                root / "file_manifest.csv"
            ).is_file(),
            "time_zone": SOURCE_TIMEZONE,
            "time_zone_documented_in_dictionary": SOURCE_TIMEZONE in dictionary,
            "relative_moisture_unit": RELATIVE_MOISTURE_UNIT,
            "relative_scale_bounds": [0, 100],
            "retained_fields": {
                "series_id": "fk_iot_node",
                "source_key": "pk_measurement",
                "timestamp_original": "measurement_date",
                "raw_value": "humidity_percentage",
                "source_row": "one-based data row after the header",
            },
        },
        "forensics": _audit_native(root),
    }
