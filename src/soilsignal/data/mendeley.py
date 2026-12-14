"""Normalize native soil-moisture records from the pinned Mendeley V2 archive."""

from pathlib import Path

import numpy as np
import pandas as pd

SUT_FILE = Path("01_raw_data/raw_sensor/MEASUREMENT_sut.csv")
SOURCE_ID = "mendeley_c837v6p8ph_v2"
SOURCE_TIMEZONE = "Europe/Rome"
RELATIVE_MOISTURE_UNIT = "relative %"
SOURCE_COLUMNS = (
    "pk_measurement",
    "fk_iot_node",
    "measurement_date",
    "humidity_percentage",
)


def source_root(extracted: Path) -> Path:
    """Find the dataset root with or without the publisher's outer directory."""
    extracted = Path(extracted)
    roots = [
        path
        for path in (extracted, *extracted.glob("*/"))
        if (path / SUT_FILE).is_file()
    ]
    if len(roots) != 1:
        raise ValueError(
            f"Expected exactly one native moisture file at {SUT_FILE} under {extracted}"
        )
    return roots[0]


def _normalize_timestamps(original: pd.Series) -> tuple[pd.Series, pd.Series]:
    valid_format = original.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
    naive = pd.to_datetime(
        original.where(valid_format), format="%Y-%m-%d %H:%M:%S", errors="coerce"
    )
    localized = naive.dt.tz_localize(
        SOURCE_TIMEZONE, ambiguous="NaT", nonexistent="NaT"
    )
    status = pd.Series("valid", index=original.index, dtype="string")
    status.loc[naive.isna()] = "invalid"
    status.loc[original.eq("")] = "missing"

    unresolved = naive.notna() & localized.isna()
    if unresolved.any():
        # A temporary fold probe distinguishes the two DST cases. Its result is
        # used only for the reason code, never as the normalized timestamp.
        fold_probe = naive.loc[unresolved].dt.tz_localize(
            SOURCE_TIMEZONE, ambiguous=True, nonexistent="NaT"
        )
        status.loc[fold_probe.index] = "ambiguous_local_time"
        status.loc[fold_probe[fold_probe.isna()].index] = "nonexistent_local_time"
    return localized.dt.tz_convert("UTC"), status


def load_mendeley(extracted: Path) -> pd.DataFrame:
    """Read only the native SUT file, preserving source row order and literals."""
    root = source_root(extracted)
    original = pd.read_csv(root / SUT_FILE, dtype="string", keep_default_na=False)
    missing = set(SOURCE_COLUMNS).difference(original.columns)
    if missing:
        raise ValueError(
            f"Mendeley moisture file is missing columns: {', '.join(sorted(missing))}"
        )
    if original.empty:
        raise ValueError("Mendeley moisture file is empty")

    timestamp, timestamp_status = _normalize_timestamps(original["measurement_date"])
    source_row = pd.Series(
        range(1, len(original) + 1), index=original.index, dtype="int64"
    )
    raw_value = original["humidity_percentage"]
    value = pd.to_numeric(raw_value, errors="coerce").astype("Float64")
    value = value.where(np.isfinite(value))
    sensor_id = original["fk_iot_node"]

    observations = pd.DataFrame(
        {
            "observation_id": SOURCE_ID + ":sut:" + source_row.astype("string"),
            "series_id": sensor_id,
            "timestamp_original": original["measurement_date"],
            "timestamp_utc": timestamp,
            "raw_value": raw_value,
            "value": value,
            "unit": RELATIVE_MOISTURE_UNIT,
            "source_file": SUT_FILE.as_posix(),
            "source_row": source_row,
            "sample_origin": "native",
            "source_key": original["pk_measurement"],
            "source_dataset": SOURCE_ID,
            "source_version": 2,
            "sensor_id": sensor_id,
            "channel": "soil_moisture",
            "timestamp_status": timestamp_status,
        }
    )
    observations.attrs["source_order"] = "descending"
    return observations
