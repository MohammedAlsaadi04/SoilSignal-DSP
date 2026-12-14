from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "timestamp",
    "sector_id",
    "soil_moisture_pct",
    "soil_ec_us_cm",
    "soil_ph",
    "irrigation_state",
}


def load_demo_fixture(path: str | Path) -> pd.DataFrame:
    """Load only the bundled synthetic demo fixture. This is not a Mendeley adapter."""
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required normalized columns: {sorted(missing)}")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame["sector_id"] = frame["sector_id"].astype("string")
    for column in ("soil_moisture_pct", "soil_ec_us_cm", "soil_ph"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.sort_values(["sector_id", "timestamp"], kind="stable").reset_index(drop=True)
    return frame
