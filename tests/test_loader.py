from pathlib import Path
from soilsignal.data.loader import load_demo_fixture


def test_demo_csv_loads_with_standard_schema():
    root = Path(__file__).resolve().parents[1]
    frame = load_demo_fixture(root / "data/fixtures/demo_soil_telemetry.csv")
    assert len(frame) > 100
    assert frame["timestamp"].dt.tz is not None
    assert set(frame["sector_id"].dropna().unique()) == {"DEMO-01"}
