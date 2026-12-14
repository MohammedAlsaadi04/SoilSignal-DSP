"""Add one optional synthetic replay to SoilSignal's existing run selector."""
import argparse
import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from soilsignal.qc.engine import analyze
from soilsignal.runs import PROJECT_ROOT, demo_observations, read_profile, sha256_file, write_run


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "data" / "runs")
    args = cli.parse_args()
    start = datetime(2026, 10, 1, tzinfo=UTC)
    profile = read_profile(PROJECT_ROOT / "config" / "qc_demo.json")
    with TemporaryDirectory() as temp:
        fixture = Path(temp) / "synthetic_jump_replay.csv"
        with fixture.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp", "sector_id", "soil_moisture_pct"])
            for series, tail in (
                ("01-shared-prefix", [46]),
                ("02-single-spike", [46, 34, 34]),
                ("03-sustained-step", [46, 46, 46]),
            ):
                for i, value in enumerate([34] * 5 + tail):
                    writer.writerow([(start + timedelta(minutes=10 * i)).isoformat(), series, value])
        observations, flags = analyze(demo_observations(fixture), profile)
        run = write_run(
            args.run_dir,
            kind="synthetic_demo",
            title="DSP Course Demo: One Jump, Two Outcomes",
            source_label="Synthetic jump replay",
            source_hash=sha256_file(fixture),
            observations=observations,
            flags=flags,
            profile=profile,
            provenance={"fixture": fixture.name, "generated_by": "scripts/dsp_course_demo.py"},
            started_at=datetime.now(UTC),
        )
    print(run)


if __name__ == "__main__":
    main()
